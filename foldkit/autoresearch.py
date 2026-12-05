"""Pure selection, curriculum, and logging logic for Karpathy-style autoresearch."""
from __future__ import annotations

import json
from pathlib import Path

from .eval_suite import CATEGORIES
from .harnesses import fatal_provider_error

TSV_COLUMNS = (
    "round", "timestamp", "model", "target_category", "target_garment",
    "dev_folded", "dev_total", "dev_rate",
    "pant_short", "pant_long", "top_short", "top_long",
    "median_steps", "unstable", "cost_usd", "decision", "reason",
)


def should_keep(candidate: dict, champion: dict, max_category_drop: int = 1) -> tuple[bool, str]:
    """Decide whether to promote a candidate work/ library over the current champion.

    Enforces a per-category regression guard, then promotes on strictly more
    folds (or tied folds with strictly faster median steps and no more
    simulator instability).
    """
    cand_cats = candidate.get("by_category") or {}
    champ_cats = champion.get("by_category") or {}
    for cat, ch in champ_cats.items():
        c_folded = (cand_cats.get(cat) or {}).get("folded", 0)
        if c_folded < ch["folded"] - max_category_drop:
            return (
                False,
                f"regression in {cat}: {c_folded}/{ch['total']} vs champion {ch['folded']}/{ch['total']}",
            )

    cand_f, champ_f = int(candidate.get("folded", 0)), int(champion.get("folded", 0))
    if cand_f > champ_f:
        return True, f"improved folds {champ_f} -> {cand_f}"
    if cand_f < champ_f:
        return False, f"fewer folds {cand_f} < {champ_f}"

    cand_u, champ_u = int(candidate.get("unstable", 0)), int(champion.get("unstable", 0))
    cand_med = candidate.get("median_steps_folded")
    champ_med = champion.get("median_steps_folded")
    if cand_f > 0 and cand_u <= champ_u and cand_med is not None and champ_med is not None:
        if cand_med < champ_med - 5.0:
            return True, f"tied folds ({cand_f}), faster median steps {champ_med:.0f} -> {cand_med:.0f}"
    return False, f"no improvement (tied at {cand_f} folds)"


def meets_target(summary: dict, target_rate: float | None, min_category_rate: float) -> bool:
    """Whether a Dev summary meets both overall and per-category stopping thresholds."""
    if target_rate is None:
        return False
    if float(summary.get("rate", 0.0)) < target_rate:
        return False
    cats = summary.get("by_category") or {}
    if not cats:
        return False
    return all(float(stats.get("rate", 0.0)) >= min_category_rate for stats in cats.values())


def pick_next_target(train_garments: dict[str, list[str]], dev_summary: dict,
                     round_idx: int, num_seeds: int = 8, seed_base: int = 100,
                     skip_categories: set[str] | None = None) -> dict:
    """Choose the next practice garment and disjoint seed block from the weakest Dev category.

    If ``skip_categories`` is given (e.g. a category that was just discarded),
    prefer another lagging category when alternatives exist so plateau detection
    never gets stuck retrying one hard category while others haven't been tried.
    """
    available = [c for c in CATEGORIES if train_garments.get(c)]
    for c in train_garments:
        if c not in available and train_garments[c]:
            available.append(c)
    if not available:
        raise ValueError("train_garments has no garments")

    candidates = [c for c in available if not skip_categories or c not in skip_categories]
    if not candidates:
        candidates = available

    by_cat = dev_summary.get("by_category") or {}
    # Sort by lowest Dev rate, breaking ties by curriculum order.
    chosen_cat = min(
        candidates,
        key=lambda c: (float((by_cat.get(c) or {}).get("rate", 0.0)), available.index(c)),
    )
    pool = train_garments[chosen_cat]
    garment = pool[(round_idx - 1) % len(pool)]
    start_seed = seed_base + (round_idx - 1) * num_seeds
    seeds = list(range(start_seed, start_seed + num_seeds))
    return {"kind": chosen_cat, "garment": garment, "seeds": seeds}


def load_train_split(path: Path) -> dict[str, list[str]]:
    """Load splits/train.json as {kind: [garment_name, ...]}."""
    raw = json.loads(Path(path).read_text())
    if isinstance(raw, dict) and isinstance(raw.get("garments"), dict):
        return {k: list(v) for k, v in raw["garments"].items()}
    if isinstance(raw, dict):
        return {k: list(v) for k, v in raw.items() if isinstance(v, list)}
    raise ValueError("train split must be a JSON object mapping category -> [garment, ...]")


def extract_round_cost(practice_dir: Path) -> float:
    """Sum total_cost_usd from agent-result.json and consolidation-result.json."""
    total = 0.0
    for name in ("agent-result.json", "consolidation-result.json"):
        file = practice_dir / name
        if file.is_file():
            data = json.loads(file.read_text())
            total += float((data.get("usage") or {}).get("total_cost_usd", 0.0))
    return round(total, 4)


def actor_failure(practice_dir: Path) -> str | None:
    """Why a practice session must not be scored, or None if it ran normally.

    A session that died on a billing/credential error, or errored before any
    model call, leaves either nothing new or work cut off mid-experiment.
    """
    file = practice_dir / "agent-result.json"
    if not file.is_file():
        return "practice produced no agent-result.json"
    data = json.loads(file.read_text())
    status = str(data.get("status") or "")
    if data.get("fatal_error"):
        return f"fatal provider error: {data['fatal_error']}"
    if not status.startswith("error"):
        return None
    fatal = fatal_provider_error(status, str(data.get("text") or ""))
    if fatal:
        return f"fatal provider error: {fatal}"
    usage = data.get("usage") or {}
    tokens = int(usage.get("total_input_tokens", 0) or 0) + int(usage.get("total_output_tokens", 0) or 0)
    if tokens == 0 and int(usage.get("num_turns", 0) or 0) == 0:
        return f"actor ended with status {status!r} and no recorded model usage"
    return None


def append_tsv(path: Path, row: dict) -> None:
    """Append one autoresearch record to results.tsv, writing the header if new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8") as fh:
        if write_header:
            fh.write("\t".join(TSV_COLUMNS) + "\n")
        values = []
        for col in TSV_COLUMNS:
            val = row.get(col, "")
            values.append("" if val is None else str(val).replace("\t", " ").replace("\n", " "))
        fh.write("\t".join(values) + "\n")


def format_cat_cell(summary: dict, cat: str) -> str:
    stats = (summary.get("by_category") or {}).get(cat)
    if not stats:
        return "-"
    return f"{stats['folded']}/{stats['total']}"
