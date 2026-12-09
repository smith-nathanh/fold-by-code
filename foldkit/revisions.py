"""Stage a committed folding policy without switching the actor's working tree."""
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def resolve_revision(work_dir: Path, revision: str) -> str:
    """Pin a work/ Git ref to a commit before consuming practice episodes."""
    work_dir = Path(work_dir).resolve()
    if not (work_dir / ".git").exists():
        raise ValueError(f"expected a Git repository at {work_dir}")
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("provide a work/ Git revision")

    git = ["git", "-C", str(work_dir)]
    resolved = subprocess.run(
        [*git, "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"],
        capture_output=True, text=True,
    )
    if resolved.returncode:
        raise ValueError(f"unknown work/ commit: {revision!r}")
    return resolved.stdout.strip()


def resolve_policy_revision(work_dir: Path, revision: str) -> str:
    """Pin a comparison ref and verify that its work.fold entrypoint exists."""
    commit = resolve_revision(work_dir, revision)
    # Read the commit tree directly; practice fixtures can make a full checkout large.
    listing = subprocess.check_output(
        ["git", "-C", str(work_dir), "ls-tree", "-r", commit, "--",
         "fold.py", "fold/__init__.py", "fold/__main__.py"], text=True,
    )
    entries = {line.split("\t")[1]: line.split(" ")[0] for line in listing.splitlines()}
    # python -m chooses a regular package over a sibling module and executes __main__.
    path = "fold.py" if "fold.py" in entries and "fold/__init__.py" not in entries else "fold/__main__.py"
    if entries.get(path) not in ("100644", "100755"):
        raise ValueError(f"work/ revision {revision!r} ({commit[:10]}) has no runnable work.fold entrypoint")
    return commit


@contextmanager
def policy_revision(work_dir: Path, revision: str):
    """Yield (full commit ID, temporary workspace) for a standalone policy run.

    The caller runs Python with this workspace as its cwd and import path.
    Git uses a private index and work tree, leaving local edits and staged
    changes in the actor's repository intact.
    """
    work_dir = Path(work_dir).resolve()
    commit = resolve_revision(work_dir, revision)
    workspace = work_dir.parent
    scratch = workspace / "scratch"
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=scratch, prefix="policy-") as temp:
        run_dir = Path(temp)
        checkout = run_dir / "work"
        checkout.mkdir()
        subprocess.run(
            ["git", "-C", str(work_dir), "--work-tree=" + str(checkout), "read-tree", "--reset", "-u",
             "--no-sparse-checkout", commit],
            env={**os.environ, "GIT_INDEX_FILE": str(run_dir / "index")},
            check=True, capture_output=True,
        )
        for path in checkout.rglob("*"):
            if path.is_symlink():
                rel = path.relative_to(checkout)
                target = path.resolve()
                if not target.is_relative_to(checkout):
                    raise ValueError(f"policy link points outside committed work/: {rel}")
                # The verifier skips Python file and directory symlinks when
                # attributing live actions to a control-code snapshot.
                if path.suffix == ".py" or (target.is_dir() and any(target.rglob("*.py"))):
                    raise ValueError(f"policy Python code must use regular files: {rel}")
        (run_dir / "foldkit").symlink_to(workspace / "foldkit", target_is_directory=True)
        if (workspace / "session.json").is_file():
            (run_dir / "session.json").symlink_to(workspace / "session.json")
        (run_dir / "scratch").mkdir()
        yield commit, run_dir
