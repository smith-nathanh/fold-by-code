"""Identify the Python control files in a work/ checkout or Git revision."""
import hashlib
from pathlib import Path


SKIP_DIRS = {".git", "__pycache__", "tests", "fixtures", ".pytest_cache"}


def is_control_file(rel: Path) -> bool:
    return (rel.suffix == ".py" and not SKIP_DIRS.intersection(rel.parts[:-1])
            and not rel.name.startswith("test_") and not rel.name.endswith("_test.py"))


def control_digest(files: dict[str, bytes]) -> str:
    h = hashlib.sha256()
    for rel, data in sorted(files.items()):
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(hashlib.sha256(data).digest())
        h.update(b"\n")
    return h.hexdigest()
