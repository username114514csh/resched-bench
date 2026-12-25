from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List


def compute_dir_fingerprint(directory: Path) -> str:
    """Deterministic SHA-256 over sorted relative file paths and byte contents (ignores timestamps)."""
    if not directory.exists():
        raise FileNotFoundError(f"Directory does not exist: {directory}")
    h = hashlib.sha256()
    files = sorted(
        (p for p in directory.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(directory).as_posix(),
    )
    for f in files:
        rel = f.relative_to(directory).as_posix().encode("utf-8")
        h.update(b"PATH:")
        h.update(rel)
        h.update(b"\0LEN:")
        data = f.read_bytes()
        h.update(str(len(data)).encode("ascii"))
        h.update(b"\0DATA:")
        h.update(data)
        h.update(b"\n")
    return h.hexdigest()


class TaskWorkspace:
    """Bit-for-bit hermetic, snapshot-forkable workspace mounted strictly from public_workspace/."""

    def __init__(self, task_dir: Path | str, work_root: Path | str | None = None) -> None:
        self.task_dir = Path(task_dir).resolve()
        self.public_src = self.task_dir / "public_workspace"
        if not self.public_src.is_dir():
            raise FileNotFoundError(f"Missing public_workspace in task dir: {self.public_src}")
        self._owns_root = work_root is None
        self.work_root = Path(tempfile.mkdtemp(prefix="resched_ws_")) if work_root is None else Path(work_root).resolve()
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.active_dir = self.work_root / "workspace"
        self.snapshot_dir = self.work_root / ".snapshots"
        self._snap_counter = 0
        self._snapshots: Dict[str, Path] = {}
        self.reset()

    def _copy_tree_clean(self, src: Path, dst: Path) -> None:
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True, exist_ok=True)
        for item in sorted(src.rglob("*"), key=lambda p: p.relative_to(src).as_posix()):
            rel = item.relative_to(src)
            target = dst / rel
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(item, target)

    def reset(self) -> str:
        """Reset active workspace strictly from immutable public_workspace/ and return SHA-256 fingerprint."""
        self._copy_tree_clean(self.public_src, self.active_dir)
        return self.fingerprint()

    def fingerprint(self) -> str:
        return compute_dir_fingerprint(self.active_dir)

    def strip_bytecode_caches(self) -> None:
        """Delete ``__pycache__`` directories and stray ``.pyc`` files, which would make the fingerprint non-deterministic."""
        for item in sorted(self.active_dir.rglob("*"), reverse=True):
            if item.is_symlink():
                continue
            if item.is_dir() and item.name in ("__pycache__", ".no_pycache"):
                shutil.rmtree(item, ignore_errors=True)
            elif item.suffix in (".pyc", ".pyo") and item.is_file():
                item.unlink(missing_ok=True)

    def snapshot_fingerprint(self, snap_id: str) -> str:
        """SHA-256 of a stored snapshot as it is on disk now."""
        if snap_id not in self._snapshots:
            raise KeyError(f"Unknown snapshot id: {snap_id}")
        return compute_dir_fingerprint(self._snapshots[snap_id])

    def snapshot(self) -> str:
        """Save an immutable snapshot of active_dir for zero-pollution tree-search branching."""
        self._snap_counter += 1
        snap_id = f"snap_{self._snap_counter:04d}"
        snap_path = self.snapshot_dir / snap_id
        self._copy_tree_clean(self.active_dir, snap_path)
        self._snapshots[snap_id] = snap_path
        return snap_id

    def restore(self, snap_id: str) -> str:
        """Restore active_dir bit-for-bit from a prior snapshot ID and return SHA-256 fingerprint."""
        if snap_id not in self._snapshots:
            raise KeyError(f"Unknown snapshot id: {snap_id}")
        self._copy_tree_clean(self._snapshots[snap_id], self.active_dir)
        return self.fingerprint()

    def list_snapshots(self) -> List[str]:
        return sorted(self._snapshots.keys())

    def close(self) -> None:
        if self._owns_root and self.work_root.exists():
            shutil.rmtree(self.work_root, ignore_errors=True)
