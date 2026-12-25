"""Runtime hardware abstraction for ReschedBench fine-tuning & evaluation.

Design contract:
- Zero top-level ``import torch_npu`` (and zero top-level ``import torch``).
- Probes ``torch`` and ``torch_npu`` lazily via ``importlib.util.find_spec`` so
  CPU-only laptops, NVIDIA CUDA boxes, and HiDevLab Ascend 910B/910C instances
  share the exact same training/evaluation codebase with zero vendor lock-in.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

SUPPORTED_BACKENDS = ("auto", "cuda", "npu", "cpu")
CHECKSUM_IGNORE_NAMES = {
    "adapter_sha256.txt",
    "adapter_sha256.json",
    ".DS_Store",
    "Thumbs.db",
    "desktop.ini",
}
CHECKSUM_IGNORE_DIRS = {"__pycache__", ".git", ".pytest_cache"}
CHECKSUM_IGNORE_SUFFIXES = (".pyc", ".pyo", ".lock", ".tmp", ".sha256")


@dataclass(frozen=True)
class DeviceInfo:
    """Normalized runtime device descriptor across CUDA, optional NPU, and CPU."""

    backend: str
    device_str: str
    index: int
    dtype: str
    bf16_supported: bool
    attn_implementation: str
    distributed_backend: str
    device_count: int
    device_name: str
    has_torch: bool
    has_torch_npu: bool
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def is_torch_available() -> bool:
    """Return True if ``torch`` can be located without importing it."""
    return importlib.util.find_spec("torch") is not None


def has_torch_npu_package() -> bool:
    """Return True if ``torch_npu`` is installed without importing it."""
    return importlib.util.find_spec("torch_npu") is not None


def _try_import_torch() -> Any:
    if not is_torch_available():
        return None
    try:
        return importlib.import_module("torch")
    except Exception:
        return None


def _try_import_torch_npu() -> Any:
    if not has_torch_npu_package():
        return None
    try:
        return importlib.import_module("torch_npu")
    except Exception:
        return None


def is_cuda_available() -> bool:
    """Lazily check whether NVIDIA CUDA (or ROCm via torch.cuda) is usable."""
    torch = _try_import_torch()
    if torch is None:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def is_torch_npu_available() -> bool:
    """Lazily check whether Ascend NPU runtime is usable via ``find_spec``."""
    if not has_torch_npu_package():
        return False
    torch = _try_import_torch()
    if torch is None:
        return False
    if _try_import_torch_npu() is None:
        return False
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None:
        return False
    try:
        return bool(npu_mod.is_available())
    except Exception:
        return False


def is_bf16_supported(backend: str, device_index: int = 0) -> bool:
    """Check BF16 support conservatively across CUDA, NPU, and CPU."""
    torch = _try_import_torch()
    if backend == "cuda" and torch is not None:
        try:
            if hasattr(torch.cuda, "is_bf16_supported"):
                return bool(torch.cuda.is_bf16_supported())
            major, _ = torch.cuda.get_device_capability(device_index)
            return major >= 8
        except Exception:
            return False
    if backend == "npu" and torch is not None:
        # Ascend 910B/910C support BF16 natively; verify tensor op availability if possible.
        npu_mod = getattr(torch, "npu", None)
        if npu_mod is not None and hasattr(npu_mod, "is_bf16_supported"):
            try:
                return bool(npu_mod.is_bf16_supported())
            except Exception:
                return True
        return hasattr(torch, "bfloat16")
    return False


def _probe_cuda_info(device_index: int) -> Tuple[int, str]:
    torch = _try_import_torch()
    if torch is None:
        return 0, "unknown-cuda"
    try:
        count = int(torch.cuda.device_count())
        name = str(torch.cuda.get_device_name(device_index)) if count > device_index else "cuda"
        return count, name
    except Exception:
        return 0, "unknown-cuda"


def _probe_npu_info(device_index: int) -> Tuple[int, str]:
    torch = _try_import_torch()
    if torch is None:
        return 0, "unknown-npu"
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None:
        return 0, "unknown-npu"
    try:
        count = int(npu_mod.device_count())
        name = str(npu_mod.get_device_name(device_index)) if count > device_index else "ascend-npu"
        return count, name
    except Exception:
        return 0, "ascend-npu"


def detect_device(preferred: str = "auto", device_index: int = 0) -> DeviceInfo:
    """Detect best available runtime device with zero vendor lock-in.

    Args:
        preferred: One of ``"auto"``, ``"cuda"``, ``"npu"``, ``"cpu"``.
        device_index: Logical accelerator index when using CUDA or NPU.

    Returns:
        ``DeviceInfo`` describing the selected device, precision, attention backend,
        and distributed collective backend.
    """
    pref = preferred.strip().lower()
    if pref not in SUPPORTED_BACKENDS:
        raise ValueError(f"Unsupported device preference {preferred!r}; expected one of {SUPPORTED_BACKENDS}")
    if device_index < 0:
        raise ValueError(f"device_index must be >= 0, got {device_index}")

    has_torch = is_torch_available()
    has_npu_pkg = has_torch_npu_package()
    notes: List[str] = []

    if pref == "cuda":
        if not is_cuda_available():
            raise RuntimeError("Requested device 'cuda', but CUDA is not available.")
        chosen = "cuda"
    elif pref == "npu":
        if not is_torch_npu_available():
            raise RuntimeError("Requested device 'npu', but torch_npu / Ascend NPU runtime is not available.")
        chosen = "npu"
    elif pref == "cpu":
        chosen = "cpu"
    else:
        if is_cuda_available():
            chosen = "cuda"
        elif is_torch_npu_available():
            chosen = "npu"
        else:
            chosen = "cpu"
            if not has_torch:
                notes.append("torch not installed; running in stdlib CPU mode.")
            elif has_npu_pkg:
                notes.append("torch_npu package found, but NPU runtime unavailable; falling back to CPU.")
            else:
                notes.append("No CUDA or NPU accelerator detected; falling back to CPU.")

    if chosen == "cuda":
        count, name = _probe_cuda_info(device_index)
        bf16 = is_bf16_supported("cuda", device_index)
        return DeviceInfo(
            backend="cuda",
            device_str=f"cuda:{device_index}",
            index=device_index,
            dtype="bfloat16" if bf16 else "float16",
            bf16_supported=bf16,
            attn_implementation="sdpa",
            distributed_backend="nccl",
            device_count=count,
            device_name=name,
            has_torch=has_torch,
            has_torch_npu=has_npu_pkg,
            notes=notes + ["Install flash-attn optionally to switch attn_implementation to flash_attention_2."],
        )

    if chosen == "npu":
        count, name = _probe_npu_info(device_index)
        bf16 = is_bf16_supported("npu", device_index)
        return DeviceInfo(
            backend="npu",
            device_str=f"npu:{device_index}",
            index=device_index,
            dtype="bfloat16" if bf16 else "float16",
            bf16_supported=bf16,
            attn_implementation="sdpa",
            distributed_backend="hccl",
            device_count=count,
            device_name=name,
            has_torch=has_torch,
            has_torch_npu=has_npu_pkg,
            notes=notes + ["Export LoRA weights as standard safetensors for direct CUDA evaluation."],
        )

    return DeviceInfo(
        backend="cpu",
        device_str="cpu",
        index=0,
        dtype="float32",
        bf16_supported=False,
        attn_implementation="eager",
        distributed_backend="gloo",
        device_count=1,
        device_name="cpu",
        has_torch=has_torch,
        has_torch_npu=has_npu_pkg,
        notes=notes,
    )


def get_training_env_hints(info: DeviceInfo) -> Dict[str, str]:
    """Return recommended environment variables for reproducible multi-hardware runs."""
    hints: Dict[str, str] = {
        "HF_ENDPOINT": os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
        "TOKENIZERS_PARALLELISM": "false",
    }
    if info.backend == "npu":
        hints.update(
            {
                "HCCL_CONNECT_TIMEOUT": "1800",
                "ASCEND_LAUNCH_BLOCKING": "0",
                "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
                "COMBINED_ENABLE": "1",
            }
        )
    elif info.backend == "cuda":
        hints.update(
            {
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "NCCL_ASYNC_ERROR_HANDLING": "1",
            }
        )
    return hints


def set_deterministic_seed(seed: int, deterministic: bool = True) -> Dict[str, Any]:
    """Seed Python, optional NumPy, and optional PyTorch/CUDA/NPU deterministically."""
    if not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    seeded: Dict[str, Any] = {
        "seed": seed,
        "deterministic": deterministic,
        "python_random": True,
        "numpy": False,
        "torch": False,
        "cuda": False,
        "npu": False,
        "torch_deterministic_algorithms": False,
    }

    if importlib.util.find_spec("numpy") is not None:
        try:
            np = importlib.import_module("numpy")
            np.random.seed(seed)
            seeded["numpy"] = True
        except Exception:
            pass

    torch = _try_import_torch()
    if torch is not None:
        torch.manual_seed(seed)
        seeded["torch"] = True
        if is_cuda_available():
            try:
                torch.cuda.manual_seed_all(seed)
                seeded["cuda"] = True
                if deterministic and hasattr(torch.backends, "cudnn"):
                    torch.backends.cudnn.deterministic = True
                    torch.backends.cudnn.benchmark = False
            except Exception:
                pass
        if is_torch_npu_available():
            try:
                torch.npu.manual_seed_all(seed)
                seeded["npu"] = True
            except Exception:
                pass
        if deterministic and hasattr(torch, "use_deterministic_algorithms"):
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
                seeded["torch_deterministic_algorithms"] = True
            except Exception:
                pass

    return seeded


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _should_ignore_path(rel_path: Path) -> bool:
    if any(part in CHECKSUM_IGNORE_DIRS for part in rel_path.parts):
        return True
    name = rel_path.name
    if name in CHECKSUM_IGNORE_NAMES:
        return True
    if name.endswith(CHECKSUM_IGNORE_SUFFIXES):
        return True
    return False


def compute_adapter_checksum(adapter_dir: Path | str) -> Dict[str, Any]:
    """Compute deterministic per-file and aggregate SHA-256 digests for a LoRA adapter directory.

    Ignores OS metadata, lock files, and previously generated checksum manifests so
    Ascend -> CUDA artifact verification is reproducible across operating systems.
    """
    root = Path(adapter_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Adapter directory does not exist: {root}")

    entries: List[Dict[str, Any]] = []
    sha256sum_lines: List[str] = []
    total_bytes = 0

    all_files = sorted(
        (p for p in root.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    for file_path in all_files:
        rel = file_path.relative_to(root)
        if _should_ignore_path(rel):
            continue
        rel_posix = rel.as_posix()
        digest = _sha256_file(file_path)
        size = file_path.stat().st_size
        total_bytes += size
        entries.append({"path": rel_posix, "size_bytes": size, "sha256": digest})
        sha256sum_lines.append(f"{digest}  {rel_posix}")

    if not entries:
        raise ValueError(f"No hashable adapter files found in {root}")

    sha256sum_text = "\n".join(sha256sum_lines) + "\n"
    aggregate = hashlib.sha256(sha256sum_text.encode("utf-8")).hexdigest()
    return {
        "adapter_dir": str(root),
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "aggregate_sha256": aggregate,
        "files": entries,
        "sha256sum_text": sha256sum_text,
    }


def write_adapter_checksum(
    adapter_dir: Path | str,
    *,
    json_path: Optional[Path | str] = None,
    txt_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Write ``adapter_sha256.json`` and ``sha256sum``-compatible ``adapter_sha256.txt``."""
    root = Path(adapter_dir).resolve()
    result = compute_adapter_checksum(root)
    jp = Path(json_path) if json_path else root / "adapter_sha256.json"
    tp = Path(txt_path) if txt_path else root / "adapter_sha256.txt"
    payload = {k: v for k, v in result.items() if k != "sha256sum_text"}
    jp.parent.mkdir(parents=True, exist_ok=True)
    tp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    tp.write_text(result["sha256sum_text"], encoding="utf-8", newline="\n")
    return payload


def _parse_sha256sum_file(manifest_path: Path) -> Dict[str, str]:
    expected: Dict[str, str] = {}
    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed sha256sum line in {manifest_path}: {raw_line!r}")
        digest, rel = parts[0].lower(), parts[1].lstrip("*").replace("\\", "/")
        expected[rel] = digest
    return expected


def verify_adapter_checksum(
    adapter_dir: Path | str,
    manifest_path: Optional[Path | str] = None,
) -> Tuple[bool, List[str]]:
    """Verify an adapter directory against ``adapter_sha256.json`` or ``adapter_sha256.txt``."""
    root = Path(adapter_dir).resolve()
    if manifest_path is None:
        cand_json = root / "adapter_sha256.json"
        cand_txt = root / "adapter_sha256.txt"
        mp = cand_json if cand_json.is_file() else cand_txt
    else:
        mp = Path(manifest_path).resolve()

    if not mp.is_file():
        return False, [f"Checksum manifest not found: {mp}"]

    actual_info = compute_adapter_checksum(root)
    actual_map = {item["path"]: item["sha256"] for item in actual_info["files"]}
    errors: List[str] = []

    if mp.suffix.lower() == ".json":
        data = json.loads(mp.read_text(encoding="utf-8"))
        expected_map = {item["path"].replace("\\", "/"): item["sha256"].lower() for item in data.get("files", [])}
        expected_agg = str(data.get("aggregate_sha256", "")).lower()
        if expected_agg and expected_agg != actual_info["aggregate_sha256"]:
            errors.append(
                f"Aggregate SHA-256 mismatch: expected {expected_agg}, got {actual_info['aggregate_sha256']}"
            )
    else:
        expected_map = _parse_sha256sum_file(mp)

    for rel, exp_hash in sorted(expected_map.items()):
        got = actual_map.get(rel)
        if got is None:
            errors.append(f"Missing file: {rel}")
        elif got != exp_hash:
            errors.append(f"SHA-256 mismatch for {rel}: expected {exp_hash}, got {got}")

    for rel in sorted(actual_map.keys()):
        if rel not in expected_map:
            errors.append(f"Unexpected extra file: {rel}")

    return len(errors) == 0, errors


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Hardware-portable device probe & adapter checksum utility.")
    parser.add_argument("--preferred", choices=SUPPORTED_BACKENDS, default="auto", help="Preferred device backend.")
    parser.add_argument("--device-index", type=int, default=0, help="Accelerator index.")
    parser.add_argument("--info", action="store_true", help="Print detected DeviceInfo JSON.")
    parser.add_argument("--env-hints", action="store_true", help="Print KEY=VALUE environment hints.")
    parser.add_argument("--seed", type=int, default=None, help="Optionally verify deterministic seeding.")
    parser.add_argument("--checksum", default=None, help="Print adapter directory checksum JSON.")
    parser.add_argument("--write-checksum", default=None, help="Write adapter_sha256.{json,txt} into adapter dir.")
    parser.add_argument("--verify-checksum", default=None, help="Verify adapter directory against checksum manifest.")
    parser.add_argument("--manifest", default=None, help="Optional explicit checksum manifest path for verification.")
    args = parser.parse_args(argv)

    if args.write_checksum:
        payload = write_adapter_checksum(args.write_checksum)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.checksum:
        result = compute_adapter_checksum(args.checksum)
        print(json.dumps({k: v for k, v in result.items() if k != "sha256sum_text"}, indent=2, ensure_ascii=False))
        return 0

    if args.verify_checksum:
        ok, errors = verify_adapter_checksum(args.verify_checksum, args.manifest)
        if ok:
            print(f"OK: adapter checksum verified for {Path(args.verify_checksum).resolve()}")
            return 0
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    info = detect_device(preferred=args.preferred, device_index=args.device_index)
    if args.env_hints:
        for k, v in get_training_env_hints(info).items():
            print(f"{k}={v}")
        return 0

    out: Dict[str, Any] = info.to_dict()
    if args.seed is not None:
        out["seed_status"] = set_deterministic_seed(args.seed, deterministic=True)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
