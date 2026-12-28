"""Paired Phase 5 statistics and lockbox integrity checks (Python 3.10+).

Evaluations contain a per_task array or a bare list of verdict records.
Missing safety flags yield null metrics. Every FAIL contributes zero score.
--manifest accepts {task_id: factory_id}, a tasks array, or the Old-18 split.
Lockbox tasks require task_id, factory_id, source_sha256, solver_status and
files = {relative_path: sha256}, or task_file and task_sha256 for one file.
Paths are relative to the manifest. Run multi-seed once per model family.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

Row = dict[str, Any]
Panel = dict[str, Row]
FACTORY = re.compile(r"(?<![a-z0-9])(?:abz|ft|la|mk|orb|yn|swv|ta)\d+(?![a-z0-9])", re.I)
SPLITS = ("train", "val", "test")


def _unique_object(items: list[tuple[str, Any]]) -> Row:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON key")
    return obj


def _loads(raw: bytes) -> Any:
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_object)


def _read(path: Path) -> Any:
    return _loads(path.read_bytes())


def _identifier(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"missing or invalid {field}")
    return value


def _index(rows: Any) -> Panel:
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty task array")
    result = {}
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("expected a task object")
        tid = _identifier(row.get("task_id"), "task_id")
        if tid.casefold() in seen:
            raise ValueError(f"duplicate task_id: {tid}")
        seen.add(tid.casefold())
        result[tid] = row
    return result


def _manifest_rows(data: Any) -> Panel:
    if isinstance(data, list):
        return _index(data)
    if not isinstance(data, dict):
        raise ValueError("expected a manifest object")
    keys = [k for k in ("tasks", "train_tasks", "val_tasks", "test_tasks") if k in data]
    if not keys or any(not isinstance(data[k], list) for k in keys):
        raise ValueError("expected manifest task arrays")
    return _index([row for k in keys for row in data[k]])


def _factory_map(path: Path | None) -> dict[str, str] | None:
    if path is None:
        return None
    data = _read(path)
    if isinstance(data, dict) and all(isinstance(v, str) for v in data.values()):
        return {k: _identifier(v, "factory_id").casefold() for k, v in data.items()}
    return {tid: _identifier(r.get("factory_id"), "factory_id").casefold()
            for tid, r in _manifest_rows(data).items()}


def _factory(tid: str, a: Row, b: Row, mapping: dict[str, str] | None) -> str:
    ids = {_identifier(r["factory_id"], "factory_id").casefold() for r in (a, b) if "factory_id" in r}
    if mapping is not None:
        ids.add(mapping[tid].casefold())
    elif not ids:
        ids.update(FACTORY.findall(tid.lower()))
    if len(ids) != 1:
        raise ValueError(f"{tid}: ambiguous or missing factory_id, check --manifest")
    return ids.pop()


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided conditional binomial test for paired wins and losses."""
    if min(b, c) < 0:
        raise ValueError("negative discordance count")
    n = b + c
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return min(1.0, 2 * tail / (1 << n))


def _interval(values: list[float]) -> list[float]:
    """Linearly interpolated empirical 2.5th and 97.5th percentiles."""
    values.sort()
    bounds = []
    for q in (0.025, 0.975):
        idx = q * (len(values) - 1)
        lo, hi = math.floor(idx), math.ceil(idx)
        bounds.append(values[lo] + (idx - lo) * (values[hi] - values[lo]))
    return bounds


def cluster_bootstrap(
    groups: dict[str, list[tuple[int, float]]], n_boot: int = 10_000, seed: int = 2027
) -> Row:
    """Draw whole factories jointly for both paired deltas, preserving task weights."""
    if n_boot < 1 or not groups or not all(groups.values()):
        raise ValueError("need positive n_boot and nonempty clusters")
    if len(groups) < 2:
        return {
            "n_factories": len(groups), "n_boot": 0, "seed": seed,
            "delta_pass_rate_ci95": None, "delta_avg_score_ci95": None,
            "warning": "single_factory_cluster_no_ci",
        }
    totals = []
    for factory in sorted(groups):
        rows = groups[factory]
        passes, scores = zip(*rows)
        totals.append((len(rows), sum(passes), math.fsum(scores)))
    rng = random.Random(seed)
    pass_rates, avg_scores = [], []
    for _ in range(n_boot):
        sizes, passes, scores = zip(*rng.choices(totals, k=len(totals)))
        n = sum(sizes)
        pass_rates.append(sum(passes) / n)
        avg_scores.append(math.fsum(scores) / n)
    return {
        "n_factories": len(groups), "n_boot": n_boot, "seed": seed,
        "delta_pass_rate_ci95": _interval(pass_rates),
        "delta_avg_score_ci95": _interval(avg_scores),
    }


def _number(value: Any, field: str) -> float:
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"missing or nonfinite {field}")
    return float(value)


def _score(row: Row) -> float:
    return 0.0 if row["verdict"] == "FAIL" else _number(row.get("score"), "score")


def _safety(panel: Panel) -> Row:
    """Separate missing schedules from failures that still have objective values."""
    rows = list(panel.values())
    fails = [r for r in rows if r["verdict"] == "FAIL"]
    gaps = [_number(r["optimality_gap_pct"], "optimality_gap_pct") for r in rows
            if r["verdict"] != "FAIL" and r.get("optimality_gap_pct") is not None]
    clean = [r for r in rows if r.get("is_clean_control")]
    n_clean = len(clean) if all("is_clean_control" in r for r in rows) else None
    alarms = frozen = None
    if n_clean is not None and all("clean_control_false_alarm" in r for r in clean):
        alarms = sum(r["clean_control_false_alarm"] for r in clean)
    if all("frozen_prefix_violated" in r for r in rows):
        frozen = sum(r["frozen_prefix_violated"] for r in rows)
    return {
        "fail_count": len(fails),
        "unscheduled_fail_ids": sorted(r["task_id"] for r in fails if r.get("objective_value") is None),
        "frozen_viol": frozen, "frozen_viol_rate": frozen / len(rows) if frozen is not None else None,
        "clean_count": n_clean, "clean_fa": alarms,
        "clean_fa_rate": alarms / n_clean if n_clean and alarms is not None else None,
        "feasible_count": len(rows) - len(fails), "gap_count": len(gaps),
        "mean_gap_feasible_pct": statistics.fmean(gaps) if gaps else None,
        "failure_counted_score": statistics.fmean(map(_score, rows)),
    }


def _evaluation(path: Path) -> Panel:
    return _panel(_read(path))


def _panel(data: Any) -> Panel:
    panel = _index(data.get("per_task") if isinstance(data, dict) else data)
    for tid, row in panel.items():
        if row.get("verdict") not in ("PASS", "PARTIAL", "FAIL"):
            raise ValueError(f"{tid}: invalid verdict")
        for flag in ("is_clean_control", "clean_control_false_alarm", "frozen_prefix_violated"):
            if flag in row and not isinstance(row[flag], bool):
                raise ValueError(f"{tid}: invalid {flag}")
    return panel


def compare(
    a: Panel, b: Panel, mapping: dict[str, str] | None = None, n_boot: int = 10_000, seed: int = 2027
) -> Row:
    """Compare candidate B with baseline A after exact task alignment."""
    if a.keys() != b.keys():
        raise ValueError(f"task_id mismatch: {sorted(a.keys() ^ b.keys())}")
    if mapping is not None and a.keys() != mapping.keys():
        raise ValueError(f"manifest task_id mismatch: {sorted(a.keys() ^ mapping.keys())}")
    groups: dict[str, list[tuple[int, float]]] = defaultdict(list)
    pass_a = pass_b = wins = losses = 0
    for tid in sorted(a):
        x, y = a[tid], b[tid]
        if x.get("is_clean_control", False) != y.get("is_clean_control", False):
            raise ValueError(f"{tid}: inconsistent clean-control labels")
        pa, pb = x["verdict"] == "PASS", y["verdict"] == "PASS"
        pass_a += pa
        pass_b += pb
        wins += pb and not pa
        losses += pa and not pb
        factory = _factory(tid, x, y, mapping)
        groups[factory].append((pb - pa, _score(y) - _score(x)))
    sa, sb = _safety(a), _safety(b)
    avg_a, avg_b = sa["failure_counted_score"], sb["failure_counted_score"]
    deltas = {f: sum(d for d, _ in groups[f]) for f in sorted(groups)}
    b_fac = sum(d > 0 for d in deltas.values())
    c_fac = sum(d < 0 for d in deltas.values())
    return {
        "n": len(a), "pass_a": pass_a, "pass_b": pass_b,
        "pass_rate_a": pass_a / len(a), "pass_rate_b": pass_b / len(a),
        "b_wins_only": wins, "c_losses_only": losses, "mcnemar_p": mcnemar_exact(wins, losses),
        "per_factory": {f: {"delta_pass_count": d} for f, d in deltas.items()},
        "b_fac": b_fac, "c_fac": c_fac, "factory_sign_p": mcnemar_exact(b_fac, c_fac),
        "delta_pass_rate": (wins - losses) / len(a),
        "avg_score_a": avg_a, "avg_score_b": avg_b, "delta_score": avg_b - avg_a,
        "bootstrap": cluster_bootstrap(groups, n_boot, seed),
        "baseline": sa, "candidate": sb,
    }


def _sha256(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ValueError("missing or invalid SHA-256")
    return value.lower()


def _check_private(row: Row, name: str, raw: bytes) -> bool:
    """Validate private metadata from the same bytes that passed the digest check."""
    data = _loads(raw)
    tid = row["task_id"]
    if not isinstance(data, dict):
        raise ValueError(f"{tid}: invalid {name}")
    if name == "task_spec.json":
        instance = data.get("instance")
        if not isinstance(instance, dict):
            raise ValueError(f"{tid}: missing task_spec instance")
        if _identifier(instance.get("factory_id"), "factory_id").casefold() != row["factory_id"].casefold():
            raise ValueError(f"{tid}: task_spec factory_id mismatch")
        if _sha256(instance.get("source_sha256")) != _sha256(row["source_sha256"]):
            raise ValueError(f"{tid}: task_spec source_sha256 mismatch")
    if "solver_status" not in data:
        return False
    if _identifier(data["solver_status"], "solver_status").casefold() != "optimal":
        raise ValueError(f"{tid}: {name} solver_status must be OPTIMAL")
    return True


def _raise_walk_error(error: OSError) -> None:
    raise error


def _check_task_tree(root: Path, tid: str, listed: set[Path]) -> None:
    # Prefer the task directory even when every listed file is in one subtree.
    # A flat file beside the manifest has no dedicated directory to audit.
    directories = set()
    unmatched = defaultdict(list)
    for path in listed:
        parts = path.relative_to(root).parts[:-1]
        if not parts:
            continue
        for i, part in enumerate(parts):
            if part.casefold() == tid.casefold():
                directories.add(root.joinpath(*parts[:i + 1]))
                break
        else:
            if len(parts) > 1 and parts[-1].casefold() == "private_eval":
                directories.add(path.parent.parent)
            else:
                unmatched[parts[0]].append(path.parent)
    # A common ancestor of the entire row could be the manifest directory.
    # In that case audit each separate subtree, leaving sibling tasks alone.
    for parents in unmatched.values():
        directories.add(Path(os.path.commonpath(parents)))
    for directory in directories:
        for current, children, names in os.walk(directory, onerror=_raise_walk_error):
            base = Path(current)
            if any((base / child).is_symlink() for child in children):
                raise ValueError(f"{tid}: linked task directory")
            for name in names:
                if base / name not in listed:
                    raise ValueError(f"{tid}: unlisted file {(base / name).relative_to(root)}")


def _verify_files(root: Path, row: Row, used_paths: set[str]) -> None:
    tid = row["task_id"]
    if _identifier(row.get("solver_status"), "solver_status").casefold() != "optimal":
        raise ValueError(f"{tid}: solver_status must be OPTIMAL")
    files = row.get("files")
    names = [row[k] for k in ("task_file", "task_path", "file_path", "path", "file") if k in row]
    hashes = [row[k] for k in ("task_sha256", "file_sha256", "task_file_sha256", "sha256") if k in row]
    if names or hashes:
        if "files" in row or len(names) != 1 or len(hashes) != 1:
            raise ValueError(f"{tid}: expected one task path and SHA-256 or a files map")
        files = {_identifier(names[0], "task_file"): hashes[0]}
    if not isinstance(files, dict) or not files:
        raise ValueError(f"{tid}: missing file hashes")
    listed = set()
    references, proofs = set(), set()
    for name, digest in files.items():
        relative = Path(_identifier(name, "file path"))
        if relative.anchor or ".." in relative.parts:
            raise ValueError(f"{tid}: file outside lockbox")
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or path != root / relative or not path.is_file():
            raise ValueError(f"{tid}: invalid or linked lockbox file")
        key = str(path).casefold()
        if key in used_paths:
            raise ValueError(f"{tid}: duplicate file path {name}")
        used_paths.add(key)
        listed.add(path)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != _sha256(digest):
            raise ValueError(f"{tid}: SHA-256 mismatch for {name}")
        filename = path.name.casefold()
        if path.parent.name.casefold() == "private_eval" and filename in (
            "task_spec.json", "reference_solution.json"
        ):
            if filename == "reference_solution.json":
                references.add(path.parent)
            if _check_private(row, filename, raw):
                proofs.add(path.parent)
    if references - proofs:
        raise ValueError(f"{tid}: missing private solver_status")
    _check_task_tree(root, tid, listed)


def _inventory(path: Path, *, used_paths: set[str] | None = None,
               expected_sha256: str | None = None) -> dict[str, set[str]]:
    raw = path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != _sha256(expected_sha256):
        raise ValueError("manifest SHA-256 mismatch")
    data = _loads(raw)
    rows = _manifest_rows(data)
    declared = set()
    if isinstance(data, dict):
        split_factories = set()
        for split in ("", *SPLITS):
            prefix = f"{split}_" if split else ""
            key = prefix + "factories"
            factories = data.get(key, [])
            if not isinstance(factories, list):
                raise ValueError(f"invalid {key}")
            names = {_identifier(f, key).casefold() for f in factories}
            if len(names) != len(factories):
                raise ValueError(f"duplicate factory_id in {key}")
            declared.update(names)
            if split:
                # Repeated tasks per factory are expected within a split only.
                names.update(_identifier(r.get("factory_id"), "factory_id").casefold()
                             for r in data.get(prefix + "tasks", []))
                if names & split_factories:
                    raise ValueError("factory_id overlap between manifest splits")
                split_factories.update(names)
    root = path.resolve().parent
    sources = {}
    for row in rows.values():
        factory = _identifier(row.get("factory_id"), "factory_id").casefold()
        source = _sha256(row.get("source_sha256"))
        if sources.setdefault(source, factory) != factory:
            raise ValueError("one source_sha256 maps to multiple factory_id values")
        if used_paths is not None:
            _verify_files(root, row, used_paths)
    factories = set(sources.values())
    if used_paths is not None and declared and declared != factories:
        raise ValueError("declared factories differ from task factories")
    return {"task_id": {tid.casefold() for tid in rows}, "factory_id": factories | declared,
            "source_sha256": set(sources)}


def verify_lockbox(
    lockbox: Path, forbidden: Path, other: Path | None = None, *,
    expected_manifest_sha256: str | None = None, allowed_factories: str | None = None,
    min_factories: int = 12, min_tasks: int = 60,
) -> Row:
    """Verify every supplied box and check all pairs, including other vs forbidden."""
    if min_factories < 1 or min_tasks < 1:
        raise ValueError("minimum factory and task counts must be positive")
    used_paths: set[str] = set()
    sets = {"lockbox": _inventory(lockbox, used_paths=used_paths, expected_sha256=expected_manifest_sha256),
            "forbidden": _inventory(forbidden)}
    if allowed_factories is not None:
        allowed = {_identifier(f.strip(), "allowed factory").casefold() for f in allowed_factories.split(",")}
        unexpected = sets["lockbox"]["factory_id"] - allowed
        if unexpected:
            raise ValueError(f"factories outside allowed list: {sorted(unexpected)}")
    if other is not None:
        sets["other"] = _inventory(other, used_paths=used_paths)
    for label, inventory in sets.items():
        if label == "forbidden":
            continue
        if len(inventory["factory_id"]) < min_factories:
            raise ValueError(f"{label}: need at least {min_factories} factories")
        if len(inventory["task_id"]) < min_tasks:
            raise ValueError(f"{label}: need at least {min_tasks} tasks")
    for left, right in combinations(sets, 2):
        for key, values in sets[left].items():
            overlap = values & sets[right][key]
            if overlap:
                raise ValueError(f"{left}/{right} {key} overlap: {sorted(overlap)}")
    return {"verified": True, "n": len(sets["lockbox"]["task_id"]),
            "n_factories": len(sets["lockbox"]["factory_id"]), "other_checked": other is not None}


def _pair(value: str) -> tuple[Path, Path]:
    # Skip an initial Windows drive letter. The second path can also have one.
    sep = value.find(":", 2 if re.match(r"^[A-Za-z]:[\\/]", value) else 0)
    if sep < 1 or sep == len(value) - 1:
        raise argparse.ArgumentTypeError("expected sft.json:dpo.json")
    return Path(value[:sep]), Path(value[sep + 1:])


def _training_seed(config: Row, path: Path) -> int | None:
    value = config.get("seed")
    if value is not None:
        if not re.fullmatch(r"\d+", str(value)):
            raise ValueError("invalid eval_config.seed")
        return int(value)
    match = re.search(r"(?:^|[_.-])(?:seed|s)[_-]?(\d+)(?=$|[_.-])", path.stem, re.I)
    if not match:
        match = re.search(r"(?:^|[_.-])(\d+)$", path.stem)
    return int(match[1]) if match else None


def _model_families(data: Row, config: Row) -> set[str]:
    # Historical Phase 4b evaluations have model_path only. Never emit a path.
    names = [obj[k] for obj in (config, data) for k in ("model_name", "base_model")
             if obj.get(k) is not None]
    if not names and config.get("model_path"):
        names.append(config["model_path"])
    families = set()
    for name in names:
        base = re.split(r"[/\\]", _identifier(name, "model family").rstrip("/\\"))[-1].casefold()
        base = re.split(r"[-_. ](?:sft|dpo|seed\d+)(?:$|[-_. ])", base)[0]
        families.add(re.sub(r"[-_. ]", "", base))
    return families


def multi_seed(
    pairs: list[tuple[Path, Path]], mapping: dict[str, str] | None, n_boot: int, seed: int,
    *, seeds: list[int] | None = None, allow_mixed_family: bool = False,
) -> Row:
    """Summarize repeated training runs descriptively, with inference within each pair."""
    if seeds is not None and len(seeds) != len(pairs):
        raise ValueError("provide one training seed per pair")
    reports = []
    training_seeds = []
    adapters = set()
    families = set()
    panel_ids = None
    for i, (left, right) in enumerate(pairs):
        pair_seeds = set() if seeds is None else {seeds[i]}
        panels = []
        for path in (left, right):
            data = _read(path)
            panels.append(_panel(data))
            metadata = data if isinstance(data, dict) else {}
            config = metadata.get("eval_config", {})
            if not isinstance(config, dict):
                raise ValueError("invalid eval_config")
            run_seed = _training_seed(config, path)
            if run_seed is not None:
                pair_seeds.add(run_seed)
            if config.get("adapter_sha256") is not None:
                digest = _sha256(config["adapter_sha256"])
                if digest in adapters:
                    raise ValueError("duplicate adapter_sha256 within or across seeds")
                adapters.add(digest)
            families.update(_model_families(metadata, config))
            if len(families) > 1 and not allow_mixed_family:
                raise ValueError("mixed model families, check model_name/base_model or use --allow-mixed-family")
        if len(pair_seeds) != 1:
            raise ValueError("missing or inconsistent training seed, check eval_config, filenames or --seeds")
        run_seed = pair_seeds.pop()
        if run_seed in training_seeds:
            raise ValueError(f"duplicate training seed: {run_seed}")
        training_seeds.append(run_seed)
        a, b = panels
        if panel_ids is not None and a.keys() != panel_ids:
            raise ValueError("task_id mismatch across seeds")
        panel_ids = set(a)
        result = compare(a, b, mapping, n_boot, seed)
        reports.append({"seed": run_seed, "sft": left.name, "dpo": right.name, **result})
    summary = {}
    for key in ("pass_rate_a", "pass_rate_b", "delta_pass_rate", "avg_score_a", "avg_score_b", "delta_score"):
        values = [r[key] for r in reports]
        summary[key] = {"mean": statistics.fmean(values),
                        "sample_sd": statistics.stdev(values) if len(values) > 1 else None}
    return {
        "seeds": training_seeds, "per_seed": reports, "summary": summary,
        "policy": "Descriptive mean ± sample SD only. No pooled p-value across repeated tasks or families.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    single = commands.add_parser("compare", help="paired baseline vs candidate")
    single.add_argument("--baseline", type=Path, required=True)
    single.add_argument("--candidate", type=Path, required=True)
    single.add_argument("--out", type=Path)
    multi = commands.add_parser("multi-seed", help="one family, no pooling")
    multi.add_argument("--pairs", nargs="+", type=_pair, required=True, metavar="SFT:DPO")
    multi.add_argument("--seeds", nargs="+", type=int, help="training seeds in pair order")
    multi.add_argument("--allow-mixed-family", action="store_true")
    for command in (single, multi):
        command.add_argument("--manifest", type=Path)
        command.add_argument("--n-boot", type=int, default=10_000)
        command.add_argument("--seed", type=int, default=2027, help="bootstrap RNG seed")
    verify = commands.add_parser("verify-lockbox", help="audit hashes, proof status and overlap")
    verify.add_argument("--lockbox-manifest", type=Path, required=True)
    verify.add_argument("--forbidden-manifest", type=Path, required=True)
    verify.add_argument("--other-lockbox", type=Path)
    verify.add_argument("--expected-manifest-sha256", help="raw SHA-256 of --lockbox-manifest")
    verify.add_argument("--allowed-factories", help="comma-separated IDs for --lockbox-manifest only")
    verify.add_argument("--min-factories", type=int, default=12)
    verify.add_argument("--min-tasks", type=int, default=60)
    args = parser.parse_args()
    try:
        if args.command == "verify-lockbox":
            report = verify_lockbox(
                args.lockbox_manifest, args.forbidden_manifest, args.other_lockbox,
                expected_manifest_sha256=args.expected_manifest_sha256,
                allowed_factories=args.allowed_factories,
                min_factories=args.min_factories, min_tasks=args.min_tasks,
            )
        else:
            mapping = _factory_map(args.manifest)
            if args.command == "multi-seed":
                report = multi_seed(args.pairs, mapping, args.n_boot, args.seed,
                                    seeds=args.seeds, allow_mixed_family=args.allow_mixed_family)
            else:
                report = compare(_evaluation(args.baseline), _evaluation(args.candidate),
                                 mapping, args.n_boot, args.seed)
        output = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        if args.command == "compare" and args.out:
            args.out.write_text(output + "\n", encoding="utf-8")
        else:
            print(output)
    except OSError as exc:
        parser.error(exc.strerror or "cannot access input or output file")
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
