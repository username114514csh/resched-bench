"""CPU-only Phase 7 builder. The entire sealed manifest is evaluator-private.

--audit prints the exclusion list. --dry-run certifies Train-10 in memory.
For a real seal supply an external
--out-dir and either --source-dir (read-only JSPLIB cache) or --fetch.
--verify-sha256 replays the proofs with an independently recorded digest.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
from urllib.request import urlopen

import ortools

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from resched_bench.generator import _assign_export_due_dates
from resched_bench.hard_feedback import CHECK_LIMIT, SOLVE_SEED, WORLDS, Case, _pass_limit, certify
from resched_bench.models import (
    DisruptionSpec, FactoryInstance, InventoryLot, ScheduleEntry,
)
from resched_bench.orlib_parser import parse_orlib_instance
from resched_bench.solver import solve_baseline
from scripts.run_hard_feedback_gate import run_factory, wrong_worlds

TRAIN10 = ("abz5", "ft06", "la01", "la02", "la03", "la04", "la05", "la07", "la08", "la09")
CANDIDATES = tuple(f"swv{i:02}" for i in range(6, 21))
TARGET = 12
ETA_SEED = 20270101
SHUFFLE_SEED = 317
URL = "https://raw.githubusercontent.com/tamy0612/JSPLIB/master/instances/"
SPLIT = ROOT / "training/unified_18factory_split_manifest.json"
PINS = ROOT / "data/phase7_source_sha256.json"
PIN_SHA = "13ab57c3a8d40469ae91952a4ba363c845f489e873376f55f1680dcafc10eaf4"
MANIFEST = "ood_d_manifest.json"
# Archived results per panel, tasks per result and number of factories.
ARCHIVES = {"phase5/ood_a": (23, 72, 16), "phase5/ood_b": (13, 72, 16),
            "phase6b/ood_c": (13, 114, 27)}


def checked_json(path: Path, digest: str) -> dict:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest.lower():
        raise ValueError(f"SHA-256 mismatch: {path.name}")
    return json.loads(raw)


def read_split() -> dict:
    pins = checked_json(PINS, PIN_SHA)
    # Only this historical manifest was pinned on Windows with CRLF. A clean
    # checkout stores LF. Source files and all lockboxes stay byte-exact.
    raw = SPLIT.read_bytes()
    if b"\r" not in raw:
        raw = raw.replace(b"\n", b"\r\n")
    if sha256(raw).hexdigest() != pins["manifest_sha256"][SPLIT.name]:
        raise ValueError(f"SHA-256 mismatch: {SPLIT.name}")
    split = json.loads(raw)
    if tuple(split["train_factories"]) != TRAIN10:
        raise ValueError("Train-10 split drift")
    return split


def audit_sources(prior_manifests: list[Path] | None = None) -> dict:
    """Reconcile every task ID across arms. Source hashes come from the original manifests."""
    pins = checked_json(PINS, PIN_SHA)
    split = read_split()
    old = pins["forbidden"]
    seen = set()
    for part in ("train", "val", "test"):
        rows = split[part + "_tasks"]
        ids = {r["factory_id"] for r in rows}
        if (ids != set(split[part + "_factories"]) or ids & seen
                or any(old[r["factory_id"]] != r["source_sha256"] for r in rows)):
            raise ValueError(f"Inconsistent {part} split")
        seen.update(ids)
    for index, (panel, (arms, tasks, size)) in enumerate(ARCHIVES.items()):
        paths = sorted((ROOT / "training/npu_results" / panel).rglob("*.json"))
        if len(paths) != arms:
            raise ValueError(f"{panel}: expected {arms} JSON results")
        reference = None
        if prior_manifests is not None:
            name = Path(panel).name + "_manifest.json"
            historical = checked_json(prior_manifests[index], pins["manifest_sha256"][name])
            reference = {r["task_id"]: r["factory_id"] for r in historical["tasks"]}
            if any(old.get(r["factory_id"]) != r["source_sha256"] for r in historical["tasks"]):
                raise ValueError(f"{panel}: source pin disagrees with original manifest")
        for path in paths:
            rows = json.loads(path.read_bytes())["per_task"]
            mapping = {r["task_id"]: r["factory_id"] for r in rows}
            if (len(rows) != tasks or len(mapping) != tasks
                    or (reference is not None and mapping != reference)):
                raise ValueError(f"{panel}: incomplete or inconsistent tasks in {path.name}")
            reference = mapping
            for row in rows:
                fid = row["factory_id"]
                if fid not in old or row.get("source_sha256", old[fid]) != old[fid]:
                    raise ValueError(f"{panel}: inconsistent source_sha256")
        ids = set(reference.values())
        if len(ids) != size or ids & seen:
            raise ValueError(f"{panel}: missing factories or overlap")
        seen.update(ids)
    if seen != set(old) or len(seen) != 77 or len(set(old.values())) != 77:
        raise ValueError("Incomplete 77-factory exclusion audit")
    if tuple(pins["candidates"]) != CANDIDATES:
        raise ValueError("Candidate order changed")
    check_disjoint(list(pins["candidates"].items()), old)
    return pins


def check_disjoint(sources: list[tuple[str, str]], forbidden: dict[str, str]) -> None:
    ids = {f.casefold() for f in forbidden}
    hashes = {s.lower() for s in forbidden.values()}
    for factory, digest in sources:
        if factory.casefold() in ids:
            raise ValueError(f"Duplicate or forbidden factory_id: {factory}")
        if digest.lower() in hashes:
            raise ValueError(f"Duplicate or forbidden source_sha256: {factory}")
        ids.add(factory.casefold())
        hashes.add(digest.lower())


def read_source(path: Path, fid: str, digest: str) -> FactoryInstance:
    raw = parse_orlib_instance(path, factory_id=fid)
    if raw.source_sha256 != digest:
        raise ValueError(f"{fid}: source_sha256 mismatch")
    return replace(raw, source_path=f"instances/{fid}")


def make_template(raw: FactoryInstance) -> Case:
    """Keep full JSP routings. Freeze the early part of large instances for tractable proofs."""
    baseline, span, _, _ = solve_baseline(
        raw, deterministic_time=0.2, time_limit_s=60, seed=SOLVE_SEED,
    )
    instance = _assign_export_due_dates(raw, baseline)
    eligible = sorted(
        (e for e in baseline.values()
         if e.start >= 3 * span // 10 and (e.job_id, e.op_idx + 1) in baseline),
        key=lambda e: (abs(100 * e.start - 88 * span), e.key()),
    )
    first = eligible[0]
    second = next(e for e in eligible
                  if e.job_id != first.job_id and e.machine_id != first.machine_id)
    freeze = min(75 * span // 100, first.start, second.start)
    lots = tuple(InventoryLot(f"lot-{i}", e.job_id, e.op_idx, "component", e.start, "DELAYED")
                 for i, e in enumerate((first, second), 1))
    return Case(instance, baseline, DisruptionSpec("material_delay", t_disrupt=freeze), lots)


def with_delays(template: Case, rng: Random) -> Case:
    span = max(e.end for e in template.baseline.values())
    lots = tuple(replace(lot, eta_time=template.baseline[lot.job_id, lot.op_idx].start
                         + rng.randint(8 * span // 100, 12 * span // 100))
                 for lot in template.late_lots)
    return replace(template, late_lots=lots)


def check_proof(proof: dict, fixed_cost: int = 5) -> None:
    optima = proof["optima"]
    if (proof["status"] != "OPTIMAL" or set(optima) != set(WORLDS)
            or any(type(cost) is not int or cost < 0 for cost in optima.values())
            or len(proof["pairs"]) != 6):
        raise ValueError("Incomplete optimality proof")
    for pair, (left, right) in zip(proof["pairs"], combinations(WORLDS, 2), strict=True):
        joint = f"{int(left, 2) | int(right, 2):02b}"
        limit = min(_pass_limit(optima[w], fixed_cost) for w in (left, right))
        if (pair["worlds"] != [left, right] or pair["joint"] != joint
                or pair["joint_min"] != optima[joint] or pair["common_max"] != limit
                or optima[joint] <= limit):
            raise ValueError("Inconsistent proof or overlapping PASS sets")


def pack(case: Case, proof: dict) -> dict:
    check_proof(proof, case.disruption.shift_fixed_cost)
    return {
        "instance": case.instance.to_dict(),
        "baseline": [e.to_dict() for e in case.baseline.values()],
        "disruption": case.disruption.to_dict(),
        "late_lots": [lot.to_dict() for lot in case.late_lots],
        "workspace_sha256": sha256(json.dumps(asdict(case.observe()), sort_keys=True).encode()).hexdigest(),
        "proof": proof,
    }


def unpack(record: dict) -> Case:
    rows = [ScheduleEntry(**r) for r in record["baseline"]]
    return Case(FactoryInstance.from_dict(record["instance"]), {e.key(): e for e in rows},
                DisruptionSpec.from_dict(record["disruption"]),
                tuple(InventoryLot(**lot) for lot in record["late_lots"]))


def task_rows(factories: dict) -> list[dict]:
    rng = Random(SHUFFLE_SEED)
    tasks = []
    for fid, record in sorted(factories.items()):
        mapping = wrong_worlds(rng)
        for world in WORLDS:
            tasks.append(dict(factory_id=fid, source_sha256=record["instance"]["source_sha256"],
                              world=world, shuffled_world=mapping[world],
                              solver_status="OPTIMAL", proven_gap_pct=0))
    rng.shuffle(tasks)
    return [dict(task_id=f"ood_d_{i:03}", **row) for i, row in enumerate(tasks, 1)]


def validate_panel(panel: dict, pins: dict, *, replay: bool = False) -> None:
    factories = panel["factories"]
    sources = [(fid, r["instance"]["source_sha256"]) for fid, r in factories.items()]
    check_disjoint(sources, pins["forbidden"])
    rejected = [r["factory_id"] for r in panel["rejected"]]
    attempted = CANDIDATES[:TARGET + len(rejected)]
    if (len(factories) != TARGET or len(panel["tasks"]) != TARGET * len(WORLDS)
            or rejected != [f for f in attempted if f not in factories]
            or attempted[-1] not in factories or not set(factories) <= set(attempted)
            or panel["tasks"] != task_rows(factories) or panel["source_pins_sha256"] != PIN_SHA
            or panel["blind_ceiling_pct"] != 25 or panel["max_check_dispatch"] != CHECK_LIMIT
            or panel["workers"] != 1 or panel["solve_seed"] != SOLVE_SEED
            or panel["eta_seed"] != ETA_SEED or panel["shuffle_seed"] != SHUFFLE_SEED
            or panel["ortools"] != ortools.__version__):
        raise ValueError("Invalid OOD-D panel")
    for fid, digest in sources:
        record = factories[fid]
        case = unpack(record)
        if case.instance.factory_id != fid or pins["candidates"].get(fid) != digest:
            raise ValueError("Unregistered source")
        proof = certify(case) if replay else record["proof"]
        if record != pack(case, proof):
            raise ValueError(f"{fid}: inconsistent case or proof")


def build(pins: dict, source_dir: Path | None, out: Path) -> dict:
    factories, rejected = {}, []
    for fid in CANDIDATES:
        digest = pins["candidates"][fid]
        if source_dir is None:
            with urlopen(URL + fid, timeout=30) as response:
                data = response.read()
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"{fid}: download source_sha256 mismatch")
            path = out / "raw" / fid
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
        else:
            path = source_dir / fid
        raw = read_source(path, fid, digest)
        try:
            case = with_delays(make_template(raw), Random(ETA_SEED))
            proof = certify(case)
        except (RuntimeError, ValueError) as exc:
            if not any(reason in str(exc) for reason in (
                "unproven optimum", "overlapping PASS sets", "solve failed",
            )):
                raise
            rejected.append({"factory_id": fid, "reason": str(exc)})
            continue
        factories[fid] = pack(case, proof)
        print(f"{len(factories)}/{TARGET} factories certified", flush=True)
        if len(factories) == TARGET:
            break
    if len(factories) != TARGET:
        raise RuntimeError(f"Only {len(factories)} certified, no seal. Rejections: {rejected}")
    panel = dict(panel="OOD-D Hard-Feedback", source_pins_sha256=PIN_SHA,
                 ortools=ortools.__version__, workers=1, solve_seed=SOLVE_SEED,
                 eta_seed=ETA_SEED, shuffle_seed=SHUFFLE_SEED, max_check_dispatch=CHECK_LIMIT,
                 blind_ceiling_pct=100 // len(WORLDS), factories=factories,
                 rejected=rejected, tasks=task_rows(factories))
    validate_panel(panel, pins)
    return panel


def external_directory(path: Path) -> Path:
    out = path.resolve()
    if out.is_relative_to(ROOT):
        raise ValueError("Sealed OOD-D output must be outside the repository")
    return out


def train_gate(pins: dict) -> dict:
    """Prove and exercise all Train-10 worlds without creating a lockbox."""
    shuffle = Random(SHUFFLE_SEED)
    wins = {"blind_v4": 0, "rerun_after_feedback": 0, "shuffled_feedback": 0}
    for fid in TRAIN10:
        raw = read_source(ROOT / "data/orlib_raw" / fid, fid, pins["forbidden"][fid])
        case = with_delays(make_template(raw), Random(ETA_SEED))
        proof = certify(case)
        if unpack(pack(case, proof)) != case:
            raise ValueError("Case round-trip failed")
        for row in run_factory(case, proof, wrong_worlds(shuffle)):
            if row["frozen_prefix_violations"] or row["probe_frozen_prefix_violations"]:
                raise RuntimeError("Train-10 gate: frozen prefix violation")
            if row["strategy"] in wins:
                wins[row["strategy"]] += int(row["passed"])
    n = len(TRAIN10) * len(WORLDS)
    adaptive = wins["rerun_after_feedback"]
    if (4 * wins["blind_v4"] > n or 4 * adaptive < 3 * n
            or 4 * (adaptive - wins["shuffled_feedback"]) < n):
        raise RuntimeError(f"Train-10 gate failed: {wins}")
    return wins


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit", action="store_true", help="Print the sorted read-only audit")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--fetch", action="store_true")
    mode.add_argument("--source-dir", type=Path)
    mode.add_argument("--verify-sha256", metavar="EXPECTED")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--prior-manifests", type=Path, nargs=3, metavar=("A", "B", "C"),
                        help="Additionally verify the three original external OOD manifests")
    args = parser.parse_args()
    pins = audit_sources(args.prior_manifests)
    if args.audit:
        print(json.dumps({"forbidden": sorted(pins["forbidden"]), "candidates": CANDIDATES,
                          "prior_manifests_checked": args.prior_manifests is not None}))
        return
    if args.dry_run:
        print("Train-10 gate PASS:", train_gate(pins))
        print("Train-10 dry-run: 40 OPTIMAL, 60 disjoint pairs. No OOD-D seal.")
        return
    if not args.out_dir:
        parser.error("--out-dir is required for production and verification")
    out = external_directory(args.out_dir)
    manifest = out / MANIFEST
    if args.verify_sha256:
        validate_panel(checked_json(manifest, args.verify_sha256), pins, replay=True)
        print("Verified OOD-D: 48 OPTIMAL, 72 disjoint pairs, blind ceiling 25%")
        return
    out.mkdir(parents=True, exist_ok=False)
    panel = build(pins, args.source_dir, out)
    raw = (json.dumps(panel, sort_keys=True, separators=(",", ":")) + "\n").encode()
    digest = sha256(raw).hexdigest()
    with manifest.open("xb") as stream:
        stream.write(raw)
    validate_panel(checked_json(manifest, digest), pins)
    with (out / (MANIFEST + ".sha256")).open("x", encoding="ascii", newline="\n") as stream:
        stream.write(f"{digest}  {MANIFEST}\n")
    print(f"Sealed 48 tasks, {len(panel['rejected'])} rejected factories. SHA-256 {digest}")


if __name__ == "__main__":
    main()
