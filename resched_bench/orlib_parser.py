from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import List, Optional

from .models import FactoryInstance, Job, Operation

_REGIONS = ["EU-Hamburg", "US-LongBeach", "ASEAN-Haiphong", "JP-Yokohama", "UK-Felixstowe", "GCC-JebelAli"]
_MACHINE_ROLES = [
    "CNC-Cutting",
    "Stamping-Press",
    "Welding-Cell",
    "Surface-Coating",
    "Sub-Assembly",
    "QC-PackLine",
    "Heat-Treat",
    "Laser-Etch",
    "Final-Test",
    "Export-Pallet",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_orlib_instance(
    path: Path | str,
    factory_id: Optional[str] = None,
) -> FactoryInstance:
    """Parse standard OR-Library / JSPLIB Job-Shop instance file into FactoryInstance."""
    p = Path(path)
    raw_lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    data_lines = [ln.strip() for ln in raw_lines if ln.strip() and not ln.strip().startswith("#")]
    if not data_lines:
        raise ValueError(f"Empty OR-Library instance file: {p}")

    header_tokens = data_lines[0].split()
    if len(header_tokens) < 2:
        raise ValueError(f"Invalid OR-Library header line in {p}: {data_lines[0]!r}")
    num_jobs, num_machines = int(header_tokens[0]), int(header_tokens[1])
    if len(data_lines) < 1 + num_jobs:
        raise ValueError(f"Expected {num_jobs} job lines in {p}, found {len(data_lines) - 1}")

    fid = factory_id or p.stem
    machines = [f"M{m}" for m in range(num_machines)]
    jobs: List[Job] = []
    operations: List[Operation] = []

    for j in range(num_jobs):
        nums = [int(tok) for tok in data_lines[1 + j].split()]
        if len(nums) != 2 * num_machines:
            raise ValueError(
                f"Job {j} in {p} has {len(nums)} values; expected {2 * num_machines}"
            )
        jid = f"J{j:02d}"
        total_work = sum(nums[1::2])
        # Initial placeholder due_date is overwritten after baseline solve in attach_export_terms()
        weight = 3 if (j % 3 == 0) else (2 if (j % 3 == 1) else 1)
        jobs.append(
            Job(
                job_id=jid,
                order_code=f"EXP-{fid.upper()}-{202700 + j}",
                customer_region=_REGIONS[j % len(_REGIONS)],
                release_time=0,
                due_date=total_work * 2,
                tardiness_weight=weight,
                is_rush=False,
            )
        )
        for k in range(num_machines):
            m_idx = nums[2 * k]
            dur = nums[2 * k + 1]
            if not (0 <= m_idx < num_machines):
                raise ValueError(f"Machine index {m_idx} out of range [0, {num_machines}) in {p}")
            operations.append(
                Operation(
                    job_id=jid,
                    op_idx=k,
                    machine_id=f"M{m_idx}",
                    duration=dur,
                )
            )

    return FactoryInstance(
        factory_id=fid,
        source_name=p.name,
        source_path=str(p.as_posix()),
        source_sha256=sha256_file(p),
        num_machines=num_machines,
        machines=machines,
        jobs=jobs,
        operations=operations,
    )


def parse_fjsp_instance(
    path: Path | str,
    factory_id: Optional[str] = None,
) -> FactoryInstance:
    """Parse a flexible job-shop file (Brandimarte / SchedulingLab text layout) into FactoryInstance.

    Header: ``num_jobs num_machines [avg_flexibility]``. Each job line: ``num_ops`` followed, per operation,
    by ``k`` and then ``k`` pairs ``machine duration``. Files use either 0- or 1-based machine indices;
    the base is inferred from the observed index range. ``machine_id``/``duration`` hold the fastest option.
    """
    p = Path(path)
    lines = [ln.split() for ln in p.read_text(encoding="utf-8", errors="replace").splitlines()]
    rows = [t for t in lines if t and not t[0].startswith("#")]
    if not rows or len(rows[0]) < 2:
        raise ValueError(f"Invalid FJSP header in {p}")
    num_jobs, num_machines = int(rows[0][0]), int(rows[0][1])
    if len(rows) < 1 + num_jobs:
        raise ValueError(f"Expected {num_jobs} job lines in {p}, found {len(rows) - 1}")

    routings: List[List[List[tuple[int, int]]]] = []
    for j in range(num_jobs):
        nums = [int(tok) for tok in rows[1 + j]]
        pos, routing = 1, []
        for _ in range(nums[0]):
            k = nums[pos]
            pairs = nums[pos + 1 : pos + 1 + 2 * k]
            if k < 1 or len(pairs) != 2 * k:
                raise ValueError(f"Truncated operation in job {j} of {p}")
            routing.append(list(zip(pairs[0::2], pairs[1::2])))
            pos += 1 + 2 * k
        if pos != len(nums):
            raise ValueError(f"Job {j} in {p} has {len(nums) - pos} trailing values")
        routings.append(routing)

    used = [m for r in routings for op in r for m, _ in op]
    base = 0 if min(used) == 0 else 1
    if max(used) - base >= num_machines:
        raise ValueError(f"Machine index {max(used)} out of range for {num_machines} machines in {p}")

    fid = factory_id or p.stem
    jobs: List[Job] = []
    operations: List[Operation] = []
    for j, routing in enumerate(routings):
        jid = f"J{j:02d}"
        for k, opts in enumerate(routing):
            eligible = {f"M{m - base}": d for m, d in sorted(opts)}
            best = min(eligible, key=lambda m: (eligible[m], m))
            operations.append(Operation(jid, k, best, eligible[best], eligible_machines=eligible))
        jobs.append(
            Job(
                job_id=jid,
                order_code=f"EXP-{fid.upper()}-{202700 + j}",
                customer_region=_REGIONS[j % len(_REGIONS)],
                release_time=0,
                due_date=2 * sum(o.duration for o in operations if o.job_id == jid),
                tardiness_weight=3 - (j % 3),
            )
        )
    return FactoryInstance(
        factory_id=fid,
        source_name=p.name,
        source_path=str(p.as_posix()),
        source_sha256=sha256_file(p),
        num_machines=num_machines,
        machines=[f"M{m}" for m in range(num_machines)],
        jobs=jobs,
        operations=operations,
    )


def parse_instance(path: Path | str, factory_id: Optional[str] = None) -> FactoryInstance:
    """Parse JSP or FJSP by location/name: ``fjsp_raw/`` files, ``*.fjs`` and ``mk*`` are flexible."""
    p = Path(path)
    if p.parent.name == "fjsp_raw" or p.suffix == ".fjs" or p.stem.lower().startswith("mk"):
        return parse_fjsp_instance(p, factory_id)
    return parse_orlib_instance(p, factory_id)


def machine_metadata(machines: List[str]) -> List[dict]:
    meta = []
    for idx, mid in enumerate(machines):
        meta.append(
            {
                "machine_id": mid,
                "name": _MACHINE_ROLES[idx % len(_MACHINE_ROLES)],
                "capacity": 1,
                "unit": "hours",
            }
        )
    return meta


def parse_factory_csv(orders_csv: Path, operations_csv: Path, machines_json: Path) -> FactoryInstance:
    """Load a custom factory instance from standardized workspace CSV/JSON files."""
    machines_data = json.loads(machines_json.read_text(encoding="utf-8"))
    machines = [m["machine_id"] for m in machines_data["machines"]]

    jobs: List[Job] = []
    with orders_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            jobs.append(
                Job(
                    job_id=row["job_id"],
                    order_code=row["order_code"],
                    customer_region=row["customer_region"],
                    release_time=int(row["release_time"]),
                    due_date=int(row["due_date"]),
                    tardiness_weight=int(row["tardiness_weight"]),
                    is_rush=row.get("is_rush", "false").strip().lower() in ("true", "1", "yes"),
                    shipping_slot_id=(row.get("shipping_slot_id") or "").strip() or None,
                )
            )

    ops: List[Operation] = []
    with operations_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            ops.append(
                Operation(
                    job_id=row["job_id"],
                    op_idx=int(row["op_idx"]),
                    machine_id=row["machine_id"],
                    duration=int(row["duration"]),
                    eligible_machines=json.loads(row["eligible_machines"]) if row.get("eligible_machines") else None,
                )
            )

    return FactoryInstance(
        factory_id=machines_data.get("factory_id", "custom"),
        source_name=orders_csv.name,
        source_path=str(orders_csv.parent.as_posix()),
        source_sha256=sha256_file(operations_csv),
        num_machines=len(machines),
        machines=machines,
        jobs=jobs,
        operations=ops,
    )
