from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

SCENARIOS: Tuple[str, ...] = (
    "machine_breakdown",
    "material_delay",
    "export_rush_order",
    "compound_cascade",
    "order_scope_change",
    "clean_no_conflict",
)

# Only maintenance_log.json entries with this status bind the schedule.
MAINT_BINDING_STATUS = "CONFIRMED"


@dataclass(frozen=True)
class Operation:
    """One routing step. ``eligible_machines`` (machine -> duration) is set only for flexible (FJSP) ops."""

    job_id: str
    op_idx: int
    machine_id: str
    duration: int
    eligible_machines: Optional[Dict[str, int]] = None

    def machine_options(self) -> Dict[str, int]:
        return dict(self.eligible_machines) if self.eligible_machines else {self.machine_id: self.duration}

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        if self.eligible_machines is None:
            data.pop("eligible_machines")  # keep the v0.1/v0.2 JSP format byte-identical
        return data


@dataclass(frozen=True)
class Job:
    job_id: str
    order_code: str
    customer_region: str
    release_time: int
    due_date: int
    tardiness_weight: int
    is_rush: bool = False
    shipping_slot_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        if self.shipping_slot_id is None:
            data.pop("shipping_slot_id")
        return data


@dataclass(frozen=True)
class ShippingSlot:
    """Vessel cut-off. Completing an assigned job after ``cutoff_time`` costs a flat step penalty."""

    slot_id: str
    vessel_name: str
    destination_region: str
    cutoff_time: int
    missed_cutoff_penalty: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class InventoryLot:
    """Material lot gating one operation: the operation cannot start before ``eta_time``."""

    lot_id: str
    job_id: str
    op_idx: int
    material_name: str
    eta_time: int
    status: str  # RECEIVED | IN_TRANSIT | EARLY | DELAYED

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MaintenanceEntry:
    """Maintenance log line. Binding only when ``status == MAINT_BINDING_STATUS``."""

    entry_id: str
    machine_id: str
    window_start: int
    window_end: int
    status: str  # CONFIRMED | SUPERSEDED | CANCELLED | COMPLETED | ADVISORY
    logged_at: int
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FactoryInstance:
    factory_id: str
    source_name: str
    source_path: str
    source_sha256: str
    num_machines: int
    machines: List[str]
    jobs: List[Job]
    operations: List[Operation]
    # v0.3 coupled export-manufacturing layer (empty for legacy tasks)
    shipping_slots: List[ShippingSlot] = field(default_factory=list)
    inventory_lots: List[InventoryLot] = field(default_factory=list)
    maintenance_log: List[MaintenanceEntry] = field(default_factory=list)

    @property
    def is_flexible(self) -> bool:
        return any(o.eligible_machines for o in self.operations)

    def job_map(self) -> Dict[str, Job]:
        return {j.job_id: j for j in self.jobs}

    def ops_by_job(self) -> Dict[str, List[Operation]]:
        grouped: Dict[str, List[Operation]] = {}
        for op in self.operations:
            grouped.setdefault(op.job_id, []).append(op)
        for jid in grouped:
            grouped[jid].sort(key=lambda o: o.op_idx)
        return grouped

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "factory_id": self.factory_id,
            "source_name": self.source_name,
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "num_machines": self.num_machines,
            "machines": list(self.machines),
            "jobs": [j.to_dict() for j in self.jobs],
            "operations": [o.to_dict() for o in self.operations],
        }
        for name in ("shipping_slots", "inventory_lots", "maintenance_log"):
            items = getattr(self, name)
            if items:
                data[name] = [x.to_dict() for x in items]
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FactoryInstance":
        return cls(
            factory_id=data["factory_id"],
            source_name=data["source_name"],
            source_path=data["source_path"],
            source_sha256=data["source_sha256"],
            num_machines=int(data["num_machines"]),
            machines=list(data["machines"]),
            jobs=[Job(**j) for j in data["jobs"]],
            operations=[Operation(**o) for o in data["operations"]],
            shipping_slots=[ShippingSlot(**s) for s in data.get("shipping_slots", [])],
            inventory_lots=[InventoryLot(**x) for x in data.get("inventory_lots", [])],
            maintenance_log=[MaintenanceEntry(**m) for m in data.get("maintenance_log", [])],
        )


@dataclass
class DisruptionSpec:
    scenario: str  # one of SCENARIOS
    t_disrupt: int
    nervousness_weight: int = 1
    shift_fixed_cost: int = 5
    # machine_breakdown / clean advisory
    machine_id: Optional[str] = None
    t_down_start: Optional[int] = None
    t_down_end: Optional[int] = None
    # material_delay / clean advisory
    affected_job_id: Optional[str] = None
    affected_op_idx: Optional[int] = None
    new_release_time: Optional[int] = None
    # export_rush_order
    added_job: Optional[Job] = None
    added_operations: List[Operation] = field(default_factory=list)
    tightened_due_dates: Dict[str, int] = field(default_factory=dict)
    # order_scope_change: unstarted operations of a cancelled order leave the schedule entirely
    cancelled_job_ids: List[str] = field(default_factory=list)
    cancelled_operations: List[Tuple[str, int]] = field(default_factory=list)
    revised_slot_cutoffs: Dict[str, int] = field(default_factory=dict)
    # metadata
    title: str = ""
    notice_text: str = ""
    provenance_note: str = "Synthesized disruption layered over unmodified public OR-Library JSP instance."

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "scenario": self.scenario,
            "t_disrupt": self.t_disrupt,
            "nervousness_weight": self.nervousness_weight,
            "shift_fixed_cost": self.shift_fixed_cost,
            "machine_id": self.machine_id,
            "t_down_start": self.t_down_start,
            "t_down_end": self.t_down_end,
            "affected_job_id": self.affected_job_id,
            "affected_op_idx": self.affected_op_idx,
            "new_release_time": self.new_release_time,
            "added_job": self.added_job.to_dict() if self.added_job else None,
            "added_operations": [o.to_dict() for o in self.added_operations],
            "tightened_due_dates": dict(self.tightened_due_dates),
            "title": self.title,
            "notice_text": self.notice_text,
            "provenance_note": self.provenance_note,
        }
        if self.cancelled_job_ids:
            data["cancelled_job_ids"] = list(self.cancelled_job_ids)
            data["cancelled_operations"] = [list(k) for k in self.cancelled_operations]
        if self.revised_slot_cutoffs:
            data["revised_slot_cutoffs"] = dict(self.revised_slot_cutoffs)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DisruptionSpec":
        return cls(
            scenario=data["scenario"],
            t_disrupt=int(data["t_disrupt"]),
            nervousness_weight=int(data.get("nervousness_weight", 1)),
            shift_fixed_cost=int(data.get("shift_fixed_cost", 5)),
            machine_id=data.get("machine_id"),
            t_down_start=int(data["t_down_start"]) if data.get("t_down_start") is not None else None,
            t_down_end=int(data["t_down_end"]) if data.get("t_down_end") is not None else None,
            affected_job_id=data.get("affected_job_id"),
            affected_op_idx=int(data["affected_op_idx"]) if data.get("affected_op_idx") is not None else None,
            new_release_time=int(data["new_release_time"]) if data.get("new_release_time") is not None else None,
            added_job=Job(**data["added_job"]) if data.get("added_job") else None,
            added_operations=[Operation(**o) for o in data.get("added_operations", [])],
            tightened_due_dates={k: int(v) for k, v in data.get("tightened_due_dates", {}).items()},
            cancelled_job_ids=list(data.get("cancelled_job_ids", [])),
            cancelled_operations=[(str(j), int(i)) for j, i in data.get("cancelled_operations", [])],
            revised_slot_cutoffs={k: int(v) for k, v in data.get("revised_slot_cutoffs", {}).items()},
            title=data.get("title", ""),
            notice_text=data.get("notice_text", ""),
            provenance_note=data.get("provenance_note", ""),
        )


@dataclass(frozen=True)
class ScheduleEntry:
    job_id: str
    op_idx: int
    machine_id: str
    start: int
    end: int

    def key(self) -> tuple[str, int]:
        return (self.job_id, self.op_idx)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VerifyCheck:
    name: str
    passed: bool
    is_hard: bool
    message: str
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VerifyReport:
    task_id: str
    verdict: str  # PASS | PARTIAL | FAIL
    score: float  # [0.0, 1.0]
    objective_value: Optional[int]
    optimal_objective: int
    optimality_gap_pct: Optional[float]
    baseline_objective: int
    num_moved_ops: int
    total_shift: int
    change_log_valid: bool
    checks: List[VerifyCheck]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "verdict": self.verdict,
            "score": round(self.score, 6),
            "objective_value": self.objective_value,
            "optimal_objective": self.optimal_objective,
            "optimality_gap_pct": round(self.optimality_gap_pct, 4) if self.optimality_gap_pct is not None else None,
            "baseline_objective": self.baseline_objective,
            "num_moved_ops": self.num_moved_ops,
            "total_shift": self.total_shift,
            "change_log_valid": self.change_log_valid,
            "checks": [c.to_dict() for c in self.checks],
        }


@dataclass
class CalibrationFixtureResult:
    fixture_name: str
    expected_verdict: str
    actual_verdict: str
    score: float
    matched: bool
    notes: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CalibrationResult:
    task_id: str
    scenario: str
    all_matched: bool
    fixtures: List[CalibrationFixtureResult]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "scenario": self.scenario,
            "all_matched": self.all_matched,
            "fixtures": [f.to_dict() for f in self.fixtures],
        }
