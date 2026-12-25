from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List


def _format_messages(traj: Dict) -> List[Dict[str, str]]:
    msgs: List[Dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are an autonomous export-manufacturing production rescheduling agent. "
                "Inspect the workspace files, preserve all frozen operations (start < t_disrupt), "
                "resolve any conflicts (or keep baseline untouched if clean), write revised_schedule.csv "
                "and change_log.json, verify schema, and call finish."
            ),
        },
        {
            "role": "user",
            "content": f"Task ID: {traj['task_id']}. Inspect the workspace and resolve any production disruption.",
        },
    ]
    for s in traj["steps"]:
        action_json = json.dumps(
            {"thought": s.get("thought", ""), "tool": s["action"]["tool"], "args": s["action"]["args"]},
            ensure_ascii=False,
        )
        msgs.append({"role": "assistant", "content": action_json})
        obs = s["observation"] if s["ok"] else f"ERROR({s['code']}): {s['error']}"
        obs_str = obs if isinstance(obs, str) else json.dumps(obs, ensure_ascii=False)
        msgs.append({"role": "tool", "content": obs_str})
    return msgs


def export_sft_jsonl(trajectories: List[Dict], out_path: Path | str, require_pass: bool = True) -> int:
    """Export verified trajectories to ms-swift / OpenDCAI DataFlow SFT JSONL."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        for traj in trajectories:
            if require_pass and traj.get("verdict") != "PASS":
                continue
            row = {
                "task_id": traj["task_id"],
                "verdict": traj["verdict"],
                "score": traj["score"],
                "messages": _format_messages(traj),
                "metadata": {
                    "workspace_init_hash": traj["workspace_init_hash"],
                    "workspace_final_hash": traj["workspace_final_hash"],
                    "num_steps": traj["num_steps"],
                },
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def export_dpo_jsonl(
    chosen_trajs: List[Dict],
    rejected_trajs: List[Dict],
    out_path: Path | str,
) -> int:
    """Export sibling PASS vs PARTIAL/FAIL preference pairs for DPO training (fills DataFlow-Agent Roadmap gap)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    by_task_rej: Dict[str, List[Dict]] = {}
    for r in rejected_trajs:
        if r.get("verdict") in ("PARTIAL", "FAIL"):
            by_task_rej.setdefault(r["task_id"], []).append(r)

    count = 0
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        for c in chosen_trajs:
            if c.get("verdict") != "PASS":
                continue
            for r in by_task_rej.get(c["task_id"], []):
                if c.get("workspace_init_hash") != r.get("workspace_init_hash"):
                    continue
                pair = {
                    "task_id": c["task_id"],
                    "prompt": f"Task ID: {c['task_id']}. Inspect the workspace and resolve any production disruption.",
                    "chosen": _format_messages(c)[2:],
                    "rejected": _format_messages(r)[2:],
                    "chosen_verdict": c["verdict"],
                    "chosen_score": c["score"],
                    "rejected_verdict": r["verdict"],
                    "rejected_score": r["score"],
                    "metadata": {
                        "workspace_init_hash": c["workspace_init_hash"],
                        "source_verified": True,
                    },
                }
                fh.write(json.dumps(pair, ensure_ascii=False) + "\n")
                count += 1
    return count


def export_split_manifest(
    tasks_root: Path | str,
    heldout_factories: List[str],
    out_path: Path | str,
) -> Dict:
    """Freeze a Workspace2Bench train/heldout split grouped strictly by source factory_id."""
    root = Path(tasks_root)
    heldout = set(heldout_factories)
    train_tasks: List[Dict] = []
    heldout_tasks: List[Dict] = []

    for spec_file in sorted(root.glob("*/private_eval/task_spec.json")):
        spec = json.loads(spec_file.read_text(encoding="utf-8"))
        entry = {
            "task_id": spec["task_id"],
            "factory_id": spec["factory_id"],
            "scenario": spec["disruption"]["scenario"],
            "source_sha256": spec["instance"]["source_sha256"],
        }
        if spec["factory_id"] in heldout:
            heldout_tasks.append(entry)
        else:
            train_tasks.append(entry)

    # Anti-leakage assertion: disjoint factory sets
    train_f = {e["factory_id"] for e in train_tasks}
    held_f = {e["factory_id"] for e in heldout_tasks}
    assert train_f.isdisjoint(held_f), f"Factory leakage detected: {train_f & held_f}"

    manifest = {
        "split_policy": "strict_source_factory_group_split",
        "train_factories": sorted(train_f),
        "heldout_factories": sorted(held_f),
        "train_tasks": train_tasks,
        "heldout_tasks": heldout_tasks,
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest
