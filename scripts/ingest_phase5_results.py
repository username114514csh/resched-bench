"""Publish a Phase 5 export with ood_a/, ood_b/ and wp3/ under --src.

Provide one leaderboard per run. Use the model family, SFT/DPO stage and
training seed in agent IDs or filenames, or supply them in eval_config.
Raw statistics are ignored and rebuilt from the sanitized verdicts.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import shutil
from tempfile import gettempdir
from uuid import uuid4

if __package__:
    from . import phase5_stats as stats
    from .compile_master_leaderboard import build_phase5, sanitize_phase5
else:
    import phase5_stats as stats
    from compile_master_leaderboard import build_phase5, sanitize_phase5


@contextmanager
def staging_directory():
    # Inherit the workspace ACL so restricted Windows processes can read the export.
    root = Path(gettempdir()) / f"phase5-{uuid4().hex}"
    root.mkdir()
    try:
        yield root
    finally:
        shutil.rmtree(root)


def _write(path: Path, data: dict) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    path.write_bytes((text + "\n").encode("utf-8"))


def _run_key(path: Path, data: dict) -> tuple | None:
    """Match the preregistered arms separately by family, recipe and seed."""
    cfg = data.get("eval_config", {})
    agent = (cfg.get("agent_id") or data["per_task"][0].get("agent_id")
             or data.get("agent_id") or data["rankings"][0]["agent_id"])
    model = cfg.get("model_name") or cfg.get("base_model") or agent
    label = f"{model} {agent} {path.stem} {cfg.get('stage', '')}".lower()
    compact = re.sub(r"[^a-z0-9]", "", label)
    if "offpolicy" in compact or "n39" in compact:
        stage = "offpolicy"
    elif "dpo" in compact:
        stage = "dpo"
    elif "sft" in compact:
        stage = "sft"
    else:
        return None
    family = re.search(r"(qwen25|qwen3|llama31)(7|8|14)b", compact)
    if family:
        model = family[1] + "_" + family[2] + "b"
    else:
        model = re.split(r"[-_. ](?:sft|(?:onpolicy|offpolicy)?dpo|s\d+|seed\d+)", model.lower())[0]
        model = re.sub(r"[^a-z0-9]+", "_", model).strip("_")
    recipe = "v4" if "v4" in compact else "v9" if "v9" in compact else "v8"
    seed = stats._training_seed(cfg, path)
    if seed is None:
        seed = stats._training_seed({}, Path(agent + ".json"))
    return model, recipe, seed, stage


def _reports(panel: str, runs: dict, mapping: dict, out: Path) -> None:
    """Use the same compare and multi-seed functions and defaults as phase5_stats.py."""
    families = defaultdict(list)

    def compare(left: Path, right: Path, contrast: str) -> None:
        report = stats.compare(stats._evaluation(left), stats._evaluation(right), mapping)
        report.update(panel=panel, baseline_run=left.stem, candidate_run=right.stem)
        _write(out / f"{panel}_{model}_{recipe}_{seed}_{contrast}.json", report)

    for (model, recipe, seed, stage), candidate in runs.items():
        if stage in {"dpo", "offpolicy"}:
            sft = runs.get((model, recipe, seed, "sft"))
            if sft:
                compare(sft, candidate, f"sft_to_{stage}")
                if stage == "dpo" and seed is not None:
                    families[model, recipe].append((seed, sft, candidate))
            off = runs.get((model, recipe, seed, "offpolicy"))
            if stage == "dpo" and off:
                compare(off, candidate, "offpolicy_to_dpo")
        if panel == "ood_b":
            if model.endswith("_14b"):
                smaller = {"qwen25_14b": "qwen25_7b", "qwen3_14b": "qwen3_8b"}.get(model)
                control = runs.get((smaller, recipe, seed, stage))
                if control:
                    compare(control, candidate, f"scale_{stage}")
            if recipe == "v9":
                control = runs.get((model, "v8", seed, stage))
                if control:
                    compare(control, candidate, f"v8_to_v9_{stage}")
                smaller = {"qwen25_14b": "qwen25_7b", "qwen3_14b": "qwen3_8b"}.get(model)
                s_ctrl = runs.get((smaller, "v8", seed, stage)) if smaller else None
                if s_ctrl and stage == "dpo":
                    compare(s_ctrl, candidate, f"vs_7b_v8_{stage}")
    for (model, recipe), triples in families.items():
        if len(triples) > 1:
            triples.sort()
            pairs = [(sft, dpo) for _, sft, dpo in triples]
            result = stats.multi_seed(pairs, mapping, 10_000, 2027, seeds=[t[0] for t in triples])
            _write(out / f"{panel}_{model}_{recipe}_multi_seed.json", result)


def ingest(src: Path, repo_root: Path, ood_a_manifest: Path, ood_b_manifest: Path) -> None:
    relative = Path("training/npu_results/phase5")
    dest = repo_root / relative
    if not src.is_dir() or src.resolve() == dest.resolve():
        raise ValueError("Expected a separate raw export directory")
    with staging_directory() as tmp:
        staged = tmp / relative
        for folder in ("ood_a", "ood_b", "wp3", "stats"):
            (staged / folder).mkdir(parents=True)
        for panel, manifest in (("ood_a", ood_a_manifest), ("ood_b", ood_b_manifest)):
            mapping = stats._factory_map(manifest)
            runs = {}
            for path in sorted((src / panel).glob("*.json")):
                if path.name.endswith("_summary.json"):
                    continue
                data = sanitize_phase5(stats._read(path))
                rows = stats._panel(data)
                if rows.keys() != mapping.keys():
                    raise ValueError(f"Manifest task_id mismatch in {panel}/{path.name}")
                for tid, row in rows.items():
                    row["factory_id"] = stats._factory(tid, row, row, mapping)
                    # Redact hidden reference optimum per preregistration disclosure policy.
                    row.pop("optimal_objective", None)
                    row.pop("reference_objective_value", None)
                clean = staged / panel / path.name
                _write(clean, data)
                key = _run_key(clean, data)
                if key is not None:
                    if key in runs:
                        raise ValueError(f"Duplicate comparison arm in {panel}: {key}")
                    runs[key] = clean
            _reports(panel, runs, mapping, staged / "stats")
        for path in sorted((src / "wp3").glob("design[12]_summary.json")):
            _write(staged / "wp3" / path.name, sanitize_phase5(stats._read(path)))
        result = build_phase5(tmp)
        if not result["present"]:
            raise ValueError("No Phase 5 results in export")
        for folder in staged.iterdir():
            target = dest / folder.name
            target.mkdir(parents=True, exist_ok=True)
            for old in target.glob("*.json"):
                if not (folder / old.name).exists():
                    raise ValueError(f"Export missing existing result {folder.name}/{old.name}")
        for path in sorted(staged.glob("*/*.json")):
            name = path.relative_to(staged)
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            target = dest / name
            target.write_bytes(raw)
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {name}")
            print(f"SHA-256 verified {digest}  {name.as_posix()}")
        print(json.dumps({**result["episode_totals"], "wp3_summaries": len(result["wp3"]),
                          "stats_files": len(result["stats"])}, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--ood-a-manifest", type=Path, required=True)
    parser.add_argument("--ood-b-manifest", type=Path, required=True)
    args = parser.parse_args()
    ingest(args.src, Path(__file__).resolve().parents[1], args.ood_a_manifest, args.ood_b_manifest)


if __name__ == "__main__":
    main()
