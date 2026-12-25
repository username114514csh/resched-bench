"""Hardware-portable local HuggingFace/PEFT evaluator for ReschedBench.

Zero top-level ``import torch`` or ``import torch_npu`` — hardware is probed lazily
via ``training.device_utils.detect_device`` so AST vendor-isolation tests stay green.
Plugs ``LocalTransformersBackend`` directly into ``resched_bench.agent_runner.AgentRunner``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from resched_bench.agent_runner import (
    AgentRunner,
    BaseAgentBackend,
    build_leaderboard,
    estimate_messages_tokens,
    estimate_tokens,
    parse_action_json,
)
from training.device_utils import detect_device, set_deterministic_seed


class LocalTransformersBackend(BaseAgentBackend):
    """Deterministic greedy local HF/PEFT chat backend for Base/SFT/DPO parity eval."""

    def __init__(
        self,
        model_path: str,
        *,
        adapter_path: Optional[str] = None,
        preferred_device: str = "auto",
        device_index: int = 0,
        max_new_tokens: int = 2048,
        enable_thinking: Optional[bool] = False,
        temperature: float = 0.0,
        label: Optional[str] = None,
    ) -> None:
        info = detect_device(preferred=preferred_device, device_index=device_index)
        import torch  # Lazy import (zero top-level vendor lock-in)
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device_info = info
        self.device = torch.device(info.device_str)
        self.max_new_tokens = max_new_tokens
        self.enable_thinking = enable_thinking
        self.temperature = temperature
        self.backend_name = f"hf_{info.backend}"
        self.model_name = label or Path(adapter_path or model_path).name
        super().__init__(backend_name=self.backend_name, model_name=self.model_name)

        dtype = torch.bfloat16 if info.dtype == "bfloat16" else (torch.float16 if info.dtype == "float16" else torch.float32)

        tok_src = adapter_path if (adapter_path and (Path(adapter_path) / "tokenizer_config.json").is_file()) else model_path
        self.tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=False)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        load_kwargs: Dict[str, Any] = {
            "torch_dtype": dtype,
            "trust_remote_code": False,
        }
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                attn_implementation=info.attn_implementation,
                **load_kwargs,
            )
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)

        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
            model = model.merge_and_unload()

        self.model = model.to(self.device)
        self.model.eval()
        self._torch = torch

    def _render_prompt(self, messages: Sequence[Dict[str, Any]]) -> str:
        # Normalize tool messages for tokenizers whose chat templates accept standard roles
        norm = []
        for m in messages:
            role = str(m.get("role", "user"))
            content = m.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            norm.append({"role": role, "content": content})

        tmpl_kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if self.enable_thinking is not None:
            tmpl_kwargs["enable_thinking"] = self.enable_thinking
        try:
            return self.tokenizer.apply_chat_template(norm, **tmpl_kwargs)
        except TypeError:
            tmpl_kwargs.pop("enable_thinking", None)
            try:
                return self.tokenizer.apply_chat_template(norm, **tmpl_kwargs)
            except Exception:
                # Fallback when 'tool' role isn't handled by an older template
                fb = [{"role": "user" if x["role"] == "tool" else x["role"], "content": x["content"]} for x in norm]
                return self.tokenizer.apply_chat_template(fb, **tmpl_kwargs)
        except Exception:
            fb = [{"role": "user" if x["role"] == "tool" else x["role"], "content": x["content"]} for x in norm]
            return self.tokenizer.apply_chat_template(fb, **tmpl_kwargs)

    def next_action(self, messages: List[Dict[str, Any]], tool_schemas: List[Dict[str, Any]]) -> Dict[str, Any]:
        prompt_text = self._render_prompt(messages)
        tok_in = estimate_messages_tokens(messages)
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        max_ctx = 12288
        if inputs["input_ids"].shape[1] > max_ctx:
            inputs = {k: v[:, -max_ctx:] for k, v in inputs.items()}
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        in_len = inputs["input_ids"].shape[1]

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "do_sample": self.temperature > 0.0,
        }
        if self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = 0.9

        with self._torch.no_grad():
            out_ids = self.model.generate(**inputs, **gen_kwargs)

        new_ids = out_ids[0, in_len:]
        raw_text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        tok_out = int(new_ids.shape[0]) or estimate_tokens(raw_text)
        self._last_raw_text = raw_text
        self._last_usage = {"tokens_in": tok_in, "tokens_out": tok_out}
        return parse_action_json(raw_text)


def _resolve_task_dirs(manifest_path: Path, splits: Sequence[str], task_ids: Optional[Sequence[str]] = None) -> List[Path]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    wanted: List[str] = []
    for sp in splits:
        key = f"{sp}_tasks"
        for entry in manifest.get(key, []):
            wanted.append(str(entry["task_id"]))
    if task_ids:
        filt = set(task_ids)
        wanted = [t for t in wanted if t in filt]

    index: Dict[str, Path] = {}
    for root in (REPO_ROOT / "tasks_v03", REPO_ROOT / "expert_pack" / "tasks_hard", REPO_ROOT / "tasks"):
        if not root.is_dir():
            continue
        for td in root.iterdir():
            if td.is_dir() and (td / "public_workspace").is_dir():
                index[td.name] = td

    missing = [t for t in wanted if t not in index]
    if missing:
        raise FileNotFoundError(f"Task packs not found on disk: {missing}")
    return [index[t] for t in wanted]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate local Base/SFT/DPO Qwen model on ReschedBench unseen factories.")
    parser.add_argument("--model", required=True, help="Local base or merged model directory.")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter directory to merge on-the-fly.")
    parser.add_argument("--label", required=True, help="Run label (e.g. Base, SFT, DPO).")
    parser.add_argument("--manifest", default=str(REPO_ROOT / "training" / "unified_18factory_split_manifest.json"))
    parser.add_argument("--splits", default="val,test", help="Comma-separated splits from manifest (default: val,test).")
    parser.add_argument("--task-ids", default=None, help="Optional comma-separated subset of task IDs.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "npu", "cpu"])
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=3072)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--allow-thinking", action="store_true")
    parser.add_argument("--no-python", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True, help="Output leaderboard JSON path.")
    parser.add_argument("--save-trajectories", default=None, help="Optional output path for full episode trajectories JSON.")
    args = parser.parse_args(argv)

    set_deterministic_seed(args.seed, deterministic=True)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    tids = [t.strip() for t in args.task_ids.split(",") if t.strip()] if args.task_ids else None
    task_dirs = _resolve_task_dirs(Path(args.manifest), splits, tids)
    print(f"[{args.label}] Loading {args.model} (adapter={args.adapter}) on {args.device}:{args.device_index} for {len(task_dirs)} tasks...", flush=True)

    t0 = time.perf_counter()
    backend = LocalTransformersBackend(
        args.model,
        adapter_path=args.adapter,
        preferred_device=args.device,
        device_index=args.device_index,
        max_new_tokens=args.max_new_tokens,
        enable_thinking=True if args.allow_thinking else False,
        temperature=args.temperature,
        label=args.label,
    )
    print(f"[{args.label}] Model ready in {time.perf_counter() - t0:.1f}s | agent_id={backend.agent_id}", flush=True)

    runner = AgentRunner(allow_python=not args.no_python, python_timeout_s=15.0)
    episodes: List[Dict[str, Any]] = []
    for idx, td in enumerate(task_dirs, start=1):
        ts = time.perf_counter()
        ep = runner.run_episode(td, backend, max_steps=args.max_steps)
        episodes.append(ep)
        print(
            f"[{args.label}] ({idx}/{len(task_dirs)}) {td.name}: {ep.get('verdict')} "
            f"score={ep.get('score')} gap={ep.get('optimality_gap_pct')} steps={ep.get('num_steps')} "
            f"froz={ep.get('frozen_prefix_violated')} cleanFA={ep.get('clean_control_false_alarm')} "
            f"t={time.perf_counter() - ts:.1f}s",
            flush=True,
        )

    lb_dict, lb_md = build_leaderboard(episodes)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(lb_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_p.with_suffix(".md").write_text(lb_md, encoding="utf-8")

    if args.save_trajectories:
        tp = Path(args.save_trajectories)
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(json.dumps(episodes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(lb_md, flush=True)
    print(f"[{args.label}] Saved leaderboard -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
