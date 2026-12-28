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
    parse_action_json,
)
from training.build_onpolicy_pairs import TrainSplit
from training.device_utils import detect_device, set_deterministic_seed
from training.run_lora_sft_dpo import _encode, _render_chat

DEFAULT_MAX_CTX = 24576
REPETITION_PENALTY = 1.0


def _load_tokenizer(model_path, adapter_path):
    from transformers import AutoTokenizer

    source = adapter_path if adapter_path and (Path(adapter_path) / "tokenizer_config.json").is_file() else model_path
    tok = AutoTokenizer.from_pretrained(source, trust_remote_code=False)
    if getattr(tok, "pad_token_id", None) is None:
        stops = _stop_token_ids(tok)
        if stops:
            tok.pad_token_id = stops[0]
    return tok


def _stop_token_ids(tokenizer):
    eos = getattr(tokenizer, "eos_token_id", None)
    candidates = list(eos) if isinstance(eos, (list, tuple)) else [eos]
    try:
        vocab = tokenizer.get_vocab() or {}
    except (AttributeError, NotImplementedError, TypeError, ValueError):
        vocab = {}
    for token in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>", "<|end_of_text|>",
                  "<|eom_id|>", "<|user|>", "<|observation|>"):
        token_id = vocab.get(token)
        if token_id is None and not vocab:
            try:
                candidate = tokenizer.convert_tokens_to_ids(token)
                if candidate != getattr(tokenizer, "unk_token_id", None) and tokenizer.convert_ids_to_tokens(candidate) == token:
                    token_id = candidate
            except (AttributeError, KeyError, TypeError, ValueError, NotImplementedError):
                continue
        candidates.append(token_id)
    return list(dict.fromkeys(i for i in candidates if isinstance(i, int) and i >= 0))


def _truncate_context(ids, max_ctx=DEFAULT_MAX_CTX, head_tokens=None):
    """Reserve the instruction prefix, then spend the remaining budget on recent turns."""
    if max_ctx < 2:
        raise ValueError("max_ctx must fit both the prompt head and tail")
    if len(ids) <= max_ctx:
        return ids
    head = max_ctx // 2 if head_tokens is None else min(head_tokens, max_ctx // 2)
    return ids[:head] + ids[-(max_ctx - head):]


def _strip_think(text):
    # Only strip leading reasoning. Literal tags inside JSON tool arguments are data.
    text = text.strip()
    had_block = False
    chars = 0
    while text.startswith("<think>"):
        had_block = True
        body, _, text = text[len("<think>"):].partition("</think>")
        chars += len(body)
        text = text.lstrip()
    return text, had_block, chars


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
        max_ctx: int = DEFAULT_MAX_CTX,
        enable_thinking: Optional[bool] = False,
        temperature: float = 0.0,
        label: Optional[str] = None,
    ) -> None:
        if max_ctx < 2:
            raise ValueError("max_ctx must fit both the prompt head and tail")
        self.max_ctx = max_ctx
        info = detect_device(preferred=preferred_device, device_index=device_index)
        import torch  # Lazy import (zero top-level vendor lock-in)
        from transformers import AutoModelForCausalLM

        self.device_info = info
        self.device = torch.device(info.device_str)
        self.max_new_tokens = max_new_tokens
        self.enable_thinking = enable_thinking
        self.temperature = temperature
        self.backend_name = f"hf_{info.backend}"
        self.model_name = label or Path(adapter_path or model_path).name
        super().__init__(backend_name=self.backend_name, model_name=self.model_name)

        dtype = torch.bfloat16 if info.dtype == "bfloat16" else (torch.float16 if info.dtype == "float16" else torch.float32)

        self.tokenizer = _load_tokenizer(model_path, adapter_path)
        self.stop_ids = _stop_token_ids(self.tokenizer)
        self.reset_episode()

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

    def reset_episode(self):
        super().reset_episode()
        self.episode_messages = []
        self.generation_usage = []

    def _render_prompt(self, messages: Sequence[Dict[str, Any]]) -> str:
        return _render_chat(self.tokenizer, messages, add_gen=True, disable_thinking=not self.enable_thinking)

    def _parse_response(self, raw_text, tok_in, tok_out, *, truncated_tokens=0):
        cleaned, had_block, chars = _strip_think(raw_text)
        self._last_raw_text = raw_text
        self._last_usage = {
            "tokens_in": tok_in, "tokens_out": tok_out,
            "prompt_tokens": tok_in, "completion_tokens": tok_out,
            "had_think_block": had_block, "raw_think_chars": chars,
            # Per-generation counters can be summed across the episode.
            "truncated_turns": int(truncated_tokens > 0), "truncated_tokens": truncated_tokens,
        }
        return parse_action_json(cleaned)

    def next_action(self, messages: List[Dict[str, Any]], tool_schemas: List[Dict[str, Any]]) -> Dict[str, Any]:
        prompt_text = self._render_prompt(messages)
        ids = _encode(self.tokenizer, prompt_text)
        original_len = len(ids)
        if original_len > self.max_ctx:
            initial = _render_chat(self.tokenizer, messages[:2], disable_thinking=not self.enable_thinking)
            ids = _truncate_context(ids, self.max_ctx, len(_encode(self.tokenizer, initial)))
        in_len = len(ids)
        input_ids = self._torch.tensor([ids], device=self.device)
        inputs = {"input_ids": input_ids, "attention_mask": self._torch.ones_like(input_ids)}

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "do_sample": self.temperature > 0.0,
            "repetition_penalty": REPETITION_PENALTY,
        }
        if self.stop_ids:
            gen_kwargs["eos_token_id"] = self.stop_ids
        if self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = 0.9

        with self._torch.no_grad():
            out_ids = self.model.generate(**inputs, **gen_kwargs)

        new_ids = out_ids[0, in_len:].tolist()
        # Some tokenizers register think tags as special tokens. Decode them
        # explicitly so telemetry still sees them, removing only the stop ID.
        stopped = new_ids and new_ids[-1] in self.stop_ids
        raw_text = self.tokenizer.decode(new_ids[:-1] if stopped else new_ids, skip_special_tokens=False).strip()
        if prompt_text.rstrip().endswith("<think>") and not raw_text.startswith("<think>"):
            raw_text = "<think>" + raw_text
        self.episode_messages = list(messages)
        try:
            action = self._parse_response(raw_text, in_len, len(new_ids), truncated_tokens=original_len - in_len)
        except ValueError:
            self.episode_messages.append({"role": "assistant", "content": _strip_think(raw_text)[0]})
            raise
        finally:
            self.generation_usage.append(self._last_usage)
        self.episode_messages.append({"role": "assistant", "content": json.dumps(action, ensure_ascii=False)})
        return action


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


def _explicit_task_dirs(path: Path) -> List[Path]:
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("--task-dirs-file must contain a non-empty JSON list")
    dirs = []
    for entry in entries:
        raw = (entry.get("task_dir") or entry.get("path")) if isinstance(entry, dict) else entry
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"Invalid task directory entry: {entry!r}")
        directory = Path(raw)
        if not directory.is_absolute() and not directory.exists():
            directory = path.parent / directory
        if not (directory / "public_workspace").is_dir():
            raise ValueError(f"Missing task directory or public_workspace: {directory}")
        dirs.append(directory)
    return dirs


def _train_identities(task_dirs):
    split = TrainSplit()
    identities = {}
    for directory in task_dirs:
        spec_path = directory / "private_eval" / "task_spec.json"
        try:
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            identities[directory] = split.validate_identity(
                spec["task_id"], spec["factory_id"], spec["instance"]["source_sha256"],
                require_train_source=False,
            )
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot verify Train-10 identity for {directory}") from exc
    return identities


def _adapter_sha256(adapter_path):
    if not adapter_path:
        return None
    path = Path(adapter_path) / "adapter_checksum.json"
    if not path.is_file():
        path = Path(adapter_path) / "adapter_sha256.json"
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return manifest.get("aggregate_sha256") or manifest.get("adapter_sha256") or manifest.get("sha256")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a local Base/SFT/DPO model on ReschedBench factories.")
    parser.add_argument("--model", required=True, help="Local base or merged model directory.")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter directory to merge on-the-fly.")
    parser.add_argument("--label", help="Run label (e.g. Base, SFT, DPO).")
    parser.add_argument("--manifest", default=str(REPO_ROOT / "training" / "unified_18factory_split_manifest.json"))
    parser.add_argument("--splits", default="val,test", help="Comma-separated splits from manifest (default: val,test).")
    parser.add_argument("--task-ids", default=None, help="Optional comma-separated subset of task IDs.")
    parser.add_argument("--task-dirs-file", type=Path, help="JSON list of task paths instead of manifest selection.")
    parser.add_argument("--train-only", action="store_true", help="Verify all task identities against Train-10 before loading weights.")
    parser.add_argument("--num-rollouts", type=int, default=1, help="Rollouts per task (default: 1).")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "npu", "cpu"])
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=3072)
    parser.add_argument("--max-ctx", type=int, default=DEFAULT_MAX_CTX, help="Maximum input tokens per turn.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--allow-thinking", action="store_true")
    parser.add_argument("--no-python", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", help="Output leaderboard JSON path.")
    parser.add_argument("--save-trajectories", default=None, help="Optional output path for full episode trajectories JSON.")
    parser.add_argument("--dry-run-template", action="store_true", help="Print a sample chat and stop IDs without weights.")
    args = parser.parse_args(argv)
    if args.num_rollouts < 1:
        parser.error("--num-rollouts must be positive")
    if args.dry_run_template:
        tok = _load_tokenizer(args.model, args.adapter)
        sample = [
            {"role": "system", "content": "Inspect the workspace. Respond with one JSON action."},
            {"role": "user", "content": "Check the production schedule."},
            {"role": "assistant", "content": '{"thought":"Inspect","tool":"list_files","args":{}}'},
            {"role": "tool", "content": '["baseline_schedule.csv"]'},
        ]
        print(_render_chat(tok, sample, add_gen=True, disable_thinking=not args.allow_thinking))
        print(f"stop_token_ids={_stop_token_ids(tok)}")
        return 0
    if not args.label or not args.out:
        parser.error("--label and --out are required for evaluation")

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    tids = [t.strip() for t in args.task_ids.split(",") if t.strip()] if args.task_ids else None
    if args.task_dirs_file:
        task_dirs = _explicit_task_dirs(args.task_dirs_file)
        splits = ["train"] if args.train_only else []
    else:
        task_dirs = _resolve_task_dirs(Path(args.manifest), splits, tids)
    identities = _train_identities(task_dirs) if args.train_only else {}
    if args.num_rollouts == 1 or args.temperature <= 0:
        set_deterministic_seed(args.seed, deterministic=True)
    print(f"[{args.label}] Loading {args.model} (adapter={args.adapter}) on {args.device}:{args.device_index} for {len(task_dirs)} tasks...", flush=True)

    t0 = time.perf_counter()
    backend = LocalTransformersBackend(
        args.model,
        adapter_path=args.adapter,
        preferred_device=args.device,
        device_index=args.device_index,
        max_new_tokens=args.max_new_tokens,
        max_ctx=args.max_ctx,
        enable_thinking=True if args.allow_thinking else False,
        temperature=args.temperature,
        label=args.label,
    )
    print(f"[{args.label}] Model ready in {time.perf_counter() - t0:.1f}s | agent_id={backend.agent_id}", flush=True)

    runner = AgentRunner(allow_python=not args.no_python, python_timeout_s=15.0)
    episodes: List[Dict[str, Any]] = []
    trials = ((td, k) for td in task_dirs for k in range(args.num_rollouts))
    for idx, (td, k) in enumerate(trials, start=1):
        ts = time.perf_counter()
        rollout_seed = args.seed + k * 1000
        if args.num_rollouts > 1 and args.temperature > 0:
            set_deterministic_seed(rollout_seed, deterministic=True)
        # The runner may return a material error before its backend reset hook.
        if args.save_trajectories:
            backend.reset_episode()
        ep = runner.run_episode(td, backend, max_steps=args.max_steps)
        if args.num_rollouts > 1:
            ep.update(rollout_idx=k, rollout_seed=rollout_seed)
        if args.train_only:
            identity = identities[td]
            if any(ep.get(key, value) != value for key, value in identity.items()):
                raise ValueError(f"Episode identity conflicts with Train-10 task spec for {td}")
            ep.update(identity)
        if args.save_trajectories:
            ep["messages"] = backend.episode_messages
            ep["generation_usage"] = backend.generation_usage
        episodes.append(ep)
        print(
            f"[{args.label}] ({idx}/{len(task_dirs) * args.num_rollouts}) {td.name}: {ep.get('verdict')} "
            f"score={ep.get('score')} gap={ep.get('optimality_gap_pct')} steps={ep.get('num_steps')} "
            f"froz={ep.get('frozen_prefix_violated')} cleanFA={ep.get('clean_control_false_alarm')} "
            f"t={time.perf_counter() - ts:.1f}s",
            flush=True,
        )

    lb_dict, lb_md = build_leaderboard(episodes)
    lb_dict["eval_config"] = {
        "max_steps": args.max_steps,
        "max_new_tokens": args.max_new_tokens,
        "max_ctx": args.max_ctx,
        "stop_ids": backend.stop_ids,
        "repetition_penalty": REPETITION_PENALTY,
        "dtype": backend.device_info.dtype,
        "splits": splits,
        "adapter_sha256": _adapter_sha256(args.adapter),
        "temperature": args.temperature,
        "allow_python": not args.no_python,
        "enable_thinking": args.allow_thinking,
        "seed": args.seed,
        "device": str(backend.device),
        "model_path": args.model,
        "adapter_path": args.adapter,
        "agent_id": backend.agent_id,
    }
    if args.num_rollouts > 1 or args.train_only or args.task_dirs_file:
        lb_dict["eval_config"].update(num_rollouts=args.num_rollouts, train_only=args.train_only)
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
