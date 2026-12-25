"""Hardware-portable LoRA SFT + DPO trainer for ReschedBench (CUDA / Ascend NPU / CPU).

Zero top-level ``import torch`` or ``import torch_npu`` — device is probed lazily
via ``training.device_utils.detect_device``. Writes deterministic SHA-256 manifests
for every saved LoRA adapter directory.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.device_utils import detect_device, set_deterministic_seed, write_adapter_checksum


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def _needs_nothink_align(tokenizer: Any) -> bool:
    """Return True when tokenizer's enable_thinking=False template injects empty <think> prefix (e.g. Qwen3)."""
    try:
        probe = tokenizer.apply_chat_template(
            [{"role": "user", "content": "x"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except Exception:
        return False
    return probe.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def _align_nothink(text: str) -> str:
    """Insert empty <think> block after every assistant header not already followed by <think>."""
    marker = "<|im_start|>assistant\n"
    prefix = "<think>\n\n</think>\n\n"
    parts = text.split(marker)
    if len(parts) <= 1:
        return text
    out = [parts[0]]
    for seg in parts[1:]:
        out.append(seg if seg.startswith("<think>") else (prefix + seg))
    return marker.join(out)


def _render_chat(
    tokenizer: Any,
    messages: List[Dict[str, Any]],
    *,
    add_gen: bool = False,
    disable_thinking: bool = True,
) -> str:
    norm = [{"role": str(m["role"]), "content": str(m["content"])} for m in messages]
    kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_gen}
    if disable_thinking:
        kwargs["enable_thinking"] = False
    try:
        return tokenizer.apply_chat_template(norm, **kwargs)
    except Exception:
        kwargs.pop("enable_thinking", None)
        try:
            return tokenizer.apply_chat_template(norm, **kwargs)
        except Exception:
            fb = [{"role": "user" if x["role"] == "tool" else x["role"], "content": x["content"]} for x in norm]
            return tokenizer.apply_chat_template(fb, **kwargs)


def run_sft(args: argparse.Namespace) -> None:
    info = detect_device(preferred=args.device, device_index=args.device_index)
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    set_deterministic_seed(args.seed, deterministic=True)
    t0 = time.perf_counter()
    print(f"[SFT] device={info.device_str} dtype={info.dtype} model={args.model}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id

    raw_rows = _read_jsonl(Path(args.sft_train))
    import inspect
    sft_params = inspect.signature(SFTConfig.__init__).parameters
    nothink_align = _needs_nothink_align(tok)
    use_aol = bool(getattr(args, "assistant_only_loss", False)) and ("assistant_only_loss" in sft_params) and (not nothink_align)
    if use_aol:
        norm_rows = [
            {"messages": [{"role": str(m["role"]), "content": str(m["content"])} for m in r["messages"]]}
            for r in raw_rows
        ]
        ds = Dataset.from_list(norm_rows)
        print(f"[SFT] Loaded {len(ds)} verified episodes (assistant_only_loss=True)", flush=True)
    else:
        texts = [
            {"text": _align_nothink(_render_chat(tok, r["messages"], add_gen=False)) if nothink_align else _render_chat(tok, r["messages"], add_gen=False)}
            for r in raw_rows
        ]
        ds = Dataset.from_list(texts)
        tag = " (nothink_aligned=True)" if nothink_align else ""
        print(f"[SFT] Loaded {len(ds)} verified train-factory episodes{tag}", flush=True)

    dtype = torch.bfloat16 if info.dtype == "bfloat16" else (torch.float16 if info.dtype == "float16" else torch.float32)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=dtype,
            attn_implementation=info.attn_implementation,
            trust_remote_code=False,
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, trust_remote_code=False)
    model = model.to(torch.device(info.device_str))
    model.config.use_cache = False

    peft_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_kwargs: Dict[str, Any] = {
        "output_dir": str(out_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": max(2, int(round(0.08 * (len(ds) * args.epochs / max(1, args.grad_accum))))),
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "bf16": info.dtype == "bfloat16",
        "fp16": info.dtype == "float16",
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": 5,
        "save_strategy": "no",
        "report_to": "none",
        "seed": args.seed,
        "data_seed": args.seed,
        "dataloader_num_workers": 0,
        "packing": False,
        "max_length": args.max_length,
    }
    if use_aol:
        cfg_kwargs["assistant_only_loss"] = True
    else:
        cfg_kwargs["dataset_text_field"] = "text"
    if "max_length" not in sft_params and "max_seq_length" in sft_params:
        cfg_kwargs["max_seq_length"] = cfg_kwargs.pop("max_length")
    cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in sft_params}
    sft_cfg = SFTConfig(**cfg_kwargs)

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": sft_cfg,
        "train_dataset": ds,
        "peft_config": peft_cfg,
    }
    try:
        try:
            trainer = SFTTrainer(processing_class=tok, **trainer_kwargs)
        except TypeError:
            trainer = SFTTrainer(tokenizer=tok, **trainer_kwargs)
    except Exception as exc:
        if not use_aol:
            raise
        print(f"[SFT] assistant_only_loss unavailable ({exc}); falling back to rendered text SFT", flush=True)
        texts = [{"text": _render_chat(tok, r["messages"], add_gen=False)} for r in raw_rows]
        ds_fb = Dataset.from_list(texts)
        cfg_kwargs.pop("assistant_only_loss", None)
        cfg_kwargs["dataset_text_field"] = "text"
        sft_cfg = SFTConfig(**cfg_kwargs)
        trainer_kwargs = {"model": model, "args": sft_cfg, "train_dataset": ds_fb, "peft_config": peft_cfg}
        try:
            trainer = SFTTrainer(processing_class=tok, **trainer_kwargs)
        except TypeError:
            trainer = SFTTrainer(tokenizer=tok, **trainer_kwargs)

    res = trainer.train()
    print(f"[SFT] Training finished in {time.perf_counter() - t0:.1f}s | loss={res.training_loss:.4f}", flush=True)
    trainer.save_model(str(out_dir))
    tok.save_pretrained(str(out_dir))
    chk = write_adapter_checksum(out_dir)
    print(f"[SFT] Saved adapter + SHA-256 ({chk['aggregate_sha256'][:16]}...) -> {out_dir}", flush=True)

    if args.merged_out:
        merged_dir = Path(args.merged_out)
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tok.save_pretrained(str(merged_dir))
        print(f"[SFT] Merged full model saved -> {merged_dir}", flush=True)


def run_dpo(args: argparse.Namespace) -> None:
    info = detect_device(preferred=args.device, device_index=args.device_index)
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    set_deterministic_seed(args.seed, deterministic=True)
    t0 = time.perf_counter()
    print(f"[DPO] device={info.device_str} dtype={info.dtype} model={args.model}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id

    raw_rows = _read_jsonl(Path(args.dpo_train))
    nothink_align = _needs_nothink_align(tok)
    records = []
    for r in raw_rows:
        prompt_str = _render_chat(tok, r["prompt"], add_gen=True, disable_thinking=True)
        chosen_full = _render_chat(tok, r["prompt"] + r["chosen"], add_gen=False, disable_thinking=True)
        rejected_full = _render_chat(tok, r["prompt"] + r["rejected"], add_gen=False, disable_thinking=True)
        if nothink_align:
            prompt_str = _align_nothink(prompt_str)
            chosen_full = _align_nothink(chosen_full)
            rejected_full = _align_nothink(rejected_full)
        elif not chosen_full.startswith(prompt_str):
            prompt_str = _render_chat(tok, r["prompt"], add_gen=True, disable_thinking=False)
            chosen_full = _render_chat(tok, r["prompt"] + r["chosen"], add_gen=False, disable_thinking=False)
            rejected_full = _render_chat(tok, r["prompt"] + r["rejected"], add_gen=False, disable_thinking=False)
        chosen_tail = chosen_full[len(prompt_str):] if chosen_full.startswith(prompt_str) else _render_chat(tok, r["chosen"], add_gen=False, disable_thinking=False)
        rejected_tail = rejected_full[len(prompt_str):] if rejected_full.startswith(prompt_str) else _render_chat(tok, r["rejected"], add_gen=False, disable_thinking=False)
        if chosen_tail and rejected_tail and chosen_tail != rejected_tail:
            records.append({"prompt": prompt_str, "chosen": chosen_tail, "rejected": rejected_tail})
    ds = Dataset.from_list(records)
    tag = " (nothink_aligned=True)" if nothink_align else ""
    print(f"[DPO] Loaded {len(ds)} verified train-factory preference pairs{tag}", flush=True)

    dtype = torch.bfloat16 if info.dtype == "bfloat16" else (torch.float16 if info.dtype == "float16" else torch.float32)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=dtype,
            attn_implementation=info.attn_implementation,
            trust_remote_code=False,
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, trust_remote_code=False)
    model = model.to(torch.device(info.device_str))
    model.config.use_cache = False

    peft_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dpo_cfg_kwargs: Dict[str, Any] = {
        "output_dir": str(out_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": max(2, int(round(0.10 * (len(ds) * args.epochs / max(1, args.grad_accum))))),
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "beta": args.beta,
        "rpo_alpha": args.rpo_alpha,
        "loss_type": "sigmoid",
        "bf16": info.dtype == "bfloat16",
        "fp16": info.dtype == "float16",
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": 5,
        "save_strategy": "no",
        "report_to": "none",
        "seed": args.seed,
        "data_seed": args.seed,
        "dataloader_num_workers": 0,
        "max_length": args.max_length,
        "max_prompt_length": args.max_prompt_length,
    }
    import inspect
    dpo_params = inspect.signature(DPOConfig.__init__).parameters
    if "rpo_alpha" not in dpo_params and "loss_weights" in dpo_params and args.rpo_alpha > 0:
        dpo_cfg_kwargs["loss_type"] = ["sigmoid", "sft"]
        dpo_cfg_kwargs["loss_weights"] = [1.0, float(args.rpo_alpha)]
    dpo_cfg_kwargs = {k: v for k, v in dpo_cfg_kwargs.items() if k in dpo_params}
    dpo_cfg = DPOConfig(**dpo_cfg_kwargs)

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "ref_model": None,
        "args": dpo_cfg,
        "train_dataset": ds,
        "peft_config": peft_cfg,
    }
    try:
        trainer = DPOTrainer(processing_class=tok, **trainer_kwargs)
    except TypeError:
        trainer = DPOTrainer(tokenizer=tok, **trainer_kwargs)

    res = trainer.train()
    print(f"[DPO] Training finished in {time.perf_counter() - t0:.1f}s | loss={res.training_loss:.4f}", flush=True)
    trainer.save_model(str(out_dir))
    tok.save_pretrained(str(out_dir))
    chk = write_adapter_checksum(out_dir)
    print(f"[DPO] Saved adapter + SHA-256 ({chk['aggregate_sha256'][:16]}...) -> {out_dir}", flush=True)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Portable LoRA SFT & DPO trainer for ReschedBench.")
    sub = parser.add_subparsers(dest="stage", required=True)

    ps = sub.add_parser("sft")
    ps.add_argument("--model", required=True)
    ps.add_argument("--sft-train", required=True)
    ps.add_argument("--out-dir", required=True)
    ps.add_argument("--merged-out", default=None)
    ps.add_argument("--device", default="auto", choices=["auto", "cuda", "npu", "cpu"])
    ps.add_argument("--device-index", type=int, default=0)
    ps.add_argument("--epochs", type=float, default=4.0)
    ps.add_argument("--lr", type=float, default=1.5e-4)
    ps.add_argument("--grad-accum", type=int, default=4)
    ps.add_argument("--lora-r", type=int, default=32)
    ps.add_argument("--lora-alpha", type=int, default=64)
    ps.add_argument("--max-length", type=int, default=8192)
    ps.add_argument("--assistant-only-loss", action="store_true")
    ps.add_argument("--seed", type=int, default=42)

    pd = sub.add_parser("dpo")
    pd.add_argument("--model", required=True)
    pd.add_argument("--dpo-train", required=True)
    pd.add_argument("--out-dir", required=True)
    pd.add_argument("--device", default="auto", choices=["auto", "cuda", "npu", "cpu"])
    pd.add_argument("--device-index", type=int, default=0)
    pd.add_argument("--epochs", type=float, default=1.5)
    pd.add_argument("--lr", type=float, default=2.0e-5)
    pd.add_argument("--grad-accum", type=int, default=4)
    pd.add_argument("--beta", type=float, default=0.1)
    pd.add_argument("--rpo-alpha", type=float, default=0.5)
    pd.add_argument("--lora-r", type=int, default=32)
    pd.add_argument("--lora-alpha", type=int, default=64)
    pd.add_argument("--max-length", type=int, default=8192)
    pd.add_argument("--max-prompt-length", type=int, default=4096)
    pd.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)
    if args.stage == "sft":
        run_sft(args)
    else:
        run_dpo(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
