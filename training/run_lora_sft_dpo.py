"""Hardware-portable LoRA SFT + DPO trainer for ReschedBench (CUDA / Ascend NPU / CPU).

Zero top-level ``import torch`` or ``import torch_npu`` — device is probed lazily
via ``training.device_utils.detect_device``. Writes deterministic SHA-256 manifests
for every saved LoRA adapter directory.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
import warnings
from pathlib import Path
from statistics import fmean
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.device_utils import detect_device, set_deterministic_seed, write_adapter_checksum


def _read_jsonl(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
                if len(rows) == limit:
                    break
    return rows


_HEADER = "<|im_start|>assistant\n"
_EMPTY_THINK = "<think>\n\n</think>\n\n"


def _needs_nothink_align(tokenizer: Any) -> bool:
    """Probe the installed template, independent of model name or adapter path."""
    try:
        probe = tokenizer.apply_chat_template(
            [{"role": "user", "content": "x"}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
    except Exception:
        return False
    return probe.endswith(_HEADER + _EMPTY_THINK)


def _align_nothink(text: str) -> str:
    parts = text.split(_HEADER)
    return _HEADER.join([parts[0]] + [
        part if part.startswith("<think>") else _EMPTY_THINK + part for part in parts[1:]
    ])


def _render_chat(
    tokenizer: Any,
    messages: List[Dict[str, Any]],
    *,
    add_gen: bool = False,
    disable_thinking: bool = True,
    nothink_align: Optional[bool] = None,
) -> str:
    """Single rendering path for generation, SFT prefixes and both DPO branches."""
    norm = []
    for message in messages:
        content = message["content"]
        norm.append({
            "role": str(message["role"]),
            "content": content if isinstance(content, str) else json.dumps(content, ensure_ascii=False),
        })

    def render(turns):
        kwargs = {"tokenize": False, "add_generation_prompt": add_gen}
        try:
            return tokenizer.apply_chat_template(turns, enable_thinking=not disable_thinking, **kwargs)
        except TypeError:  # Older tokenizers lack enable_thinking.
            return tokenizer.apply_chat_template(turns, **kwargs)

    tools = [m for m in norm if m["role"] == "tool"]
    try:
        text = render(norm)
        # Some templates silently omit unknown roles. Probe with a plain
        # marker before falling back, since native tool text may be escaped.
        if tools and tools[-1]["content"].strip() not in text:
            marker = "RESCHED_TOOL_PROBE"
            probe = [dict(m, content=marker) if m is tools[-1] else m for m in norm]
            if marker not in render(probe):
                text = None
    except Exception:
        if not tools:
            raise
        text = None
    if text is None:
        text = render([
            {"role": "user", "content": "[TOOL_OUTPUT]\n" + m["content"]}
            if m["role"] == "tool" else m for m in norm
        ])
    if disable_thinking and nothink_align is None:
        nothink_align = _needs_nothink_align(tokenizer)
    return _align_nothink(text) if disable_thinking and nothink_align else text


def _encode(tokenizer, text):
    # Rendered templates already contain their own BOS and turn delimiters.
    if hasattr(tokenizer, "encode"):
        ids = list(tokenizer.encode(text, add_special_tokens=False))
    else:
        ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
    _check_no_double_bos(tokenizer, ids)
    return ids


def _check_no_double_bos(tokenizer, ids):
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is not None and len(ids) >= 2 and ids[0] == ids[1] == bos:
        warnings.warn(f"Double BOS detected: two leading bos_token_id={bos} tokens")
        return False
    return True


def _print_smoke_stats(lengths, ratios, overlong, *, dpo=False):
    mean = fmean(ratios) if ratios else 0.0
    print(f"max_total_tokens={max(lengths, default=0)} overlong_count={overlong} "
          f"assistant_token_ratio_mean={mean:.4f} dpo_dropped_overlong={overlong if dpo else 0}")


class _NoAssistantTokens(ValueError):
    pass


def _build_assistant_only_labels(
    tokenizer, messages, *, nothink_align=False, max_length=8192, include_empty_think=False,
    token_counts=None,
):
    """Supervise full assistant turns including terminators, or return None if overlong."""
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    align = nothink_align or _needs_nothink_align(tokenizer)

    def render(turns, gen=False):
        return _render_chat(tokenizer, turns, add_gen=gen, nothink_align=align)

    full = render(messages)
    ids = _encode(tokenizer, full)
    if token_counts is not None:
        token_counts.append(len(ids))
    if len(ids) > max_length:
        return None
    labels = [-100] * len(ids)

    def boundary(prefix):
        prefix_ids = _encode(tokenizer, prefix)
        if not full.startswith(prefix) or ids[:len(prefix_ids)] != prefix_ids:
            raise ValueError("Chat template changed a rendered prefix or token boundary")
        return len(prefix_ids)

    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prompt = render(messages[:i], gen=True)
        if include_empty_think and align:
            prompt = prompt.removesuffix(_EMPTY_THINK)
        start = boundary(prompt)
        # Exclude template whitespace after EOS. Never search for action text
        # inside observations, which may contain identical JSON.
        end = boundary(render(messages[:i + 1]).rstrip())
        if end <= start:
            raise ValueError(f"Empty assistant continuation at message {i}")
        labels[start:end] = ids[start:end]

    if not any(label != -100 for label in labels[1:]):
        raise _NoAssistantTokens("No supervised assistant tokens in conversation")
    return ids, [1] * len(labels), labels


def _sft_records(tok, rows, args, *, smoke=False):
    align = _needs_nothink_align(tok)
    records = []
    overlong = 0
    lengths, ratios = [], []
    for i, row in enumerate(rows, 1):
        messages = row["messages"]
        try:
            result = _build_assistant_only_labels(
                tok, messages, nothink_align=align, max_length=args.max_length,
                token_counts=lengths if smoke else None,
            )
        except _NoAssistantTokens as exc:
            warnings.warn(f"Dropping SFT row {i}: {exc}")
            continue
        if result is None:
            overlong += 1
            continue
        ids, mask, labels = result
        if smoke:
            first = next(j for j, m in enumerate(messages) if m["role"] == "assistant")
            prompt = _render_chat(tok, messages[:first], add_gen=True, nothink_align=align)
            count = sum(label != -100 for label in labels)
            ratios.append(count / len(ids))
            print(f"[SFT] row={i} prompt={prompt!r} prefix_ok=True tokens={len(ids)} "
                  f"supervised={count} assistant_ratio={count / len(ids):.4f}")
        records.append({"input_ids": ids, "attention_mask": mask,
                        "labels": labels if args.assistant_only_loss else ids})
    print(f"[SFT] rows={len(records)} dropped={len(rows)-len(records)} dropped_overlong={overlong} "
          f"assistant_only_loss={args.assistant_only_loss} nothink_aligned={align}", flush=True)
    if smoke:
        _print_smoke_stats(lengths, ratios, overlong)
    if not records:
        raise ValueError(f"No SFT rows with supervised assistant tokens remain "
                         f"(max_length={args.max_length}, dropped_overlong={overlong})")
    return records


def _dpo_records(tok, rows, *, smoke=False, max_length=8192, max_prompt_length=4096, single_turn=False):
    if single_turn:
        from training.build_onpolicy_pairs import _first_action_fork

    align = _needs_nothink_align(tok)
    records = []
    fallbacks = 0
    overlong = 0
    lengths, ratios = [], []
    for i, row in enumerate(rows, 1):
        history = row["prompt"]
        chosen, rejected = row["chosen"], row["rejected"]
        if single_turn:
            fork = _first_action_fork(chosen, rejected)
            if fork is None:
                warnings.warn(f"Dropping DPO row {i}: no assistant action fork under shared history")
                continue
            history = history + chosen[:fork]
            chosen, rejected = [chosen[fork]], [rejected[fork]]
        branches = [history + chosen, history + rejected]
        full = [_render_chat(tok, b, nothink_align=align) for b in branches]
        ids = [_encode(tok, text) for text in full]
        total = max(map(len, ids))
        if smoke:
            lengths.append(total)
        if total > max_length:
            overlong += 1
            continue
        # Some templates have a generation-only header. Back off to the
        # rendered history only if TRL can tokenize both splits losslessly.
        for gen in (True, False):
            prompt = _render_chat(tok, history, add_gen=gen, nothink_align=align)
            prompt_ids = _encode(tok, prompt)
            tails = [text[len(prompt):] for text in full]
            if prompt_ids and all(
                text.startswith(prompt) and tokens == prompt_ids + _encode(tok, tail)
                for text, tokens, tail in zip(full, ids, tails)
            ):
                break
            if gen:
                fallbacks += 1
                warnings.warn(f"DPO row {i}: generation prefix mismatch, checking history fallback")
        else:
            if smoke:
                raise ValueError(f"DPO row {i}: no exact shared prompt_ids prefix")
            warnings.warn(f"Dropping DPO row {i}: no exact shared prompt_ids prefix")
            continue
        if len(prompt_ids) > max_prompt_length:
            overlong += 1
            continue
        if any(len(tokens) <= len(prompt_ids) for tokens in ids) or ids[0] == ids[1]:
            if smoke:
                raise ValueError(f"DPO row {i}: empty or identical continuations")
            warnings.warn(f"Dropping DPO row {i}: empty or identical continuations")
            continue
        if smoke:
            _, _, labels = _build_assistant_only_labels(
                tok, branches[0], nothink_align=align, max_length=max_length
            )
            ratio = sum(label != -100 for label in labels) / len(labels)
            ratios.append(ratio)
            print(f"[DPO] row={i} prompt={prompt!r} prefix_ok=True prompt_tokens={len(prompt_ids)} "
                  f"chosen_tokens={len(ids[0])} rejected_tokens={len(ids[1])} assistant_ratio={ratio:.4f}")
        records.append({"prompt": prompt, "chosen": tails[0], "rejected": tails[1]})
    print(f"[DPO] pairs={len(records)} fallback_pairs={fallbacks} dropped={len(rows)-len(records)} "
          f"dropped_overlong={overlong}", flush=True)
    if smoke:
        _print_smoke_stats(lengths, ratios, overlong, dpo=True)
    if not records:
        raise ValueError(f"No distinct DPO pairs with an exact shared prompt_ids prefix remain "
                         f"(max_prompt_length={max_prompt_length}, max_length={max_length}, "
                         f"dropped_overlong={overlong})")
    return records


def _prepare_dpo(tok, rows, args, *, smoke=False):
    return _dpo_records(tok, rows, smoke=smoke, max_length=args.max_length,
                        max_prompt_length=args.max_prompt_length,
                        single_turn=getattr(args, "dpo_single_turn", False))


def run_sft(args: argparse.Namespace) -> None:
    info = detect_device(preferred=args.device, device_index=args.device_index)
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, default_data_collator

    set_deterministic_seed(args.seed, deterministic=True)
    t0 = time.perf_counter()
    print(f"[SFT] device={info.device_str} dtype={info.dtype} model={args.model}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id

    raw_rows = _read_jsonl(Path(args.sft_train))
    ds = Dataset.from_list(_sft_records(tok, raw_rows, args))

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
    }
    # The batch size is one. Preserve the explicit labels even when PAD == EOS.
    # A language-modeling collator would rebuild them from input_ids.
    trainer = Trainer(
        model=get_peft_model(model, peft_cfg),
        args=TrainingArguments(**cfg_kwargs),
        train_dataset=ds,
        data_collator=default_data_collator,
    )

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


def _dpo_loss_kwargs(loss_type, alpha, params):
    # Preserve the original RPO default unless a pure loss was requested.
    if loss_type is None:
        loss_type = "sigmoid+sft" if alpha > 0 else "sigmoid"
    if loss_type != "sigmoid+sft":
        return {"loss_type": loss_type}
    if alpha <= 0:
        raise ValueError("sigmoid+sft requires --rpo-alpha > 0")
    if "rpo_alpha" in params:
        return {"loss_type": "sigmoid", "rpo_alpha": alpha}
    if "loss_weights" in params:
        return {"loss_type": ["sigmoid", "sft"], "loss_weights": [1.0, alpha]}
    raise ValueError("Installed TRL does not support rpo_alpha or loss_weights")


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
    ds = Dataset.from_list(_prepare_dpo(tok, raw_rows, args))
    dpo_params = inspect.signature(DPOConfig.__init__).parameters
    loss_kwargs = _dpo_loss_kwargs(getattr(args, "loss_type", None), args.rpo_alpha, dpo_params)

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
        **loss_kwargs,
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
        "use_logits_to_keep": True,
    }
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

    # TRL may add a BOS during its own tokenization of the rendered prompt.
    prepared = getattr(trainer, "train_dataset", None)
    if prepared is not None and len(prepared):
        _check_no_double_bos(tok, prepared[0].get("prompt_input_ids", []))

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
    ps.add_argument("--merged-out", default=None)
    ps.add_argument("--device", default="auto", choices=["auto", "cuda", "npu", "cpu"])
    ps.add_argument("--device-index", type=int, default=0)
    ps.add_argument("--epochs", type=float, default=4.0)
    ps.add_argument("--lr", type=float, default=1.5e-4)
    ps.add_argument("--grad-accum", type=int, default=4)
    ps.add_argument("--lora-r", type=int, default=32)
    ps.add_argument("--lora-alpha", type=int, default=64)
    ps.add_argument("--max-length", type=int, default=8192)
    ps.add_argument("--assistant-only-loss", action=argparse.BooleanOptionalAction, default=True)
    ps.add_argument("--seed", type=int, default=42)

    pd = sub.add_parser("dpo")
    pd.add_argument("--model", required=True)
    pd.add_argument("--dpo-train", required=True)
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
    pd.add_argument("--dpo-single-turn", action="store_true",
                    help="Score only the first diverging assistant action, excluding later observations.")
    pd.add_argument("--seed", type=int, default=42)

    pd.add_argument("--loss-type", choices=["sigmoid", "ipo", "sigmoid+sft"])
    for stage in (ps, pd):
        stage.add_argument("--out-dir")
        stage.add_argument("--smoke-check", nargs="?", type=int, const=3, metavar="N",
                           help="Check the first N rows with just the tokenizer (default 3).")

    args = parser.parse_args(argv)
    if args.smoke_check is not None:
        if args.smoke_check < 1:
            parser.error("--smoke-check requires a positive row count")
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
        path = args.sft_train if args.stage == "sft" else args.dpo_train
        rows = _read_jsonl(Path(path), limit=args.smoke_check)
        if args.stage == "sft":
            _sft_records(tok, rows, args, smoke=True)
        else:
            _prepare_dpo(tok, rows, args, smoke=True)
        return 0
    if not args.out_dir:
        parser.error("--out-dir is required for training")
    if args.stage == "sft":
        run_sft(args)
    else:
        run_dpo(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
