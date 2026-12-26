"""CPU-only template, evaluation and train-split contracts. No model downloads."""

import ast
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

TRAINING = Path(__file__).resolve().parents[1]
if str(TRAINING.parent) not in sys.path:
    sys.path.insert(0, str(TRAINING.parent))

from training import build_onpolicy_pairs as builder
from training import run_lora_sft_dpo as train

# AgentRunner imports YAML for workspace loading. These tests only use its JSON parser.
with nullcontext() if importlib.util.find_spec("yaml") else patch.dict(sys.modules, {"yaml": SimpleNamespace()}):
    from training import npu_local_eval as local

THINK = "<think>\n\n</think>\n\n"
TASK = "v03_ft06_clean_no_conflict"
ACTION = '{"thought":"inspect","tool":"list_files","args":{}}'
FINISH = '{"thought":"done","tool":"finish","args":{}}'
PROMPT = [{"role": "system", "content": "System rules"}, {"role": "user", "content": "Task instructions"}]
HISTORY = PROMPT + [{"role": "assistant", "content": ACTION}, {"role": "tool", "content": ACTION}]
MESSAGES = HISTORY + [{"role": "assistant", "content": FINISH}]


class Tokenizer:
    """Character tokens plus atomic turn ends. Model templates supply their own BOS."""

    eos_token_id = pad_token_id = 1

    def __init__(self, family="qwen3"):
        self.family = family
        self.end = {"llama": "<|eot_id|>", "glm": "<eos>"}.get(family, "<|im_end|>")

    def get_vocab(self):
        return {self.end: self.eos_token_id}

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return list(map(ord, text.replace(self.end, "\x01")))

    def header(self, role):
        if self.family == "llama":
            return f"<|start_header_id|>{role}<|end_header_id|>\n\n"
        if self.family == "glm":
            return f"<|{role}|>\n"
        return f"<|im_start|>{role}\n"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking=True):
        assert tokenize is False
        text = "<bos>"
        for msg in messages:
            if self.family == "llama" and msg["role"] == "tool":
                raise ValueError("unsupported role")
            text += self.header(msg["role"]) + msg["content"] + self.end + "\n"
        if add_generation_prompt:
            text += self.header("assistant")
            if self.family == "qwen3" and not enable_thinking:
                text += THINK
        return text


def backend(tok, thinking=False):
    instance = local.LocalTransformersBackend.__new__(local.LocalTransformersBackend)
    instance.tokenizer = tok
    instance.enable_thinking = thinking
    instance.max_ctx = local.DEFAULT_MAX_CTX
    instance.stop_ids = local._stop_token_ids(tok)
    instance.device_info = SimpleNamespace(dtype="float32")
    instance.reset_episode()
    return instance


def test_probe_and_idempotent_alignment():
    tok = Tokenizer()
    assert train._needs_nothink_align(tok)
    assert not train._needs_nothink_align(Tokenizer("qwen2.5"))
    raw = tok.apply_chat_template(MESSAGES, tokenize=False, add_generation_prompt=False)
    aligned = train._align_nothink(raw)
    assert aligned.count(THINK) == 2
    assert train._align_nothink(aligned) == aligned
    assert train._align_nothink(aligned.replace(THINK, "<think>reason</think>")).count(THINK) == 0
    assert THINK not in backend(tok, True)._render_prompt(HISTORY)


@pytest.mark.parametrize("family", ["qwen3", "qwen2.5", "llama", "glm"])
def test_exact_assistant_spans_and_eval_parity(family):
    tok = Tokenizer(family)
    rendered = train._render_chat(tok, MESSAGES)
    prompt = backend(tok)._render_prompt(HISTORY)
    assert local._render_chat is train._render_chat
    assert prompt == train._render_chat(tok, HISTORY, add_gen=True)
    assert rendered.startswith(prompt)
    if family == "llama":
        assert tok.header("user") + "[TOOL_OUTPUT]\n" + ACTION in prompt
    ids, mask, labels = train._build_assistant_only_labels(tok, MESSAGES, nothink_align=family == "qwen3")
    assert ids == tok.encode(rendered, add_special_tokens=False)
    assert mask == [1] * len(ids)
    expected = [-100] * len(ids)
    for turns, action in [(PROMPT, ACTION), (HISTORY, FINISH)]:
        start = len(tok.encode(backend(tok)._render_prompt(turns), add_special_tokens=False))
        supervised = list(map(ord, action)) + [tok.eos_token_id]
        expected[start:start + len(supervised)] = supervised
    assert labels == expected
    assert sum(label != -100 for label in labels) == len(ACTION) + len(FINISH) + 2
    assert labels.count(tok.eos_token_id) == 2


def test_optional_empty_think_and_no_assistant():
    tok = Tokenizer()
    _, _, labels = train._build_assistant_only_labels(tok, MESSAGES, include_empty_think=True)
    assert "".join(chr(i) for i in labels if i != -100).count(THINK) == 2
    with pytest.raises(ValueError, match="No supervised"):
        train._build_assistant_only_labels(tok, PROMPT)
    args = SimpleNamespace(max_length=8192, assistant_only_loss=True)
    with pytest.warns(UserWarning, match="Dropping SFT row"):
        rows = train._sft_records(tok, [{"messages": PROMPT}, {"messages": MESSAGES}], args)
    assert len(rows) == 1 and rows[0]["labels"].count(tok.eos_token_id) == 2
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="No SFT rows"):
        train._sft_records(tok, [{"messages": PROMPT}], args)


@pytest.mark.parametrize("assistant_only", [True, False])
def test_sft_drops_whole_overlong_row_and_reports_raw_length(assistant_only, capsys):
    tok = Tokenizer()
    ids, _, labels = train._build_assistant_only_labels(tok, MESSAGES)
    limit = len(ids)
    long = MESSAGES + [{"role": "tool", "content": "ok"}, MESSAGES[-1]]
    long_len = len(train._encode(tok, train._render_chat(tok, long)))
    assert train._build_assistant_only_labels(tok, long, max_length=limit) is None
    args = SimpleNamespace(max_length=limit, assistant_only_loss=assistant_only)
    row, = train._sft_records(tok, [{"messages": long}, {"messages": MESSAGES}], args, smoke=True)
    assert row["input_ids"] == ids and row["labels"] == (labels if assistant_only else ids)
    out = capsys.readouterr().out
    assert "dropped_overlong=1" in out and f"max_total_tokens={long_len}" in out
    ratio = sum(label != -100 for label in labels) / limit
    assert "overlong_count=1" in out and f"assistant_token_ratio_mean={ratio:.4f}" in out
    with pytest.raises(ValueError, match="No SFT rows.*dropped_overlong=1"):
        train._sft_records(tok, [{"messages": long}], args)


def test_double_bos_detected_at_encoding():
    tok = Tokenizer("llama")
    tok.bos_token_id = 0
    assert train._check_no_double_bos(tok, [])
    assert train._check_no_double_bos(tok, [0, 1, 0])
    assert train._check_no_double_bos(Tokenizer(), [0, 0])
    with pytest.warns(UserWarning, match="Double BOS"):
        assert not train._check_no_double_bos(tok, [0, 0, 1])
    with pytest.warns(UserWarning, match="Double BOS"):
        train._encode(tok, "\x00\x00prompt")


def test_legacy_tokenizer_and_structured_observations():
    class Legacy(Tokenizer):
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            return super().apply_chat_template(messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt)

    tok = Legacy("llama")
    history = HISTORY[:-1] + [{"role": "tool", "content": {"valid": False}}]
    rendered = backend(tok)._render_prompt(history)
    assert rendered == train._render_chat(tok, history, add_gen=True)
    assert '[TOOL_OUTPUT]\n{"valid": false}' in rendered


def test_silent_tool_drop_uses_explicit_user_observation():
    class Silent(Tokenizer):
        def apply_chat_template(self, messages, **kwargs):
            return super().apply_chat_template([m for m in messages if m["role"] != "tool"], **kwargs)

    tok = Silent("glm")
    history = HISTORY[:-1] + [{"role": "tool", "content": "observation"}]
    rendered = backend(tok)._render_prompt(history)
    assert "[TOOL_OUTPUT]\nobservation" in rendered
    assert train._render_chat(tok, history + MESSAGES[-1:]).startswith(rendered)


def test_think_stripping_and_usage_before_parsing(monkeypatch):
    agent = backend(Tokenizer())
    parser = local.parse_action_json
    seen = []
    monkeypatch.setattr(local, "parse_action_json", lambda text: seen.append(text) or parser(text))
    raw = f"<think>{FINISH}</think>\n<think>abc</think>\n{ACTION}"
    assert agent._parse_response(raw, 100, 42)["tool"] == "list_files"
    assert seen == [ACTION]
    assert agent._last_usage["had_think_block"] is True
    assert agent._last_usage["raw_think_chars"] == len(FINISH) + 3
    assert agent._last_usage["prompt_tokens"] == 100
    assert agent._last_usage["truncated_turns"] == agent._last_usage["truncated_tokens"] == 0
    assert agent._last_raw_text == raw
    literal = ACTION.replace("inspect", "<think>literal</think>")
    assert agent._parse_response(literal, 5, 6)["thought"] == "<think>literal</think>"
    assert agent._last_usage["had_think_block"] is False and agent._last_usage["raw_think_chars"] == 0
    with pytest.raises(ValueError):
        agent._parse_response("<think>" + ACTION, 12, 12)
    assert agent._last_usage["had_think_block"] and seen[-1] == ""


def test_context_keeps_initial_instructions_and_most_recent_tokens():
    tok = Tokenizer()
    initial = train._encode(tok, train._render_chat(tok, PROMPT))
    full = list(range(30000))
    full[:len(initial)] = initial
    result = local._truncate_context(full, head_tokens=len(initial))
    assert len(result) == 24576
    assert result[:len(initial)] == initial
    assert result[len(initial):] == full[-(24576 - len(initial)):]
    assert local._truncate_context(initial) == initial
    assert local._truncate_context(full, head_tokens=2345) == full[:2345] + full[-22231:]
    assert local._truncate_context(full, max_ctx=4097, head_tokens=2345) == full[:2048] + full[-2049:]


def test_stop_ids_deduplicate_and_ignore_unknown():
    tok = SimpleNamespace(eos_token_id=[1, 2], get_vocab=lambda: {
        "<|im_end|>": 2, "<|eot_id|>": 3, "<|endoftext|>": 4, "<|end_of_text|>": 5,
    })
    assert local._stop_token_ids(tok) == [1, 2, 3, 4, 5]
    assert local._stop_token_ids(SimpleNamespace(eos_token_id=0)) == [0]
    assert local._stop_token_ids(SimpleNamespace()) == []


def test_next_action_preserves_head_and_decodes_think_tags():
    tok = Tokenizer()
    agent = backend(tok)
    agent.device = "cpu"
    agent.temperature = 0
    agent.max_new_tokens = 200
    agent.stop_ids = [1, 2]
    agent._torch = SimpleNamespace(
        tensor=lambda rows, device: rows, ones_like=lambda rows: [[1] * len(rows[0])], no_grad=nullcontext
    )
    prompt = [dict(PROMPT[0], content="tool schemas" * 200), PROMPT[1]]
    history = prompt + [HISTORY[2], {"role": "tool", "content": "x" * 30000 + "latest observation"}]
    full = train._encode(tok, agent._render_prompt(history))
    head = train._encode(tok, train._render_chat(tok, prompt))
    answer = "<think>private</think>" + FINISH

    class Generation:
        def __getitem__(self, key):
            assert key == (0, slice(24576, None))
            return SimpleNamespace(tolist=lambda: list(map(ord, answer)) + [2])

    def generate(**kwargs):
        assert kwargs["input_ids"][0] == head + full[-(24576 - len(head)):]
        assert kwargs["attention_mask"] == [[1] * 24576]
        assert kwargs["eos_token_id"] == [1, 2]
        assert kwargs["repetition_penalty"] == 1.0 and kwargs["do_sample"] is False
        return Generation()

    agent.model = SimpleNamespace(generate=generate)
    tok.decode = lambda ids, skip_special_tokens: "" if skip_special_tokens else "".join(map(chr, ids))
    assert agent.next_action(history, [])["tool"] == "finish"
    assert agent.generation_usage[0]["raw_think_chars"] == 7
    assert agent._last_usage["truncated_turns"] == 1
    assert agent._last_usage["truncated_tokens"] == len(full) - 24576
    assert json.loads(agent.episode_messages[-1]["content"]) == json.loads(FINISH)
    agent.reset_episode()
    assert agent.generation_usage == agent.episode_messages == []


@pytest.mark.parametrize("custom", [False, True])
def test_leaderboard_config_and_trajectory_roundtrip(tmp_path, monkeypatch, custom):
    from training.eval_gain_report import load_leaderboard_run

    agent = backend(Tokenizer())
    agent.device, agent.backend_name, agent.model_name = "cpu", "hf_cpu", "mock"
    ctx, steps = (16384, 18) if custom else (24576, 12)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    digest = "ab" * 32 if custom else None
    options = []
    if custom:
        (adapter / "adapter_checksum.json").write_text(json.dumps({"aggregate_sha256": digest}), encoding="utf-8")
        options = ["--max-ctx", str(ctx), "--max-steps", str(steps)]

    def make_backend(*args, **kwargs):
        assert kwargs["max_ctx"] == ctx
        agent.max_ctx = kwargs["max_ctx"]
        return agent

    monkeypatch.setattr(local, "LocalTransformersBackend", make_backend)
    monkeypatch.setattr(local, "set_deterministic_seed", lambda *a, **kw: None)
    monkeypatch.setattr(local, "_resolve_task_dirs", lambda *a: [Path(TASK)])

    def run_episode(self, path, backend, max_steps):
        assert max_steps == steps
        backend.episode_messages = MESSAGES
        backend.generation_usage = [{"had_think_block": False, "raw_think_chars": 0}]
        return {"task_id": path.name, "agent_id": backend.agent_id, "workspace_init_hash": "same",
                "verdict": "PASS", "score": 1, "num_steps": 2, "total_elapsed_ms": 10, "termination_reason": "finished"}

    monkeypatch.setattr(local.AgentRunner, "run_episode", run_episode)
    out, saved = tmp_path / "leaderboard.json", tmp_path / "trajectories.json"
    assert local.main(["--model", "mock", "--label", "mock", "--out", str(out), "--adapter", str(adapter),
                       "--save-trajectories", str(saved), "--splits", "train", "--no-python", *options]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["eval_config"] == {
        "max_steps": steps, "max_new_tokens": 3072, "temperature": 0, "allow_python": False,
        "enable_thinking": False, "seed": 42, "device": "cpu", "model_path": "mock",
        "adapter_path": str(adapter), "agent_id": agent.agent_id,
        "max_ctx": ctx, "stop_ids": [1], "repetition_penalty": 1.0,
        "dtype": "float32", "splits": ["train"], "adapter_sha256": digest,
    }
    assert load_leaderboard_run("mock", out)["by_task"][TASK]["verdict"] == "PASS"
    episodes = json.loads(saved.read_text(encoding="utf-8"))
    assert episodes[0]["generation_usage"][0]["had_think_block"] is False
    assert builder.build_onpolicy_pairs(episodes)[0][0]["messages"] == MESSAGES


def preference():
    return {"prompt": HISTORY, "chosen": MESSAGES[-1:], "rejected": [HISTORY[2]]}


def test_dpo_drops_overlong_prompt_and_either_tail_at_exact_limits(capsys):
    tok = Tokenizer()
    pair = preference()
    prompt_len = len(train._encode(tok, train._render_chat(tok, HISTORY, add_gen=True)))
    limit = len(train._encode(tok, train._render_chat(tok, HISTORY + pair["rejected"])))
    long_prompt = [dict(PROMPT[0], content=PROMPT[0]["content"] + "!"), *HISTORY[1:]]
    # A longer prompt alone crosses the prompt limit, but both short tails still fit.
    short = [{"role": "assistant", "content": "short"}]
    long = [{"role": "assistant", "content": ACTION + "!"}]
    pairs = [pair, dict(pair, prompt=long_prompt, rejected=short),
             dict(pair, chosen=long), dict(pair, rejected=long)]
    row, = train._dpo_records(tok, pairs, max_length=limit, max_prompt_length=prompt_len, smoke=True)
    assert row["prompt"] == train._render_chat(tok, HISTORY, add_gen=True)
    out = capsys.readouterr().out
    assert f"max_total_tokens={limit + 1}" in out
    assert "overlong_count=3" in out and "dpo_dropped_overlong=3" in out
    with pytest.raises(ValueError, match="dropped_overlong=1"):
        train._dpo_records(tok, [pair], max_prompt_length=prompt_len - 1)


def test_single_turn_fork_ignores_thought_and_stops_before_observation(tmp_path):
    tok = Tokenizer()
    first = dict(HISTORY[2], content=ACTION.replace("inspect", "look around"))
    good_step = {"role": "assistant", "content": {"tool": "read_file", "args": {"path": "a"}}}
    bad_step = {"role": "assistant", "content": json.dumps({"args": {"path": "b"}, "tool": "read_file"})}
    tail = [{"role": "tool", "content": "post-fork observation"}, MESSAGES[-1]]
    good = episode("PASS", FINISH, messages=HISTORY + [good_step] + tail)
    bad = episode("FAIL", ACTION, messages=PROMPT + [first, HISTORY[3], bad_step] + tail)
    same = dict(bad, messages=PROMPT + [first, HISTORY[3], good_step] + tail)
    assert not builder.build_onpolicy_pairs([good, same])[1]
    different_obs = dict(bad, messages=PROMPT + [first, dict(HISTORY[3], content="other"), bad_step])
    assert not builder.build_onpolicy_pairs([good, different_obs])[1]
    pair, = builder.build_onpolicy_pairs([good, bad])[1]
    assert pair["prompt"] == HISTORY and pair["chosen"] == [good_step] + tail
    path = tmp_path / "rollouts.json"
    path.write_text(json.dumps([good, bad]), encoding="utf-8")
    assert builder.main(["--rollouts", str(path), "--out-dir", str(tmp_path), "--single-turn-fork"]) == 0
    fork = json.loads((tmp_path / "dpo_train.jsonl").read_text(encoding="utf-8"))
    assert fork["prompt"] == HISTORY and fork["chosen"] == [good_step] and fork["rejected"] == [bad_step]

    untrimmed = {"prompt": PROMPT, "chosen": good["messages"][2:], "rejected": bad["messages"][2:]}
    row, = train._dpo_records(tok, [untrimmed], single_turn=True)
    assert row == train._dpo_records(tok, [fork])[0]
    assert row["prompt"] == train._render_chat(tok, HISTORY, add_gen=True)
    assert all("post-fork" not in row[key] for key in ("chosen", "rejected"))
    assert "post-fork" in train._dpo_records(tok, [untrimmed])[0]["chosen"]


def test_dpo_prefix_and_loss_selection():
    tok = Tokenizer()
    row, = train._dpo_records(tok, [preference()])
    assert row["prompt"] == backend(tok)._render_prompt(HISTORY)
    assert row["prompt"] + row["chosen"] == train._render_chat(tok, MESSAGES)
    assert row["rejected"].startswith(ACTION)
    for loss in ("sigmoid", "ipo"):
        assert train._dpo_loss_kwargs(loss, .5, {"rpo_alpha"}) == {"loss_type": loss}
    assert train._dpo_loss_kwargs("sigmoid+sft", .4, {"rpo_alpha"}) == {"loss_type": "sigmoid", "rpo_alpha": .4}
    assert train._dpo_loss_kwargs(None, .5, {"loss_weights"})["loss_weights"] == [1., .5]
    with pytest.raises(ValueError):
        train._dpo_loss_kwargs("sigmoid+sft", 0, {"rpo_alpha"})


def test_dpo_rejected_prefix_cannot_be_sliced_blindly():
    class Unstable(Tokenizer):
        def encode(self, text, **kwargs):
            ids = super().encode(text, **kwargs)
            if text.count(ACTION) == 3:
                ids[0] = 99
            return ids

    with pytest.warns(UserWarning, match="prefix"), pytest.raises(ValueError, match="prompt_ids"):
        train._dpo_records(Unstable(), [preference()])


def test_verified_history_fallback_is_counted(capsys):
    class ExtraHeader(Tokenizer):
        def apply_chat_template(self, messages, **kwargs):
            text = super().apply_chat_template(messages, **kwargs)
            return text + "generation only" if kwargs["add_generation_prompt"] else text

    tok = ExtraHeader("glm")
    with pytest.warns(UserWarning, match="fallback"):
        row, = train._dpo_records(tok, [preference()])
    assert "fallback_pairs=1" in capsys.readouterr().out
    assert row["prompt"] == train._render_chat(tok, HISTORY)
    assert row["prompt"] + row["rejected"] == train._render_chat(tok, HISTORY + [HISTORY[2]])


def test_tokenizer_only_cli(monkeypatch, tmp_path, capsys):
    factory = SimpleNamespace(from_pretrained=lambda *a, **kw: Tokenizer())
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=factory))
    for stage, row in [("sft", {"messages": MESSAGES}), ("dpo", preference())]:
        path = tmp_path / f"{stage}.jsonl"
        path.write_text(json.dumps(row) + "\ninvalid beyond smoke limit\n", encoding="utf-8")
        flags = ["--dpo-single-turn"] if stage == "dpo" else []
        assert train.main([stage, "--model", "mock", f"--{stage}-train", str(path), "--smoke-check", "1", *flags]) == 0
        out = capsys.readouterr().out
        assert "prefix_ok=True" in out and "assistant_ratio=" in out
        assert "max_total_tokens=" in out and "assistant_token_ratio_mean=" in out
        assert "overlong_count=0" in out and "dpo_dropped_overlong=0" in out
    assert local.main(["--model", "mock", "--dry-run-template"]) == 0
    out = capsys.readouterr().out
    assert THINK in out and "stop_token_ids=[1]" in out


def episode(verdict, action, **extra):
    return {"task_id": TASK, "workspace_init_hash": "same", "verdict": verdict,
            "score": 1 if verdict == "PASS" else 0, "num_steps": 2,
            "messages": HISTORY + [{"role": "assistant", "content": action}], **extra}


def test_train_only_verified_pairs_and_dedup():
    good = episode("PASS", FINISH)
    bad = episode("FAIL", ACTION, failure_attribution={"sub_reason": "bad_schema"})
    slow = episode("PASS", "slow", num_steps=4)
    partial = episode("PARTIAL", "partial", score=.5)
    other = episode("FAIL", "unmatched", workspace_init_hash="other")
    incomplete = episode("PASS", "truncated", termination_reason="max_steps_exceeded")
    sft, pairs, stats = builder.build_onpolicy_pairs([slow, bad, good, bad, partial, other, incomplete])
    assert stats["leakage_check_passed"] is True
    assert stats["num_onpolicy_pass"] == len(sft) == 2
    assert stats["num_pairs"] == len(pairs) == 3
    assert stats["num_onpolicy_hard_neg"] == 4
    assert stats["failure_mode_breakdown"]["bad_schema"] == 1
    assert all(p["prompt"] == HISTORY and p["chosen"] == good["messages"][-1:] for p in pairs)
    assert {p["rejected_verdict"] for p in pairs} == {"PASS", "FAIL", "PARTIAL"}
    assert all(p["workspace_init_hash"] == "same" for p in pairs)
    assert len(train._dpo_records(Tokenizer(), pairs)) == 3


@pytest.mark.parametrize("tid,factory", [("v03_la06_machine_breakdown", "la06"), ("v03_ft10_clean_no_conflict", "ft10")])
def test_leakage_rejected_before_filters(tid, factory):
    bad = {"task_id": tid, "factory_id": factory}
    with pytest.raises(ValueError, match="leakage"):
        builder.build_onpolicy_pairs([episode("PASS", FINISH), bad])
    with pytest.raises(ValueError, match="leakage"):
        builder.build_onpolicy_pairs([], reference_sft=[bad])
    with pytest.raises(ValueError, match="leakage"):
        builder.build_onpolicy_pairs([episode("FAIL", ACTION, metadata={"factory_id": factory})])
    with pytest.raises(ValueError, match="leakage"):
        builder.build_onpolicy_pairs([], manifest={"train_tasks": [bad]})
    with pytest.raises(ValueError, match="leakage"):
        builder.build_onpolicy_pairs([episode("PASS", FINISH, messages=[
            {"role": "user", "content": f"Task ID: {tid}. Inspect the workspace."}, MESSAGES[-1]
        ])])


def test_reference_anchor_and_cli(tmp_path):
    anchor = episode("PASS", FINISH, metadata={"workspace_init_hash": "same"})
    del anchor["workspace_init_hash"]
    path = tmp_path / "rollouts.json"
    path.write_text(json.dumps([episode("FAIL", ACTION)]), encoding="utf-8")
    ref = tmp_path / "anchor.jsonl"
    ref.write_text(json.dumps(anchor) + "\n", encoding="utf-8")
    assert builder.main(["--rollouts", str(path), "--reference-sft", str(ref), "--out-dir", str(tmp_path)]) == 0
    assert (tmp_path / "sft_train.jsonl").read_text() == ""
    pair = json.loads((tmp_path / "dpo_train.jsonl").read_text())
    assert pair["chosen_source"] == "reference" and pair["rejected_verdict"] == "FAIL"
    assert json.loads((tmp_path / "summary.json").read_text())["num_pairs"] == 1
    del anchor["metadata"]
    with pytest.warns(UserWarning, match="workspace_init_hash"):
        assert not builder.build_onpolicy_pairs([episode("FAIL", ACTION)], reference_sft=[anchor])[1]


def test_legacy_steps_and_verifier_consistency():
    def legacy(verdict, tool):
        return {"task_id": TASK, "verdict": verdict, "workspace_init_hash": "hash",
                "steps": [{"action": {"tool": tool, "args": {}}, "ok": True,
                           "thought": "check", "observation": "ok", "state_hash_before": "hash"}]}

    good, bad = legacy("PASS", "finish"), legacy("FAIL", "list_files")
    sft, pairs, _ = builder.build_onpolicy_pairs([good, bad])
    assert len(sft) == len(pairs) == 1
    assert json.loads(pairs[0]["rejected"][0]["content"])["tool"] == "list_files"
    good["verification"] = {"verdict": "FAIL"}
    assert not builder.build_onpolicy_pairs([good, bad])[0]


def test_no_top_level_torch_imports():
    for path in TRAINING.rglob("*.py"):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                continue
            assert not {mod.split(".")[0] for mod in modules} & {"torch", "torch_npu"}, path
