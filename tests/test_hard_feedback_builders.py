"""Phase 7 contracts. All solver, trajectory and mock-agent tests use Train-10."""

import json
import sys
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from resched_bench.agent_runner import parse_action_json
from resched_bench.hard_feedback import WORLDS, certify, make_dispatch
from scripts import build_ood_d_hard_feedback as builder
from scripts import eval_ood_d_hard_feedback as evaluator
from scripts import gen_hard_feedback_train10 as train
from docs.submission_kit import validate_kit
from training import run_lora_sft_dpo as trainer
from training.tests.test_qwen3_template_parity import Tokenizer
sys.path.pop(0)


@pytest.fixture(scope="module")
def template():
    sources = train.train_sources(builder.read_split())
    raw = builder.read_source(builder.ROOT / "data/orlib_raw/ft06", "ft06", sources["ft06"])
    return builder.make_template(raw)


@pytest.fixture(scope="module")
def rows(template):
    return train.generate_factory(template, 3, Random(train.SEED))


def test_complete_exclusion_and_renamed_source():
    pins = builder.audit_sources()
    old = pins["forbidden"]
    assert len(old) == len(set(old.values())) == 77
    assert {"abz5", "abz6", "ft20", "swv05", "yn4", "mk10"} <= old.keys()
    assert not old.keys() & pins["candidates"].keys()
    assert len(set(pins["candidates"].values())) >= 12
    digest = pins["candidates"]["swv06"]
    with pytest.raises(ValueError, match="factory_id"):
        builder.check_disjoint([("FT20", digest)], old)
    with pytest.raises(ValueError, match="source_sha256"):
        builder.check_disjoint([("swv06", old["yn4"].upper())], old)
    with pytest.raises(ValueError, match="source_sha256"):
        builder.check_disjoint([("swv06", digest), ("swv07", digest)], old)
    with pytest.raises(ValueError, match="source_sha256"):
        builder.read_source(builder.ROOT / "data/orlib_raw/ft06", "swv06", digest)
    with pytest.raises(ValueError, match="outside"):
        builder.external_directory(builder.ROOT / "build/ood_d")
    with pytest.raises(ValueError, match="SHA-256"):
        builder.checked_json(builder.PINS, "0" * 64)


def test_checkout_line_endings_only_for_old_split(monkeypatch):
    # Git stores LF. The original Windows manifest was fingerprinted with CRLF.
    original = builder.read_split()
    read_bytes = Path.read_bytes
    lf = builder.SPLIT.read_bytes().replace(b"\r\n", b"\n")
    monkeypatch.setattr(Path, "read_bytes", lambda p: lf if p == builder.SPLIT else read_bytes(p))
    assert builder.read_split() == original
    with pytest.raises(ValueError, match="SHA-256"):
        builder.checked_json(builder.SPLIT, "0" * 64)
    lf += b" "
    with pytest.raises(ValueError, match="SHA-256"):
        builder.read_split()


def test_incomplete_archive_row_set_fails_even_with_all_factories(monkeypatch):
    path = next((builder.ROOT / "training/npu_results/phase5/ood_a").glob("*.json"))
    data = json.loads(path.read_bytes())
    data["per_task"].pop()
    read_bytes = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: json.dumps(data).encode()
                        if p == path else read_bytes(p))
    with pytest.raises(ValueError, match="ood_a"):
        builder.audit_sources()


def test_download_rejects_train_bytes_before_parsing_or_writing(monkeypatch):
    def download(url, timeout):
        assert url == builder.URL + "swv06" and timeout > 0
        return BytesIO((builder.ROOT / "data/orlib_raw/ft06").read_bytes())

    monkeypatch.setattr(builder, "urlopen", download)
    with pytest.raises(ValueError, match="download source_sha256"):
        builder.build(builder.audit_sources(), None, None)


@pytest.mark.parametrize("held", ["la06", "orb02", "ft20", "yn4", "swv06"])
def test_train_factory_leaks_are_fatal(held):
    split = builder.read_split()
    split["train_tasks"][0]["factory_id"] = held
    with pytest.raises(ValueError, match="leakage"):
        train.train_sources(split)


def test_train_hash_and_output_guards():
    split = builder.read_split()
    sources = train.train_sources(split)
    assert set(sources) == set("abz5 ft06 la01 la02 la03 la04 la05 la07 la08 la09".split())
    split["test_tasks"][0]["source_sha256"] = sources["la08"]
    with pytest.raises(ValueError, match="leakage"):
        train.train_sources(split)
    sft, dpo = [], []
    for i, (fid, digest) in enumerate(sources.items()):
        for kind in ("clean", "one_call", "single_delay", "progressive", "negative"):
            (dpo if kind == "negative" else sft).append(
                dict(factory_id=fid, source_sha256=digest, category=kind,
                     world=("01", "10")[i % 2] if kind == "single_delay" else "11"))
    report = train.audit_rows(sft, dpo, sources, 1)
    assert report["val"] == report["test"] == report["ood"] == 0
    dpo[-1]["factory_id"] = dpo[0]["factory_id"]
    dpo[-1]["source_sha256"] = dpo[0]["source_sha256"]
    with pytest.raises(ValueError, match="40/40/20"):
        train.audit_rows(sft, dpo, sources, 1)
    dpo[-1]["factory_id"] = "swv06"
    with pytest.raises(ValueError, match="leakage"):
        train.audit_rows(sft, dpo, sources, 1)


def test_train_rejects_renamed_ood_source(template):
    digest = builder.audit_sources()["candidates"]["swv06"]
    split = builder.read_split()
    for row in split["train_tasks"]:
        if row["factory_id"] == "ft06":
            row["source_sha256"] = digest
    with pytest.raises(ValueError, match="leakage"):
        train.train_sources(split)
    renamed = replace(template, instance=replace(template.instance, source_sha256=digest))
    with pytest.raises(ValueError, match="Train-10"):
        train.generate_factory(renamed, 1, Random(train.SEED))


def test_certified_roundtrip_and_fail_closed(template):
    case = builder.with_delays(template, Random(builder.ETA_SEED))
    proof = certify(case)
    record = builder.pack(case, proof)
    assert builder.unpack(json.loads(json.dumps(record))) == case
    with pytest.raises(ValueError, match="proof"):
        builder.check_proof(dict(proof, status="FEASIBLE"))
    stale = deepcopy(proof)
    stale["pairs"][0]["joint_min"] += 1
    with pytest.raises(ValueError, match="proof"):
        builder.check_proof(stale)
    proof["pairs"][0]["joint_min"] = proof["pairs"][0]["common_max"]
    with pytest.raises(ValueError, match="overlapping"):
        builder.check_proof(proof)
    with pytest.raises(ValueError, match="forbidden"):
        builder.validate_panel({"factories": {"ft06": record}}, builder.audit_sources())


def test_real_feedback_and_preference_forks(rows):
    sft, dpo = rows
    assert Counter(r["category"] for r in sft + dpo) == {
        "clean": 3, "one_call": 3, "single_delay": 3, "progressive": 3, "negative": 3,
    }
    for row in sft:
        messages = row["messages"]
        assert [m["role"] for m in messages[:2]] == ["system", "user"]
        assert not any(k in json.dumps(messages) for k in ("world", "eta_time", "optimal", "J*"))
        known = []
        schedule = []
        checks = 0
        for i in range(2, len(messages), 2):
            assert messages[i]["role"] == "assistant"
            call = parse_action_json(messages[i]["content"])
            if i == len(messages) - 1:
                assert call["tool"] == "submit_schedule" and call["args"]["schedule"] == schedule
                break
            assert messages[i+1]["role"] == "tool"
            result = json.loads(messages[i+1]["content"])
            if call["tool"] == "check_dispatch":
                assert call["args"]["schedule"] == schedule
                checks += 1
                if not result["ok"]:
                    conflict, = result["conflicts"]
                    assert type(conflict["earliest_start"]) is int
                    known.append(conflict)
            else:
                assert call["tool"] == "solve" and call["args"]["releases"] == known
                schedule = result["schedule"]
        assert (checks, len(known)) == {
            "clean": (1, 0), "one_call": (1, 1), "single_delay": (2, 1), "progressive": (2, 2)
        }[row["category"]]
    demos = {r["task_id"]: r["messages"] for r in sft}
    assert {p["rejection"] for p in dpo} == {"blind", "ignore_feedback", "frozen_prefix"}
    for pair in dpo:
        assert pair["prompt"] + pair["chosen"] == demos[pair["task_id"]]
        assert pair["chosen"][0]["role"] == pair["rejected"][0]["role"] == "assistant"
        assert pair["chosen"][0] != pair["rejected"][0]
        if pair["rejection"] == "blind":
            assert [m["role"] for m in pair["prompt"]] == ["system", "user"]
            assert parse_action_json(pair["chosen"][0]["content"])["tool"] == "check_dispatch"
            assert parse_action_json(pair["rejected"][0]["content"])["tool"] == "submit_schedule"


def test_sft_jsonl_submits_the_schedule_that_passed(tmp_path, monkeypatch):
    out = tmp_path / "train"
    monkeypatch.setattr(sys, "argv", ["gen", "--out-dir", str(out), "--groups-per-factory", "1"])
    train.main()
    observed = Counter()
    for line in (out / "sft_train.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        messages = row["messages"]
        if not json.loads(messages[-2]["content"]).get("ok"):
            continue
        calls = [parse_action_json(m["content"]) for m in messages[2::2]]
        tools = [c["tool"] for c in calls]
        submitted = calls[-1]["args"]["schedule"]
        assert submitted == calls[-2]["args"]["schedule"]
        assert calls[0]["args"]["schedule"] == []
        if row["world"] == "00":
            assert tools == ["check_dispatch", "submit_schedule"]
            assert submitted == []
        else:
            assert row["world"] in ("01", "10")
            assert tools == ["check_dispatch", "solve", "check_dispatch", "submit_schedule"]
            conflict = json.loads(messages[3]["content"])
            assert not conflict["ok"] and len(conflict["conflicts"]) == 1
            assert calls[1]["args"]["releases"] == conflict["conflicts"]
            assert submitted and submitted == json.loads(messages[5]["content"])["schedule"]
        observed[row["world"]] += 1
    assert observed == {"00": 10, "01": 5, "10": 5}


def test_dpo_submissions_replay_against_both_discovered_delays(template, rows):
    for pair in rows[1]:
        messages = pair["prompt"] + pair["chosen"]
        public = json.loads(messages[1]["content"])
        view = replace(template.observe(), t_disrupt=public["t_disrupt"])
        releases = {(c["job_id"], c["op_idx"]): c["earliest_start"]
                    for m in messages if m["role"] == "tool"
                    for c in json.loads(m["content"]).get("conflicts", [])}
        assert len(releases) == 2
        dispatch = make_dispatch(view, releases)
        assert dispatch(train.submitted(view, messages))["ok"]
        assert not dispatch(train.submitted(view, pair["rejected"]))["ok"]


@pytest.mark.parametrize("family", ["llama", "qwen2.5", "qwen3"])
def test_trainer_preprocessing(rows, family):
    sft, dpo = rows
    tok = Tokenizer(family)
    args = SimpleNamespace(max_length=8192, assistant_only_loss=True)
    prepared = trainer._sft_records(tok, sft, args)
    assert len(prepared) == len(sft)
    assert all(-100 in r["labels"] and max(r["labels"]) > 0 for r in prepared)
    for single in (False, True):
        assert len(trainer._dpo_records(tok, dpo, single_turn=single)) == len(dpo)


def test_train_only_episode_replay_and_matched_shuffle(template):
    case = builder.with_delays(template, Random(builder.ETA_SEED))
    factories = {"ft06": builder.pack(case, certify(case))}
    panel = dict(factories=factories, tasks=builder.task_rows(factories))
    # Build a policy indexed solely by the observed chat prefix.
    actions = {}
    for world in WORLDS:
        view = case.observe()
        demo = train.demonstrate(view, make_dispatch(view, case.releases(world)))
        for i in range(2, len(demo), 2):
            key = json.dumps(demo[:i])
            call = parse_action_json(demo[i]["content"])
            assert actions.setdefault(key, call) == call
    backend = SimpleNamespace(reset_episode=lambda: None,
                              next_action=lambda history, schemas: actions[json.dumps(history)])
    blind = evaluator.evaluate(panel)
    real = evaluator.evaluate(panel, backend)
    wrong = evaluator.evaluate(panel, backend, shuffled=True)
    evaluator.check_control(panel, real, wrong)
    assert sum(r["verdict"] == "PASS" for r in blind) == 1
    assert all(r["verdict"] == "PASS" and r["checks"] <= 2 for r in real)
    assert all(r["verdict"] == "FAIL" for r in wrong)
    drift = deepcopy(wrong)
    drift[0]["trace_sha256"] = ""
    with pytest.raises(RuntimeError, match="Unmatched"):
        evaluator.check_control(panel, real, drift)


@pytest.mark.parametrize("arm", ["base", "sft", "dpo"])
def test_model_pin_required_before_panel_access(tmp_path, monkeypatch, arm):
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    argv = ["eval", "--arm", arm, "--model", str(tmp_path), "--manifest", "mock.json",
            "--expected-sha256", "a" * 64, "--out-dir", str(tmp_path / "out")]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(evaluator, "checked_json", lambda *_: pytest.fail("panel accessed"))
    with pytest.raises(SystemExit):
        evaluator.main()
    argv.extend(["--model-sha256", "0" * 64])
    with pytest.raises(ValueError, match="Model digest mismatch"):
        evaluator.main()


@pytest.mark.parametrize("arm,fault", [
    ("blind_v4", None), ("base", None), ("sft", None), ("dpo", "shuffle"), ("dpo", "check"),
])
def test_arm_persistence_before_control(tmp_path, monkeypatch, arm, fault):
    out = tmp_path / "out"
    argv = ["eval", "--arm", arm, "--manifest", "mock.json", "--expected-sha256", "a" * 64,
            "--out-dir", str(out)]
    config = dict(seed=42, model="blind_v4", family="CP-SAT", device="cpu", dtype="int64",
                  model_sha256=None, adapter_sha256=None)
    if arm != "blind_v4":
        model = tmp_path / "merged"
        model.mkdir()
        (model / "model.safetensors").write_bytes(b"weights")
        digest = evaluator.compute_adapter_checksum(model)["aggregate_sha256"]
        argv.extend(["--model", str(model), "--model-sha256", digest])
        config.update(model=str(model.resolve()), model_sha256=digest, family="qwen3",
                      device="cuda:0", dtype="bfloat16")
    if arm == "dpo":
        adapter = tmp_path / "adapter"
        adapter.mkdir()
        (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
        config["adapter_sha256"] = evaluator.compute_adapter_checksum(adapter)["aggregate_sha256"]
        argv.extend(["--adapter", str(adapter), "--adapter-sha256", config["adapter_sha256"]])

    def assert_saved(name):
        path = out / f"{name}.json"
        raw = path.read_bytes()
        assert json.loads(raw) == dict(arm=name, per_task=[{"arm": name}],
                                       manifest_sha256="a" * 64, eval_config=config)
        assert (out / f"{name}.json.sha256").read_text() == f"{sha256(raw).hexdigest()}  {path.name}\n"

    def evaluate(panel, backend, shuffled=False):
        if shuffled:
            assert_saved("dpo")
            if fault == "shuffle":
                raise RuntimeError("shuffle failed")
        return [{"arm": "shuffled_feedback" if shuffled else arm}]

    def check_control(*args):
        assert_saved("shuffled_feedback")
        raise RuntimeError("check failed")

    backend = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(model_type="qwen3")),
                              device="cuda:0", device_info=SimpleNamespace(dtype="bfloat16"))
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(evaluator, "external_directory", lambda path: path)
    monkeypatch.setattr(evaluator, "checked_json", lambda *_: {"ortools": evaluator.ortools.__version__})
    monkeypatch.setattr(evaluator, "audit_sources", lambda: {})
    monkeypatch.setattr(evaluator, "validate_panel", lambda *_: None)
    monkeypatch.setattr(evaluator, "set_deterministic_seed", lambda *_: None)
    monkeypatch.setattr(evaluator, "LocalTransformersBackend", lambda *a, **kw: backend)
    monkeypatch.setattr(evaluator, "evaluate", evaluate)
    monkeypatch.setattr(evaluator, "check_control", check_control)
    if fault:
        with pytest.raises(RuntimeError, match=f"{fault} failed"):
            evaluator.main()
    else:
        evaluator.main()
    assert_saved(arm)
    assert (out / "shuffled_feedback.json").exists() == (fault == "check")


def test_third_check_cannot_submit(template):
    view = template.observe()
    backend = SimpleNamespace(reset_episode=lambda: None, next_action=lambda *args: {
        "thought": "", "tool": "check_dispatch", "args": {"schedule": []},
    })
    final, stats = evaluator.interact(backend, view, make_dispatch(view, {}))
    assert final is None and stats["checks"] == 2


def test_phase7_document_links_and_markers():
    path = validate_kit.KIT_DIR / "preregistration_phase7.md"
    text = path.read_text(encoding="utf-8")
    assert not validate_kit._check_relative_links(path, text)
    assert not validate_kit._check_banned_leaks(path, text)
    assert "TBD" not in text
