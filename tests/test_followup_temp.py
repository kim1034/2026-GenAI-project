"""CPU checks for the temperature-baseline pipeline (no model, no GPU)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from followup_temp import pipeline as p
from scripts.run_experiment import _uniforms


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "OUT", tmp_path)
    monkeypatch.setattr(p, "REUSE", tmp_path / "reuse")
    monkeypatch.setattr(p, "SAMPLES", tmp_path / "outputs" / "samples")
    monkeypatch.setattr(p, "MANIFESTS", tmp_path / "outputs" / "manifests")
    monkeypatch.setattr(p, "SMOKE_PATH", tmp_path / "smoke.json")
    monkeypatch.setattr(p, "SELECTION_PATH", tmp_path / "selection.json")
    monkeypatch.setattr(p, "LOCK_PATH", tmp_path / "LOCK.json")
    monkeypatch.setattr(p, "PUBLISHED_LOCK", p.ROOT / "docs" / "results" / "followup_temp" / "data" / "LOCK.json")
    return tmp_path


def _row(t, auroc, maj_acc=0.9, invalid=0.02):
    return {"alpha": t, "auroc": auroc, "maj_acc": maj_acc, "invalid": invalid, "status": "complete",
            "label_classes_complete": True}


BASELINE = {"condition": "A", "split": "dev_select", "status": "complete", "run_id": "fresh", "maj_acc": 0.9,
            "invalid": 0.02}


def _selection():
    return p.load_plan()["selection"]


def test_plan_and_config_describe_the_registered_design():
    plan = p.load_plan()
    base, digest = p.load_base(plan)
    assert digest == plan["expected_config_sha256"]
    assert base["model"]["dtype"] == plan["precision"]["weights"] and base["model"]["logits_dtype"] == "float32"
    assert base["decode"]["batch_rows"] == plan["batch_rows"] and plan["k"] == 16
    assert (base["model"]["dtype"], plan["batch_rows"]) in (("float32", 16), ("bfloat16", 8), ("bfloat16", 16))
    assert plan["dev"]["temperature_grid"] == [0.5, 0.6, 0.7, 0.8, 1.0]
    assert plan["analysis"]["primary"] == ["Cprime", "Ap"] and plan["analysis"]["primary_analysis_no"] == 101
    # Only precision and batch size differ from the V1.4 config.
    v14 = p.load_config(p.ROOT / "configs/generated/budget120/pilot/base.yaml")
    changed = json.loads(json.dumps(base))
    changed["model"]["dtype"] = "float32"
    del changed["model"]["logits_dtype"], changed["decode"]["batch_rows"]
    assert changed == v14
    with pytest.raises(SystemExit, match="placeholders"):
        p.require_filled_plan({**plan, "hardware": {"gpu": "x", "vram": "<fill>"}})
    p.require_filled_plan({**plan, "hardware": {"gpu": "x", "vram": "8188 MiB"}})


def test_each_temperature_gets_its_own_run_id():
    plan = p.load_plan()
    names = {p.run_name(plan, "dev", "dev_select", "A", None, t) for t in (0.5, 0.6, 0.7, 0.8, 1.0, 1.2)}
    assert len(names) == 6
    assert p.run_name(plan, "dev", "dev_select", "A", None, 0.7).startswith("fu2_dev_dev_select_A_aNA_T0.70_NA_s0_k16_v2_")
    c_name = p.run_name(plan, "test", "test", "C", 0.174, 0.5)
    assert c_name.startswith("fu2_test_test_C_a0.1740_T0.50_B0_s0_k16_v2_")
    assert all(c_name != entry["run_id"] for entry in plan["reuse"].values())


def test_two_batches_of_eight_use_the_same_uniforms_as_one_batch_of_sixteen():
    plan = p.load_plan()
    base, _ = p.load_base(plan)
    run = p.run_spec(plan, "test", "A", None, 0.8)
    whole = _uniforms(base, run, "test-0042")
    assert whole.shape == (16, base["decode"]["max_new_tokens"])
    for start in (0, 8):
        part = _uniforms(base, {**run, "row_start": start, "n_rows": 8}, "test-0042")
        assert np.array_equal(part, whole[start:start + 8])
    bf16 = p.load_config(p.ROOT / "configs/generated/followup_temp/base_bf16.yaml")  # the 6-8 GB variant
    assert bf16["model"]["dtype"] == "bfloat16" and bf16["decode"]["batch_rows"] == 8


def test_fp32_logits_head_matches_float64_reference():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    linear = torch.nn.Linear(24, 1000, bias=False).to(torch.bfloat16)
    head = p.fp32_logits_head(linear, chunk_rows=128)
    assert head.weight is linear.weight
    hidden = torch.randn(3, 1, 24).to(torch.bfloat16)
    logits = head(hidden)
    assert logits.dtype == torch.float32 and logits.shape == (3, 1, 1000)
    reference = hidden.double() @ linear.weight.double().T
    assert torch.allclose(logits.double(), reference, atol=1e-5, rtol=0)
    assert torch.equal(logits.argmax(-1), reference.argmax(-1))
    with pytest.raises(ValueError, match="bias"):
        p.fp32_logits_head(torch.nn.Linear(4, 4, bias=True))


def test_selection_takes_the_best_feasible_temperature():
    rows = [_row(0.5, 0.80), _row(0.6, 0.82), _row(0.7, 0.86), _row(0.8, 0.84), _row(1.0, 0.83)]
    choice = p.choose_temperature(rows, BASELINE, _selection())
    assert choice["t_best"] == 0.7 and choice["reason"] == "ok" and not choice["needs_edge"]


def test_selection_ties_go_to_the_smallest_temperature():
    rows = [_row(0.5, 0.80), _row(0.6, 0.856), _row(0.7, 0.860), _row(0.8, 0.858), _row(1.0, 0.83)]
    assert p.choose_temperature(rows, BASELINE, _selection())["t_best"] == 0.6  # within 0.005 of the best


def test_selection_excludes_infeasible_temperatures():
    rows = [_row(0.5, 0.80), _row(0.6, 0.81), _row(0.7, 0.82),
            _row(0.8, 0.95, maj_acc=0.84), _row(1.0, 0.96, invalid=0.08)]  # accuracy / INVALID limits broken
    choice = p.choose_temperature(rows, BASELINE, _selection())
    assert choice["t_best"] == 0.7 and choice["feasible_count"] == 3


def test_selection_can_keep_the_baseline_temperature():
    rows = [_row(0.5, 0.86), _row(0.6, 0.857), _row(0.7, 0.85), _row(0.8, 0.84), _row(1.0, 0.83)]
    choice = p.choose_temperature(rows, BASELINE, _selection())
    assert choice["t_best"] == 0.5 and not choice["needs_edge"]


def test_upper_edge_is_checked_once_and_needs_a_real_gain():
    rows = [_row(0.5, 0.80), _row(0.6, 0.81), _row(0.7, 0.82), _row(0.8, 0.83), _row(1.0, 0.86)]
    first = p.choose_temperature(rows, BASELINE, _selection())
    assert first["grid_choice"] == 1.0 and first["needs_edge"]
    accepted = p.choose_temperature(rows, BASELINE, _selection(), _row(1.2, 0.87))
    assert accepted["t_best"] == 1.2 and accepted["edge"] == {"temperature": 1.2, "accepted": True}
    small_gain = p.choose_temperature(rows, BASELINE, _selection(), _row(1.2, 0.864))
    assert small_gain["t_best"] == 1.0 and small_gain["edge"]["accepted"] is False
    infeasible = p.choose_temperature(rows, BASELINE, _selection(), _row(1.2, 0.95, maj_acc=0.8))
    assert infeasible["t_best"] == 1.0


def test_reused_run_with_a_wrong_hash_is_rejected(sandbox):
    plan = p.load_plan()
    entry = plan["reuse"]["test_C"]
    with pytest.raises(FileNotFoundError):
        p.reuse_run(plan, "test_C", ["x"] * entry["problems"])
    path = sandbox / "reuse" / "outputs" / "manifests" / f"{entry['run_id']}.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"output_sha256": entry["output_sha256"]}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        p.reuse_run(plan, "test_C", ["x"] * entry["problems"])


def test_test_stage_is_sealed_until_the_lock_matches_the_plan(sandbox):
    plan = p.load_plan()
    base, _ = p.load_base(plan)
    with pytest.raises(SystemExit, match="select stage"):
        p.require_lock(plan, base)
    p.json_write(p.LOCK_PATH, {"study_id": plan["study_id"], "plan_sha256": "0" * 64})
    with pytest.raises(SystemExit, match="plan changed"):
        p.require_lock(plan, base)
    p.json_write(p.LOCK_PATH, {"study_id": plan["study_id"], "plan_sha256": p.sha256(p.PLAN_PATH), "t_best": 0.7})
    assert p.require_lock(plan, base)["t_best"] == 0.7


def test_test_stage_is_sealed_until_the_lock_is_committed_and_pushed(sandbox, tmp_path, monkeypatch):
    published = tmp_path / "published" / "LOCK.json"
    monkeypatch.setattr(p, "ROOT", tmp_path)
    monkeypatch.setattr(p, "PUBLISHED_LOCK", published)
    p.json_write(p.LOCK_PATH, {"t_best": 0.7})
    with pytest.raises(SystemExit, match="copy LOCK.json"):
        p.require_published_lock()
    published.parent.mkdir()
    published.write_bytes(b"{}")
    with pytest.raises(SystemExit, match="copy LOCK.json"):  # a different file does not count
        p.require_published_lock()
    published.write_bytes(p.LOCK_PATH.read_bytes())

    state = {"tracked": 1, "dirty": "", "head": "a", "upstream": "a"}

    def fake_git(*args):
        if args[0] == "ls-files":
            return SimpleNamespace(returncode=state["tracked"], stdout="")
        if args[0] == "status":
            return SimpleNamespace(returncode=0, stdout=state["dirty"])
        return SimpleNamespace(returncode=0, stdout=state["upstream"] if args[1] == "@{u}" else state["head"])
    monkeypatch.setattr(p, "_git", fake_git)

    with pytest.raises(SystemExit, match="not committed"):  # untracked
        p.require_published_lock()
    state.update(tracked=0, dirty=" M published/LOCK.json")
    with pytest.raises(SystemExit, match="not committed"):  # modified after the commit
        p.require_published_lock()
    state.update(dirty="", head="b")
    with pytest.raises(SystemExit, match="not been pushed"):
        p.require_published_lock()
    state.update(head="a")
    p.require_published_lock()


def test_test_stage_generates_ap_then_cprime_and_optionally_a05(sandbox, monkeypatch):
    plan = p.load_plan()
    base, digest = p.load_base(plan)
    p.json_write(p.LOCK_PATH, {"study_id": plan["study_id"], "plan_sha256": p.sha256(p.PLAN_PATH), "t_best": 0.8})
    monkeypatch.setattr(p, "require_published_lock", lambda: None)
    calls = []
    monkeypatch.setattr(p, "generate", lambda *_args, **kwargs: calls.append(
        (kwargs["condition"], kwargs["alpha"], kwargs["temperature"], kwargs["split"], len(kwargs["rows"]))))
    p.stage_test(plan, base, digest)
    assert calls == [("A", None, 0.8, "test", 1319), ("C", 0.174, 0.5, "test", 1319)]
    calls.clear()
    p.stage_test(plan, base, digest, with_a05=True)
    assert calls[-1] == ("A", None, 0.5, "test", 1319) and len(calls) == 3


def test_c_run_prepares_a_sixteen_row_gaussian_bank_before_loading_the_model(sandbox, monkeypatch):
    plan = p.load_plan()
    base, digest = p.load_base(plan)
    rows = p.problem_rows("dev_select", base)[:2]

    def stop(_base):
        raise RuntimeError("model would load here")
    monkeypatch.setattr(p, "_model", stop)
    kwargs = {"label": "unit", "split": "dev_select", "rows": rows, "condition": "C", "alpha": 0.174,
              "temperature": 0.5}
    with pytest.raises(RuntimeError, match="model would load here"):
        p.generate(plan, base, digest, **kwargs)
    name = p.run_name(plan, "unit", "dev_select", "C", 0.174, 0.5)
    manifest = json.loads((p.MANIFESTS / f"{name}.json").read_text(encoding="utf-8"))
    assert manifest["n_rows"] == 16 and manifest["precision"] == {
        "weights": plan["precision"]["weights"], "logits": "float32", "batch_rows": plan["batch_rows"]}
    assert sorted(int(layer) for layer in manifest["layer_scales"]) == base["noise"]["layers_0idx"]
    assert all(value > 0 for value in manifest["layer_scales"].values())
    bank = np.load(sandbox / "banks" / "unit" / "bank" / "C" / "B0" / "s0" / "dev_select_rows0-15.npy")
    assert bank.shape == (2, 16, base["noise"]["d"]) and bank.dtype == np.float32
    with pytest.raises(RuntimeError, match="different"):  # a changed config fingerprint is rejected on resume
        p.generate(plan, base, "f" * 64, **kwargs)
    with pytest.raises(ValueError):  # D/E and other conditions are outside this study
        p.generate(plan, base, digest, **{**kwargs, "condition": "D"})
    with pytest.raises(ValueError):
        p.generate(plan, base, digest, **{**kwargs, "condition": "A"})


def test_scores_and_strength_helpers():
    answers = [["1"] * 8 + ["1", "2"] * 4, ["3", p.INVALID] * 8]
    scores = p.entropy_scores(answers)
    assert scores.shape == (2, 2) and scores[0, 0] == 0 and scores[0, 1] == pytest.approx(np.log(2))
    assert p.entropy_scores(answers, group=16).shape == (2, 1)
    assert p.entropy_scores(answers, invalid="drop")[1, 0] == 0  # only "3" remains
    assert p.flip_strength(answers, ["1", "3"]) == pytest.approx((4 / 16 + 8 / 16) / 2)
