"""CPU checks for the A/B follow-up pipeline (no model, no GPU)."""

import json

import numpy as np
import pytest

from followup_ab import pipeline as p
from src.noise import uniform_base


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "OUT", tmp_path)
    monkeypatch.setattr(p, "SAMPLES", tmp_path / "outputs" / "samples")
    monkeypatch.setattr(p, "MANIFESTS", tmp_path / "outputs" / "manifests")
    monkeypatch.setattr(p, "SMOKE_PATH", tmp_path / "smoke.json")
    monkeypatch.setattr(p, "SELECTION_PATH", tmp_path / "selection.json")
    monkeypatch.setattr(p, "LOCK_PATH", tmp_path / "LOCK.json")
    return tmp_path


def _items(run, answers, tokens=None):
    return [{"k": k, "answer": answer, "prompt_sha256": "same", "run_id": run,
             "token_ids": (tokens or [1, 2, 3]) + [k]} for k, answer in enumerate(answers)]


def test_plan_pins_the_unchanged_v14_config_and_design():
    plan = p.load_plan()
    base, digest = p.load_base(plan)
    assert digest == plan["expected_config_sha256"]
    assert plan["k"] == base["decode"]["k_main"] == 8 and plan["temperature"] == base["decode"]["sample_temperature"]
    assert plan["dev"]["alpha_grid"] == base["noise"]["conditions"]["B"]["grid"]
    assert plan["analysis"]["primary"] == ["D", "B"]
    assert len(p.problem_rows("dev_select", base)[:plan["dev"]["first_n"]]) == 50


def test_first_k_keeps_only_the_fixed_leading_block():
    grouped = {"a": _items("old", [str(k) for k in range(16)])}
    assert [item["k"] for item in p.first_k(grouped, 8)["a"]] == list(range(8))
    grouped["a"].pop(3)
    with pytest.raises(ValueError, match="incomplete"):
        p.first_k(grouped, 8)


def test_compare_first8_counts_token_and_answer_agreement():
    old = {"a": _items("old", ["1"] * 8)}
    new = {"a": _items("new", ["1"] * 7 + ["2"])}
    new["a"][0]["token_ids"] = [9]
    result = p.compare_first8(new, old, ["a"])
    assert result["responses"] == 8 and result["identical_answers"] == 7 and result["identical_token_sequences"] == 7
    new["a"][1]["prompt_sha256"] = "other"
    with pytest.raises(ValueError, match="prompt"):
        p.compare_first8(new, old, ["a"])


def test_run_names_cannot_collide_with_v14_runs():
    plan = p.load_plan()
    name = p.run_name(plan, "test", "test", "B", 0.09)
    assert name.startswith("fu1_test_test_B_a0.0900_T0.50_B0_s0_k8_v2_")
    assert p.run_name(plan, "test", "test", "A", None).startswith("fu1_test_test_A_aNA_T0.50_NA_s0_k8_v2_")
    assert all(name != entry["run_id"] for entry in plan["reuse"].values())


def test_test_stage_is_sealed_without_the_followup_lock(sandbox):
    plan = p.load_plan()
    base, _ = p.load_base(plan)
    with pytest.raises(SystemExit, match="sealed"):
        p.require_lock(plan, base)
    p.json_write(p.LOCK_PATH, {"study_id": plan["study_id"], "plan_sha256": "0" * 64})
    with pytest.raises(SystemExit, match="plan changed"):
        p.require_lock(plan, base)


def test_test_stage_can_run_a_single_condition_with_the_locked_alpha(sandbox, monkeypatch):
    plan = p.load_plan()
    base, digest = p.load_base(plan)
    p.json_write(p.LOCK_PATH, {"study_id": plan["study_id"], "plan_sha256": p.sha256(p.PLAN_PATH),
                               "selected_alpha_B": 0.07})
    calls = []
    monkeypatch.setattr(p, "generate", lambda *_args, **kwargs: calls.append(
        (kwargs["condition"], kwargs["alpha"], kwargs["split"], len(kwargs["rows"]))))
    p.stage_test(plan, base, digest, only="B")
    assert calls == [("B", 0.07, "test", 1319)]
    calls.clear()
    p.stage_test(plan, base, digest)
    assert calls == [("A", None, "test", 1319), ("B", 0.07, "test", 1319)]


def test_dev_stage_requires_a_passed_smoke_check(sandbox):
    waived = p.load_plan()
    assert waived["smoke"]["required"] is False and p.require_smoke(waived) is None
    plan = {**waived, "smoke": {**waived["smoke"], "required": True}}
    with pytest.raises(SystemExit, match="smoke"):
        p.require_smoke(plan)
    p.json_write(p.SMOKE_PATH, {"passed": False, "plan_sha256": p.sha256(p.PLAN_PATH)})
    with pytest.raises(SystemExit, match="did not pass"):
        p.require_smoke(plan)


def test_b_run_prepares_original_positive_uniform_before_loading_the_model(sandbox, monkeypatch):
    plan = p.load_plan()
    base, digest = p.load_base(plan)
    rows = p.problem_rows("dev_select", base)[:2]

    def stop(_base):
        raise RuntimeError("model would load here")
    monkeypatch.setattr(p, "_model", stop)
    with pytest.raises(RuntimeError, match="model would load here"):
        p.generate(plan, base, digest, label="unit", split="dev_select", rows=rows, condition="B", alpha=0.09)

    name = p.run_name(plan, "unit", "dev_select", "B", 0.09)
    manifest = json.loads((p.MANIFESTS / f"{name}.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "running" and manifest["n_rows"] == 8 and manifest["alpha"] == 0.09
    assert set(manifest["layer_scales"].values()) == {0.09}  # absolute alpha, no rho scaling
    assert sorted(int(layer) for layer in manifest["layer_scales"]) == base["noise"]["layers_0idx"]

    bank = np.load(sandbox / "banks" / "unit" / "bank" / "B" / "B0" / "s0" / "dev_select_rows0-7.npy")
    assert bank.shape == (2, 8, base["noise"]["d"]) and bank.dtype == np.float32
    assert bank.min() >= 0 and bank.max() < 1 and abs(float(bank.mean()) - 0.5) < 0.01  # not centred
    index = int(rows[1]["id"].split("-")[1])
    expected = uniform_base(d=base["noise"]["d"], seed_set=0, split_key=0, original_index=index,
                            response_index=5, global_seed=base["global_seed"])
    assert np.array_equal(bank[1, 5], expected)  # same RNG key 7 stream as the V1.4 B definition

    with pytest.raises(RuntimeError, match="model would load here"):  # resuming the same run is accepted
        p.generate(plan, base, digest, label="unit", split="dev_select", rows=rows, condition="B", alpha=0.09)
    with pytest.raises(RuntimeError, match="different"):  # a changed config fingerprint is rejected
        p.generate(plan, base, "f" * 64, label="unit", split="dev_select", rows=rows, condition="B", alpha=0.09)


def test_a_run_has_no_bank_and_zero_scales(sandbox, monkeypatch):
    plan = p.load_plan()
    base, digest = p.load_base(plan)
    rows = p.problem_rows("dev_select", base)[:1]
    monkeypatch.setattr(p, "_model", lambda _base: (_ for _ in ()).throw(RuntimeError("model would load here")))
    with pytest.raises(RuntimeError, match="model would load here"):
        p.generate(plan, base, digest, label="unit", split="dev_select", rows=rows, condition="A", alpha=None)
    manifest = json.loads((p.MANIFESTS / f"{p.run_name(plan, 'unit', 'dev_select', 'A', None)}.json")
                          .read_text(encoding="utf-8"))
    assert manifest["bank_file"] is None and set(manifest["layer_scales"].values()) == {0.0}
    with pytest.raises(ValueError):
        p.generate(plan, base, digest, label="unit", split="dev_select", rows=rows, condition="A", alpha=0.1)
