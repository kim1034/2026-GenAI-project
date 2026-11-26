"""Follow-up 1: generate A (no noise) and B (original positive Uniform) with K=8.

The existing runner, base config, LOCK and V1.4 outputs are not modified.  New
files go under ``outputs/followup_ab/``; the completed greedy/C/D/E/dev runs are
read from ``outputs/followup_ab/reuse/`` after their SHA-256 values are checked
against ``followup_ab/plan.json``.

Stages (run from the repository root):

    python -m followup_ab.pipeline preflight   # CPU: plan, data and reused files
    python -m followup_ab.pipeline smoke       # GPU: K8 vs old K16 first-8 check
    python -m followup_ab.pipeline dev         # GPU: B alpha grid on 50 dev problems
    python -m followup_ab.pipeline select      # CPU: choose alpha_B, forecast, LOCK
    python -m followup_ab.pipeline test        # GPU: A and B on the 1,319 test problems
    python -m followup_ab.pipeline analyze     # CPU: first-K8 AUROC table and D-B

    python -m followup_ab.pipeline prepare     # preflight + smoke + dev + select
    python -m followup_ab.pipeline final       # test + analyze

    python -m followup_ab.pipeline test --condition B   # one condition only (second machine)
"""

import argparse
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from scripts.run_experiment import _layer_scales, _uniforms, git_head, json_write, run_id, sha256
from src.bank import build_bank, load_bank
from src.config import config_sha256, load_config, verify_data_source
from src.extract import INVALID, extract_lenient, extract_main, is_correct
from src.prompt import load_messages, render_prompt
from src.result_io import load_completed, summarize_run
from src.select_alpha import selection_decision


ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = ROOT / "followup_ab" / "plan.json"
OUT = ROOT / "outputs" / "followup_ab"
REUSE = OUT / "reuse"
SAMPLES = OUT / "outputs" / "samples"
MANIFESTS = OUT / "outputs" / "manifests"
SMOKE_PATH = OUT / "smoke.json"
SELECTION_PATH = OUT / "selection.json"
LOCK_PATH = OUT / "LOCK.json"
ANALYSIS_DIR = OUT / "analysis"

_MODEL = None


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_plan() -> dict:
    return json.loads(PLAN_PATH.read_text(encoding="utf-8"))


def load_base(plan: dict) -> tuple[dict, str]:
    """Load the unchanged V1.4 base config and require its recorded fingerprint."""
    base = load_config(ROOT / plan["base_config"])
    analysis = yaml.safe_load((ROOT / base["stats"]["analysis_list"]).read_text(encoding="utf-8"))
    digest = config_sha256(base, analysis)
    if digest != plan["expected_config_sha256"]:
        raise RuntimeError("base config differs from the one used by the reused C/D/E runs")
    return base, digest


def problem_rows(split: str, base: dict) -> list[dict]:
    """Read one split in its canonical ID order (the follow-up has its own test gate)."""
    ids = (ROOT / "data" / "splits" / f"{split}.ids").read_text(encoding="ascii").splitlines()
    if len(ids) != base["data"]["splits"][split] or len(ids) != len(set(ids)):
        raise ValueError("split IDs have an unexpected count or duplicates")
    source = "test" if split == "test" else "train"
    text = (ROOT / "data" / "processed" / f"{source}.jsonl").read_text(encoding="utf-8")
    by_id = {row["id"]: row for row in (json.loads(line) for line in text.split("\n") if line)}
    return [by_id[problem_id] for problem_id in ids]


def reuse_run(plan: dict, key: str, ids: list[str]) -> dict[str, list[dict]]:
    """Load one completed V1.4 run after matching the pinned manifest and output hashes."""
    entry = plan["reuse"][key]
    manifest_path = REUSE / "outputs" / "manifests" / f"{entry['run_id']}.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"reused manifest is missing: {manifest_path}")
    if sha256(manifest_path) != entry["manifest_sha256"]:
        raise RuntimeError(f"reused manifest hash mismatch: {key}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["output_sha256"] != entry["output_sha256"] or len(ids) != entry["problems"]:
        raise RuntimeError(f"reused run does not match the plan: {key}")
    return load_completed(REUSE, manifest, ids)


def first_k(grouped: dict[str, list[dict]], k: int, ids: list[str] | None = None) -> dict[str, list[dict]]:
    """Keep response indices 0..k-1 only; never choose a better-looking block."""
    result = {}
    for problem_id in (ids if ids is not None else list(grouped)):
        items = [item for item in grouped[problem_id] if item["k"] < k]
        if [item["k"] for item in items] != list(range(k)):
            raise ValueError(f"responses 0..{k - 1} are incomplete for {problem_id}")
        result[problem_id] = items
    return result


def compare_first8(new: dict[str, list[dict]], old: dict[str, list[dict]], ids: list[str]) -> dict:
    """Token-level and answer-level agreement between new K8 rows and old K16 rows 0..7."""
    total = same_tokens = same_answer = 0
    for problem_id in ids:
        if len(new[problem_id]) != len(old[problem_id]):
            raise ValueError("compared runs have different response counts")
        for fresh, previous in zip(new[problem_id], old[problem_id]):
            if fresh["k"] != previous["k"] or fresh["prompt_sha256"] != previous["prompt_sha256"]:
                raise ValueError("compared responses are not aligned or use a different prompt")
            total += 1
            same_tokens += fresh["token_ids"] == previous["token_ids"]
            same_answer += fresh["answer"] == previous["answer"]
    return {"responses": total, "identical_token_sequences": same_tokens, "identical_answers": same_answer,
            "token_agreement": same_tokens / total, "answer_agreement": same_answer / total}


def run_spec(plan: dict, split: str, condition: str, alpha: float | None) -> dict:
    return {"split": split, "condition": condition, "alpha": None if alpha is None else float(alpha),
            "temperature": float(plan["temperature"]), "basis": None if condition == "A" else "B0",
            "seed_set": int(plan["seed_set"]), "n_rows": int(plan["k"]), "id_version": 2}


def run_name(plan: dict, label: str, split: str, condition: str, alpha: float | None) -> str:
    return f"fu1_{label}_{run_id(run_spec(plan, split, condition, alpha))}"


def completed_manifest(name: str) -> dict:
    path = MANIFESTS / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"run has not started: {name}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError(f"run is not complete: {name}")
    return manifest


def seconds_per_problem(manifest: dict) -> float:
    if not manifest.get("timed_problems"):
        raise RuntimeError(f"no timing was recorded for {manifest['run_id']}")
    return manifest["timed_seconds"] / manifest["timed_problems"]


def _model(base: dict):
    global _MODEL
    if _MODEL is None:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        from src.model import load_model
        _MODEL = load_model(base)
    return _MODEL


def generate(plan: dict, base: dict, config_hash: str, *, label: str, split: str, rows: list[dict],
             condition: str, alpha: float | None) -> dict:
    """Run one condition for the given problems with K responses; resumable per problem."""
    if condition not in ("A", "B", "C") or (condition == "A") != (alpha is None):
        raise ValueError("only A (no alpha), B and the smoke-check C are supported")
    run = run_spec(plan, split, condition, alpha)
    name = f"fu1_{label}_{run_id(run)}"
    k = run["n_rows"]
    ids = [row["id"] for row in rows]
    sample_dir = SAMPLES / name
    final_path = SAMPLES / f"{name}.jsonl"
    manifest_path = MANIFESTS / f"{name}.json"
    fewshot = ROOT / base["prompt"]["fewshot_file"]
    system = ROOT / base["prompt"]["system_file"]
    rho_path = ROOT / base["noise"]["rho_file"] if condition == "C" else None

    bank = bank_file = None
    if condition != "A":
        bank_file, bank_manifest = build_bank(OUT / "banks" / label, ids, base, condition=condition,
                                              split=split, seed_set=run["seed_set"], row_start=0, n_rows=k)
        bank = load_bank(bank_file, bank_manifest, ids, row_start=0, n_rows=k)
        if condition == "B" and not (float(bank[0].min()) >= 0.0 and float(bank[0].max()) < 1.0):
            raise RuntimeError("B bank is not the uncentred U[0,1) base")
    scales = _layer_scales(base, condition, run["alpha"])
    if condition == "B" and any(value != run["alpha"] for value in scales.values()):
        raise RuntimeError("B must use the absolute alpha at every injected layer")

    identity = {
        "plan_sha256": sha256(PLAN_PATH), "config_sha256": config_hash,
        "ids_sha256": hashlib.sha256("\n".join(ids).encode("ascii")).hexdigest(),
        "bank_sha256": sha256(bank_file) if bank_file else None,
        "rho_sha256": sha256(rho_path) if rho_path else None,
        "fewshot_sha256": sha256(fewshot), "system_sha256": sha256(system),
    }
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        changed = [key for key, value in identity.items() if manifest.get(key) != value]
        if changed:
            raise RuntimeError(f"{name}: existing run was started with different {changed}")
        if manifest.get("status") == "complete":
            if not final_path.is_file() or sha256(final_path) != manifest.get("output_sha256"):
                raise RuntimeError(f"{name}: completed output no longer matches its manifest")
            print(f"{name}: already complete ({manifest['sample_count']} responses)", flush=True)
            return manifest
    else:
        manifest = {
            "run_id": name, "study_id": plan["study_id"], "status": "running", "started_at_utc": now(),
            "label": label, "run_parameters": run, "condition": condition, "split": split,
            "alpha": run["alpha"], "temperature": run["temperature"], "n_rows": k, "row_start": 0,
            "problem_count": len(ids), "model_id": base["model"]["id"],
            "model_revision": base["model"]["revision"], "git_head": git_head(),
            "layer_scales": {str(layer): value for layer, value in scales.items()},
            "bank_file": bank_file.relative_to(OUT).as_posix() if bank_file else None,
            "timed_problems": 0, "timed_seconds": 0.0, **identity,
        }
        json_write(manifest_path, manifest)

    model, tokenizer = _model(base)
    import torch
    from scripts.run_experiment import execution_environment
    from src.decode import decode
    from src.hook import MLPNoise

    sample_dir.mkdir(parents=True, exist_ok=True)
    manifest.setdefault("execution_invocations", []).append({
        "observed_at_utc": now(), "environment": execution_environment(model, tokenizer),
        "pipeline_sha256": sha256(Path(__file__).resolve()), "git_head": git_head(),
        "existing_problem_files": len(list(sample_dir.glob("*.json"))),
    })
    json_write(manifest_path, manifest)
    hook = MLPNoise(model, base["noise"]["layers_0idx"], scales)
    completed = 0
    try:
        for bank_row, row in enumerate(rows):
            result_path = sample_dir / f"{row['id']}.json"
            if result_path.exists():
                existing = json.loads(result_path.read_text(encoding="utf-8"))
                if len(existing) != k or any(item["run_id"] != name for item in existing):
                    raise RuntimeError(f"incomplete existing problem output: {row['id']}")
                completed += 1
                continue
            started = time.monotonic()
            messages = load_messages(system, fewshot, row["question"])
            _, token_ids, prompt_sha = render_prompt(tokenizer, messages)
            prompt_ids = torch.tensor([token_ids], dtype=torch.long, device="cuda")
            noise_base = (torch.from_numpy(np.array(bank[bank_row], copy=True)).to("cuda")
                          if bank is not None else None)
            tokens, lengths, finishes = decode(
                model, prompt_ids, n_rows=k, temperature=run["temperature"],
                uniforms=_uniforms(base, run, row["id"]),
                max_new_tokens=base["decode"]["max_new_tokens"],
                eos_token_ids=base["decode"]["eos_token_ids"],
                noise_hook=hook, noise_base=noise_base,
            )
            result = []
            for index in range(k):
                raw_tokens = tokens[index, :lengths[index]].tolist()
                if finishes[index] == "eos":
                    raw_tokens = raw_tokens[:-1]
                text = tokenizer.decode(raw_tokens, skip_special_tokens=True)
                answer = extract_main(text)
                result.append({
                    "id": row["id"], "k": index, "subset": index // base["decode"]["k_main"],
                    "cond": condition, "alpha": run["alpha"], "basis": run["basis"] or "NA",
                    "seed_set": run["seed_set"], "temperature": run["temperature"], "n_rows": k,
                    "text": text, "n_new_tokens": lengths[index],
                    "token_ids": tokens[index, :lengths[index]].tolist(),
                    "finish_reason": finishes[index], "answer": answer,
                    "extract_path": "anchor" if answer != INVALID else "invalid",
                    "answer_lenient": extract_lenient(text),
                    "correct": is_correct(answer, row["gold_number"]),
                    "prompt_sha256": prompt_sha,
                    "bank_file": manifest["bank_file"],
                    "bank_row": bank_row if bank is not None else None,
                    "run_id": name,
                })
            json_write(result_path, result)
            completed += 1
            seconds = time.monotonic() - started
            manifest["timed_problems"] += 1
            manifest["timed_seconds"] += seconds
            print(json.dumps({"run_id": name, "completed": completed, "total": len(rows),
                              "problem_id": row["id"], "seconds": round(seconds, 2)}), flush=True)
            if completed % 10 == 0:
                manifest["completed_problems"] = completed
                json_write(manifest_path, manifest)

        temporary = final_path.with_suffix(".jsonl.tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                for item in json.loads((sample_dir / f"{row['id']}.json").read_text(encoding="utf-8")):
                    handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        os.replace(temporary, final_path)
        manifest.update({
            "status": "complete", "completed_problems": completed, "sample_count": completed * k,
            "completed_at_utc": now(), "output_sha256": sha256(final_path),
            "gpu_max_memory_bytes": torch.cuda.max_memory_allocated(), "hook_calls": hook.calls,
        })
        json_write(manifest_path, manifest)
        print(f"{name}: {completed} problems, {manifest['sample_count']} responses", flush=True)
    finally:
        hook.remove()
    return manifest


def stage_preflight(plan: dict, base: dict, config_hash: str) -> None:
    verify_data_source(base, ROOT)
    dev_ids = [row["id"] for row in problem_rows(plan["dev"]["split"], base)]
    test_ids = [row["id"] for row in problem_rows("test", base)]
    if len(test_ids) != plan["test"]["n"]:
        raise RuntimeError("test split size differs from the plan")
    for key in plan["reuse"]:
        ids = test_ids if key.startswith("test_") else dev_ids
        grouped = reuse_run(plan, key, ids)
        if not key.endswith("greedy"):
            first_k(grouped, plan["k"])
        print(f"preflight: reused {key} verified ({len(grouped)} problems)", flush=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
    print(json.dumps({"preflight": "ok", "config_sha256": config_hash, "git_head": git_head(),
                      "git_clean": status.returncode == 0 and not status.stdout.strip(),
                      "plan_sha256": sha256(PLAN_PATH)}), flush=True)


def stage_smoke(plan: dict, base: dict, config_hash: str) -> dict:
    """Compare fresh K8 rows with rows 0..7 of the old K16 runs on fixed dev problems."""
    spec = plan["smoke"]
    all_rows = problem_rows(spec["split"], base)
    all_ids = [row["id"] for row in all_rows]
    rows = all_rows[:spec["first_n"]]
    ids = all_ids[:spec["first_n"]]
    report = {"study_id": plan["study_id"], "plan_sha256": sha256(PLAN_PATH), "problem_ids": ids,
              "min_answer_agreement": spec["min_answer_agreement"], "conditions": {}}
    for condition, alpha, key in (("A", None, "dev_select_A"), ("C", spec["c_alpha"], "dev_select_C")):
        manifest = generate(plan, base, config_hash, label=f"smoke{spec['first_n']}", split=spec["split"],
                            rows=rows, condition=condition, alpha=alpha)
        fresh = load_completed(OUT, manifest, ids)
        previous = first_k(reuse_run(plan, key, all_ids), plan["k"], ids)
        report["conditions"][condition] = {
            **compare_first8(fresh, previous, ids), "run_id": manifest["run_id"],
            "seconds_per_problem": seconds_per_problem(manifest),
            "gpu_max_memory_bytes": manifest.get("gpu_max_memory_bytes"), "hook_calls": manifest.get("hook_calls"),
        }
    report["passed"] = all(item["answer_agreement"] >= spec["min_answer_agreement"]
                           for item in report["conditions"].values())
    report["completed_at_utc"] = now()
    json_write(SMOKE_PATH, report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not report["passed"]:
        raise SystemExit("smoke check failed: K8 output differs too much from the old K16 rows 0..7; "
                         "do not continue before the cause is understood")
    return report


def require_smoke(plan: dict) -> dict | None:
    """Return the passed smoke report, or None when the plan records that it was waived."""
    if not plan["smoke"].get("required", True):
        return None
    if not SMOKE_PATH.is_file():
        raise SystemExit("run the smoke stage first")
    report = json.loads(SMOKE_PATH.read_text(encoding="utf-8"))
    if report.get("passed") is not True or report.get("plan_sha256") != sha256(PLAN_PATH):
        raise SystemExit("the smoke check did not pass for the current plan")
    return report


def dev_problems(plan: dict, base: dict) -> tuple[list[dict], list[str], list[str]]:
    all_rows = problem_rows(plan["dev"]["split"], base)
    rows = all_rows[:plan["dev"]["first_n"]]
    return rows, [row["id"] for row in rows], [row["id"] for row in all_rows]


def stage_dev(plan: dict, base: dict, config_hash: str) -> None:
    require_smoke(plan)
    if LOCK_PATH.exists():
        print("dev: LOCK already exists; development runs are only verified, not extended", flush=True)
    rows, _, _ = dev_problems(plan, base)
    for alpha in plan["dev"]["alpha_grid"]:
        generate(plan, base, config_hash, label=f"dev{plan['dev']['first_n']}", split=plan["dev"]["split"],
                 rows=rows, condition="B", alpha=alpha)


def stage_select(plan: dict, base: dict, config_hash: str) -> dict:
    """Choose alpha_B with the unchanged V1.4 rule, forecast the test time and write the LOCK."""
    smoke = require_smoke(plan)
    rows, ids, all_ids = dev_problems(plan, base)
    gold = {row["id"]: row["gold_number"] for row in rows}
    greedy_all = reuse_run(plan, "dev_select_greedy", all_ids)
    greedy = {problem_id: greedy_all[problem_id] for problem_id in ids}
    baseline_summary, _, _ = summarize_run(first_k(reuse_run(plan, "dev_select_A", all_ids), plan["k"], ids),
                                           greedy, gold)
    baseline = {"condition": "A", "split": "dev_select", "status": "complete",
                "run_id": plan["reuse"]["dev_select_A"]["run_id"],
                "maj_acc": baseline_summary["maj_acc"], "invalid": baseline_summary["invalid"]}
    candidates, timings = [], {}
    label = f"dev{plan['dev']['first_n']}"
    for alpha in plan["dev"]["alpha_grid"]:
        manifest = completed_manifest(run_name(plan, label, plan["dev"]["split"], "B", alpha))
        summary, _, _ = summarize_run(load_completed(OUT, manifest, ids), greedy, gold)
        if not summary["label_classes_complete"]:
            raise SystemExit("selection unavailable: the development labels contain only one class")
        candidates.append({"alpha": float(alpha), "status": "complete", "run_id": manifest["run_id"], **summary})
        timings[str(alpha)] = seconds_per_problem(manifest)
    decision = selection_decision(candidates, baseline, base["selection"])
    alpha_b = decision["selected_alpha"]
    seconds_b = timings[str(alpha_b)]
    # Without a smoke run there is no measured A time; B's time stands in for it.
    seconds_a = smoke["conditions"]["A"]["seconds_per_problem"] if smoke else None
    forecast_hours = plan["test"]["n"] * ((seconds_a if seconds_a is not None else seconds_b) + seconds_b) / 3600
    selection = {
        "study_id": plan["study_id"], "selected_alpha_B": alpha_b, "reason": decision["reason"],
        "feasible_count": decision["feasible_count"], "rule": dict(base["selection"]),
        "baseline_A_first8": {**baseline, "summary": baseline_summary},
        "candidates": candidates, "development_problem_ids": ids,
        "seconds_per_problem": {"A_k8_smoke": seconds_a, "B_k8_by_alpha": timings},
        "test_forecast_hours": forecast_hours, "target_hours": plan["analysis"]["target_hours"],
        "forecast_note": "개발 문항 실측으로 계산한 예상치이며 상한이 아니다. 뱅크 생성·모델 로딩·분석·백업 시간은 제외.",
    }
    lock = {
        "study_id": plan["study_id"], "selected_alpha_B": alpha_b, "selection_reason": decision["reason"],
        "smoke_check": "passed" if smoke else "waived_by_plan",
        "plan_sha256": sha256(PLAN_PATH), "config_sha256": config_hash,
        "pipeline_sha256": sha256(Path(__file__).resolve()), "git_head": git_head(),
        "reuse": plan["reuse"], "analysis": plan["analysis"],
        "candidates_sha256": hashlib.sha256(
            json.dumps(candidates, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest(),
    }
    if LOCK_PATH.exists():
        previous = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        if any(previous.get(key) != value for key, value in lock.items() if key != "git_head"):
            raise RuntimeError("an existing follow-up LOCK disagrees with this selection; nothing was changed")
        print("select: existing LOCK matches this selection", flush=True)
    else:
        json_write(SELECTION_PATH, selection)
        json_write(LOCK_PATH, {**lock, "locked_at_utc": now()})
    print(json.dumps({"selected_alpha_B": alpha_b, "reason": decision["reason"],
                      "test_forecast_hours": round(forecast_hours, 2),
                      "target_hours": plan["analysis"]["target_hours"]}, ensure_ascii=False), flush=True)
    if forecast_hours > plan["analysis"]["target_hours"]:
        print("주의: 예상 시간이 목표를 넘습니다. test를 시작하기 전에 범위를 다시 확인하세요.", flush=True)
    return lock


def require_lock(plan: dict, base: dict) -> dict:
    """Follow-up test gate: selection is frozen and the plan is unchanged since then."""
    verify_data_source(base, ROOT)
    if not LOCK_PATH.is_file():
        raise SystemExit("test is sealed: run the select stage first")
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    if lock.get("plan_sha256") != sha256(PLAN_PATH) or lock.get("study_id") != plan["study_id"]:
        raise SystemExit("test is sealed: the plan changed after the follow-up LOCK")
    return lock


def stage_test(plan: dict, base: dict, config_hash: str, only: str | None = None) -> None:
    """Generate test A then B; ``only`` runs one of them so two machines can share the work."""
    lock = require_lock(plan, base)
    rows = problem_rows("test", base)
    for condition, alpha in (("A", None), ("B", lock["selected_alpha_B"])):
        if only is not None and condition != only:
            continue
        generate(plan, base, config_hash, label="test", split="test", rows=rows,
                 condition=condition, alpha=alpha)


def stage_analyze(plan: dict, base: dict, config_hash: str) -> dict:
    from sklearn.metrics import average_precision_score
    from src.stats import shared_subset_bootstrap

    lock = require_lock(plan, base)
    rows = problem_rows("test", base)
    ids = [row["id"] for row in rows]
    gold = {row["id"]: row["gold_number"] for row in rows}
    k = plan["k"]
    greedy = reuse_run(plan, "test_greedy", ids)
    grouped, run_ids = {}, {}
    for condition, alpha in (("A", None), ("B", lock["selected_alpha_B"])):
        manifest = completed_manifest(run_name(plan, "test", "test", condition, alpha))
        grouped[condition] = load_completed(OUT, manifest, ids)
        run_ids[condition] = manifest["run_id"]
    for condition in plan["test"]["reused_conditions"]:
        grouped[condition] = first_k(reuse_run(plan, f"test_{condition}", ids), k)
        run_ids[condition] = plan["reuse"][f"test_{condition}"]["run_id"]

    labels, metrics, scores = None, {}, {}
    for condition, items in grouped.items():
        summary, y, score = summarize_run(items, greedy, gold)
        if not summary["label_classes_complete"] or score.shape != (len(ids), 1):
            raise RuntimeError(f"{condition}: unexpected labels or score shape")
        if labels is None:
            labels = y
        elif not np.array_equal(labels, y):
            raise RuntimeError("conditions do not share the same greedy labels")
        summary["auprc"] = float(average_precision_score(y, score[:, 0]))
        metrics[condition] = {**summary, "run_id": run_ids[condition]}
        scores[condition] = score

    pairs = [tuple(plan["analysis"]["primary"])] + [tuple(pair) for pair in plan["analysis"]["secondary"]]
    boot = shared_subset_bootstrap(labels, scores, pairs, repeats=plan["analysis"]["bootstrap_attempts"],
                                   analysis_no=plan["analysis"]["bootstrap_analysis_no"],
                                   global_seed=base["global_seed"])
    valid = boot["valid_mask"]
    comparisons = []
    for number, (left, right) in enumerate(pairs):
        draws = boot["subset_deltas"][valid, number, 0]
        low, high = (float(value) for value in np.percentile(draws, [2.5, 97.5]))
        comparisons.append({"comparison": f"{left}-{right}", "role": "primary" if number == 0 else "secondary",
                            "delta": float(boot["point_subset_deltas"][number, 0]),
                            "ci95_low": low, "ci95_high": high, "se": float(draws.std(ddof=1))})
    report = {
        "study_id": plan["study_id"], "status_of_inference": plan["status_of_inference"],
        "estimand": plan["analysis"]["estimand"], "k": k, "problems": len(ids),
        "positive_labels": int(labels.sum()), "selected_alpha_B": lock["selected_alpha_B"],
        "selection_reason": lock["selection_reason"], "metrics": metrics, "comparisons": comparisons,
        "bootstrap": {"attempted": boot["attempted"], "valid": boot["valid"], "skipped": boot["skipped"],
                      "key": [10, plan["analysis"]["bootstrap_analysis_no"]], "global_seed": base["global_seed"]},
        "lock_sha256": sha256(LOCK_PATH), "plan_sha256": sha256(PLAN_PATH), "config_sha256": config_hash,
        "generated_at_utc": now(),
        "note": "기존 V1.4의 '두 K8 묶음 평균 AUROC'와 다른 추정량(첫 K8)이다. V1.4 D-C 결과를 대체하지 않는다.",
    }
    json_write(ANALYSIS_DIR / "analysis.json", report)
    (ANALYSIS_DIR / "report.md").write_text(render_report(report), encoding="utf-8", newline="\n")
    print(render_report(report), flush=True)
    return report


def render_report(report: dict) -> str:
    names = {"A": "A 무잡음 T=0.5", "B": f"B 원형 Uniform α={report['selected_alpha_B']}",
             "C": "C Gaussian", "D": "D GUE", "E": "E 대조군"}
    lines = [
        "# A·B 보완 결과 (첫 K8, 사후 보완 비교)", "",
        f"문항 {report['problems']}개, 오류 라벨 {report['positive_labels']}개, 조건당 응답 {report['k']}개.",
        f"B의 α는 개발 50문항에서 선택({report['selection_reason']}). C·D·E는 기존 응답 k=0..7 재사용.", "",
        "| 조건 | AUROC | AUPRC | 다수결 정확도 | INVALID | 잘림 | 평균 고유 답 수 | FA | Hit | Sel |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for condition in ("A", "B", "C", "D", "E"):
        m = report["metrics"][condition]
        lines.append(f"| {names[condition]} | {m['auroc']:.4f} | {m['auprc']:.4f} | {m['maj_acc']:.4f} | "
                     f"{m['invalid']:.4f} | {m['truncated']:.4f} | {m['mean_unique8']:.3f} | "
                     f"{m['fa']:.4f} | {m['hit']:.4f} | {m['sel']:.4f} |")
    lines += ["", "| 비교 | 구분 | ΔAUROC | 95% CI | SE |", "| --- | --- | ---: | --- | ---: |"]
    for item in report["comparisons"]:
        role = "주 비교" if item["role"] == "primary" else "보조"
        lines.append(f"| {item['comparison']} | {role} | {item['delta']:+.4f} | "
                     f"[{item['ci95_low']:+.4f}, {item['ci95_high']:+.4f}] | {item['se']:.4f} |")
    boot = report["bootstrap"]
    lines += ["", f"부트스트랩: 시도 {boot['attempted']}, 유효 {boot['valid']}, 제외 {boot['skipped']} "
                  "(문항 쌍체 재표집, percentile 95% CI).",
              "", report["note"],
              "CI가 0을 포함하면 우열 미확정이며 동등하다는 뜻이 아니다. 원논문 수치의 재현이 아니다.", ""]
    return "\n".join(lines)


STAGES = {"preflight": stage_preflight, "smoke": stage_smoke, "dev": stage_dev, "select": stage_select,
          "test": stage_test, "analyze": stage_analyze}
CHAINS = {"prepare": ("preflight", "smoke", "dev", "select"), "final": ("test", "analyze")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=[*STAGES, *CHAINS])
    parser.add_argument("--condition", choices=["A", "B"],
                        help="with the test stage only: generate just this condition (for a second machine)")
    args = parser.parse_args()
    if args.condition and args.stage != "test":
        parser.error("--condition can only be used with the test stage")
    plan = load_plan()
    base, config_hash = load_base(plan)
    for stage in CHAINS.get(args.stage, (args.stage,)):
        if stage == "smoke" and args.stage in CHAINS and not plan["smoke"].get("required", True):
            print("=== follow-up stage: smoke skipped (waived in plan.json) ===", flush=True)
            continue
        print(f"=== follow-up stage: {stage} ({now()}) ===", flush=True)
        if stage == "test":
            stage_test(plan, base, config_hash, only=args.condition)
        else:
            STAGES[stage](plan, base, config_hash)


if __name__ == "__main__":
    main()
