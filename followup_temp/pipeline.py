"""Follow-up 2: temperature-only baseline A' against freshly generated Gaussian C'.

Design: reports/온도기준선_실험_인계서.md.  The existing runner, V1.4 config, LOCK,
``followup_ab`` and their outputs are not modified.  New files go under
``outputs/followup_temp/``; completed V1.4 runs are read from
``outputs/followup_temp/reuse/`` after their SHA-256 values are checked against
``followup_temp/plan.json``.

Stages (run from the repository root, Python 3.12):

    python -m followup_temp.pipeline preflight        # CPU: plan, data, reused files
    python -m followup_temp.pipeline smoke            # GPU: 10 dev problems, rerun identity
    python -m followup_temp.pipeline dev              # GPU: A(T) grid on 200 dev problems
    python -m followup_temp.pipeline dev --with-c     # GPU: optional dev C'
    python -m followup_temp.pipeline dev --edge       # GPU: T=1.2, only if T_best is the top
    python -m followup_temp.pipeline select           # CPU: T_best, forecast, LOCK
    python -m followup_temp.pipeline test             # GPU: A' and C' on 1,319 test problems
    python -m followup_temp.pipeline test --with-a05  # GPU: optional test A(0.5)
    python -m followup_temp.pipeline analyze          # CPU: all analyses and result files

The test stage starts only after LOCK.json has been copied to
``docs/results/followup_temp/data/``, committed and pushed.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from followup_ab.pipeline import problem_rows, seconds_per_problem
from scripts.run_experiment import _layer_scales, _uniforms, git_head, json_write, run_id, sha256
from src.bank import build_bank, load_bank
from src.config import config_sha256, load_config, verify_data_source
from src.extract import INVALID, extract_lenient, extract_main, is_correct
from src.prompt import load_messages, render_prompt
from src.result_io import load_completed, summarize_run
from src.score import answer_entropy, flip_fraction, majority
from src.select_alpha import accept_edge, selection_decision


ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = ROOT / "followup_temp" / "plan.json"
OUT = ROOT / "outputs" / "followup_temp"
REUSE = OUT / "reuse"
SAMPLES = OUT / "outputs" / "samples"
MANIFESTS = OUT / "outputs" / "manifests"
SMOKE_PATH = OUT / "smoke.json"
SELECTION_PATH = OUT / "selection.json"
LOCK_PATH = OUT / "LOCK.json"
ANALYSIS_DIR = OUT / "analysis"
PUBLISHED_LOCK = ROOT / "docs" / "results" / "followup_temp" / "data" / "LOCK.json"
PREFIX = "fu2"
C_ALPHA_CONDITION = "C"

_MODEL = None


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_plan() -> dict:
    return json.loads(PLAN_PATH.read_text(encoding="utf-8"))


def load_base(plan: dict) -> tuple[dict, str]:
    """Load this study's config and require the fingerprint and precision written in the plan."""
    base = load_config(ROOT / plan["base_config"])
    analysis = yaml.safe_load((ROOT / base["stats"]["analysis_list"]).read_text(encoding="utf-8"))
    digest = config_sha256(base, analysis)
    if digest != plan["expected_config_sha256"]:
        raise RuntimeError("config differs from the fingerprint recorded in the plan")
    logits = base["model"].get("logits_dtype", base["model"]["dtype"])
    if (plan["precision"]["weights"] != base["model"]["dtype"] or plan["precision"]["logits"] != logits
            or plan["batch_rows"] != base["decode"]["batch_rows"] or plan["k"] % plan["batch_rows"]
            or plan["k"] != 2 * base["decode"]["k_main"]):
        raise RuntimeError("plan precision, batch rows or K disagree with the config")
    return base, digest


def require_filled_plan(plan: dict) -> None:
    """The draft leaves hardware values as <...>; they must be real before anything is recorded."""
    values = [plan["expected_config_sha256"], *plan["hardware"].values()]
    if any("<" in str(value) for value in values):
        raise SystemExit("plan.json still has <...> placeholders (hardware.vram); fill them in first")


def temperature_of(base: dict, condition: str, value: float) -> tuple[float | None, float]:
    """Plan entries are [A, temperature] or [C, alpha]; C always samples at the base temperature."""
    if condition == "A":
        return None, float(value)
    if condition == C_ALPHA_CONDITION:
        return float(value), float(base["decode"]["sample_temperature"])
    raise ValueError("only A (temperature) and C (Gaussian alpha) are part of this study")


def c_alpha(plan: dict) -> float:
    return float(plan["test"]["new_conditions"][1][1])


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


def compare_rows(new: dict[str, list[dict]], old: dict[str, list[dict]], ids: list[str]) -> dict:
    """Token-level and answer-level agreement between two runs of the same rows."""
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


def run_spec(plan: dict, split: str, condition: str, alpha: float | None, temperature: float) -> dict:
    return {"split": split, "condition": condition, "alpha": None if alpha is None else float(alpha),
            "temperature": float(temperature), "basis": None if condition == "A" else "B0",
            "seed_set": int(plan["seed_set"]), "n_rows": int(plan["k"]), "id_version": 2}


def run_name(plan: dict, label: str, split: str, condition: str, alpha: float | None, temperature: float) -> str:
    return f"{PREFIX}_{label}_{run_id(run_spec(plan, split, condition, alpha, temperature))}"


def manifest_or_none(name: str) -> dict | None:
    path = MANIFESTS / f"{name}.json"
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return manifest if manifest.get("status") == "complete" else None


def completed_manifest(name: str) -> dict:
    manifest = manifest_or_none(name)
    if manifest is None:
        raise FileNotFoundError(f"run is missing or not complete: {name}")
    return manifest


def fp32_logits_head(linear, chunk_rows: int = 16384):
    """Replace a low-precision output layer by float32 logits computed from the same weight object.

    bfloat16 logits near 16 are spaced 0.125 apart, which merges token probabilities at T=0.5.
    The hidden state and the weight rows are upcast in chunks, so no float32 copy of the full
    matrix is kept.
    """
    import torch

    if linear.bias is not None:
        raise ValueError("the output layer is expected to have no bias")

    class Fp32LogitsHead(torch.nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.weight = weight

        def forward(self, hidden):
            x = hidden.to(torch.float32)
            return torch.cat([x @ self.weight[start:start + chunk_rows].to(torch.float32).T
                              for start in range(0, self.weight.shape[0], chunk_rows)], dim=-1)

    return Fp32LogitsHead(linear.weight)


def _model(base: dict):
    """Load the pinned model in the configured precision (src.model accepts float32 only)."""
    global _MODEL
    if _MODEL is None:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        from transformers import AutoModelForCausalLM
        from src.model import load_pinned_tokenizer

        weights = base["model"]["dtype"]
        logits = base["model"].get("logits_dtype", weights)
        if weights not in ("float32", "bfloat16") or logits != "float32":
            raise ValueError("supported precision: float32 or bfloat16 weights with float32 logits")
        if base["model"]["attn_implementation"] != "eager" or not base["model"]["revision"]:
            raise ValueError("eager attention and a pinned revision are required")
        if not torch.cuda.is_available():
            raise RuntimeError("this experiment requires a CUDA GPU")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        tokenizer = load_pinned_tokenizer(base)
        model = AutoModelForCausalLM.from_pretrained(
            base["model"]["id"], revision=base["model"]["revision"],
            torch_dtype=getattr(torch, weights), attn_implementation="eager",
        ).to("cuda")
        model.eval()
        for name, expected in base["model"]["expect"].items():
            if getattr(model.config, name) != expected:
                raise ValueError(f"unexpected model {name}: {getattr(model.config, name)}")
        if weights != "float32":
            model.lm_head = fp32_logits_head(model.lm_head)
        _MODEL = (model, tokenizer)
    return _MODEL


def generate(plan: dict, base: dict, config_hash: str, *, label: str, split: str, rows: list[dict],
             condition: str, alpha: float | None, temperature: float) -> dict:
    """Run one condition with 16 responses per problem in fixed row batches; resumable per problem."""
    if condition not in ("A", C_ALPHA_CONDITION) or (condition == "A") != (alpha is None):
        raise ValueError("only A (no alpha) and Gaussian C (with alpha) are supported")
    run = run_spec(plan, split, condition, alpha, temperature)
    name = f"{PREFIX}_{label}_{run_id(run)}"
    k = run["n_rows"]
    batch = int(base["decode"]["batch_rows"])
    ids = [row["id"] for row in rows]
    sample_dir = SAMPLES / name
    final_path = SAMPLES / f"{name}.jsonl"
    manifest_path = MANIFESTS / f"{name}.json"
    fewshot = ROOT / base["prompt"]["fewshot_file"]
    system = ROOT / base["prompt"]["system_file"]
    rho_path = ROOT / base["noise"]["rho_file"] if condition != "A" else None

    bank = bank_file = None
    if condition != "A":
        bank_file, bank_manifest = build_bank(OUT / "banks" / label, ids, base, condition=condition,
                                              split=split, seed_set=run["seed_set"], row_start=0, n_rows=k)
        bank = load_bank(bank_file, bank_manifest, ids, row_start=0, n_rows=k)
    scales = _layer_scales(base, condition, run["alpha"])
    precision = {"weights": base["model"]["dtype"],
                 "logits": base["model"].get("logits_dtype", base["model"]["dtype"]), "batch_rows": batch}

    identity = {
        "plan_sha256": sha256(PLAN_PATH), "config_sha256": config_hash,
        "ids_sha256": hashlib.sha256("\n".join(ids).encode("ascii")).hexdigest(),
        "bank_sha256": sha256(bank_file) if bank_file else None,
        "rho_sha256": sha256(rho_path) if rho_path else None,
        "fewshot_sha256": sha256(fewshot), "system_sha256": sha256(system), "precision": precision,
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
    environment = execution_environment(model, tokenizer)
    manifest.setdefault("execution_invocations", []).append({
        "observed_at_utc": now(), "environment": environment,
        "pipeline_sha256": sha256(Path(__file__).resolve()), "git_head": git_head(),
        "existing_problem_files": len(list(sample_dir.glob("*.json"))),
    })
    manifest.update({"gpu_name": environment["gpu_name"], "gpu_total_memory": environment["gpu_total_memory"]})
    json_write(manifest_path, manifest)
    weight_dtype = next(model.model.parameters()).dtype
    torch.cuda.reset_peak_memory_stats()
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
            result = []
            for start in range(0, k, batch):
                # Noise is cast to the weight dtype: bf16 activation + float32 noise would be
                # promoted to float32 and fail at the next projection.
                noise_base = (torch.from_numpy(np.array(bank[bank_row][start:start + batch], copy=True))
                              .to("cuda", dtype=weight_dtype) if bank is not None else None)
                tokens, lengths, finishes = decode(
                    model, prompt_ids, n_rows=batch, temperature=run["temperature"],
                    uniforms=_uniforms(base, {**run, "row_start": start, "n_rows": batch}, row["id"]),
                    max_new_tokens=base["decode"]["max_new_tokens"],
                    eos_token_ids=base["decode"]["eos_token_ids"],
                    noise_hook=hook, noise_base=noise_base,
                )
                for index in range(batch):
                    raw_tokens = tokens[index, :lengths[index]].tolist()
                    if finishes[index] == "eos":
                        raw_tokens = raw_tokens[:-1]
                    text = tokenizer.decode(raw_tokens, skip_special_tokens=True)
                    answer = extract_main(text)
                    result.append({
                        "id": row["id"], "k": start + index,
                        "subset": (start + index) // base["decode"]["k_main"],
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
            "gpu_max_memory_bytes": max(torch.cuda.max_memory_allocated(),
                                        manifest.get("gpu_max_memory_bytes") or 0),
            "hook_calls": hook.calls,
        })
        json_write(manifest_path, manifest)
        print(f"{name}: {completed} problems, {manifest['sample_count']} responses", flush=True)
    finally:
        hook.remove()
    return manifest


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def stage_preflight(plan: dict, base: dict, config_hash: str) -> None:
    require_filled_plan(plan)
    verify_data_source(base, ROOT)
    dev_ids = [row["id"] for row in problem_rows(plan["dev"]["split"], base)]
    test_ids = [row["id"] for row in problem_rows("test", base)]
    if len(test_ids) != plan["test"]["n"] or len(dev_ids) != plan["dev"]["first_n"]:
        raise RuntimeError("split sizes differ from the plan")
    for key in plan["reuse"]:
        grouped = reuse_run(plan, key, test_ids if key.startswith("test_") else dev_ids)
        print(f"preflight: reused {key} verified ({len(grouped)} problems)", flush=True)
    status = _git("status", "--porcelain")
    print(json.dumps({"preflight": "ok", "config_sha256": config_hash, "git_head": git_head(),
                      "git_clean": status.returncode == 0 and not status.stdout.strip(),
                      "plan_sha256": sha256(PLAN_PATH), "python": sys.version.split()[0]}), flush=True)


def stage_smoke(plan: dict, base: dict, config_hash: str) -> dict:
    """Generate 10 dev problems for A(0.5) and C, then regenerate the first 2 and require identical tokens."""
    require_filled_plan(plan)
    spec = plan["smoke"]
    all_rows = problem_rows(spec["split"], base)
    all_ids = [row["id"] for row in all_rows]
    rows = all_rows[:spec["first_n"]]
    ids = [row["id"] for row in rows]
    again_rows = rows[:spec["rerun_first_n"]]
    again_ids = ids[:spec["rerun_first_n"]]
    report = {"study_id": plan["study_id"], "plan_sha256": sha256(PLAN_PATH), "problem_ids": ids,
              "rerun_problem_ids": again_ids, "conditions": {}}
    for condition, value in spec["conditions"]:
        alpha, temperature = temperature_of(base, condition, value)
        first = generate(plan, base, config_hash, label=f"smoke{spec['first_n']}", split=spec["split"],
                         rows=rows, condition=condition, alpha=alpha, temperature=temperature)
        second = generate(plan, base, config_hash, label=f"smoke_rerun{spec['rerun_first_n']}",
                          split=spec["split"], rows=again_rows, condition=condition, alpha=alpha,
                          temperature=temperature)
        fresh = load_completed(OUT, first, ids)
        rerun = compare_rows(load_completed(OUT, second, again_ids), {key: fresh[key] for key in again_ids},
                             again_ids)
        previous = reuse_run(plan, "dev_select_A" if condition == "A" else "dev_select_C", all_ids)
        report["conditions"][condition] = {
            "run_id": first["run_id"], "rerun_run_id": second["run_id"], "rerun": rerun,
            "vs_v14_rows_0_15_report_only": compare_rows(fresh, previous, ids),
            "seconds_per_problem": seconds_per_problem(first),
            "gpu_max_memory_bytes": first.get("gpu_max_memory_bytes"), "hook_calls": first.get("hook_calls"),
            "gpu_name": first.get("gpu_name"), "gpu_total_memory": first.get("gpu_total_memory"),
        }
    report["passed"] = all(item["rerun"]["token_agreement"] == 1.0 for item in report["conditions"].values())
    report["precision"] = plan["precision"]
    report["batch_rows"] = plan["batch_rows"]
    report["completed_at_utc"] = now()
    json_write(SMOKE_PATH, report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not report["passed"]:
        raise SystemExit("smoke check failed: regenerating the same rows gave different tokens; "
                         "do not continue before the cause is understood")
    return report


def require_smoke(plan: dict) -> dict:
    if not SMOKE_PATH.is_file():
        raise SystemExit("run the smoke stage first")
    report = json.loads(SMOKE_PATH.read_text(encoding="utf-8"))
    if report.get("passed") is not True or report.get("plan_sha256") != sha256(PLAN_PATH):
        raise SystemExit("the smoke check did not pass for the current plan")
    return report


def dev_context(plan: dict, base: dict) -> dict:
    rows = problem_rows(plan["dev"]["split"], base)[:plan["dev"]["first_n"]]
    ids = [row["id"] for row in rows]
    return {"rows": rows, "ids": ids, "gold": {row["id"]: row["gold_number"] for row in rows},
            "greedy": reuse_run(plan, "dev_select_greedy", ids)}


def dev_row(plan: dict, context: dict, condition: str, alpha: float | None, temperature: float) -> dict | None:
    """One development summary row (the selection magnitude is the temperature), or None if not run."""
    manifest = manifest_or_none(run_name(plan, "dev", plan["dev"]["split"], condition, alpha, temperature))
    if manifest is None:
        return None
    summary, labels, scores = summarize_run(load_completed(OUT, manifest, context["ids"]),
                                            context["greedy"], context["gold"])
    if not summary["label_classes_complete"]:
        raise SystemExit("selection unavailable: the development labels contain only one class")
    return {"alpha": float(temperature), "temperature": float(temperature), "condition": condition,
            "status": "complete", "run_id": manifest["run_id"], **summary,
            "seconds_per_problem": seconds_per_problem(manifest), "_labels": labels, "_scores": scores,
            "_manifest": manifest}


def public(row: dict) -> dict:
    return {key: value for key, value in row.items() if not key.startswith("_")}


def choose_temperature(candidates: list[dict], baseline: dict, selection: dict,
                       edge_row: dict | None = None) -> dict:
    """V1.4 selection rule with the temperature as magnitude, plus the single upper-edge check."""
    decision = selection_decision(candidates, baseline, selection)
    chosen = decision["selected_alpha"]
    result = {"grid_choice": chosen, "t_best": chosen, "reason": decision["reason"],
              "feasible_count": decision["feasible_count"], "needs_edge": False, "edge": None}
    if chosen == max(float(row["alpha"]) for row in candidates):
        if edge_row is None:
            result["needs_edge"] = True
        else:
            accepted = accept_edge(decision["selected_metrics"], edge_row,
                                   baseline_accuracy=baseline["maj_acc"], baseline_invalid=baseline["invalid"],
                                   max_accuracy_drop=selection["max_acc_drop"],
                                   max_invalid_increase=selection["max_invalid_increase"],
                                   minimum_gain=selection["edge_min_gain"])
            result["edge"] = {"temperature": float(edge_row["alpha"]), "accepted": bool(accepted)}
            if accepted:
                result["t_best"] = float(edge_row["alpha"])
    return result


def dev_selection(plan: dict, base: dict) -> dict:
    """Summaries of every completed development run and the resulting temperature choice."""
    context = dev_context(plan, base)
    split = plan["dev"]["split"]
    grid = [float(value) for value in plan["dev"]["temperature_grid"]]
    candidates = [dev_row(plan, context, "A", None, value) for value in grid]
    missing = [value for value, row in zip(grid, candidates) if row is None]
    if missing:
        raise SystemExit(f"development runs are not complete for T = {missing}")
    base_condition, base_t = plan["selection"]["baseline"]
    baseline_row = next(row for row in candidates if row["alpha"] == float(base_t))
    baseline = {"condition": base_condition, "split": split, "status": "complete",
                "run_id": baseline_row["run_id"], "maj_acc": baseline_row["maj_acc"],
                "invalid": baseline_row["invalid"]}
    edge_row = dev_row(plan, context, "A", None, float(plan["dev"]["upper_edge_extra"]))
    choice = choose_temperature([public(row) for row in candidates], baseline, plan["selection"],
                                public(edge_row) if edge_row else None)
    if edge_row is not None and choice["edge"] is None:
        raise RuntimeError("an upper-edge run exists although the grid choice is not the top of the grid")
    alpha, c_t = temperature_of(base, C_ALPHA_CONDITION, c_alpha(plan))
    return {"context": context, "candidates": candidates, "baseline": baseline, "edge_row": edge_row,
            "choice": choice, "c_row": dev_row(plan, context, C_ALPHA_CONDITION, alpha, c_t)}


def stage_dev(plan: dict, base: dict, config_hash: str, *, edge: bool = False, with_c: bool = False) -> None:
    require_filled_plan(plan)
    require_smoke(plan)
    if LOCK_PATH.exists():
        print("dev: LOCK already exists; development runs are only verified, not extended", flush=True)
    rows = problem_rows(plan["dev"]["split"], base)[:plan["dev"]["first_n"]]
    common = {"label": "dev", "split": plan["dev"]["split"], "rows": rows}
    if edge:
        if not dev_selection(plan, base)["choice"]["grid_choice"] == max(plan["dev"]["temperature_grid"]):
            raise SystemExit("the upper-edge run is allowed only when the grid choice is the top of the grid")
        generate(plan, base, config_hash, condition="A", alpha=None,
                 temperature=float(plan["dev"]["upper_edge_extra"]), **common)
    else:
        for value in plan["dev"]["temperature_grid"]:
            generate(plan, base, config_hash, condition="A", alpha=None, temperature=float(value), **common)
    if with_c:
        alpha, temperature = temperature_of(base, C_ALPHA_CONDITION, c_alpha(plan))
        generate(plan, base, config_hash, condition=C_ALPHA_CONDITION, alpha=alpha, temperature=temperature,
                 **common)


def bootstrap_mean_delta(labels, scores: dict, pair: tuple[str, str], *, repeats: int, analysis_no: int,
                         global_seed: int) -> dict:
    """Paired problem bootstrap of the mean-over-subsets AUROC difference (V1.4 estimand)."""
    from src.stats import shared_subset_bootstrap

    boot = shared_subset_bootstrap(labels, scores, [pair], repeats=repeats, analysis_no=analysis_no,
                                   global_seed=global_seed)
    per_subset = boot["subset_deltas"][boot["valid_mask"], 0, :]
    draws = per_subset.mean(axis=1)
    low, high = (float(value) for value in np.percentile(draws, [2.5, 97.5]))
    return {"comparison": f"{pair[0]}-{pair[1]}", "delta": float(boot["point_subset_deltas"][0].mean()),
            "ci95_low": low, "ci95_high": high, "se": float(draws.std(ddof=1)),
            "subset_deltas": [float(value) for value in boot["point_subset_deltas"][0]],
            "bootstrap": {"attempted": boot["attempted"], "valid": boot["valid"], "skipped": boot["skipped"],
                          "key": [10, analysis_no], "global_seed": global_seed},
            "_per_subset_draws": per_subset}


def stage_select(plan: dict, base: dict, config_hash: str) -> dict:
    """Choose T_best with the unchanged rule, forecast the test time and write the LOCK."""
    from src.stats import projection_details

    require_filled_plan(plan)
    smoke = require_smoke(plan)
    state = dev_selection(plan, base)
    choice = state["choice"]
    if choice["needs_edge"]:
        raise SystemExit("T_best is the top of the grid: run `dev --edge` once, then `select` again")
    t_best = choice["t_best"]
    rows = state["candidates"] + ([state["edge_row"]] if state["edge_row"] else [])
    best_row = next(row for row in rows if row["alpha"] == t_best)
    baseline = state["baseline"]
    selection_cfg = plan["selection"]
    table = []
    for row in rows:
        table.append({**public(row),
                      "feasible": bool(row["maj_acc"] >= baseline["maj_acc"] - selection_cfg["max_acc_drop"]
                                       and row["invalid"] <= baseline["invalid"] + selection_cfg["max_invalid_increase"]),
                      "upper_edge_run": row is state["edge_row"]})
    c_row = state["c_row"]
    seconds_c = c_row["seconds_per_problem"] if c_row else smoke["conditions"][C_ALPHA_CONDITION]["seconds_per_problem"]
    forecast_hours = plan["test"]["n"] * (best_row["seconds_per_problem"] + seconds_c) / 3600
    projection = None
    if c_row is not None:
        spec = plan["analysis"]["dev_projection"]
        boot = bootstrap_mean_delta(best_row["_labels"], {"Cprime": c_row["_scores"], "Ap": best_row["_scores"]},
                                    ("Cprime", "Ap"), repeats=plan["analysis"]["bootstrap_attempts"],
                                    analysis_no=spec["analysis_no"], global_seed=plan["analysis"]["global_seed"])
        details = projection_details(boot.pop("_per_subset_draws"), n_dev=len(state["context"]["ids"]),
                                     n_test=plan["test"]["n"], target_subsets=2)
        projection = {"dev_delta": boot["delta"], "dev_se": boot["se"], "bootstrap": boot["bootstrap"], **details,
                      "review_k32_before_test": bool(details["se"] is not None
                                                     and details["se"] > spec["se_review_threshold"])}
    manifest = best_row["_manifest"]
    hardware = {"gpu_name": manifest.get("gpu_name"), "gpu_total_memory": manifest.get("gpu_total_memory"),
                "gpu_max_memory_bytes_dev": max(row["_manifest"].get("gpu_max_memory_bytes") or 0 for row in rows)}
    candidates_public = [public(row) for row in rows]
    selection = {
        "study_id": plan["study_id"], "t_best": t_best, "choice": choice, "rule": selection_cfg,
        "baseline_fresh_A": baseline, "candidates": table,
        "dev_Cprime": public(c_row) if c_row else None, "dev_projection": projection,
        "development_problem_ids": state["context"]["ids"],
        "seconds_per_problem": {"Ap_at_t_best": best_row["seconds_per_problem"], "Cprime": seconds_c,
                                "Cprime_source": "dev" if c_row else "smoke"},
        "test_forecast_hours": forecast_hours, "forecast_gate_hours": plan["forecast_gate_hours"],
        "hardware": hardware, "precision": plan["precision"], "batch_rows": plan["batch_rows"],
        "python": sys.version.split()[0],
        "note": "dev 오답 라벨이 적어 dev AUROC의 표준오차가 크다. T_best가 실제 최적이라는 보장은 없다. "
                "예상 시간은 dev 실측 기반이며 뱅크 생성·모델 로딩·분석 시간은 제외.",
    }
    lock = {
        "study_id": plan["study_id"], "t_best": t_best, "selection_reason": choice["reason"],
        "edge": choice["edge"], "plan_sha256": sha256(PLAN_PATH), "config_sha256": config_hash,
        "pipeline_sha256": sha256(Path(__file__).resolve()), "git_head": git_head(),
        "precision": plan["precision"], "batch_rows": plan["batch_rows"], "hardware": hardware,
        "reuse": plan["reuse"], "analysis": plan["analysis"],
        "test_forecast_hours": forecast_hours, "dev_projected_test_se": projection["se"] if projection else None,
        "candidates_sha256": hashlib.sha256(
            json.dumps(candidates_public, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest(),
    }
    if LOCK_PATH.exists():
        previous = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        if any(previous.get(key) != value for key, value in lock.items() if key != "git_head"):
            raise RuntimeError("an existing LOCK disagrees with this selection; nothing was changed")
        print("select: existing LOCK matches this selection", flush=True)
    else:
        json_write(SELECTION_PATH, selection)
        json_write(LOCK_PATH, {**lock, "locked_at_utc": now()})
    print(json.dumps({"t_best": t_best, "reason": choice["reason"], "edge": choice["edge"],
                      "test_forecast_hours": round(forecast_hours, 2),
                      "forecast_gate_hours": plan["forecast_gate_hours"],
                      "dev_projected_test_se": lock["dev_projected_test_se"]}, ensure_ascii=False), flush=True)
    if forecast_hours > plan["forecast_gate_hours"]:
        print("주의: 예상 시험 시간이 기준을 넘습니다. test 전에 부록 B(다른 GPU) 전환을 검토하세요.", flush=True)
    if projection and projection["review_k32_before_test"]:
        print("주의: 투영 SE가 기준을 넘습니다. test 전에 강화안(K32) 여부를 정하세요.", flush=True)
    print(f"다음: LOCK.json·selection.json·plan.json을 {PUBLISHED_LOCK.parent.relative_to(ROOT).as_posix()}/ 에 "
          "복사해 commit·push한 뒤 test를 시작하세요.", flush=True)
    return lock


def require_lock(plan: dict, base: dict) -> dict:
    """The selection is frozen and the plan is unchanged since then."""
    verify_data_source(base, ROOT)
    if not LOCK_PATH.is_file():
        raise SystemExit("test is sealed: run the select stage first")
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    if lock.get("plan_sha256") != sha256(PLAN_PATH) or lock.get("study_id") != plan["study_id"]:
        raise SystemExit("test is sealed: the plan changed after the LOCK")
    return lock


def require_published_lock() -> None:
    """The LOCK must be committed at the tracked path and pushed before any test problem is generated."""
    if not PUBLISHED_LOCK.is_file() or PUBLISHED_LOCK.read_bytes() != LOCK_PATH.read_bytes():
        raise SystemExit("test is sealed: copy LOCK.json to docs/results/followup_temp/data/ first")
    relative = PUBLISHED_LOCK.relative_to(ROOT).as_posix()
    tracked = _git("ls-files", "--error-unmatch", "--", relative)
    dirty = _git("status", "--porcelain", "--", relative)
    if tracked.returncode or dirty.returncode or dirty.stdout.strip():
        raise SystemExit("test is sealed: the published LOCK.json is not committed")
    head, upstream = _git("rev-parse", "HEAD"), _git("rev-parse", "@{u}")
    if head.returncode or upstream.returncode or head.stdout.strip() != upstream.stdout.strip():
        raise SystemExit("test is sealed: the commit with the LOCK has not been pushed (HEAD != upstream)")


def test_conditions(plan: dict, base: dict, lock: dict) -> dict[str, tuple[str, float | None, float]]:
    alpha, c_t = temperature_of(base, C_ALPHA_CONDITION, c_alpha(plan))
    _, a05_t = temperature_of(base, "A", plan["test"]["optional_conditions"][0][1])
    return {"Ap": ("A", None, float(lock["t_best"])), "Cprime": (C_ALPHA_CONDITION, alpha, c_t),
            "A05": ("A", None, a05_t)}


def stage_test(plan: dict, base: dict, config_hash: str, *, with_a05: bool = False) -> None:
    lock = require_lock(plan, base)
    require_published_lock()
    rows = problem_rows("test", base)
    conditions = test_conditions(plan, base, lock)
    for key in ("Ap", "Cprime", "A05"):
        if key == "A05" and not with_a05:
            continue
        condition, alpha, temperature = conditions[key]
        generate(plan, base, config_hash, label="test", split="test", rows=rows,
                 condition=condition, alpha=alpha, temperature=temperature)


def answers_of(grouped: dict, ids: list[str]) -> list[list[str]]:
    return [[item["answer"] for item in grouped[problem_id]] for problem_id in ids]


def entropy_scores(answers: list[list[str]], *, group: int = 8, invalid: str = "singleton") -> np.ndarray:
    return np.asarray([[answer_entropy(row[start:start + group], invalid=invalid)
                        for start in range(0, len(row), group)] for row in answers])


def flip_strength(answers: list[list[str]], greedy_answers: list[str]) -> float:
    """Label-free strength F: share of responses whose answer differs from the greedy answer."""
    return float(np.mean([flip_fraction(row, greedy) for row, greedy in zip(answers, greedy_answers)]))


def stage_analyze(plan: dict, base: dict, config_hash: str) -> dict:
    from sklearn.metrics import average_precision_score
    from src.stats import false_alarm_interpolate, mean_auroc, verdict

    lock = require_lock(plan, base)
    rows = problem_rows("test", base)
    ids = [row["id"] for row in rows]
    gold = {row["id"]: row["gold_number"] for row in rows}
    greedy = reuse_run(plan, "test_greedy", ids)
    greedy_answers = [greedy[problem_id][0]["answer"] for problem_id in ids]
    spec = plan["analysis"]
    delta = spec["practical_delta"]
    repeats, seed = spec["bootstrap_attempts"], spec["global_seed"]

    grouped, run_ids = {}, {}
    for key, (condition, alpha, temperature) in test_conditions(plan, base, lock).items():
        manifest = manifest_or_none(run_name(plan, "test", "test", condition, alpha, temperature))
        if manifest is None:
            if key != "A05":
                raise SystemExit(f"test run is not complete: {key}")
            continue
        grouped[key] = load_completed(OUT, manifest, ids)
        run_ids[key] = manifest["run_id"]
    grouped["C_v14"] = reuse_run(plan, "test_C", ids)
    run_ids["C_v14"] = plan["reuse"]["test_C"]["run_id"]

    labels, metrics, scores, answers = None, {}, {}, {}
    for key, items in grouped.items():
        summary, y, score = summarize_run(items, greedy, gold)
        if not summary["label_classes_complete"] or score.shape != (len(ids), 2):
            raise RuntimeError(f"{key}: unexpected labels or score shape")
        if labels is None:
            labels = y
        elif not np.array_equal(labels, y):
            raise RuntimeError("conditions do not share the same greedy labels")
        answers[key] = answers_of(items, ids)
        summary["auprc"] = float(np.mean([average_precision_score(y, score[:, j]) for j in range(2)]))
        summary["strength_F"] = flip_strength(answers[key], greedy_answers)
        summary["k_curve"] = {str(size): mean_auroc(y, entropy_scores(answers[key], group=size))
                              for size in (2, 4, 8, 16)}
        summary["auroc_invalid_drop"] = mean_auroc(y, entropy_scores(answers[key], invalid="drop"))
        summary["auroc_invalid_merge"] = mean_auroc(y, entropy_scores(answers[key], invalid="merge"))
        summary["auroc_first_k8"] = mean_auroc(y, score[:, :1])
        metrics[key] = {**summary, "run_id": run_ids[key]}
        scores[key] = score

    def compare(left: str, right: str, analysis_no: int, role: str) -> dict:
        result = bootstrap_mean_delta(labels, {left: scores[left], right: scores[right]}, (left, right),
                                      repeats=repeats, analysis_no=analysis_no, global_seed=seed)
        result["role"] = role
        return result

    primary = compare(*spec["primary"], spec["primary_analysis_no"], "primary")
    first_k8 = primary.pop("_per_subset_draws")[:, 0]
    primary["verdict"] = verdict((primary["ci95_low"], primary["ci95_high"]), practical_delta=delta)
    primary["sensitivity"] = {
        "first_k8_only": {"delta": primary["subset_deltas"][0],
                          "ci95": [float(value) for value in np.percentile(first_k8, [2.5, 97.5])]},
        "invalid_drop": metrics["Cprime"]["auroc_invalid_drop"] - metrics["Ap"]["auroc_invalid_drop"],
        "invalid_merge": metrics["Cprime"]["auroc_invalid_merge"] - metrics["Ap"]["auroc_invalid_merge"],
    }
    bridge = compare(*spec["bridge"]["pair"], spec["bridge"]["analysis_no"], "bridge")
    bridge.pop("_per_subset_draws")
    bridge["within_practical_delta"] = bool(-delta < bridge["ci95_low"] and bridge["ci95_high"] < delta)
    comparisons = [primary, bridge]

    matched = None
    if "A05" in grouped and lock["t_best"] != test_conditions(plan, base, lock)["A05"][2]:
        for entry in spec["secondary"]:
            item = compare(*entry["pair"], entry["analysis_no"], "secondary")
            item.pop("_per_subset_draws")
            comparisons.append(item)
        f_low, f_c, f_high = (metrics[key]["strength_F"] for key in ("A05", "Cprime", "Ap"))
        matched = {"F_A05": f_low, "F_Cprime": f_c, "F_Ap": f_high, "applicable": bool(f_low < f_c < f_high)}
        if matched["applicable"]:
            from src.stats import shared_subset_bootstrap
            weight = (f_c - f_low) / (f_high - f_low)
            number = spec["matched_strength"]["analysis_no"]
            boot = shared_subset_bootstrap(labels, {key: scores[key] for key in ("Cprime", "A05", "Ap")},
                                           [("Cprime", "A05"), ("Cprime", "Ap")], repeats=repeats,
                                           analysis_no=number, global_seed=seed)
            draws = boot["subset_deltas"][boot["valid_mask"]].mean(axis=2)
            mixed = (1 - weight) * draws[:, 0] + weight * draws[:, 1]
            point = boot["point_subset_deltas"].mean(axis=1)
            matched.update({
                "weight_on_Ap": weight,
                "interpolated_temperature_auroc": (1 - weight) * metrics["A05"]["auroc"] + weight * metrics["Ap"]["auroc"],
                "delta_Cprime_minus_interpolated": float((1 - weight) * point[0] + weight * point[1]),
                "ci95": [float(value) for value in np.percentile(mixed, [2.5, 97.5])],
                "se": float(mixed.std(ddof=1)), "key": [10, number],
                "note": "보간 가중치는 전체 표본의 F로 한 번 정하고 bootstrap에서 다시 추정하지 않았다.",
            })

    dev_matched = None
    try:
        state = dev_selection(plan, base)
        if state["c_row"] is not None:
            curve = state["candidates"] + ([state["edge_row"]] if state["edge_row"] else [])
            fa = [row["fa"] for row in curve]
            target = state["c_row"]["fa"]
            dev_matched = {"Cprime_fa": target, "Cprime_hit": state["c_row"]["hit"],
                           "Cprime_auroc": state["c_row"]["auroc"],
                           "temperature_curve": [{"temperature": row["alpha"], "fa": row["fa"], "hit": row["hit"],
                                                  "auroc": row["auroc"]} for row in curve],
                           "within_curve": bool(min(fa) <= target <= max(fa))}
            if dev_matched["within_curve"]:
                dev_matched["temperature_hit_at_Cprime_fa"] = false_alarm_interpolate(
                    fa, [row["hit"] for row in curve], target)
                dev_matched["temperature_auroc_at_Cprime_fa"] = false_alarm_interpolate(
                    fa, [row["auroc"] for row in curve], target)
    except SystemExit as error:
        dev_matched = {"unavailable": str(error)}

    report = {
        "study_id": plan["study_id"], "status_of_inference": plan["status_of_inference"],
        "estimand": spec["estimand"], "k": plan["k"], "problems": len(ids), "positive_labels": int(labels.sum()),
        "t_best": lock["t_best"], "c_alpha": c_alpha(plan), "practical_delta": delta,
        "precision": lock["precision"], "batch_rows": lock["batch_rows"], "hardware": lock["hardware"],
        "metrics": metrics, "comparisons": comparisons, "matched_strength": matched,
        "dev_matched_false_alarm": dev_matched,
        "lock_sha256": sha256(LOCK_PATH), "plan_sha256": sha256(PLAN_PATH), "config_sha256": config_hash,
        "python": sys.version.split()[0], "generated_at_utc": now(),
    }
    json_write(ANALYSIS_DIR / "analysis.json", report)
    text = render_report(report)
    (ANALYSIS_DIR / "report.md").write_text(text, encoding="utf-8", newline="\n")
    write_tables(report, ids, labels, scores, answers)
    print(text, flush=True)
    return report


def write_tables(report: dict, ids: list[str], labels, scores: dict, answers: dict) -> None:
    fields = ["problems", "responses", "auroc", "auprc", "maj_acc", "invalid", "truncated", "mean_unique8",
              "fa", "hit", "sel", "strength_F", "auroc_first_k8", "auroc_invalid_drop", "auroc_invalid_merge"]
    with (ANALYSIS_DIR / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["condition", *fields, "auroc_k2", "auroc_k4", "auroc_k8", "auroc_k16", "run_id"])
        for key, item in report["metrics"].items():
            writer.writerow([key, *(item[name] for name in fields),
                             *(item["k_curve"][size] for size in ("2", "4", "8", "16")), item["run_id"]])
    with (ANALYSIS_DIR / "comparisons.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["comparison", "role", "delta", "ci95_low", "ci95_high", "se", "verdict", "rng_key"])
        for item in report["comparisons"]:
            writer.writerow([item["comparison"], item["role"], item["delta"], item["ci95_low"], item["ci95_high"],
                             item["se"], item.get("verdict", ""), "-".join(str(v) for v in item["bootstrap"]["key"])])
    with (ANALYSIS_DIR / "per_problem_scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        keys = list(scores)
        writer.writerow(["id", "label", *(f"{key}_{name}" for key in keys
                                           for name in ("entropy_rows0_7", "entropy_rows8_15", "majority16"))])
        for index, problem_id in enumerate(ids):
            writer.writerow([problem_id, int(labels[index]),
                             *(value for key in keys for value in (scores[key][index, 0], scores[key][index, 1],
                                                                   majority(answers[key][index])))])


VERDICT_TEXT = {
    1: "노이즈가 실질적으로 낫다 (CI 전체 ≥ +δ). PR4 확인.",
    2: "노이즈가 낫지만 차이는 δ보다 작다 (0 < CI < δ). PR4 확인, 크기는 작음.",
    3: "노이즈가 낫다 (CI 하한 > 0, 상한은 δ 이상). PR4 확인.",
    4: "온도가 실질적으로 낫다 (CI 전체 ≤ −δ). PR4 틀림.",
    5: "온도가 낫지만 차이는 δ보다 작다. PR4 틀림.",
    6: "온도가 낫다 (CI 상한 < 0, 하한은 −δ 이하). PR4 틀림.",
    7: "±δ 안에서 동등 (CI가 0을 포함하고 ±δ 안). PR4 틀림: 온도만 맞춰도 노이즈만큼 탐지한다.",
    8: "결론 불가. 상한·하한만 보고한다.",
}


def render_report(report: dict) -> str:
    names = {"Ap": f"A′ 온도만 T={report['t_best']}", "Cprime": f"C′ Gaussian α={report['c_alpha']}",
             "A05": "A(0.5) 온도 0.5", "C_v14": "C (V1.4, float32·A5000)"}
    precision = report["precision"]
    lines = [
        "# 온도 기준선(A′) 실험 결과", "",
        f"문항 {report['problems']}개, 오류 라벨 {report['positive_labels']}개, 조건당 응답 {report['k']}개 "
        "(8개씩 두 묶음 AUROC의 평균).",
        f"정밀도: 가중치 {precision['weights']}, 로짓 {precision['logits']}, {report['batch_rows']}행 배치. "
        f"GPU: {report['hardware'].get('gpu_name')}.", "",
        "| 조건 | AUROC | AUPRC | 다수결 정확도 | INVALID | 잘림 | 평균 고유 답 수 | FA | Hit | Sel | 세기 F |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in ("Ap", "Cprime", "A05", "C_v14"):
        if key not in report["metrics"]:
            continue
        m = report["metrics"][key]
        lines.append(f"| {names[key]} | {m['auroc']:.4f} | {m['auprc']:.4f} | {m['maj_acc']:.4f} | "
                     f"{m['invalid']:.4f} | {m['truncated']:.4f} | {m['mean_unique8']:.3f} | "
                     f"{m['fa']:.4f} | {m['hit']:.4f} | {m['sel']:.4f} | {m['strength_F']:.4f} |")
    roles = {"primary": "주 비교(확증)", "bridge": "다리 측정", "secondary": "기술"}
    lines += ["", "| 비교 | 구분 | ΔAUROC | 95% CI | SE | 판정 | RNG 키 |", "| --- | --- | ---: | --- | ---: | ---: | --- |"]
    for item in report["comparisons"]:
        lines.append(f"| {item['comparison']} | {roles[item['role']]} | {item['delta']:+.4f} | "
                     f"[{item['ci95_low']:+.4f}, {item['ci95_high']:+.4f}] | {item['se']:.4f} | "
                     f"{item.get('verdict', '—')} | {tuple(item['bootstrap']['key'])} |")
    primary, bridge = report["comparisons"][0], report["comparisons"][1]
    sensitivity = primary["sensitivity"]
    lines += [
        "", f"**주 비교 판정 {primary['verdict']}** (δ = {report['practical_delta']}): "
            f"{VERDICT_TEXT[primary['verdict']]}",
        "", "다리 측정(C′ − V1.4 C): " + (
            "CI가 ±δ 안이다. V1.4 수치와 나란히 논의할 수 있다." if bridge["within_practical_delta"] else
            "CI가 ±δ를 벗어난다. 이 결과는 이 정밀도·하드웨어 설정 안에서만 해석하고 "
            "float32 V1.4 수치와 직접 비교하지 않는다."),
        "", "민감도 (C′ − A′ 점추정): "
            f"첫 K8만 {sensitivity['first_k8_only']['delta']:+.4f} "
            f"[{sensitivity['first_k8_only']['ci95'][0]:+.4f}, {sensitivity['first_k8_only']['ci95'][1]:+.4f}], "
            f"INVALID drop {sensitivity['invalid_drop']:+.4f}, merge {sensitivity['invalid_merge']:+.4f}.",
        "", "| 조건 | K2 | K4 | K8 | K16 |", "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key in ("Ap", "Cprime", "A05", "C_v14"):
        if key in report["metrics"]:
            curve = report["metrics"][key]["k_curve"]
            lines.append(f"| {names[key]} | " + " | ".join(f"{curve[size]:.4f}" for size in ("2", "4", "8", "16")) + " |")
    matched = report["matched_strength"]
    if matched is not None:
        if matched["applicable"]:
            lines += ["", f"라벨 없는 세기 맞춤: F_A(0.5) {matched['F_A05']:.4f} < F_C′ {matched['F_Cprime']:.4f} < "
                          f"F_A′ {matched['F_Ap']:.4f}. 보간한 온도 AUROC {matched['interpolated_temperature_auroc']:.4f}, "
                          f"C′ − 보간 {matched['delta_Cprime_minus_interpolated']:+.4f} "
                          f"[{matched['ci95'][0]:+.4f}, {matched['ci95'][1]:+.4f}]."]
        else:
            lines += ["", f"라벨 없는 세기 맞춤: F_C′({matched['F_Cprime']:.4f})가 두 온도 점 "
                          f"({matched['F_A05']:.4f}, {matched['F_Ap']:.4f}) 사이에 있지 않아 보간하지 않았다."]
    dev = report["dev_matched_false_alarm"]
    if dev and dev.get("within_curve"):
        lines += ["", f"dev 같은 헛경보율 비교: C′ FA {dev['Cprime_fa']:.4f}에서 온도 곡선의 Hit "
                      f"{dev['temperature_hit_at_Cprime_fa']:.4f} (C′ {dev['Cprime_hit']:.4f}), AUROC "
                      f"{dev['temperature_auroc_at_Cprime_fa']:.4f} (C′ {dev['Cprime_auroc']:.4f})."]
    lines += ["", "확증 비교는 C′ − A′ 하나뿐이다. 나머지는 판정 없는 기술 분석이다.",
              "한 모델·한 과제·생성 seed 하나의 결과이며, T_best는 dev 200문항(오답 35개)에서 고른 값이다.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["preflight", "smoke", "dev", "select", "test", "analyze"])
    parser.add_argument("--edge", action="store_true", help="dev only: run T=1.2 (allowed when T_best is the top)")
    parser.add_argument("--with-c", action="store_true", help="dev only: also generate the optional dev C'")
    parser.add_argument("--with-a05", action="store_true", help="test only: also generate the optional A(0.5)")
    args = parser.parse_args()
    if (args.edge or args.with_c) and args.stage != "dev":
        parser.error("--edge and --with-c can only be used with the dev stage")
    if args.with_a05 and args.stage != "test":
        parser.error("--with-a05 can only be used with the test stage")
    if sys.version_info < (3, 12):
        # sum() changed in 3.12 (compensated summation) and moves entropy ties; V1.4 was analysed on 3.12.
        raise SystemExit("Python 3.12 or newer is required so that scores match the V1.4 analysis")
    plan = load_plan()
    base, config_hash = load_base(plan)
    print(f"=== temperature-baseline stage: {args.stage} ({now()}) ===", flush=True)
    if args.stage == "dev":
        stage_dev(plan, base, config_hash, edge=args.edge, with_c=args.with_c)
    elif args.stage == "test":
        stage_test(plan, base, config_hash, with_a05=args.with_a05)
    else:
        {"preflight": stage_preflight, "smoke": stage_smoke, "select": stage_select,
         "analyze": stage_analyze}[args.stage](plan, base, config_hash)


if __name__ == "__main__":
    main()
