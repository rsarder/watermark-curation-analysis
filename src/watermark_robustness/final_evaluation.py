"""Sequential held-out and official-test evaluation of the reported 57-model study.

The model scope is derived from named conditions, never from repository locks
or machine-specific manifest hashes. The original 150-test Holm family remains.
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from uuid import uuid4

import pandas as pd

from .checkpoints import run_lock
from .config import ExperimentConfig
from .data import SOURCE_FINGERPRINTS, source_fingerprint
from .protocol import canonical_hash, protocol_hash, require_protocol, source_revision
from .storage import experiment_manifest, file_hash, read_manifest, read_prepared, write_artifacts
from .training import evaluate_model, load_checkpoint
from .verification import (
    VARIANTS,
    align_predictions,
    hypothesis_family,
    load_context,
    model_registry,
    summarize_predictions,
)

VERSION = "final-evaluation-v1"


def timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.parent / f".{path.name}-{uuid4().hex}.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def study_model_keys() -> list[str]:
    """9 uncurated + 36 main fits + 12 extra removal-seed controls = 57."""
    jobs = []
    for seed in (42, 43, 44):
        for corpus in ("clean", *VARIANTS):
            jobs.append(f"{corpus}/uncurated/seed_{seed}")
            for method in ("embedding_knn_outlier", "semantic_deduplication"):
                for control in ("treatment", "random_42"):
                    jobs.append(f"{corpus}/{method}/0.1/{control}/seed_{seed}")
                if seed == 42:
                    for removal_seed in (43, 44):
                        jobs.append(f"{corpus}/{method}/0.1/random_{removal_seed}/seed_{seed}")
    return jobs


def final_decisions(correction: pd.DataFrame, observed: set[str]) -> pd.DataFrame:
    """Change only the reviewed completeness gate; p-values/Holm remain unchanged."""
    if (
        len(correction) != 150
        or not correction.hypothesis_id.is_unique
        or len(observed) != 38
        or set(correction.loc[correction.observed, "hypothesis_id"]) != observed
    ):
        raise ValueError("Incomplete approved final hypothesis scope")
    result = correction.copy()
    decisions = []
    for row in result.itertuples():
        raw = Fraction(int(row.p_value_numerator), int(row.p_value_denominator))
        adjusted = Fraction(
            int(row.adjusted_p_value_numerator), int(row.adjusted_p_value_denominator)
        )
        if not row.observed:
            if raw != 1 or adjusted != 1:
                raise ValueError("Unrun hypotheses must remain p=1")
            decisions.append("not_run_not_tested")
        else:
            decisions.append("reject" if adjusted <= Fraction(1, 20) else "do_not_reject")
    result["decision"] = decisions
    return result


def preflight(config: ExperimentConfig):
    execution_source = source_revision()
    panel, views, curated, conditions = load_context(config, "evaluation_probe")
    family = hypothesis_family(config, conditions)
    runs = model_registry(config, conditions, curated)
    if set(runs) != set(study_model_keys()):
        raise ValueError(
            "evaluate-final requires exactly the 57 models listed by train-study --dry-run"
        )
    data = read_prepared(config.output_dir)
    test = data.splits["test"]
    if (
        len(test) != 7600
        or source_fingerprint(test) != SOURCE_FINGERPRINTS[config.data.revision]["test_fingerprint"]
    ):
        raise ValueError("Official test set changed")
    input_paths = {
        "prepared": config.output_dir,
        "watermarks": config.watermark_dir,
        "embeddings": config.embedding_dir,
        "curation": config.curation_dir,
        "metrics": config.metrics_dir,
    }
    inputs = {}
    for name, directory in input_paths.items():
        read_manifest(directory)
        inputs[name] = file_hash(directory / "manifest.json")
    scope = {
        "analysis_version": VERSION,
        "base_protocol_sha256": protocol_hash(config),
        "family_size": len(family),
        "observed_hypotheses": 38,
        "unrun_hypotheses": 112,
        "unrun_p_value": 1,
        "alpha": 0.05,
        "correction": "holm",
        "single_final_look": True,
        "additional_training": False,
        "family": family,
        "evaluation_panel_sha256": canonical_hash(panel.to_json(orient="records")),
        "evaluation_units": len(panel),
        "official_test_rows": len(test),
        "official_test_fingerprint": source_fingerprint(test),
        "input_manifests": inputs,
        "verification_plan": config.plan["verification"],
        "models": {
            key: {k: v for k, v in run.items() if k != "directory"} for key, run in runs.items()
        },
    }
    return scope, execution_source, panel, views, curated, family, runs, test


def predict_model(directory: Path, views: dict, test: pd.DataFrame, settings):
    """Only deterministic inference; no optimizer, fitting, or model selection."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.set_num_threads(settings.threads)
    torch.use_deterministic_algorithms(True)
    if settings.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    model, tokenizer = load_checkpoint(directory / "checkpoint")
    model.to(settings.device)
    try:
        predictions = {
            view: evaluate_model(model, tokenizer, frame, settings)[0]
            for view, frame in views.items()
        }
        test_predictions, test_metrics = evaluate_model(model, tokenizer, test, settings)
        return predictions, test_predictions, test_metrics
    finally:
        del model
        if settings.device == "cuda":
            torch.cuda.empty_cache()


def register_final_look(
    output: Path, execution_source: str, scope_hash: str, *, resume=False
) -> dict:
    """Exclusive registration permits only recovery of the identical final look."""
    ledger_path = output / "execution.json"
    contract = {
        "analysis_version": VERSION,
        "scope_sha256": scope_hash,
        "execution_source_sha256": execution_source,
        "output": str(output),
    }
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        if not resume or ledger["contract"] != contract:
            raise ValueError(
                "Final look already registered; only --resume of that exact look is allowed"
            )
        return ledger
    if resume:
        raise ValueError("No registered final look to resume")
    ledger = {
        "contract": contract,
        "run_id": uuid4().hex,
        "started_at": timestamp(),
        "state": "running",
    }
    with ledger_path.open("x", encoding="utf-8") as stream:
        json.dump(ledger, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    return ledger


def run_final_evaluation(config: ExperimentConfig, output: Path, *, resume=False) -> Path:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    result_dir = output / "results"
    if result_dir.exists():
        saved = read_manifest(result_dir)
        require_protocol(saved, config)
        if saved.get("analysis_version") != VERSION:
            raise ValueError("Existing results belong to another analysis")
        return result_dir
    ledger_path = output / "execution.json"
    status_path = output / "status.json"
    with run_lock(output):
        scope, execution_source, panel, views, curated, family, runs, test = preflight(config)
        scope_hash = canonical_hash(scope)
        ledger = register_final_look(output, execution_source, scope_hash, resume=resume)
        if not (output / "scope.json").exists():
            atomic_json(output / "scope.json", scope)
        elif canonical_hash(json.loads((output / "scope.json").read_text())) != scope_hash:
            raise ValueError("Saved evaluation scope differs from this run")
        contract = ledger["contract"]
        if result_dir.exists():
            read_manifest(result_dir)
            return result_dir
        work = output / "models"
        work.mkdir(exist_ok=True)
        status = {
            "state": "running",
            "started_at": ledger["started_at"],
            "run_id": ledger["run_id"],
            "models_total": len(runs),
            "completed": 0,
            "current": None,
            **contract,
        }
        start = time.perf_counter()
        try:
            for index, (key, run) in enumerate(runs.items(), 1):
                if source_revision() != execution_source:
                    raise ValueError("Reviewed execution inputs changed during the final look")
                status["current"] = key
                atomic_json(status_path, status)
                model_dir = work / f"model_{index:03d}"
                if model_dir.exists():
                    saved = read_manifest(model_dir)
                    if (
                        saved["model_key"] != key
                        or saved["model_manifest_sha256"] != run["manifest_sha256"]
                        or saved["run_id"] != ledger["run_id"]
                        or saved["scope_sha256"] != scope_hash
                    ):
                        raise ValueError("Per-model inference recovery contract mismatch")
                else:
                    corpus = run["condition"].split("/", 1)[0]
                    selected = (
                        views
                        if corpus == "clean"
                        else {"clean": views["clean"], corpus: views[corpus]}
                    )
                    predicted, test_pred, metrics = predict_model(
                        Path(run["directory"]), selected, test, config.classifier
                    )
                    pairs = pd.concat(
                        [
                            align_predictions(frame, panel).assign(model_key=key, view=view)
                            for view, frame in predicted.items()
                        ],
                        ignore_index=True,
                    )
                    if (
                        test_pred.record_id.tolist() != test.record_id.tolist()
                        or test_pred.label.tolist() != test.label.tolist()
                    ):
                        raise ValueError("Official-test prediction pairing mismatch")
                    actual_accuracy = float(test_pred.predicted_label.eq(test_pred.label).mean())
                    if actual_accuracy != metrics["accuracy"]:
                        raise ValueError("Official-test accuracy mismatch")
                    manifest = {
                        **experiment_manifest(config),
                        "kind": "final_model_inference",
                        "analysis_version": VERSION,
                        "scope_sha256": scope_hash,
                        "source_sha256": execution_source,
                        "training_source_sha256": run["training_source_sha256"],
                        "model_key": key,
                        "model_manifest_sha256": run["manifest_sha256"],
                        "run_id": ledger["run_id"],
                        "data": metrics,
                    }
                    write_artifacts(
                        {
                            "verification_predictions": pairs,
                            "official_test_predictions": test_pred.assign(model_key=key),
                        },
                        manifest,
                        model_dir,
                    )
                status["completed"] = index
                atomic_json(status_path, status)
                # Progress only: no early p-values, rejection decisions or score-based gates.
                print(
                    json.dumps(
                        {
                            "time": timestamp(),
                            "model_completed": index,
                            "total": len(runs),
                            "model": key,
                        }
                    ),
                    flush=True,
                )
            tables, tests, accuracies = [], [], []
            for index, (key, run) in enumerate(runs.items(), 1):
                directory = work / f"model_{index:03d}"
                manifest = read_manifest(directory)
                tables.append(pd.read_parquet(directory / "verification_predictions.parquet"))
                test_preds = pd.read_parquet(directory / "official_test_predictions.parquet")
                tests.append(test_preds)
                accuracies.append(
                    {
                        "model_key": key,
                        "condition_id": run["condition"],
                        "seed": run["seed"],
                        "test_rows": len(test_preds),
                        "correct": int(test_preds.label.eq(test_preds.predicted_label).sum()),
                        "accuracy": manifest["data"]["accuracy"],
                        "loss": manifest["data"]["loss"],
                    }
                )
            status["current"] = "final_summary"
            atomic_json(status_path, status)
            frames = summarize_predictions(
                pd.concat(tables, ignore_index=True),
                panel,
                runs,
                "evaluation_probe",
                family,
                final=False,
            )
            observed = {key for key in runs if key.split("/", 1)[0] in VARIANTS}
            frames["holm"] = final_decisions(frames["holm"], observed)
            frames["official_test_predictions"] = pd.concat(tests, ignore_index=True)
            frames["official_test_metrics"] = pd.DataFrame(accuracies)
            input_paths = {
                "prepared": config.output_dir,
                "watermarks": config.watermark_dir,
                "embeddings": config.embedding_dir,
                "curation": config.curation_dir,
                "metrics": config.metrics_dir,
            }
            for name, expected in scope["input_manifests"].items():
                if file_hash(input_paths[name] / "manifest.json") != expected:
                    raise ValueError("Input changed during final execution")
            for run in runs.values():
                manifest = read_manifest(run["directory"])
                if file_hash(Path(run["directory"]) / "manifest.json") != run["manifest_sha256"]:
                    raise ValueError("Trained checkpoint changed during final execution")
            if source_revision() != execution_source:
                raise ValueError("Execution source changed before publication")
            metadata = {
                "pool": "evaluation_probe",
                "panel_units": len(panel),
                "panel_sha256": scope["evaluation_panel_sha256"],
                "models": len(runs),
                "family_size": 150,
                "observed_hypotheses": len(observed),
                "unrun_hypotheses": 112,
                "unrun_p_value": 1,
                "correction": "holm",
                "alpha": 0.05,
                "confirmatory_decisions_made": True,
                "official_test_predictions": True,
                "official_test_rows_per_model": len(test),
                "duration_seconds": time.perf_counter() - start,
                "class_specific_tests": "descriptive",
                "model_selection": "previous clean-validation selection only",
                "scope_definition": "reported 57-model study; original 150-hypothesis family",
                "single_final_look": True,
            }
            manifest = {
                **experiment_manifest(config),
                "kind": "amended_final_evaluation",
                "analysis_version": VERSION,
                "scope_sha256": scope_hash,
                "source_sha256": execution_source,
                "training_sources": {
                    key: run["training_source_sha256"] for key, run in runs.items()
                },
                "verification_plan": config.plan["verification"],
                "models": {
                    key: {**run, "directory": str(run["directory"])} for key, run in runs.items()
                },
                "sources": curated["sources"],
                "run_id": ledger["run_id"],
                "data": metadata,
            }
            write_artifacts(frames, manifest, result_dir)
            status.update(
                state="complete", current=None, finished_at=timestamp(), results=str(result_dir)
            )
            atomic_json(status_path, status)
            ledger.update(
                state="complete",
                finished_at=status["finished_at"],
                results_manifest_sha256=file_hash(result_dir / "manifest.json"),
            )
            atomic_json(ledger_path, ledger)
            return result_dir
        except BaseException as error:
            status.update(state="failed", error=str(error), failed_at=timestamp())
            atomic_json(status_path, status)
            raise
