"""FastAPI server exposing calibration metrics, candidate diffs, interactive gate evaluation, and static UI."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from eval_harness.gate import evaluate_gate
from eval_harness.models import (
    BenchmarkResults,
    CalibrationTrace,
    CandidateTrace,
    GateThresholds,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = REPO_ROOT / "bench" / "results" / "results.json"
CAL_TRACES_PATH = REPO_ROOT / "bench" / "results" / "calibration_traces.jsonl"
CAND_TRACES_PATH = REPO_ROOT / "bench" / "results" / "candidate_traces.jsonl"
UI_DIR = REPO_ROOT / "ui"
UI_INDEX_PATH = UI_DIR / "index.html"
UI_DATA_DIR = UI_DIR / "data"
ARCH_SVG_PATH = REPO_ROOT / "doc" / "architecture.svg"


class GateEvalRequest(BaseModel):
    baseline: str = "v1-baseline"
    candidate: str = "v3-regressed-pr"
    judge_mode: str = "calibrated"
    min_kappa: float = Field(default=0.75, ge=0.0, le=1.0)
    max_overall_pass_rate_drop: float = Field(default=0.0, ge=0.0, le=1.0)
    max_overall_score_drop: float = Field(default=0.0, ge=0.0, le=4.0)
    max_category_pass_rate_drop: float = Field(default=0.05, ge=0.0, le=1.0)


def _load_results(results_path: Path = RESULTS_PATH) -> BenchmarkResults:
    if not results_path.exists():
        raise HTTPException(status_code=503, detail=f"Benchmark results not found at {results_path}")
    return BenchmarkResults.model_validate(json.loads(results_path.read_text(encoding="utf-8")))


def _load_jsonl(path: Path, cls: type):
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(cls.model_validate(json.loads(line)))
    return rows


def create_app(
    results_path: Path = RESULTS_PATH,
    cal_traces_path: Path = CAL_TRACES_PATH,
    cand_traces_path: Path = CAND_TRACES_PATH,
) -> FastAPI:
    app = FastAPI(
        title="Eval Harness CI — Human-Calibrated LLM-as-Judge Dashboard",
        version="0.1.0",
    )

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "results_loaded": results_path.exists(),
            "calibration_traces": cal_traces_path.exists(),
            "candidate_traces": cand_traces_path.exists(),
        }

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        if not UI_INDEX_PATH.exists():
            raise HTTPException(status_code=404, detail="UI index.html not found")
        return HTMLResponse(UI_INDEX_PATH.read_text(encoding="utf-8"))

    @app.get("/architecture.svg")
    def architecture_svg() -> FileResponse:
        svg_path = UI_DIR / "architecture.svg" if (UI_DIR / "architecture.svg").exists() else ARCH_SVG_PATH
        if not svg_path.exists():
            raise HTTPException(status_code=404, detail="architecture.svg not rendered yet")
        return FileResponse(svg_path, media_type="image/svg+xml")

    @app.get("/data/{filename}")
    def static_ui_data(filename: str) -> FileResponse:
        allowed = {"results.json", "calibration.json", "candidate_traces.json"}
        if filename not in allowed:
            raise HTTPException(status_code=404, detail=f"Unknown UI data file '{filename}'")
        target = UI_DATA_DIR / filename
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"UI data file '{filename}' not exported yet")
        return FileResponse(target, media_type="application/json")

    @app.get("/api/results")
    def get_results() -> dict:
        return _load_results(results_path).model_dump()

    @app.get("/api/calibration")
    def get_calibration() -> dict:
        results = _load_results(results_path)
        traces = _load_jsonl(cal_traces_path, CalibrationTrace)
        return {
            "judge_model": results.judge_model,
            "reports": {k: v.model_dump() for k, v in results.calibration_runs.items()},
            "traces": [t.model_dump() for t in traces],
        }

    @app.get("/api/candidates")
    def get_candidates() -> dict:
        results = _load_results(results_path)
        return {
            "candidates": {k: v.model_dump() for k, v in results.candidate_runs.items()},
            "gate_decisions": {k: v.model_dump() for k, v in results.gate_decisions.items()},
        }

    @app.get("/api/diff/{candidate_name}")
    def get_diff(candidate_name: str, baseline: str = "v1-baseline", judge_mode: str = "calibrated") -> dict:
        results = _load_results(results_path)
        if candidate_name not in results.candidate_runs:
            raise HTTPException(status_code=404, detail=f"Unknown candidate '{candidate_name}'")
        if baseline not in results.candidate_runs:
            raise HTTPException(status_code=404, detail=f"Unknown baseline '{baseline}'")
        if judge_mode not in results.calibration_runs:
            raise HTTPException(status_code=404, detail=f"Unknown judge_mode '{judge_mode}'")
        all_traces = _load_jsonl(cand_traces_path, CandidateTrace)
        base_traces = [t for t in all_traces if t.candidate_name == baseline]
        cand_traces = [t for t in all_traces if t.candidate_name == candidate_name]
        decision = evaluate_gate(
            calibration=results.calibration_runs[judge_mode],
            baseline_summary=results.candidate_runs[baseline],
            candidate_summary=results.candidate_runs[candidate_name],
            baseline_traces=base_traces,
            candidate_traces=cand_traces,
        )
        return {
            "decision": decision.model_dump(),
            "baseline_traces": {t.item_id: t.model_dump() for t in base_traces},
            "candidate_traces": {t.item_id: t.model_dump() for t in cand_traces},
        }

    @app.post("/api/gate/evaluate")
    def evaluate_custom_gate(req: GateEvalRequest) -> dict:
        results = _load_results(results_path)
        if req.candidate not in results.candidate_runs:
            raise HTTPException(status_code=404, detail=f"Unknown candidate '{req.candidate}'")
        if req.baseline not in results.candidate_runs:
            raise HTTPException(status_code=404, detail=f"Unknown baseline '{req.baseline}'")
        if req.judge_mode not in results.calibration_runs:
            raise HTTPException(status_code=404, detail=f"Unknown judge_mode '{req.judge_mode}'")
        all_traces = _load_jsonl(cand_traces_path, CandidateTrace)
        base_traces = [t for t in all_traces if t.candidate_name == req.baseline]
        cand_traces = [t for t in all_traces if t.candidate_name == req.candidate]
        decision = evaluate_gate(
            calibration=results.calibration_runs[req.judge_mode],
            baseline_summary=results.candidate_runs[req.baseline],
            candidate_summary=results.candidate_runs[req.candidate],
            baseline_traces=base_traces,
            candidate_traces=cand_traces,
            thresholds=GateThresholds(
                min_kappa=req.min_kappa,
                max_overall_pass_rate_drop=req.max_overall_pass_rate_drop,
                max_overall_score_drop=req.max_overall_score_drop,
                max_category_pass_rate_drop=req.max_category_pass_rate_drop,
            ),
        )
        return decision.model_dump()

    return app


app = create_app()
