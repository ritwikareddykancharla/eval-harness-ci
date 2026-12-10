"""Bundle static JSON data and architecture SVG into ui/ for zero-backend S3/CloudFront hosting."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = REPO_ROOT / "bench" / "results" / "results.json"
CAL_TRACES_PATH = REPO_ROOT / "bench" / "results" / "calibration_traces.jsonl"
CAND_TRACES_PATH = REPO_ROOT / "bench" / "results" / "candidate_traces.jsonl"
ARCH_SVG_SRC = REPO_ROOT / "doc" / "architecture.svg"

UI_DIR = REPO_ROOT / "ui"
UI_DATA_DIR = UI_DIR / "data"


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def export_ui_assets() -> None:
    UI_DATA_DIR.mkdir(parents=True, exist_ok=True)

    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    cal_traces = _read_jsonl(CAL_TRACES_PATH)
    cand_traces = _read_jsonl(CAND_TRACES_PATH)

    (UI_DATA_DIR / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    calibration_payload = {
        "judge_model": results["judge_model"],
        "recorded_at_utc": results["recorded_at_utc"],
        "reports": results["calibration_runs"],
        "traces": cal_traces,
    }
    (UI_DATA_DIR / "calibration.json").write_text(
        json.dumps(calibration_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    traces_by_candidate: dict[str, dict[str, dict]] = {}
    for row in cand_traces:
        cand = row["candidate_name"]
        traces_by_candidate.setdefault(cand, {})[row["item_id"]] = row

    (UI_DATA_DIR / "candidate_traces.json").write_text(
        json.dumps(traces_by_candidate, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if ARCH_SVG_SRC.exists():
        shutil.copy2(ARCH_SVG_SRC, UI_DIR / "architecture.svg")

    print(
        f"Exported static UI assets to {UI_DIR}: "
        f"results.json, calibration.json ({len(cal_traces)} traces), "
        f"candidate_traces.json ({len(cand_traces)} traces), architecture.svg"
    )


if __name__ == "__main__":
    export_ui_assets()
