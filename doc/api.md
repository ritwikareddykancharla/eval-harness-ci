# API & CLI Reference

## CLI (`eval-gate`)

Installed via `uv sync` (`[project.scripts]` entry point `eval-gate = "eval_harness.cli:main"`).

### Exit Codes

| Exit Code | Meaning | CI Behavior |
| ---: | --- | --- |
| `0` | `PASS` — judge calibrated ($\kappa \ge \text{floor}$) and candidate satisfies overall + per-category thresholds | PR merge allowed |
| `1` | `FAIL_REGRESSION` — candidate regressed overall pass rate, mean rubric score, or any category beyond tolerance | PR merge blocked |
| `2` | `ABORT_UNCALIBRATED` — judge calibration Cohen's $\kappa$ fell below floor (default `0.75`) | Pipeline aborted before trusting verdicts |

### Subcommands

#### `eval-gate calibrate`

Runs the LLM judge (`naive` or `calibrated`) across the 20 human-labeled calibration items via Hugging Face Inference Router (`HF_TOKEN` required).

```bash
uv run eval-gate calibrate \
  --dataset bench/data/golden_dataset.jsonl \
  --judge-model Qwen/Qwen2.5-72B-Instruct \
  --judge-mode calibrated \
  --min-kappa 0.75 \
  --strict \
  --output /tmp/calibration.json \
  --traces-out /tmp/calibration_traces.jsonl
```

#### `eval-gate run`

Evaluates one registered candidate (`v1-baseline`, `v2-improved-pr`, or `v3-regressed-pr`) across the 40-item golden regression split using the calibrated rubric judge.

```bash
uv run eval-gate run \
  --candidate v2-improved-pr \
  --judge-model Qwen/Qwen2.5-72B-Instruct \
  --output /tmp/v2_summary.json \
  --traces-out /tmp/v2_traces.jsonl
```

#### `eval-gate gate`

Compares a PR candidate against the baseline using recorded calibration and trace files, prints the Markdown PR scorecard comment, optionally writes it to `--comment-out`, and exits `0`, `1`, or `2`.

```bash
uv run eval-gate gate \
  --calibration /tmp/calibration.json \
  --baseline /tmp/v1_summary.json \
  --candidate /tmp/v3_summary.json \
  --baseline-traces /tmp/v1_traces.jsonl \
  --candidate-traces /tmp/v3_traces.jsonl \
  --min-kappa 0.75 \
  --max-overall-drop 0.0 \
  --max-score-drop 0.0 \
  --max-category-drop 0.05 \
  --comment-out /tmp/pr_comment.md
```

#### `eval-gate replay`

Runs the exact same gate engine offline against checked-in benchmark results (`bench/results/results.json` and `bench/results/candidate_traces.jsonl`). Used in `.github/workflows/ci.yml` to verify all three exit codes (`0`, `1`, `2`) without requiring `HF_TOKEN`.

```bash
uv run eval-gate replay --candidate v2-improved-pr
uv run eval-gate replay --candidate v3-regressed-pr
uv run eval-gate replay --judge-mode naive --candidate v2-improved-pr
```

#### `eval-gate serve`

Starts the FastAPI evaluation dashboard on `http://127.0.0.1:8000/`.

```bash
uv run eval-gate serve --host 127.0.0.1 --port 8000
```

---

## HTTP API (FastAPI Dashboard)

| Method & Path | Description |
| --- | --- |
| `GET /` | Static single-page dashboard (`ui/index.html`) showing judge calibration confusion matrices, 3-candidate scorecards, interactive PR diff/gate simulator, and architecture SVG. |
| `GET /health` | Liveness check and artifact availability flags (`results_loaded`, `calibration_traces`, `candidate_traces`). |
| `GET /architecture.svg` | Serves the rendered Excalidraw architecture SVG (`doc/architecture.svg`). |
| `GET /api/results` | Full `BenchmarkResults` JSON payload (`calibration_runs`, `candidate_runs`, `gate_decisions`, environment metadata). |
| `GET /api/calibration` | Naive vs. calibrated `CalibrationReport` objects plus all 40 item-level `CalibrationTrace` records. |
| `GET /api/candidates` | Summary scorecards for `v1-baseline`, `v2-improved-pr`, and `v3-regressed-pr` plus recorded gate decisions. |
| `GET /api/diff/{candidate_name}?baseline=v1-baseline&judge_mode=calibrated` | Item-level diff between `baseline` and `candidate_name`, including side-by-side responses and judge rationales. |
| `POST /api/gate/evaluate` | Dynamically evaluates a `GateDecision` against custom thresholds (`min_kappa`, `max_overall_pass_rate_drop`, `max_overall_score_drop`, `max_category_pass_rate_drop`) and returns the updated exit code and rendered Markdown PR comment. |

### `POST /api/gate/evaluate` Request Body

```json
{
  "baseline": "v1-baseline",
  "candidate": "v3-regressed-pr",
  "judge_mode": "calibrated",
  "min_kappa": 0.75,
  "max_overall_pass_rate_drop": 0.0,
  "max_overall_score_drop": 0.0,
  "max_category_pass_rate_drop": 0.05
}
```
