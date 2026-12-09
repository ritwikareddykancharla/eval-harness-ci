"""Generate doc/architecture.excalidraw on a clean non-crossing grid."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from excal import (  # noqa: E402
    BG_BLUE,
    BG_GRAY,
    BG_GREEN,
    BG_RED,
    BG_VIOLET,
    BG_YELLOW,
    RED,
    STROKE_BLUE,
    STROKE_GREEN,
    STROKE_VIOLET,
    STROKE_YELLOW,
    Diagram,
)


def main() -> None:
    d = Diagram()
    d.title(
        "Eval Harness CI — Human-Calibrated LLM-as-Judge & Blocking PR Gate",
        "20-item human calibration (Cohen's kappa >= 0.75) gates 40-item cross-family PR regression checks",
    )

    # Three clean columns with dedicated arrow channels at x=410 and x=900
    d.group(40, 110, 340, 425, "1. Trigger & Golden Dataset (60 items)")
    d.group(440, 110, 435, 425, "2. Calibration & Live HF Router Eval")
    d.group(930, 110, 330, 425, "3. Blocking PR Gate & Artifacts")

    # Column 1
    d.box("pr", 65, 155, 290, 72, "GitHub Pull Request\nPrompt / Model Diff", bg=BG_BLUE, stroke=STROKE_BLUE)
    d.box(
        "cal_data",
        65,
        270,
        290,
        95,
        "Calibration Split (20 items)\nHuman PASS/FAIL + 1-5 Rubric\n10 PASS / 10 FAIL across 4 cats",
        bg=BG_GRAY,
    )
    d.box(
        "reg_data",
        65,
        410,
        290,
        95,
        "Regression Split (40 items)\nKB Chunks + Reference Rubric\n10 items / failure category",
        bg=BG_GRAY,
    )

    # Column 2
    d.box(
        "cal_engine",
        465,
        155,
        385,
        90,
        "Judge Calibration Gate\nQwen/Qwen2.5-72B-Instruct (temp=0)\nCohen's kappa + Spearman rho + CM",
        bg=BG_VIOLET,
        stroke=STROKE_VIOLET,
    )
    d.box(
        "cal_abort",
        465,
        285,
        180,
        82,
        "CI ABORT (exit 2)\nkappa < 0.75\nUncalibrated Judge",
        bg=BG_RED,
        stroke=RED,
        text_color=RED,
    )
    d.box(
        "cand_runner",
        465,
        410,
        180,
        95,
        "Candidate Runner\nLlama-3.1-8B / 3.3-70B\nCross-Family Eval",
        bg=BG_BLUE,
        stroke=STROKE_BLUE,
    )
    d.box(
        "rubric_judge",
        675,
        410,
        175,
        95,
        "Calibrated Judge\nFew-Shot Rubric +\nCitation Pre-Check",
        bg=BG_VIOLET,
        stroke=STROKE_VIOLET,
    )

    # Column 3
    d.box(
        "gate_engine",
        955,
        155,
        280,
        95,
        "PR Regression Gate\nOverall Delta >= 0 &\nPer-Cat Drop <= 5 pp",
        bg=BG_YELLOW,
        stroke=STROKE_YELLOW,
    )
    d.box(
        "gate_pass",
        955,
        295,
        128,
        74,
        "PASS (exit 0)\nMerge Allowed",
        bg=BG_GREEN,
        stroke=STROKE_GREEN,
    )
    d.box(
        "gate_fail",
        1107,
        295,
        128,
        74,
        "FAIL (exit 1)\nBlock PR",
        bg=BG_RED,
        stroke=RED,
        text_color=RED,
    )
    d.box(
        "artifacts",
        955,
        415,
        280,
        90,
        "PR Scorecard Comment\n+ JSONL Traces + FastAPI UI\n(item-level diff & CM)",
        bg=BG_GRAY,
    )

    # Arrows (strictly orthogonal, zero crossings)
    d.arrow([(355, 185), (465, 185)], start="pr", end="cal_engine", label="CI trigger", label_at=(372, 162))
    d.arrow(
        [(355, 318), (412, 318), (412, 222), (465, 222)],
        start="cal_data",
        end="cal_engine",
        label="20 labeled",
        label_at=(360, 295),
    )
    d.arrow(
        [(555, 245), (555, 285)],
        start="cal_engine",
        end="cal_abort",
        label="kappa < 0.75",
        label_at=(460, 255),
        color=RED,
    )
    d.arrow(
        [(762, 245), (762, 410)],
        start="cal_engine",
        end="rubric_judge",
        label="kappa >= 0.75\napproved",
        label_at=(772, 305),
        color=STROKE_GREEN,
    )
    d.arrow(
        [(355, 458), (465, 458)],
        start="reg_data",
        end="cand_runner",
        label="40 prompts",
        label_at=(368, 434),
    )
    d.arrow([(645, 458), (675, 458)], start="cand_runner", end="rubric_judge")
    d.arrow(
        [(850, 458), (900, 458), (900, 202), (955, 202)],
        start="rubric_judge",
        end="gate_engine",
        label="scored\ntraces",
        label_at=(860, 310),
    )
    d.arrow(
        [(1019, 250), (1019, 295)],
        start="gate_engine",
        end="gate_pass",
        label="delta >= 0",
        label_at=(948, 262),
        color=STROKE_GREEN,
    )
    d.arrow(
        [(1171, 250), (1171, 295)],
        start="gate_engine",
        end="gate_fail",
        label="regressed",
        label_at=(1180, 262),
        color=RED,
    )
    d.arrow([(1019, 369), (1019, 415)], start="gate_pass", end="artifacts", color=STROKE_GREEN)
    d.arrow([(1171, 369), (1171, 415)], start="gate_fail", end="artifacts", color=RED)

    out_path = Path(__file__).resolve().parent / "architecture.excalidraw"
    d.save(str(out_path))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
