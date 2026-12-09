"""Golden dataset loading, splitting, and invariant validation."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from eval_harness.models import EvalItem, FailureCategory

DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[2] / "bench" / "data" / "golden_dataset.jsonl"


def load_dataset(path: str | Path = DEFAULT_DATASET_PATH) -> list[EvalItem]:
    """Load and validate all EvalItems from a JSONL golden dataset."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Golden dataset not found: {p}")

    items: list[EvalItem] = []
    seen_ids: set[str] = set()
    with p.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                item = EvalItem.model_validate(json.loads(line))
            except Exception as exc:
                raise ValueError(f"Invalid dataset row at {p}:{line_no}: {exc}") from exc
            if item.id in seen_ids:
                raise ValueError(f"Duplicate item id '{item.id}' at {p}:{line_no}")
            seen_ids.add(item.id)
            if item.split == "calibration" and (
                item.candidate_response is None
                or item.human_label is None
                or item.human_score is None
            ):
                raise ValueError(
                    f"Calibration item '{item.id}' missing candidate_response, human_label, or human_score"
                )
            items.append(item)
    return items


def split_dataset(items: list[EvalItem]) -> tuple[list[EvalItem], list[EvalItem]]:
    """Split loaded dataset into (calibration_items, regression_items)."""
    calibration = [it for it in items if it.split == "calibration"]
    regression = [it for it in items if it.split == "regression"]
    return calibration, regression


def summarize_dataset(items: list[EvalItem]) -> dict[str, int]:
    """Return compact dataset split and per-category counts."""
    cal, reg = split_dataset(items)
    by_cat = Counter(it.category.value for it in items)
    summary: dict[str, int] = {
        "total": len(items),
        "calibration": len(cal),
        "regression": len(reg),
        "calibration_human_pass": sum(1 for it in cal if it.human_label is True),
        "calibration_human_fail": sum(1 for it in cal if it.human_label is False),
    }
    for cat in FailureCategory:
        summary[f"cat_{cat.value}"] = by_cat.get(cat.value, 0)
    return summary
