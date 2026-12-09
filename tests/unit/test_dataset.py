"""Unit tests for the 60-item golden dataset and loader validation."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from eval_harness.dataset import (
    DEFAULT_DATASET_PATH,
    load_dataset,
    split_dataset,
    summarize_dataset,
)
from eval_harness.models import FailureCategory


def test_golden_dataset_splits_and_balance() -> None:
    items = load_dataset(DEFAULT_DATASET_PATH)
    assert len(items) == 60
    cal, reg = split_dataset(items)
    assert len(cal) == 20
    assert len(reg) == 40

    # Calibration split is perfectly balanced: 10 PASS / 10 FAIL, 5 per category
    assert sum(1 for it in cal if it.human_label is True) == 10
    assert sum(1 for it in cal if it.human_label is False) == 10
    cal_cats = Counter(it.category for it in cal)
    reg_cats = Counter(it.category for it in reg)
    for cat in FailureCategory:
        assert cal_cats[cat] == 5
        assert reg_cats[cat] == 10

    # Every item has non-empty chunks, rubric criteria, and valid expected doc_ids
    for it in items:
        assert it.context_chunks
        assert it.rubric_criteria
        chunk_ids = {c.doc_id for c in it.context_chunks}
        for exp in it.expected_doc_ids:
            assert exp in chunk_ids

    summary = summarize_dataset(items)
    assert summary["total"] == 60
    assert summary["calibration"] == 20
    assert summary["regression"] == 40


def test_dataset_loader_rejects_duplicate_ids(tmp_path: Path) -> None:
    items = load_dataset(DEFAULT_DATASET_PATH)
    row = items[0].model_dump()
    dup_file = tmp_path / "dup.jsonl"
    dup_file.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate item id"):
        load_dataset(dup_file)
