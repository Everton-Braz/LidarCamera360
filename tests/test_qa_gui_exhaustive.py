"""Pytest wrapper for the exhaustive GUI QA state-machine and geometry audit."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.qa_gui_runner import run_qa_matrix


def test_gui_exhaustive_matrix_offscreen():
    manifest = run_qa_matrix(out_dir=None, save_screenshots=False, test_viewer=False)
    assert manifest["exceptions"] == [], (
        "GUI QA exceptions:\n" + "\n".join(f"- {e['check']}: {e['error']}" for e in manifest["exceptions"])
    )
    geom_errors = [g for g in manifest["geometry_issues"] if g["severity"] == "error"]
    assert not geom_errors, f"Geometry errors found: {geom_errors[:10]}"
    assert manifest["summary"]["failed_checks"] == 0, manifest["checks"]
    assert manifest["summary"]["passed_checks"] >= 25
