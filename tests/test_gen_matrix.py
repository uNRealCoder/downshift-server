"""scripts/gen_matrix.py: a fixture whose make_model() raises must be skipped, and a worse
status must fail the run. tests.models.broken_factory exists for the skip case."""

import pytest

from scripts import check_real_models, gen_matrix
from scripts.gen_matrix import COLUMNS, Row, _run_fixture, regressions, render


def _row(name: str, status: str) -> Row:
    return Row(name, "hazard", ("generic", status, "trace", "0.0e+00", "✓", "onnxruntime"))


def test_a_fixture_whose_factory_raises_is_skipped_not_a_crash():
    row = _run_fixture("broken_factory")

    assert row.model == "broken_factory"
    assert len(row.cells) == len(COLUMNS) - 2  # Model and Hazard are separate fields
    assert "skipped" in row.cells[1]  # Export column
    assert "RuntimeError" in row.cells[1]


@pytest.mark.parametrize("status", ["FAILED", "skipped (AttributeError)"])
def test_a_worse_status_is_a_regression(status):
    old = render([_row("m", "CLEAN")])
    new = render([_row("m", status)])

    assert regressions(old, new) == [f"m: CLEAN -> {status}"]


@pytest.mark.parametrize(
    ("old_rows", "new_rows"),
    [
        ([_row("m", "FAILED")], [_row("m", "CLEAN")]),
        ([_row("m", "DEGRADED")], [_row("m", "DEGRADED")]),
        ([], [_row("m", "FAILED")]),  # a new fixture
        ([_row("m", "CLEAN")], []),  # a deleted fixture
    ],
    ids=["better", "unchanged", "new", "deleted"],
)
def test_no_regression(old_rows, new_rows):
    assert regressions(render(old_rows), render(new_rows)) == []


def test_rows_of_the_real_models_section_are_ignored():
    # A real-model row with the same id must not replace the status of the matrix row.
    spec = {"id": "m"}
    result = {"outcome": "skipped", "note": "not downloaded"}
    section = check_real_models.render_section([spec], [result], {})
    old = render([_row("m", "CLEAN")]) + "\n" + section

    assert regressions(old, render([_row("m", "FAILED")])) == ["m: CLEAN -> FAILED"]


def test_main_returns_1_on_a_regression_and_still_writes(tmp_path, monkeypatch):
    output = tmp_path / "compatibility.md"
    readme = tmp_path / "README.md"
    output.write_text(render([_row("m", "CLEAN")]), encoding="utf-8")
    readme.write_text(f"{gen_matrix.MATRIX_START}\n{gen_matrix.MATRIX_END}\n", encoding="utf-8")
    monkeypatch.setattr(gen_matrix, "OUTPUT", output)
    monkeypatch.setattr(gen_matrix, "README", readme)
    monkeypatch.setattr(gen_matrix, "_discover", lambda: ["m"])
    monkeypatch.setattr(gen_matrix, "_run_fixture", lambda name: _row(name, "FAILED"))

    assert gen_matrix.main() == 1
    assert "FAILED" in output.read_text(encoding="utf-8").split("| `m` |")[1].splitlines()[0]
    assert "| `m` |" in readme.read_text(encoding="utf-8")
