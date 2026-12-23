"""scripts/check_real_models.py: a model that is not downloaded keeps its old table row."""

from scripts.check_real_models import NOT_DOWNLOADED, old_rows, render_section

SPEC = {"id": "org/model"}
CLEAN = {
    "outcome": "ok",
    "exit_code": 0,
    "seconds": 1.5,
    "verdict": {"status": "CLEAN", "model_family": "hf"},
}
SKIPPED = {"outcome": "skipped", "note": NOT_DOWNLOADED}
KEPT_SENTENCE = "Their rows are from an earlier run: `org/model`."


def _published() -> dict[str, str]:
    return old_rows(render_section([SPEC], [CLEAN], {}))


def test_a_model_that_is_not_downloaded_keeps_its_old_row():
    old = _published()

    section = render_section([SPEC], [SKIPPED], old)

    assert old_rows(section) == old
    assert KEPT_SENTENCE in section


def test_a_model_with_no_old_row_shows_not_downloaded():
    section = render_section([SPEC], [SKIPPED], {})

    assert NOT_DOWNLOADED in old_rows(section)["org/model"]
    assert KEPT_SENTENCE not in section


def test_a_crashed_model_does_not_keep_its_old_row():
    section = render_section([SPEC], [{"outcome": "crashed", "error": "boom"}], _published())

    assert "| crashed |" in old_rows(section)["org/model"]
    assert KEPT_SENTENCE not in section
