
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.pipeline.color_preview import ColorCatchPreview
from juggletrack.types import Arc, CatchEvent


def flight():
    a = Arc(id=1, t_start=1., t_end=1.6, ay=.7, by=-.42, cy=.58,
            bx=.25, cx=.35, n_points=18, rmse=.001)
    return CatchEvent(t=1.61, x=.49, arc_id=1), a


class Witness:
    def __init__(self, *, veto=False, inconclusive=False):
        self.veto = veto
        self.inconclusive = inconclusive

    def evaluate(self, arc, *, record):
        assert not record
        return dict(veto=self.veto, inconclusive=self.inconclusive, budget_shortage_pairs=0)


def test_preview_needs_two_stable_mature_observations_and_reconciles_renumbered_fit():
    event, arc = flight()
    preview = ColorCatchPreview(record=True)
    signals = [(event, arc)]
    witness = Witness()
    preview.observe(signals, witness, 1.8, 54, 8, final=False)
    preview.observe(signals, witness, 2., 60, 8, final=False)
    assert not preview.records
    renumbered = arc.model_copy(update={"id": 17})
    preview.observe([(event, renumbered)], witness, 2.1, 63, 8, final=False)
    assert preview.pending == len(preview.records) == 1
    preview.confirm(event, arc, 3., 90, "primary")
    preview.observe([], witness, 3., 90, 8, final=True)
    assert preview.pending == 0
    row, = preview.records
    assert (row["issued_frame"], row["status"], row["resolution_source"], row["resolved_frame"]) == (
        63, "confirmed", "primary", 90)


@pytest.mark.parametrize("witness", [Witness(veto=True), Witness(inconclusive=True)])
def test_attachment_or_missing_evidence_suppresses_early_cues(witness):
    p = ColorCatchPreview(record=True)
    for time in (2., 2.1, 2.2):
        p.observe([flight()], witness, time, 60, 8, final=False)
    assert p.pending == 0 and not p.records


@pytest.mark.parametrize("final,expected", [(False, "retracted"), (True, "expired")])
def test_disappearing_preview_is_closed_and_cannot_repeat_on_later_refit(final, expected):
    p = ColorCatchPreview(record=True)
    for time in (2., 2.1):
        p.observe([flight()], Witness(), time, 64, 8, final=False)
    p.observe([], Witness(), 2.2, 66, 8, final=final)
    assert p.records[0]["status"] == expected
    for t in (2.3, 2.4, 2.5):
        p.observe([flight()], Witness(), t, 70, 8, final=False)
    assert len(p.records) == 1 and p.pending == 0


def test_webcam_mode_retains_only_the_recent_flights():
    p = ColorCatchPreview(record=False)
    for t in (2., 2.1):
        p.observe([flight()], Witness(), t, 60, 8, final=False)
    assert p.records is None and p.pending == 1
    p.observe([], Witness(), 12., 360, 8, final=False)
    assert not p.recent and not p.previous


def test_cli_requires_color_input_for_preview():
    result = CliRunner().invoke(app, ["live", "0", "--no-display", "--preview-color-catches"])
    assert result.exit_code == 2
    assert "requires color enrollment" in result.output


def test_slow_source_rechecks_the_current_fit_and_retracts_on_new_attachment():
    p = ColorCatchPreview(record=True)
    for t in (2., 2.2):
        p.observe([flight()], Witness(), t, round(t*15), 8, final=False)
    assert p.pending == 1
    event, arc = flight()
    revised = arc.model_copy(update={"rmse": .0015})
    p.observe([(event, revised)], Witness(veto=True), 2.4, 36, 8, final=False)
    assert p.pending == 0 and p.records[0]["status"] == "retracted"


def test_later_primary_fit_reconciles_withdrawn_cue_from_shared_observed_path():
    p = ColorCatchPreview(record=True)
    event, arc = flight()
    for t in (2., 2.1):
        p.observe([(event, arc)], Witness(), t, 63, 8, final=False)
    p.observe([], Witness(), 2.2, 66, 8, final=False)
    changed_landing = event.model_copy(update={"t": event.t - .18})
    p.confirm(changed_landing, arc, 2.6, 78, "primary")
    row, = p.records
    assert (row["status"], row["withdrawn_frame"], row["resolved_frame"]) == (
        "confirmed_after_retraction", 66, 78)
    assert p.pending == 0
