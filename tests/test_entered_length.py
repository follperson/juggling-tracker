"""The person types the real length of a streak in the live window or the score window."""
import json
import random

import numpy as np
import pytest
from typer.testing import CliRunner

import juggletrack.pipeline.live as live
from juggletrack.cli import app
from juggletrack.pipeline.live import PracticeScore, _review_score
from juggletrack.pipeline.live_text import LatestStreak
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.pipeline.realtime import RealtimeState, RunRecord
from juggletrack.sim import simulate_cascade
from tests.helpers import write_test_video

ENTER, BACKSPACE, ESCAPE = "\r", "\x7f", "\x1b"


def records(*catches):
    return tuple(RunRecord(start_t=10 * i, end_t=10 * i + 9, catches=n, throws=n + 1, drops=1, end_reason="close")
                 for i, n in enumerate(catches))


def practice(*catches, other=0):
    """A break after these streaks, with some catches that are in none."""
    state = RealtimeState(t=100, catches_total=sum(catches) + other, drops_total=len(catches),
                          runs_completed=len(catches))
    return PracticeScore(primary_runs=records(*catches)), state


def press(score, state, keys, **options):
    for key in keys:
        score.handle_key(ord(key), state, **options)


@pytest.mark.parametrize("enter", ["\r", "\n"])
def test_the_entered_length_replaces_the_count_of_the_last_streak(enter):
    score, state = practice(12, 45, other=2)
    press(score, state, "47")
    assert score.primary_run_catches is None and score.catch_total(state) == 59
    press(score, state, enter)
    assert score.primary_run_catches == [12, 47]
    assert score.primary_run_entered == [False, True]
    assert score.catch_total(state) == 61
    assert score.primary_runs == records(12, 45) and state.catches_total == 59
    press(score, state, "u")
    assert not score.edited
    assert score.primary_run_catches is score.primary_run_entered is None
    assert score.catch_total(state) == 59


def test_a_catch_that_the_counter_confirms_later_does_not_change_it():
    score, state = practice(12, 45)
    press(score, state, "47" + ENTER)
    score.primary_runs = records(12, 46)
    assert score.primary_run_catches == [12, 47]
    assert score.catch_total(state.model_copy(update={"catches_total": 58})) == 59


@pytest.mark.parametrize(("keys", "total", "counts"), [
    (f"47{ENTER}s", 60, [12, 46]),          # one less than entered
    (f"ss47{ENTER}", 61, [12, 47]),         # the entered number counts, not what was taken before
    (f"ss47{ENTER}u", 57, [12, 43]),
    (f"47{ENTER}50{ENTER}", 64, [12, 50]),
    (f"47{ENTER}50{ENTER}u", 61, [12, 47]),
    (f"45{ENTER}", 59, [12, 45]),           # the counter was right, and the person says so
    (f"0{ENTER}", 14, [12, 0]),
    (f"0{ENTER}s", 14, [12, 0]),
    (f"0047{ENTER}", 61, [12, 47]),
    (f"47{ENTER}-", 60, [12, 47]),          # one of the others
    (f"-47{ENTER}", 60, [12, 47]),
    (f"d47{ENTER}d", 61, [12, 47]),
])
def test_it_goes_together_with_the_other_corrections(keys, total, counts):
    score, state = practice(12, 45, other=2)
    press(score, state, keys)
    assert (score.catch_total(state), score.primary_run_catches) == (total, counts)
    assert score.drop_total(state) == 2 - keys.count("d")


def test_the_total_holds_at_least_the_entered_length():
    score, state = practice(45)
    press(score, state, "---42" + ENTER)
    assert score.primary_run_catches == [42]
    assert score.catch_total(state) == 42
    press(score, state, "-")
    assert score.catch_total(state) == 42
    press(score, state, "u")
    assert score.catch_total(state) == 42 and score.primary_run_catches is None


def test_any_order_of_corrections_adds_up_and_can_be_undone():
    rng = random.Random(0)
    for _ in range(400):
        score, state = practice(*rng.choices(range(6), k=rng.randint(1, 4)), other=rng.randint(0, 3))
        history = [(score.catch_total(state), score.drop_total(state), score.primary_run_catches)]
        for _ in range(rng.randint(1, 25)):
            key = rng.choice(["-", "s", "a", "d", "p", "n", "u", f"{rng.randint(0, 9)}{ENTER}"])
            edits = len(score._edits)
            press(score, state, key, final=True)
            now = (score.catch_total(state), score.drop_total(state), score.primary_run_catches)
            if len(score._edits) > edits:
                if key in "-s":
                    assert now[0] == history[-1][0] - 1
                history.append(now)
            elif len(score._edits) < edits:
                history.pop()
            assert now == history[-1]
            counts, entered = now[2] or [], score.primary_run_entered or []
            assert now[0] >= sum(n for n, mine in zip(counts, entered) if mine)
            assert min(*now[:2], *counts) >= 0


def test_the_digits_can_be_taken_back_before_enter():
    score, state = practice(45)
    press(score, state, "48")
    assert score.hints(state) == ["Run 1: 45 catches -> 48_", "[Enter] save  [Backspace] delete"]
    press(score, state, BACKSPACE)
    assert score.typed == "4"
    press(score, state, "u")
    assert score.typed == ""
    press(score, state, "9" + ESCAPE + ENTER)
    assert not score.typed and not score.edited
    press(score, state, "12345")
    assert score.typed == "1234"


def test_no_other_key_works_between_the_digits_and_enter():
    score, state = practice(45, 3)
    press(score, state, "4s-dap7" + ENTER, final=True)
    assert score.primary_run_catches == [45, 47]
    assert score.catch_total(state) == 92 and not score.has_drop_edits
    press(score, state, "u", final=True)
    assert not score.edited


def test_digits_without_enter_do_not_reach_the_next_streak():
    score, state = practice(45)
    press(score, state, "4")
    running = state.model_copy(update={"run_active": True})
    press(score, running, "7" + ENTER)
    score.primary_runs = records(45, 20)
    after = state.model_copy(update={"catches_total": 65, "runs_completed": 2})
    press(score, after, ENTER)
    assert not score.typed and not score.edited
    press(score, after, "21" + ENTER)
    assert score.primary_run_catches == [45, 21]


def test_the_keys_correct_the_streak_that_the_large_number_shows():
    """The counter can open a streak for a few throws without a catch."""
    score, state = practice(45, 0)
    assert "[0-9] real length of run 1" in score.hints(state)
    press(score, state, "47" + ENTER)
    assert score.primary_run_catches == [47, 0]
    press(score, state, "s")
    assert score.primary_run_catches == [46, 0]
    large = LatestStreak().feed(0., 0, score.primary_runs, corrected=score.primary_run_catches)
    assert large.number == 46


def test_a_streak_without_any_counted_catch_can_get_its_length():
    score, state = practice(0)
    press(score, state, "5" + ENTER)
    assert score.primary_run_catches == [5] and score.catch_total(state) == 5
    large = LatestStreak().feed(0., 0, score.primary_runs, corrected=score.primary_run_catches)
    assert large.number == 5


def test_without_a_streak_there_is_nothing_to_enter():
    score, state = practice(other=1)
    press(score, state, "47" + ENTER)
    assert not score.typed and not score.edited
    assert not any("[0-9]" in line for line in score.hints(state))


@pytest.fixture()
def score_window(monkeypatch):
    """Runs the score window with these keys. Returns its pictures."""
    def run(score, state, keys):
        pictures, waiting = [], [*keys]
        monkeypatch.setattr(live.cv2, "imshow", lambda _, image: pictures.append(image))
        monkeypatch.setattr(live.cv2, "waitKey", lambda _: ord(waiting.pop(0)))
        monkeypatch.setattr(live.cv2, "getWindowProperty", lambda *_: 1)
        monkeypatch.setattr(live.cv2, "destroyWindow", lambda _: None)
        _review_score(score, state)
        assert not waiting
        return pictures
    return run


def test_enter_saves_the_number_before_it_closes_the_score_window(score_window):
    score, state = practice(12, 45)
    pictures = score_window(score, state, f"47{ENTER}{ENTER}")
    assert score.primary_run_catches == [12, 47]
    assert len(pictures) == 4 and len({image.tobytes() for image in pictures}) == 4
    assert len({image.shape for image in pictures}) == 1


def test_escape_removes_the_digits_before_it_closes_the_score_window(score_window):
    score, state = practice(45)
    pictures = score_window(score, state, f"47{ESCAPE}{ESCAPE}")
    assert not score.edited
    assert np.array_equal(pictures[0], pictures[-1])


def test_the_score_window_can_put_a_split_streak_right(score_window):
    """The counter saw 47 catches as 20 and 25. The whole length goes to one part, 0 to the other."""
    score, state = practice(12, 20, 25)
    score_window(score, state, f"47{ENTER}p0{ENTER}ppps nn{ENTER}")
    assert score.primary_run_catches == [11, 0, 47]
    assert score.primary_run_entered == [False, True, True]
    assert score.catch_total(state) == 58


def test_digits_typed_before_the_end_stay_with_their_streak(score_window):
    """The last analysis can find another streak after the person began to type."""
    score, state = practice(45)
    press(score, state, "47")
    score.primary_runs = records(45, 3)
    score_window(score, state.model_copy(update={"catches_total": 48, "runs_completed": 2}), ENTER * 2)
    assert score.primary_run_catches == [47, 3]


@pytest.fixture()
def session(tmp_path, monkeypatch):
    """Two streaks and the break after each. ``keys`` maps a streak to what is typed after it."""
    first, second = simulate_cascade(n_throws=12, seed=1).detections, simulate_cascade(n_throws=8, seed=2).detections
    later = [d.model_copy(update={"frame_idx": d.frame_idx + 450, "t": d.t + 15}) for d in second]
    video, dets = tmp_path / "practice.mp4", tmp_path / "dets.jsonl"
    write_test_video(video, n_frames=900, fps=30.)
    save_detections_jsonl(first + later, dets)

    def run(name, keys=None):
        shown, waiting = [], {n: [*typed] for n, typed in (keys or {}).items()}

        def key(_delay):
            large, lines = shown[-1]
            now = waiting.get(int(lines[0].split()[1])) if lines[0].startswith("runs ") else None
            return ord(now.pop(0)) if now and large and large.final else -1

        monkeypatch.setattr(live, "draw_live_text", lambda _, large, lines: shown.append((large, list(lines))))
        monkeypatch.setattr(live.cv2, "imshow", lambda *_: None)
        monkeypatch.setattr(live.cv2, "waitKey", key)
        monkeypatch.setattr(live.cv2, "destroyAllWindows", lambda: None)
        result = CliRunner().invoke(app, ["live", str(video), "--detections", str(dets), "--display",
                                          "--out", str(tmp_path / name)])
        assert result.exit_code == 0, result.output
        assert not any(waiting.values())
        report = json.loads((tmp_path / name / "live_session.json").read_text())
        del report["last_analysis_ms"]
        return shown, report, result.output
    return run


def test_a_typed_length_reaches_the_window_the_file_and_the_summary(session):
    _, automatic, _ = session("automatic")
    first, second = [run["catches"] for run in automatic["primary_runs"]["records"]]
    shown, report, output = session("typed", {1: f"47{ENTER}"})
    total = automatic["catches_total"] - first + 47
    assert report.pop("practice") == {
        "catches_total": total, "manually_removed": 0, "manually_added": 47 - first,
        "primary_run_catches": [47, second], "primary_run_entered": [True, False]}
    assert report == automatic
    large = [text for text, _ in shown if text]
    assert [text.final for text in large if text.number == 47 and not text.words.startswith("last")] == [
        True] * sum(text.number == 47 for text in large)
    assert {text.words for text in large if text.words.startswith("last ")} == {"last 47"}
    lines = [line for _, small in shown for line in small]
    assert f"Run 1: {first} catches -> 47_" in lines
    assert f"Practice {automatic['catches_total'] - second - first + 47} catches" in lines
    assert "Practice runs: 47  best 47" in lines and "[u] undo entered length" in lines
    assert f"catches {first} (you entered 47)  no drop seen" in output
    assert f"Practice total: {total} catches ({47 - first} manually added)" in output
    assert f"Practice runs: last {second} catches, best 47 catches" in output


def test_the_same_number_is_saved_as_the_word_of_the_person(session):
    _, automatic, _ = session("automatic")
    first, second = [run["catches"] for run in automatic["primary_runs"]["records"]]
    _, report, output = session("typed", {2: f"{second}{ENTER}"})
    assert report["practice"] == {"catches_total": automatic["catches_total"], "manually_removed": 0,
                                  "primary_run_catches": [first, second], "primary_run_entered": [False, True]}
    assert f"catches {second} (you entered {second})" in output
    assert "Practice total" not in output


@pytest.mark.parametrize("keys", [f"47{ENTER}u", "47"])
def test_undone_or_without_enter_the_file_is_the_automatic_one(session, keys):
    _, automatic, _ = session("automatic")
    _, report, output = session("typed", {2: keys})
    assert report == automatic
    assert "entered" not in output and "Practice" not in output
