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
# What a Mac gives for the keys that write no character, and for Enter on the number pad.
LEFT, RIGHT, F5, F10, F24, PAGE_DOWN, CLEAR = "\uf702\uf703\uf708\uf70d\uf71b\uf72d\uf739"
PAD_ENTER = "\x03"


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


@pytest.mark.parametrize("enter", [ENTER, "\n", PAD_ENTER])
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
    (f"00047{ENTER}", 61, [12, 47]),
    (f"47{ENTER}-", 60, [12, 47]),
    (f"-47{ENTER}", 60, [12, 47]),
    (f"d47{ENTER}d", 61, [12, 47]),
])
def test_it_goes_together_with_the_other_corrections(keys, total, counts):
    score, state = practice(12, 45, other=2)
    press(score, state, keys)
    assert (score.catch_total(state), score.primary_run_catches) == (total, counts)
    assert score.drop_total(state) == 2 - keys.count("d")


def test_a_catch_off_the_total_stays_off_in_the_next_break():
    score, state = practice(45)
    press(score, state, "47" + ENTER + "-")
    assert score.catch_total(state) == 46
    score.primary_runs = records(45, 20)
    assert score.catch_total(state.model_copy(update={"catches_total": 65})) == 66


def test_any_order_of_corrections_adds_up_and_can_be_undone():
    rng = random.Random(0)
    for _ in range(400):
        automatic = rng.choices(range(6), k=rng.randint(1, 4))
        score, state = practice(*automatic, other=rng.randint(0, 3))
        run = max((i for i, n in enumerate(automatic) if n), default=len(automatic) - 1)
        # What the person sees, computed from the keys alone: total, drops, streaks. Then the
        # streak that the edit changed.
        history = [(state.catches_total, len(automatic), automatic, None)]
        for _ in range(rng.randint(1, 25)):
            key = rng.choice(["-", "s", "a", "d", "p", "n", "u", f"{rng.randint(0, 9)}{ENTER}"])
            press(score, state, key, final=True)
            total, drops, streaks, changed = history[-1]
            if key == "u":
                if len(history) > 1:
                    history.pop()
                    run = run if changed is None else changed
            elif key == "p":
                run = max(run - 1, 0)
            elif key == "n":
                run = min(run + 1, len(automatic) - 1)
            elif key == "a" or (key == "d" and drops):
                history.append((total, drops + (1 if key == "a" else -1), streaks, None))
            elif key == "-" and total > 0:
                history.append((total - 1, drops, streaks, None))
            elif key[0].isdigit() or (key == "s" and total > 0 and streaks[run]):
                length = int(key[0]) if key[0].isdigit() else streaks[run] - 1
                history.append((total + length - streaks[run], drops,
                                [*streaks[:run], length, *streaks[run + 1:]], run))
            total, drops, streaks, _ = history[-1]
            assert (score.catch_total(state), score.drop_total(state), score.run) == (max(0, total), drops, run)
            assert (score.primary_run_catches or automatic) == streaks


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
    after = state.model_copy(update={"t": 120, "catches_total": 65, "runs_completed": 2})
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


@pytest.mark.parametrize("gap", [.1, .2, .5, .9])
def test_a_number_begun_before_the_streak_closes_is_saved_whole_or_not_at_all(gap):
    saved = {}
    for start in np.arange(-3, 1, .05).round(2):
        score, state = practice(12, 45)
        for i, key in enumerate("147" + ENTER):
            t = start + i * gap
            press(score, state.model_copy(update={"t": 100 + t, "run_active": bool(t < 0)}), key)
        saved[start] = score.primary_run_catches
    assert all(counts == ([12, 147] if start >= 0 else None) for start, counts in saved.items())


def test_a_second_after_the_digits_that_came_too_early_a_number_counts_again():
    score, state = practice(45)
    press(score, state.model_copy(update={"t": 99.9, "run_active": True}), "4")
    press(score, state.model_copy(update={"t": 100.1}), "7")
    press(score, state.model_copy(update={"t": 101.2}), "47" + ENTER)
    assert score.primary_run_catches == [47]


def test_enter_ends_the_number_that_came_too_early():
    """Nothing was saved, so the person types it again at once."""
    score, state = practice(45)
    press(score, state.model_copy(update={"t": 99.9, "run_active": True}), "4")
    press(score, state.model_copy(update={"t": 100.1}), "7" + ENTER)
    assert not score.edited
    press(score, state.model_copy(update={"t": 100.3}), "47" + ENTER)
    assert score.primary_run_catches == [47]


def test_a_streak_between_two_digits_spoils_the_number():
    score, state = practice(45)
    press(score, state, "1")
    score.handle_key(255, state.model_copy(update={"t": 100.2, "run_active": True}))
    press(score, state.model_copy(update={"t": 100.4}), "47" + ENTER)
    assert not score.edited


def test_removed_catches_and_an_entered_length_both_count():
    score, state = practice(3)
    press(score, state, "----" + "0" + ENTER)      # the fourth does nothing, the total is 0
    score.primary_runs = records(3, 40)
    assert score.catch_total(state.model_copy(update={"catches_total": 43})) == 43 - 3 - 3


def test_after_a_late_catch_the_keys_follow_the_large_number():
    score, state = practice(2, 0)
    assert "[-] catch -1  [s] run 1 & total -1" in score.hints(state)
    press(score, state, "9" + ENTER)
    score.primary_runs = records(2, 2)
    later = state.model_copy(update={"catches_total": 4})
    assert "[-] catch -1  [s] run 2 & total -1" in score.hints(later)
    press(score, later, "3" + ENTER)
    assert score.primary_run_catches == [9, 3]


def test_a_late_catch_does_not_move_the_number_that_is_being_typed():
    score, state = practice(2, 0)
    press(score, state, "9")
    score.primary_runs = records(2, 2)
    press(score, state.model_copy(update={"catches_total": 4}), ENTER)
    assert score.primary_run_catches == [9, 2]


def test_a_break_offers_no_other_streak():
    score, state = practice(12, 45)
    press(score, state, "p47" + ENTER)
    assert score.primary_run_catches == [12, 47]


def test_a_streak_without_any_counted_catch_can_get_its_length():
    score, state = practice(0)
    press(score, state, "5" + ENTER)
    assert score.primary_run_catches == [5] and score.catch_total(state) == 5
    assert "Practice 5 catches" in score.hints(state)
    # Another one follows. The keys and the large number stay with the streak that has catches.
    score.primary_runs = records(0, 0)
    large = LatestStreak().feed(0., 0, score.primary_runs, corrected=score.primary_run_catches)
    assert large.number == 5
    press(score, state, "s")
    assert score.primary_run_catches == [4, 0]


def test_the_hint_does_not_offer_to_shorten_a_streak_at_zero():
    score, state = practice(12, 45)
    assert "[-] catch -1  [s] run 2 & total -1" in score.hints(state)
    press(score, state, "0" + ENTER)
    assert "[-] catch -1" in score.hints(state)


def test_without_a_streak_there_is_nothing_to_enter():
    score, state = practice(other=1)
    press(score, state, "47" + ENTER)
    assert not score.typed and not score.edited
    assert not any("[0-9]" in line for line in score.hints(state))


@pytest.fixture()
def words(monkeypatch):
    """What the score window says after these keys, from top to bottom."""
    def read(score, state, keys=""):
        said = []
        press(score, state, keys, final=True)
        with monkeypatch.context() as patch:
            patch.setattr(live.cv2, "putText", lambda _, message, place, *rest: said.append((place[1], message)))
            live._score_view(score, state)
        return [message for _, message in sorted(said)]
    return read


def test_the_score_window_shows_the_chosen_streak(words):
    score, state = practice(12, 45, other=2)
    assert words(score, state) == [
        "[Enter] Done", "Practice score", "Catches", "Drops seen", "2", "59", "Automatic 2", "Automatic 59",
        "Run 2 of 2:  45", "Automatic 45", "Best run 45",
        "[-] Remove a catch", "[a] Add a missed drop", "[d] Remove a drop", "[s] This run and total -1",
        "[0-9] Type this run's real length", "[p] [n] Previous, next run"]
    typing = words(score, state, "47")
    assert typing[0] == "[Enter] Save" and "Run 2 of 2:  45 -> 47_" in typing
    assert [line for line in typing if line.startswith("[")] == ["[Enter] Save", "[Backspace] Delete a digit"]
    entered = words(score, state, ENTER)
    assert {"61", "Automatic 59", "Run 2 of 2:  47", "Automatic 45", "Best run 47", "[u] Undo last edit"} < {*entered}
    first = words(score, state, "p0" + ENTER)
    assert {"49", "Run 1 of 2:  0", "Automatic 12", "Best run 47"} < {*first}
    assert not any("[s]" in line for line in first)


def test_a_corrected_number_of_drops_is_no_longer_only_what_was_seen(words):
    score, state = practice(12)
    for keys, label, total in (("", "Drops seen", "1"), ("-", "Drops seen", "1"), ("a", "Drops", "2"),
                               ("d", "Drops", "1"), ("uu", "Drops seen", "1")):
        said = words(score, state, keys)
        assert [line for line in said if line.startswith("Drops")] == [label]
        assert {total, "Automatic 1"} < {*said}


def test_undo_in_the_score_window_shows_the_streak_that_it_changes(words):
    score, state = practice(12, 20, 25)
    assert "Run 2 of 3:  0" in words(score, state, f"47{ENTER}p0{ENTER}")
    assert "Run 2 of 3:  20" in words(score, state, "u")
    assert "Run 3 of 3:  25" in words(score, state, "u")


def test_the_score_window_without_or_with_one_streak(words):
    assert not any("run" in line.lower() for line in words(*practice(other=2)))
    assert "[p] [n] Previous, next run" not in words(*practice(45))


@pytest.fixture()
def score_window(monkeypatch):
    """Runs the score window with these keys. Returns its pictures."""
    def run(score, state, keys):
        pictures, waiting = [], [*keys]
        monkeypatch.setattr(live.cv2, "imshow", lambda _, image: pictures.append(image))
        monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: ord(waiting.pop(0)))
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


# On Linux, Enter has a longer code, and Num Lock adds to it.
@pytest.mark.parametrize("enter", [ENTER, PAD_ENTER, "\uff0d", "\U0010ff0d"])
def test_enter_works_with_the_codes_of_each_system(score_window, enter):
    score, state = practice(45)
    score_window(score, state, f"47{enter}{enter}")
    assert score.primary_run_catches == [47]


def test_the_arrow_keys_choose_a_streak_in_the_score_window(score_window):
    score, state = practice(12, 20, 25)
    score_window(score, state, f"{RIGHT}s{LEFT}s{LEFT}{LEFT}s{RIGHT}s{ENTER}")
    assert score.primary_run_catches == [11, 18, 24]


@pytest.mark.parametrize("key", [LEFT, RIGHT, F5, F10, F24, PAGE_DOWN, CLEAR])
def test_a_key_without_a_character_is_no_enter_and_no_digit(score_window, key):
    score, state = practice(45)
    score_window(score, state, f"{key}4{key}7{key}{PAD_ENTER}{key}{PAD_ENTER}")
    assert score.primary_run_catches == [47] and score.catch_total(state) == 47


def test_a_digit_from_the_streak_does_not_lock_the_score_window(score_window):
    """The clock of the session stands still there."""
    score, state = practice(45)
    press(score, state.model_copy(update={"run_active": True}), "1")
    score_window(score, state, f"47{ENTER}{ENTER}")
    assert score.primary_run_catches == [47]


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
        monkeypatch.setattr(live.cv2, "waitKeyEx", key)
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
    assert f"catches {first} (your count 47)  no drop seen" in output
    assert f"Practice total: {total} catches ({47 - first} manually added)" in output
    assert f"Practice runs: last {second} catches, best 47 catches" in output


def test_the_same_number_is_saved_as_the_word_of_the_person(session):
    _, automatic, _ = session("automatic")
    first, second = [run["catches"] for run in automatic["primary_runs"]["records"]]
    _, report, output = session("typed", {2: f"{second}{ENTER}"})
    assert report["practice"] == {"catches_total": automatic["catches_total"], "manually_removed": 0,
                                  "primary_run_catches": [first, second], "primary_run_entered": [False, True]}
    assert f"catches {second} (your count {second})" in output
    assert "Practice total" not in output


@pytest.mark.parametrize("keys", [f"47{ENTER}u", "47", f"47{RIGHT}{F10}", PAGE_DOWN])
def test_undone_or_without_enter_the_file_is_the_automatic_one(session, keys):
    _, automatic, _ = session("automatic")
    _, report, output = session("typed", {2: keys})
    assert report == automatic
    assert "your count" not in output and "Practice" not in output


def test_the_summary_calls_the_streak_last_that_the_window_showed(tmp_path, monkeypatch):
    def run(_source, _detector, *, practice, **_options):
        score, state = PracticeScore(primary_runs=records(45, 0)), RealtimeState(t=20, catches_total=45, runs_completed=2)
        press(score, state, "47" + ENTER + "s")
        practice.primary_runs, practice._edits = score.primary_runs, score._edits
        return state, 30.

    dets = tmp_path / "dets.jsonl"
    write_test_video(tmp_path / "v.mp4", n_frames=2, fps=30.)
    save_detections_jsonl([], dets)
    monkeypatch.setattr(live, "run_live", run)
    result = CliRunner().invoke(app, ["live", str(tmp_path / "v.mp4"), "--detections", str(dets), "--no-display"])
    assert result.exit_code == 0, result.output
    assert "catches 45 (your count 46)" in result.output
    assert "Primary runs: last 45 catches, best 45 catches" in result.output
    assert "Practice runs: last 46 catches, best 46 catches" in result.output
