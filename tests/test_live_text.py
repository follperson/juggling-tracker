"""What a juggler reads in the live window, and when."""
from itertools import groupby

import numpy as np
import pytest

from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline import live, live_text
from juggletrack.pipeline.live import PracticeScore, run_live
from juggletrack.pipeline.live_text import SETTLE_S, LargeText, LatestStreak, dim_live_text, draw_live_text, places
from juggletrack.pipeline.realtime import RunRecord
from juggletrack.sim import simulate_cascade
from tests.helpers import write_test_video


def _streak(catches, drops=0):
    return RunRecord(start_t=0, end_t=1, catches=catches, throws=catches, drops=drops, end_reason="close")


def _reads(moments, **options):
    """What stands there after each (time, running count, closed streaks)."""
    screen = LatestStreak()
    return [screen.feed(t, running, records, **options) for t, running, records in moments]


def test_nothing_large_before_the_first_catch():
    assert _reads([(0, 0, []), (1, 0, [_streak(0)])]) == [None, None]


def test_the_running_streak_counts_up_in_yellow():
    first, second = _reads([(1, 3, []), (9, 5, [_streak(17)])])
    assert first == LargeText(3, final=False)
    assert second == LargeText(5, final=False, words="last 17")


@pytest.mark.parametrize("drops,words", [(0, "no drop seen"), (1, "drop"), (2, "2 drops")])
def test_a_closed_streak_says_how_it_ended_once_nothing_changes(drops, words):
    streaks = [_streak(28, drops)]
    assert _reads([(9, 28, []), (10, 0, streaks), (11.4, 0, streaks), (11.5, 0, streaks), (60, 0, streaks)]) == [
        LargeText(28, final=False),
        *[LargeText(28, final=False, words="counting")] * 2,
        *[LargeText(28, final=True, words=words)] * 2,
    ]


@pytest.mark.parametrize("later,number,words", [
    (_streak(29), 29, "no drop seen"), (_streak(28, 1), 28, "drop"),
])
def test_a_late_change_turns_the_number_yellow_again(later, number, words):
    before, changed, still, after = _reads([
        (10, 0, [_streak(28)]), (15, 0, [_streak(28)]), (16, 0, [later]), (17.4, 0, [later]), (17.5, 0, [later]),
    ])[1:]
    assert before == LargeText(28, final=True, words="no drop seen")
    assert changed == still == LargeText(number, final=False, words="counting")
    assert after == LargeText(number, final=True, words=words)


def test_the_last_number_stays_until_the_next_streak_has_a_catch():
    opened, failed, counted = _reads([
        (10, 0, [_streak(28, 1)]), (20, 0, [_streak(28, 1)]), (22, 0, [_streak(28, 1), _streak(0, 1)]),
        (25, 1, [_streak(28, 1), _streak(0, 1)]),
    ])[1:]
    assert opened == failed == LargeText(28, final=True, words="drop")
    assert counted == LargeText(1, final=False, words="last 28")


def test_a_late_catch_reaches_the_streak_before_the_running_one():
    assert _reads([(10, 4, [_streak(28)]), (11, 5, [_streak(29)])])[1].words == "last 29"


def test_the_number_follows_a_correction_and_stays_white():
    screen = LatestStreak()
    streaks = [_streak(17), _streak(28, 1)]
    screen.feed(10, 0, streaks)
    screen.feed(12, 0, streaks)
    assert screen.feed(12.1, 0, streaks, corrected=[17, 27]) == LargeText(27, final=True, words="drop")
    assert screen.feed(12.2, 0, streaks, corrected=[17, 0]) == LargeText(0, final=True, words="drop")
    assert screen.feed(20, 1, streaks, corrected=[17, 27]).words == "last 27"


def test_one_hint_and_only_with_a_final_number():
    hints = {"not recording", "add light", "step back"}
    moments = [(10, 0, [_streak(28)]), (12, 0, [_streak(28)]), (20, 3, [_streak(28)])]
    assert [text.hint for text in _reads(moments, hints=hints)] == ["", "step back", ""]
    assert _reads(moments, hints=hints - {"step back"})[1].hint == "add light"
    assert _reads(moments, hints={"not recording"})[1].hint == "not recording"


@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080), (640, 480), (1080, 1920)])
@pytest.mark.parametrize("large", [
    None, LargeText(3, final=False), LargeText(128, final=True, words="no drop seen", hint="not recording"),
])
def test_every_small_line_has_its_own_place_in_the_picture(monkeypatch, size, large):
    width, height = size
    drawn = []
    monkeypatch.setattr(live_text, "draw_hud", lambda frame, line, y, x: drawn.append((line, x, y)))
    lines = [f"line {i}" for i in range(19)]
    draw_live_text(np.zeros((height, width, 3), np.uint8), large, lines)
    assert [line for line, _, _ in drawn] == lines
    spots = [(x, y) for _, x, y in drawn]
    scale = min(size) / 480
    assert all(0 < x < width / scale and 12 < y < height / scale for x, y in spots)
    # A line can be as long as the picture is wide, so no two share a row.
    rows = sorted(y for _, y in spots)
    assert min(b - a for a, b in zip(rows, rows[1:])) > 15


def test_lines_without_room_below_the_large_number_continue_beside_it():
    assert places(3, 480, right=200, below=400) == [(10, 424), (10, 448), (10, 472)]
    assert places(3, 480, right=200, below=430) == [(10, 454), (210, 24), (210, 48)]


@pytest.mark.parametrize("text", ["0123456789", *live_text.HINTS, "no drop seen", "counting", "last 17"])
def test_no_letter_is_cut_off(text):
    image = live_text._drawn(text, 72, (240, 240, 240)).max(axis=2)
    assert image.any()
    assert not np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]]).any()


@pytest.fixture()
def practice(tmp_path, monkeypatch):
    """Two streaks, the first with a drop. Returns the score and what stood there at each time."""
    dropped = simulate_cascade(n_throws=12, drop_at_throw=11, seed=1).detections
    whole = [d.model_copy(update={"frame_idx": d.frame_idx + 450, "t": d.t + 15})
             for d in simulate_cascade(n_throws=8, seed=2).detections]
    video = tmp_path / "practice.mp4"
    write_test_video(video, n_frames=900, fps=30.)

    def run(press=lambda large: None):
        read, times = [], []
        monkeypatch.setattr(live, "draw_live_text", lambda frame, large, lines: read.append(large))
        monkeypatch.setattr(live.cv2, "imshow", lambda *_: None)
        monkeypatch.setattr(live.cv2, "waitKey", lambda _: ord(press(read[-1]) or "x"))
        monkeypatch.setattr(live.cv2, "destroyAllWindows", lambda: None)
        score = PracticeScore()
        run_live(str(video), FakeDetector(dropped + whole), practice=score,
                 on_state=lambda state, _: times.append(state.t))
        return score, list(zip(times, read, strict=True))
    return run


def test_a_practice_from_the_first_catch_to_the_last_ending(practice):
    score, read = practice()
    first, second = [run.catches for run in score.primary_runs]
    assert [run.drops for run in score.primary_runs] == [1, 0]
    stages = [(key, [large.number for _, large in group]) for key, group in groupby(
        ((t, large) for t, large in read if large), key=lambda item: (item[1].final, item[1].words))]
    assert [key for key, _ in stages] == [
        (False, ""), (False, "counting"), (True, "drop"), (False, f"last {first}"), (False, "counting"),
        (True, "no drop seen"),
    ]
    assert all(numbers == sorted(numbers) for _, numbers in stages)
    assert [numbers[-1] for _, numbers in stages[2::3]] == [first, second]


def test_the_ending_waits_until_nothing_has_changed(practice):
    _, read = practice()
    changed, turned_white = 0., []
    for (_, before), (t, now) in zip(read, read[1:]):
        if (before and before.number) != (now and now.number):
            changed = t
        if now and now.final and not before.final:
            turned_white.append(t - changed)
    assert len(turned_white) == 2 and min(turned_white) >= SETTLE_S - .001


def test_the_large_number_follows_the_correction_key(practice):
    keys = ["s"]
    score, read = practice(lambda large: keys.pop() if keys and large and large.final else None)
    first = score.primary_runs[0].catches
    after = [large for _, large in read if large and large.words == "drop"]
    assert list(dict.fromkeys(after)) == [
        LargeText(first, final=True, words="drop"), LargeText(first - 1, final=True, words="drop")]
    assert any(large and large.words == f"last {first - 1}" for _, large in read)


def test_marks_of_the_balls_stay_bright_behind_the_text():
    frame = np.full((720, 1280, 3), 90, np.uint8)
    large = LargeText(8, final=True, words="drop")
    dim_live_text(frame, large, ["history: 8"])
    assert (frame[5, 5] == 30).all() and (frame[5, 1200] == 90).all()
    frame[4:9, 4:9] = (0, 255, 255)
    draw_live_text(frame, large, ["history: 8"])
    assert (frame[4:9, 4:9] == (0, 255, 255)).all()
