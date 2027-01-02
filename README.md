# juggletrack

Physics-first juggling tracker: detects juggling balls in video, verifies them
against ballistic physics, and counts throws, catches, runs, and drops — offline
on recorded video or live from a webcam.

**How it works:** a fine-tuned YOLO detector proposes ball positions; everything
downstream is physics. Detections only count when they lie on a fitted parabolic
arc (gravity is the precision filter), catches/throws come from arcs crossing an
estimated hand line, runs chain periodic arcs, and drops need agreeing signals.
A ball that touches the hand and keeps falling freely past it is a drop too.
Catches are counted per-arc, not per-tracked-ID, so identity switches don't
corrupt counts.

## Setup

```bash
uv sync --locked
```

On Linux, HDR phone recordings reach the detector in other colors than on an Apple
chip Mac, so counts can differ
([issue 183](https://github.com/follperson/juggling-tracker/issues/183)).

Inference commands use `--model`, then `JUGGLETRACK_MODEL`, then
`models/juggletrack-v3/best.pt` relative to the working directory. This is the
fine-tuned yolo11n v3 detector used in the recorded benchmarks.

Weights are not included in Git and are not distributed. Copy a v3 checkpoint
to that location, point `--model` at it, or set
`JUGGLETRACK_MODEL=/absolute/path/to/best.pt`. To experiment with the
stock detector, explicitly pass `--model yolo11n.pt` (Ultralytics may download
it). Missing default weights produce an actionable error. Saved-detection
replay and motion labeling do not need ball-detector weights.

## Usage

Live webcam demo (press `q` to quit; prints the session summary):

```bash
uv run juggletrack live 0 --model models/juggletrack-v3/best.pt --display
```

On a Mac, the screen stays on while the live window shows the webcam.

One large number shows the count of your latest streak, sized to be read from
about 3 m away. It is yellow while it can still change. When the streak is over
and the number has stayed the same for 1.5 seconds, it turns white. The words
below it then say `drop` or `no drop seen`, and one short hint can follow, such
as `step back`. While you juggle, the words show the streak before, such as
`last 17`. A late catch or drop can still turn the number yellow again. With
color recovery, the large number covers primary catches only.

To see an early estimate while you juggle, add `--preview-catches`.
The live window shows **Pending catches** separately while the tracker
checks recent landings. The number can fall when a catch confirms or
a candidate disappears. A dropped ball may briefly show as pending.
The streak, history and saved totals still use confirmed catches.
With color recovery, the preview covers primary catches only.

To check which way your high throws travel while you practice, try
[`live 0 --pattern-motion`](docs/pattern-recognition.md#watch-the-directions-while-you-practice).
This experimental cue shows the high and low directions on screen when it
sees a repeated exchange. It leaves the count alone.

Place the camera so that the picture shows at least 0.8 m from bottom to top
where you juggle. A closer view may not count your catches at all. Low, quick
throws need more room. An upright phone works as long as your throws stay in
the picture. To count throws of 1 m or more to the side, show about four times
that distance from side to side.

Leave at least a quarter of the picture free below your hands. A dropped ball
counts only when the tracker sees it fall well below them. In a test of ten
recordings with a newer detector, `live` found 12 of 25 drops as filmed. It found
3 after the balls were moved down until the hands were a tenth of the picture
above its lower edge. The number of catches in a streak hardly changed.

When two throws leave the picture at the top, or two at the sides, within four
seconds, the terminal says so, once for each. The live window shows the advice
while no streak is being counted and hides it when the next streak starts.
Without a hint, some throws can still leave the picture: the check doesn't
notice all of them. A hint about the sides can be wrong when you walk out of the
picture with balls in your hands or a dropped ball rolls out. A camera needs at
least 20 frames a second for the check.

`analyze` makes the same check on a recording. When it notices such throws, one
line after the totals names the edge, gives an example time and tells you how
to place the camera next time. When throws left at the top and at the sides, it
names the top. If the line is missing, that does not prove that every throw
stayed in the picture.

Both commands also say when your hands were too close to the lower edge during a
streak of at least three catches. `live` prints it once, after the first such
streak, and its window shows it after each one. `analyze` prints it after the
totals. Check the room below your hands yourself, because this hint often stays
away. It works only when the tracker follows the balls down to your hands. When
it loses them higher up, for example because they blur, it takes that height for
your hands. In two test videos where that happened, it also missed many catches.

`live` needs enough pictures from a webcam. When fewer than 20 a second arrive over ten
seconds, the terminal says so and names the cause, once for each: this computer is too
busy, or the camera sends too few. When it cannot tell, it gives the advice for both.
The window repeats it between streaks for as long as it lasts. One long pause does not
count. `live_session.json` keeps the slowest ten seconds, judged the same way, and the
average with all pauses. It has neither when there are too few pictures to tell, for
example in a session of under five seconds. In a test of 14 recordings with a newer
detector, `live` got 8 of 23 streaks right as filmed. With pictures left out, it got 5
or 6 right at 20 pictures a second and 0 to 5 at 15.

On a new webcam, add `--check-framing` to try an experimental setup check.
Toss one ball several times at practice height. If it repeatedly disappears
near an edge, the preview may suggest stepping back. When the background
shifts across both sides of the preview, the check can clear the old hint
and start fresh. If the hint sticks after you move the camera, press `r` to
reset it. **Inconclusive** means you check your framing yourself.

If the detector loses a faint ball near the top, the preview can follow
its outline for up to 0.15 seconds after the first missed detection.
A visible turn back into the picture can prevent an unnecessary suggestion
to step back. Keep tossing one ball at a time. A similar object or a
busy background can still fool the check.

The warm-up and replay show the whole throw with instructions underneath.
The overview fits within 640 pixels. The detector sees the original camera frame.

If the ball looks small, press `z` during warm-up or replay. The side panel
shows a 128 × 128 crop from the original frame at twice its size. Look for
space between the ball and the blue area outside the camera view. The panel
follows the highest-scoring detection, which can be the wrong object. Check
it against the full view. Press `z` again to hide the panel.

When a single ball disappears from the detections, **Last position**
shows fresh pixels at that spot for up to 0.15 seconds. If recent motion
could carry the ball out of the crop, the panel switches to **1x**.
You see a wider 256 × 256 area at the original resolution. The center
stays put. A fast ball can still leave the panel, so check the overview
too. A tie, a longer gap or a miss after multiple detections leaves
the panel blank.

If the zoom keeps showing the background or a hand instead of a nearby
ball, press **3** during live setup to try a 320-pixel detector input.
Toss again and press **6** to return to 640. The number on screen shows
the current size. Switching clears old hints and replay frames. Space
keeps your choice for practice. The camera picture and recording keep
their original resolution.

These keys appear with PyTorch `.pt` weights at 320 or 640 unless you
set a separate color calibration size. They work before practice, outside
replay. Smaller inputs can lose distant balls or cause false drops.
[One drill showed both benefits and risks](docs/practice-results.md#trying-a-second-detector-size-during-setup).

After a catch, press `p` to replay up to two seconds of warm-up at half
speed. Check for space above the ball and around your hands. If setup
detects a camera adjustment, replay tries to start in the new view.
With only one frame in that view, it starts paused.

Press `j` to step back one frame, even into the previous view, or `k` to
go forward one. The picture stays paused while you step through the
throw or use `z` to zoom. Press `p` to return to the live camera.
Unpaused replay ends automatically.

Replay holds up to 121 preview frames and their detail crops in memory.
It cannot show anything outside the camera view. Returning to live or
pressing `r` clears the replay and the old hint.

Press Space even during replay to start counting from the next fresh
camera frame, or `q` to cancel. Warm-up throws stay out of the session
and the frame limit. This requires a display and a webcam index.

If the camera stops during setup or before the first practice frame,
reconnect it and press **C** within 30 seconds to retry the same camera
index. Check the new preview in case the index now points to a different
camera. Your detector size stays selected. Press Space again to start,
or **Q** to quit and leave the previous session untouched.

To fix a score between runs, focus the live window.

- Type the number of catches that you counted, such as `47`, and press Enter.
  The number replaces the count of the streak that the large number shows, and
  the practice total changes by the difference. Backspace or `u` removes a
  digit. The other correction keys do nothing until you press Enter. Digits
  without Enter are not saved. As with all of these keys, a streak must have
  closed, about two seconds after its last flight. If you begin a number
  before that, all of it is ignored. Press Enter and type it again.
- Press `s` to subtract one from that streak and the practice total. The large
  number follows. The window shows the last five practice runs and your
  adjusted best. A run at zero stays at zero.
- Press `-` to remove one catch from the session total alone. At 0 it does
  nothing. Catches that you removed with `-` and a length that you enter later
  both count, even if the total already shows 0.
- Press `d` to subtract one false drop from the practice total. It belongs to
  no streak, so the large words stay as they are.
- Press `u` to undo the latest correction, even during a later break.

The closing summary includes the practice total if it differs from the
automatic one and, after a streak edit, the adjusted last and best runs.
Automatic counts, run records, timestamps and color cohorts stay unchanged.
With `--out`, `live_session.json` saves `practice.catches_total` and
`practice.manually_removed` while corrections remain. When you entered more
catches than you removed, that is 0 and `practice.manually_added` holds the
difference. If a streak correction remains, `practice.primary_run_catches`
lists adjusted counts in the same order as `primary_runs.records`, which keep
the automatic counts. If you entered a length,
`practice.primary_run_entered` says in the same order for which streaks, also
when you entered the same number.

A number that you entered stays, even if the counter confirms another catch
of that streak later. If the counter split a streak in two, enter the whole
length for the last part. The first part stays in the total until you set it to
0, for which you need the score window of `--review-score`. If the counter
missed a streak completely, you cannot enter it: the number would replace the
streak before it. While you type, the window names the run and its count.
Catches that color recovery added stay in the total on top of the length that
you enter.

During a break, the window shows the adjusted drop count. To correct
the final score, run `juggletrack live 0 --review-score`. Press `q` to
stop the camera. The score window opens after the last confirmations,
including when a file ends or you reach `--max-frames`.

Use the break keys above, plus `p` and `n` (on a Mac also the left and right
arrow keys) to go to the previous or next streak, and `a` to add a missed
drop. For example, if the tracker counted
your last slip as a catch, press `s` to subtract the catch from the last run
and the total, then `a` to add the drop. Each press of `u` undoes one edit.
Adding a drop is available only here because more drops can still come in
during a break.

With `--out`, drop edits save `practice.drops_total` and the applicable
`practice.manually_added_drops` and `practice.manually_removed_drops`
counts. They leave individual run drops and the automatic timeline intact.

The automatic totals stay visible below the practice totals. `Drops seen`
becomes `Drops` when you correct that number. Press Enter to finish and
write any requested output. After digits, Enter saves the number, and the
next Enter finishes. Closing the window also keeps your edits. This option
requires a display. Ctrl-C during capture skips the score window.

Between runs, `history` shows the last five completed streaks. The live
window totals older streaks under `catches in earlier runs`. A catch that is
confirmed after its streak closed is added to that streak, so a number in
`history` can still rise, during a break or while the next streak runs. If the
automatic total includes catches that are in no saved streak yet, the
difference appears as `other catches`. The next streak can still take such a
catch when it opens. These catches are already in the total.

After a streak closes, the live window shows your best completed primary
run. Stopping practice also finishes an open run. The terminal then lists
every streak with its start, last catch, count and drops, and ends with the
totals, such as `3 runs, 38 catches, 1 drop seen @ 30 fps`, and the last and
best primary counts. These are automatic estimates: after `0 drops seen`, you
can still have dropped a ball. Color recovery stays separate. A count that you
corrected or entered shows both numbers. A streak with `drops 1` can still have
catches after that drop.

`live --out DIR` saves the session as `live_session.json` and prints its
path. You can use the same folder for every practice. The new session gets
that name, and the one before it is renamed to `live_session-1.json`, the
next one to `live_session-2.json`, and so on. Do not let two practices write
to one folder at the same time. If both end at the same moment, one can be lost.
Ctrl-C, a stop request (SIGTERM), and closing the terminal window also save the
session. If the detector fails, `live` saves what it counted, then shows the
error and exits with a failure code.

Add `--record` to keep the video as well: `live 0 --out DIR --record` saves
`raw.mp4` without drawings or sound, and `frames.csv` with the counter's time of
each picture. A minute takes about 20 to 35 MB at 1280x720 and 50 to 300 MB at
1920x1080, and more when the picture is dark and noisy. The window shows `REC`.
An earlier video keeps the number of its session, such as `raw-1.mp4`. A
webcam's counter never waits for the recording. If the computer is too busy, the
video loses pictures, and `live` says how many at the end. The recording does
not start, or stops, when less than 1 GB of disk space is left. The count then
goes on. If the detector fails, the last picture of the video can be the one it
failed on, which is not counted. Run `analyze DIR/raw.mp4` to count the practice
again. To replay it with `live`, give another folder as `--out`, so that the new
session does not take the number of the old one.

With `live --out DIR`, sessions with completed runs include
`primary_runs` in `live_session.json`. Version 1 records when each streak
started, when its last catch landed (`last_catch_t`, empty without a catch),
when the tracker closed it (`end_t`), and its confirmed catches, throws and
drops. The start is the first throw, or the moment its ball was first detected
if the fitted throw lies before that. A streak closes about two seconds after
its last flight, or when you stop, so use `last_catch_t` for the end of the
juggling. The end reason is `close` after the waiting period or `finalize` when
you stop.

Each confirmation counts at most once. A catch or drop that arrives after its
streak closed is added to that streak, even if the next one is already open. The
last confirmed catch may have a fitted landing just past the final frame. The
throws of all streaks can add up to less than the session total. Single tosses
are in no streak, and a first throw is left out when a later fit places it just
before the start. A throw near the end of a streak can be left out or counted in
the neighboring one. The start does not move while a streak is open. A catch
that landed before the start and is found later is then in no streak, or in the
streak before if that one had not closed when the catch landed. A short pause
can merge two attempts.

### Record a practice take

To record a practice take on macOS, run the capture helper in a terminal with
camera access. It uses FFmpeg's AVFoundation input and `ffprobe`. Choose a new
directory for each take.

```bash
python3 scripts/record_webcam.py --out ~/Movies/practice/take-01 \
  --seconds 30 --camera 0 --note "Three-ball cascade, evening light"
```

The helper requests 720p at 30 fps and saves a silent, unannotated `raw.mp4`.
Without `--out`, `analyze` saves its results for this take in `outputs/take-01`,
and `label` its pictures in `outputs/labels/take-01`.
Press Ctrl-C once to finish a take early. Wait for the saved path before
starting the next take. If a take ended without Ctrl-C, the first press while
the recorder checks the video does not stop the save. A second press within a
second of the first is ignored. A later one abandons the save and can leave an
unreadable `capture.partial.mp4`.
Closing the terminal window also finishes the take and releases the camera.
The video retains gaps in the camera timestamps. `capture.json` records the
note, start time, requested duration, and the finished video's dimensions,
duration and frame count.

If two consecutive frames are at least 100 ms apart, the terminal shows
the number of long intervals and where to replay the longest one. Check
that part of the video before trusting the catch count. A take can reach
its requested duration and still have a gap.

In `capture.json`, `timestamp_gaps` lists each interval with the zero-based
frame numbers on either side and times in seconds from the first displayed
frame. The interval includes the normal time between frames. It cannot
tell you how many throws or camera frames were missed. An empty list means
no interval reached the threshold. A null value means the timestamps could
not be checked. Each continuation has its own clock.

If a camera stops sending frames while it stays
connected, the helper closes the camera and saves the frames it received.
The receipt gives the `stop_reason`: `capture_timeout` for a stalled take, or
`user_interrupt` for a partial take that you stopped with Ctrl-C or by closing
the terminal. If you stop a take that already has its full length, the reason
is `duration_reached`. A `partial` value of `true` means the video fell more
than one nominal frame short of the requested duration.
A clean exit with a short video is recorded as `short_capture`. Both early
camera EOF and a timestamp gap near the cutoff can produce this result.
`stopped_early` is `true` only for a partial take that you stopped before the
recorder started to check the video. If no frames arrive, capture fails and any
partial output stays in the take's directory. Use the MP4 directly with
`analyze` or package it for review with [`practice-intake`](docs/research-plan.md#package-a-contributed-recording).

If the FFmpeg camera reader exits with an error, the default command fails
and leaves any partial file in the take directory. To keep usable footage
and try the camera again once, start the take with both options enabled.

```bash
python3 scripts/record_webcam.py --out ~/Movies/practice/take-02 \
  --seconds 30 --camera 0 --recover-reader-error --reconnect-after 2
```

`--recover-reader-error` lets the recorder save a take after a reader error
only if the encoder finished successfully and every reported frame decodes.
The terminal shows the recovered frame count. Check the end of the video.
The receipt records `camera_error` and the reader's `camera_exit_code` even
when the file spans the requested duration. If you press Ctrl-C or close the
terminal after the camera fails, the take is still saved and the camera is not
reopened. With only this option, the camera is never reopened. Empty or
unreadable files and encoder failures still fail.

With `--reconnect-after 2`, when a saved take
falls more than one 30 fps frame short, the helper waits two seconds and
tries the same camera index once for the remaining recording time. It prints
the first saved path before waiting. A successful reopen saves
`continuation/raw.mp4` with its own source clock and receipt. Ctrl-C or a
closed terminal at any point ends the session without reopening the camera.
The helper allows eight seconds for the camera to start sending data. Once
data arrives, it allows the requested duration plus two seconds before
stopping the reader. Writing and checking the MP4 can take a little longer.

Use both files when reviewing the session. Each receipt records the UTC
times when the recorder started and finished that capture attempt. These
times help identify the break between files. Any catches during that break
are unobserved. Use the same creator and session aliases when packaging the
two files for practice intake.

### Try automatic color enrollment

To try automatic color enrollment during one live pass, add
`--learn-colors-for 12 --catch-events --out /tmp/practice-session`. The primary
detector starts immediately. Compact appearance samples from its first twelve
source seconds can establish one or two prop colors for later supplemental
cohorts. The HUD and report show calibration, activation or abstention; weak
enrollment adds no color catches. Calibration pixels never count as supplemental
evidence, and qualifying cohorts can surface several seconds after contact.
The counter looks for two props in flight together. Image evidence of a hand
remaining attached through the rise and fall can withhold a color count.
This experimental option also accepts a file source and cannot be combined with
explicit recovery profiles or a separate activation time.

At a primary input size of 1,280, add `--color-calibration-imgsz 640` to run
a second detector during enrollment. Add `--preview-color-catches` to show
tentative catches while the counter is still verifying the run. The session
report records which cues were confirmed or withdrawn. [Phone replay results and example command](docs/practice-results.md)

To record when the live engine actually confirms each drop, add
`--drop-timeline /tmp/drop-timeline.json`. This optional report separates the
estimated crossing time from the frame and source time when the counter changes,
and marks confirmations added only at finalization. See
[drop confirmation timing](docs/center-review.md#record-live-drop-confirmation-times).

When a visible loss produces no report, use `drop-audit --interval` to
inspect the original frames, detector proposals and any recorded live evidence.
[Review a drop by frame range](docs/drop-audit.md)

To measure catch confirmation delay on a recorded source, run
`uv run juggletrack live path/to/video.mp4 --detections path/to/detections.jsonl --no-display --catch-events --out /tmp/catch-timing`.
In `live_session.json`, `catch_events.confirmation_timing` lists each catch's
signed source delay and reports the minimum, median and maximum for feed
confirmations whose native source and engine clocks agree. Delays start at the
fitted catch estimate, which requires source review before treating it as
physical contact. Finalization, unavailable native clocks and clock mismatches
are excluded with explicit reasons. Measuring processing or display latency
requires a separate wall clock.
Open the slowest eligible confirmation with
`uv run juggletrack live-catch-review path/to/video.mp4 /tmp/catch-timing/live_session.json --catch-index N --around issue --out /tmp/slow-catch-review`,
using `max_delay_catch_index` for `N`. Indices follow one-based confirmation
order, including finalization entries. Equal maximum delays select the first.

Analyze a recorded video (writes `analysis.json` + debug overlay):

```bash
uv run juggletrack analyze path/to/video.mp4 --model models/juggletrack-v3/best.pt
```

Each run gets a line. It shows `end=drop` when the tracker saw a drop, and
`end=video_end` when the recording ends before the last throw comes down. When
it says `no drop seen`, you can still have dropped a ball: the tracker misses
some drops, so look at the end of the run in the video. `(hands too low)` after
it means that a dropped ball could have left the picture unseen. The marked video
uses the same words. The total, such as `0 drops seen`, misses the same drops.
The list after `live` shows `drops 1` instead of `end=drop` and does not say
when the video ended first.

Below each run with enough throws, a line describes them, with what stands out
first. This example is simulated:

```text
run 1: 0.51s to 14.72s  catches 36  no drop seen
  throws: 28 cm higher at the end than at the start, heights to each side vary by about 5 cm, 2.6 throws a second (from 36 throws)
```

- **Higher at the end than at the start** compares the tops of the throws in
  the last third of the run with those in the first third. Throws that climb
  slow the pattern down.
- **Higher to the left of the picture** compares the throws that land left of
  the juggler's middle with those that land right of it. In a cascade, the
  throws that land left come from the hand on the right of the picture. The
  difference is left out when the throws do not clearly land on the two sides in
  turn. In a half shower, or any other pattern that throws higher to one side, it
  belongs to the pattern. Film from the front: in a fountain seen from an angle,
  the nearer hand seems to throw higher.
- **Heights to each side vary by about** is the typical difference in height
  between one throw and the next one to that side. When a pattern sends both high
  and low throws to one side, it includes the difference between them. The line
  says only **heights vary by about** when the throws do not clearly land on the
  two sides in turn. Then a difference between the sides is included too.
- **Throws a second** counts a throw that the tracker missed. The line then
  ends with, for example, `from 47 of about 54 throws`. It ends with
  `from about 82 throws` when some of the tracked flights were not throws.

The first two appear only when the difference is at least 8 cm and larger than
chance, and a climb only from 16 throws. Walking toward or away from the camera
moves the tops in the picture too, so the more you move, the larger a climb must
be to appear. Keep the phone level: walking can still look like a climb when the
phone leans to one side, or stands on the floor and is tilted up steeply.

When the throws do not follow each other evenly, as in 55514 or with one hand
throwing much higher, the typical difference, the throws a second and the number
of missed throws can be wrong.

The centimeters come from the fall of the balls, so keep the camera still and
record at real speed. Slow motion makes the numbers wrong. Most slow recordings
get no line, because the balls seem to fall in a picture more than 7 m high, but
half speed close to the camera can go unnoticed. A run also gets no line when it
has fewer than 12 throws before its first drop, when too many throws were missed,
or when both hands throw at the same time.

The line does not give the height above your hands, because that number depends
on how much of each throw the detector sees. `streak_stats` in `analysis.json`
holds the unrounded values.

If a dot disappears mid-throw, try the experimental `--dots tracked` overlay.

```bash
uv run juggletrack analyze practice.mp4 --dots tracked --out tracked-review
```

In `tracked-review/overlay.mp4`, white dots show detections assigned to a
flight. Orange rings estimate where the ball was during a gap of one to
three frames. Pause or step through the throw to check them. The tracker
checks the image against both ends of the gap and skips uncertain positions,
including those near the hands. When a finger moves with the ball in two
consecutive frames, the overlay can skip the ring on both frames. After
release, rings can resume in the same gap. On compressed video, the tracker
also checks for a grip in small patches of the image when the ball is at
least eight pixels across. It can still draw a ring on a held ball, especially
when the hand blends into the background. Blur and camera movement can leave
a gap empty. The estimates affect only the saved video. Detections, catches,
drops and live tracking stay unchanged.

If you hold a ball still while setting up or after finishing, the tracker
can mistake flights through that spot for background. Pick a pause before
the first throw or after the last catch. To analyze from four seconds up to
but excluding 33 seconds, run

```bash
uv run juggletrack analyze practice.mp4 --from-s 4 --to-s 33 --detections detections.jsonl --out practice-only
```

Either limit works on its own. Omit `--detections` to run the detector.
The limits select observations on the original video clock. A flight in
progress at a boundary can still count, and its estimated throw or catch
can fall outside the interval. The tracker fits flights together, so
cutting through a run can also change earlier catches. Leave time to see
a save or a drop. To verify a final hold, the experimental low-catch
check needs to see the ball through the end of the recording.

The overlay leaves excluded frames unmarked. `--save-intermediates` keeps
the full sampled detection stream so you can try different limits. Choose
a separate output directory and supply the limits again when replaying it.

Keep `--stride 1` for counting. Skipping frames can turn a real run into zero
catches. At 30 fps, sampling every fifth frame can let stationary clutter
through, and every sixth frame puts samples 0.20 seconds apart, beyond the
0.18-second linking limit. The warning uses average fps. Actual frame times
can vary. If you recorded detections sparsely, rerun the detector on the
original video at stride 1 to recover the skipped frames. For a faster retry
of one attempt, choose pauses on either side of it. For example, to count
the middle 30 seconds of a 90-second take, run

```bash
uv run juggletrack analyze practice.mp4 --stride 1 --from-s 30 --to-s 60 --out retry
```

The detector skips batches outside the interval, keeping the first batch
for GPU startup and whole batches at the edges. The tracker still reads
the video through the end to preserve the original clock. Adding
`--save-intermediates` runs detection throughout so you can reuse the full
stream. Replaying a sparse `--detections` file cannot recover frames the
detector skipped.

The detector runs on CUDA when it is available, otherwise on the Apple Silicon
GPU (MPS), otherwise on the CPU. Pass `--device cpu` to force the CPU.

During full-frame offline analysis, the counter can learn prop colors and sizes
from flights it has already counted. It checks gaps between runs for additional
visible crossing flights and estimates hand height within each recovered run.
Use `--no-recover-color-runs` to skip the additional video passes. For a
saved detection stream or a strided detector run, use `--recover-color-runs`
to request this source-pixel pass. [Indoor phone results](docs/practice-results.md)

### Check a slip counted as a catch

If a ball fell past your hand and stayed on the floor, try a second
analysis of the original video. Pause where the ball has settled. Estimate
the height of its center **from the top** as a fraction of the picture.
For a center three quarters of the way down, use 0.75.

```bash
uv run juggletrack analyze practice.mp4 --check-floor-y 0.75 --out review-floor
```

This experimental option checks the whole take at that floor level.
Use a fixed camera with the floor visible. The extra video pass looks
for a ball continuing down through a credited catch and settling at
the specified level for about half a second. A quick pickup, a rolling
ball or an obstructed view can leave the original credit in place.

The check can follow a falling ball briefly hidden by a different-colored
ball you throw back up. Check the replay carefully if two balls of the
same color crossed at your hand. The tracker can follow the wrong one.
If a correction is wrong, keep your first analysis. Use this version or
newer to read a corrected run. The default analysis is unchanged.
[Results and limits](docs/practice-results.md#checking-a-fall-to-the-floor)

### When a low save shows up as a drop in live practice

With a fixed camera and balls of different colors, try the live floor
check. Put a ball on the floor where you practice. If its center is 90%
of the way down the picture, use 0.90.

```bash
uv run juggletrack live 0 --check-floor-y 0.90 --out low-save
```

This experimental check can keep a low dip and lift out of the drop
total. It follows the same color through the turn and checks for a hold
before the drop would be confirmed. It adds no catch. A provisional
warning can still appear. Missing boxes, similar colors, or a blocked
view can leave the original drop in place. An incorrect floor level or
an unseen swap can hide a real loss. Leave the option off if you cannot
see where the ball would land.
[Results and limits](docs/practice-results.md#live-low-saves)

### Check a low catch at the end of a take

If you reached down to save the last throw but the counter reported a
drop, replay the original video in a new output directory.

```bash
uv run juggletrack analyze practice.mp4 --recover-low-catches --out review-ending
```

This experimental option looks for the ball slowing down, rising with
your hand and staying near hand height through the last frame. Keep
the saved ball in view when you stop. This checks one reported drop
near the end of the last run.

If you threw the saved ball again, also supply the height of a ball
resting on the floor. For example, if its center is 90% of the way
down the picture, try

```bash
uv run juggletrack analyze practice.mp4 --recover-low-catches --check-floor-y 0.90 --out review-rethrow
```

With both options, a run that ended normally can regain a missed
low catch before its final throw. Keep the entire turn and the next
peak in view. A second ball, clutter or a turn too close to the floor
can prevent the correction.

If the terminal reports a correction, check the overlay for a slip
or a second ball. Use this version or newer to read the revised
analysis. Default and live counting stay the same.
[Results and limits](docs/practice-results.md#low-saves-at-the-end-of-a-take)

### Check an undercount in a steady run

If the dots jitter or swap balls at crossings, try a second analysis in a new
directory. Keep the original result so you can compare the overlays.

```bash
uv run juggletrack analyze practice.mp4 --recover-noisy-flights --out review-steady
```

Use this experimental option if your camera picks up the balls but the
count falls short. In a steady run with at least 12 counted catches and
no reported drop, it follows each ball through crossings using a longer
stretch of motion.

If you skipped frames and a continuous three-ball cascade looks much too
short, the same option can check for balls that swapped paths at a
crossing. It needs a clear view up and down and a matching rethrow for
each new catch. If it replaces mixed paths, check the last three catches
yourself. They have no rethrow to confirm them. A spare ball can also
hide a slip. For a more reliable count, retry at `--stride 1` on the
original video. [Simulated example](docs/practice-results.md#following-a-cascade-with-skipped-frames)

Sometimes the tracker follows a ball past the top of its throw but loses
it before it reaches your hand. In a recording with no reported drops,
this option can finish the flight using extra points on the way down
and a clear rethrow from the same spot. It keeps the original throw
count and all previously reported catch times.
[Simulated examples](docs/practice-results.md#when-a-flight-ends-short-of-the-hand)

You can leave the camera running between attempts. The tracker looks for
missed catches inside steady runs. It needs counted catches on both sides
and a distinct rethrow from the same spot. If you drop a ball, the check
can still help on a separate attempt before or after the drop. It needs
a clear gap in ball detections between that attempt and the drop. It
leaves the pause and the run with the drop alone.

The option also checks for separate throws that the tracker joined into
one implausibly flat flight. That check can help in shorter runs. It needs
a counted catch on either side of the gap and evidence of a hold or rethrow
at each new landing. If it succeeds, the extra check for multiple runs
is skipped.

If the overlay follows short lifts in your hands and misses the throws
between them, the same option can replace those lifts with one steady
cascade. The terminal tells you when this happens. Every counted landing
needs a visible turn back up through consecutive frames. A gap, a second
ball at the hand or a reported drop can prevent recovery. This check can
change the start, end and timing of the run.
[Simulated examples](docs/research-plan.md#when-the-tracker-counts-hand-lifts)

If a ball held still during setup hid the tops of your throws, the same
option can retry an analysis that found no flights. It looks for an
alternating cascade with clear paths on both sides of the stationary
spot. If you sampled every fourth frame, it can use as few as three
positions on the way up and three on the way down. It stops at the first
landing without a matching throw from that hand. Expect the last few
catches to be missing. If the paths are too sparse, try a smaller stride.
Another ball of the same size can still look like a rethrow. Check the
video before trusting the count.
[Simulated setup replay](docs/practice-results.md#retrying-a-cascade-hidden-by-a-stationary-ball)

For the other checks, the terminal says how many catches the extra pass
added. Check them against the video, especially after a slip. Another ball
near the hand can be misleading. Removing the flat flight can shorten the
reported run.
[Results and limits](docs/practice-results.md#missed-catches-in-a-steady-run)

The option can also take a catch away. If a ball held still at another time
in the video hid a fall at your hand, that catch becomes a drop and the
terminal says so. Check the video for a save or another ball.
[How the check works](docs/practice-results.md#when-a-later-hold-hides-a-drop)

### Review a missed brightly colored ball

When the detector misses a close-up prop, try registering its color and size.
Choose a frame with the whole ball visible. Drag a snug box around it and press
Enter. Use the same lighting and a similar apparent ball size in the practice
recording. Repeat registration for each distinct color.

```bash
uv run juggletrack balls register setup.mp4 --frame 30 --pick --out green.json
uv run juggletrack balls propose practice.mp4 --profile green.json --out candidates.jsonl
uv run juggletrack analyze practice.mp4 --detections candidates.jsonl --dots all --out review
```

Open `review/overlay.mp4` to inspect which moving regions were picked up.
For headless use, replace `--pick` with `--circle X Y R` in upright source
pixels. Frame numbers start at zero. Repeat `--profile` to use several colors.
Profiles store numeric color and size, and can be reused across recordings.

If a ball disappears for one frame as it passes a similar-colored sleeve
or sign, try `balls propose --separate-neighbors` with the same profile.
The experimental option looks for a round patch of the enrolled color
separated from the larger object by a visible gap. It needs confirmed
motion on both sides. Check the result in the overlay, since a moving
decoration can also look like a ball. Use this option on its own, without
`--ballistic-apex` or `--merge-overlapping-profiles`.

For an experimental low-rate color pass, add `--ballistic-apex` to `balls propose`.
It requires five positions around an apex and adjacent-frame foreground contrast.
It can recover dim props against a similar-colored wall, but camera motion can
produce false positions and carried props can pass its witness. Review the
export before using it; it does not classify catches. It cannot combine with
`--merge-overlapping-profiles`. [Evidence and limits](docs/practice-results.md)

To review early catches in a low-rate recording, supply the primary detections
and extra color proposals from that same video. Each candidate includes its
supporting frame indices. Its contribution to the count requires a source
review of the released prop entering the hand and staying there.

```bash
uv run juggletrack balls propose practice.mp4 --profile green.json --ballistic-apex --out colors.jsonl
uv run juggletrack reconcile-prefix practice.mp4 --detections primary/detections.jsonl --proposals colors.jsonl --out catches.json
uv run juggletrack prefix-review practice.mp4 catches.json --out /tmp/private-prefix-review
```

Open the gallery's `index.html` locally to inspect consecutive native source
frames around each estimated contact, with the later issue frame identified
separately. Adjust `--before`/`--after` when prop identity or post-contact
retention needs more context; frame caps reject oversized windows without
subsampling. Choose retained, unretained, uncertain, or leave unreviewed. Save
decisions JSON in the gallery, then pass that file to `reconcile-prefix --review`
with the same inputs. Load the file in the gallery to resume; mismatched or
incomplete candidate sets are rejected. Frames and decisions are private local
artifacts and should stay out of git. For a losslessly sampled video, add
`--parent-video original.mp4 --sample-receipt sampled/frames.json` to inspect
every native parent frame. The receipt's hashes, clocks, mapping and exact
sampled pixels are verified first. Parent-only frames are marked and never
claimed as detector support; decisions retain the sampled report's IDs. An
optional fit-center marker identifies the proposed prop only within its
observed fit span, with interpolation labeled explicitly. Raw PNGs stay
unmodified and accessible. Overlapping candidate windows share one PNG per
native source frame, exported in a single pass.


To preserve the counts from a calibrated live session, include
`--baseline-session live/live_session.json` from a persistent replay with
`--catch-events`. To record a review, copy the report's `prefix_review`
object into a JSON file. Set `review_method` to `human` or `model_assisted`
and set each reviewed outcome to `retained`, `unretained`, or `uncertain`.
Repeat the command with `--review decisions.json` and a new output path.
Only `retained` adds a catch. The source and detection fingerprints bind
decisions to this replay. [Phone and control results](docs/practice-results.md#low-frame-rate-catch-displacement)

For a reproducible calibration package, provide a source circle and a declared
exclusive cutoff in native session seconds (zero at the first source PTS):

```bash
uv run juggletrack balls enroll-color setup.mp4 --frame 30 --circle 200 300 24 \
  --before-s 2 --note "Held green ball, full contour visible" --out calibration
uv run juggletrack balls propose practice.mp4 --profile calibration/profile.json --out candidates.jsonl
```

The new directory contains the reusable profile and an enrollment receipt with
source and decoded-pixel hashes, native frame PTS, circle and note. This requires
`ffprobe`; missing native PTS or disagreement with the decoder fails explicitly.
The cutoff is checked against the selected frame's native timestamp. It may be
later than the recording's final frame; the receipt records that final observed
timestamp separately without implying recorded duration. It does not verify the selected
prop's identity, full visibility or that juggling has not started. Choose the
same apparent size and lighting as the later recording; moving closer during
calibration can produce a profile that misses balls after stepping back.

To pool several warmup appearances at the actual juggling distance, save a JSON
list of `[frame, x, y, full_radius]` circles in strictly increasing frame order:

```json
[[30, 200, 300, 24], [45, 210, 260, 24], [60, 220, 300, 24]]
```

```bash
uv run juggletrack balls enroll-palette setup.mp4 --selections circles.json \
  --before 7 --note "Visible warmup surfaces at practice distance" --out palette
```

The new directory contains `profile-0.json`, an optional `profile-1.json`, and
`enrollment.json` with every circle, sampled pixel hash, native timestamp and
aggregation rule. Select at least three distinct frames. Two hues require at
least three frames per group and sufficient hue separation; otherwise the
command saves one supported profile. Broad mixed or near-antipodal hues are
rejected rather than assigned an unstable circular mean. Every
selected frame must strictly precede the declared cutoff; `--before-s` is an
alias for `--before`. Warmup can include earlier juggling. Its cutoff does not
establish that the samples are independent or that a new run has begun. Use
`--profile` once per exported file when proposing candidates.

This experimental workflow can miss distant, still, crossing or poorly lit
balls and can pick up moving hands or clothing. Counts produced by replaying
these candidates need visual review. The [registration experiment](docs/research-plan.md#ball-registration)
records where this helped and where it lost catches.

If ordinary analysis of a recording finds zero runs, supply profiles measured
on that recording to try the experimental recovery pass. This also works with
saved detector proposals and reads the original video frames.

```bash
uv run juggletrack analyze practice.mp4 --recovery-profile green.json --out recovered
```

Use one `--recovery-profile` per prop color. Development recordings showed
additional confirmed catches with early timestamps; verify both identity and
contact timing. [Results and limits](docs/practice-results.md)

When the moving ball blends into a similar-colored background, add
`--profile-motion-recovery` to that command. It compares the original frames
on either side of the ball. Where alternate fits agree on the surrounding
flights, it can also recover a missing catch within a run found by that pass.
[Results on real recordings](docs/practice-results.md)

### Command reference

Use `--help` on any command for its options.

| Command | Purpose |
|---|---|
| `practice-intake` | Package an original recording with creator and session aliases, its playback clock, and permitted uses. [Recording intake](docs/research-plan.md#package-a-contributed-recording) |
| `source-review` | Mark one ball and its receiving palm on consecutive source frames. [Usage and timestamps](docs/center-review.md#inspect-a-suspected-catch-or-drop-without-an-event) |
| `warning-review` | Mark a visible loss, its onset, or a quiet interval on original video frames, then export labels for `drop-warning-eval`. [Review a recording](docs/drop-audit.md#measure-when-a-signal-reached-the-live-tracker) |
| `balls register` / `balls enroll-color` / `balls propose` | Sample a colored prop, save source-bound enrollment, and export moving candidates for review |
| `balls propose-templates` | Find a moving prop from source-reviewed appearances in [both flight directions](docs/center-review.md#locate-a-familiar-moving-ball-from-reviewed-appearances) |
| `balls review-receptions` | [Review extra receptions](docs/center-review.md#review-additional-receptions-outside-an-existing-run) outside the accepted runs |
| `analyze` | Offline pipeline: detect → arcs → events → runs/drops, with debug overlay (`--dots all` shows raw detections) |
| `live` | Realtime tracker: webcam index or video file, HUD overlay, `--detections` replays saved detections |
| `patterns` | Review a whole run, fixed windows or a selected time range for cascade-like throws, asynchronous fountain-like throws, or alternating landings ([examples and measured coverage](docs/pattern-recognition.md#review-a-selected-passage)) |
| `pattern-review-eval` | [Compare patterns you marked](docs/pattern-recognition.md#compare-reviewed-frames-with-fixed-window-verdicts) with the tracker's verdicts on the same frames |
| `eval` | Score an `analysis.json` against hand labels (catch error, run IoU, drop P/R) |
| `benchmark` | Evaluate a manifest of saved detections and reviewed labels; optional realtime replay, with configuration/input hashes |
| `label` | Propose COCO ball boxes for review. Use `--detector motion` with a fixed camera or `--negatives` to mine hard negatives. |
| `coverage` | Per-frame detection-count stats for a video (detector health check) |
| `detection-eval` | Compare saved detections with Meschke ball centers: precision, recall, duplicate candidates, and localization error |
| `tracks` | Export provisional offline detection identities for trajectory review ([format and limitations](docs/offline-track-ids.md)) |
| `review-centers` / `correct-centers` | [Mark ball centers on the original frames](docs/center-review.md), resume a review, or correct a frame marked empty |
| `reception-motion` | Measure displacement and relative velocity between a reviewed ball and its receiving palm. [Paired review](docs/center-review.md#mark-the-receiving-palm) |
| `focal-proposal-eval` | Check raw detector coverage near one source-reviewed ball; report native pixel offsets. [Usage](docs/offline-track-ids.md#check-raw-proposals-around-a-missed-reception) |
| `focal-track-eval` | Measure how long one track stays near the reviewed ball after a fixed start frame. [Usage](docs/offline-track-ids.md#follow-a-reviewed-ball-through-contact) |
| `reviewed-detection-eval` | Compare ball centers and optional visible box extents on reviewed source frames |
| `check-training-data` | Stop a training list with unaudited labels, untraceable pictures, test recordings or too few pictures without a ball. `train` runs it first ([sources and rules](docs/training-data.md)) |
| `train` | Fine-tune YOLO on an assembled dataset |
| `export` | Export weights to CoreML (blocked by torch/coremltools version skew as of 2026-08; see bench findings) |

## Outputs

All coordinates are normalized to the frame, with `y` growing downward. Times
are seconds from the start of the video. `src/juggletrack/types.py` is the
schema of record.

| File | Written by | Contents |
|---|---|---|
| `analysis.json` | `analyze` | Runs, drops, fitted arcs, optional throw measures for each run, hand height, optional per-catch timing, schema version and metadata |
| `overlay.mp4` | `analyze` | The input video with the hand line, arc tails, drop markers, and a counter. After a run, its final count and how it ended stay until the next run starts |
| `detections.jsonl` | `analyze --save-intermediates` | One detection per line: `frame_idx`, `t`, `x`, `y`, `w`, `h`, `confidence` |
| `drop-timeline.json` | `live --drop-timeline FILE` | Confirmation estimates, surfaced frames/source times, HUD changes, clock modes, finalization and stop reason |
| `live_session.json` | `live --out DIR` | The final live state, including the run, catch, and drop counters. Earlier sessions keep a number, such as `live_session-1.json` |
| `raw.mp4`, `frames.csv` | `live --out DIR --record` | The pictures that `live` counted, without drawings, and the time of each one in seconds. Earlier ones keep the number of their session |

Each run in `analysis.json` has `start_t`, `end_t`, `catches`, `throws`,
`end_reason` (`drop`, `stop`, or `video_end`), `period_s`, and the ids of its
arcs. `stop` means that no drop was seen. A run that was already under way when
the video started has a negative `start_t`: the time of its first throw,
extrapolated from the fitted arc.
`event_rules` names the counting rules the run was made with. Keep it when you
copy or edit a file, because commands recount the run with those rules. Pass
a saved `detections.jsonl` back with `--detections` to re-run the event core
without the detector. To reproduce a run that used automatic color recovery,
supply the original video and add `--recover-color-runs`. The saved detection
file holds the original detector proposals. Recovered runs carry their local
`hand_line_y` in `analysis.json`.

Catches can be missing from the count when the paths do not fit the rest of the
recording, for example after you move the camera between two streaks. `analyze`
then names the time, the streaks or catches that this part has more, and the
options that count it alone. The totals stay as they are, because balls that you
move up and down in your hands can cause the same notice. When the count of the
part alone would hide a streak that is already in the totals, `analyze` says so.
`uncounted` in `analysis.json` holds the start and end of each such part in
seconds, and the catches and streaks that it shows alone.

After a complete source pass, `meta.frames_decoded` and `meta.decoded_last_t`
give the frame count and last timestamp actually read. The video header supplies
`meta.frame_count` and `meta.duration_s`. These values can disagree on phone
videos and downloaded clips.

In whole-recording analysis the top-level `catches` table gives the source
time used by replay (`t`), the original hand-line projection (`crossing_t`)
and the counted arc ID. A supported slowdown near the receiving hand uses
`timing_source="ball_motion"`. Otherwise replay uses `"hand_line"`.
Pass `--no-estimate-contact-times` for a geometry-only replay. See
[how the two timestamps are measured](docs/benchmarking.md#timing-catches-against-visible-contact).

## Accuracy envelope (measured)

- An earlier 22-video offline comparison scores 9/26
  reference runs (34.6%) within one catch, including unmatched runs as failures.
  Those videos were used for parameter tuning, and the trajectory-derived
  reference events have known boundary errors. This is a diagnostic result,
  not a verified holdout accuracy claim.
- On the saved v3 long cascade, the current offline counter matches all 177
  complete flights in one run, plus a partial flight at the opening. The
  corrected replay timestamps preserve those 177 matches. Three reviewed
  first-contact windows and separate phone recordings measure how closely
  those timestamps align with the hands. Live replay of the same detections
  counts the same 178 catches in one run with no drops. The contact-timing pass
  runs after offline counting. [Counting and timing results](docs/cascade-apex-recovery.md)
- On the 22 labelled Meschke clips, offline analysis matches 1,273 of 1,485
  complete flights, with 14 duplicate or unmatched catches. The thresholds were
  chosen on these clips, so this is a diagnostic result.
  [How flights are scored](docs/benchmarking.md#flight-reference-check)
- Known gap: a held ball moved up and down is counted as caught at most of its
  tops.
  [Limits of flight seeding](docs/parameter-tuning.md#limits)
- Scope: 3-ball patterns. The detector is trained on juggling balls — other
  thrown objects won't detect reliably.

## Development

The [product roadmap](docs/product-roadmap.md) covers recorded review, live practice
and additional patterns. The [research plan](docs/research-plan.md) connects each
milestone to the evidence and its acceptance criteria.

```bash
uv run pytest -q          # excludes detector tests requiring weights/footage
uv run ruff check src tests scripts
```

GitHub Actions runs the standard suite and lint. Run optional detector checks
with `uv run pytest -m detector`; set `JUGGLETRACK_TEST_VIDEO` to override the
local smoke-test video. These checks can download stock weights and train a
small smoke-test model.

A weekly job runs `uv audit --locked` against `uv.lock`. To clear a finding,
upgrade only the named package with `uv lock --upgrade-package <name>`, then
rerun both test tiers.

For seeded cascades, drops, held balls and empty controls with visible masks, persistent ball IDs, training boxes and replay video, see the [synthetic dataset instructions](docs/synthetic-data.md).

Use a new, empty directory for each export, crop and dataset.
`label --detector motion` can find moving objects without weights. Clothing
and background patches can also follow a parabola. Every image with a
proposed motion label needs review, even when all detections fit the arc.
Use the same `--detector motion` flag when replaying motion detections.
The replay file alone cannot tell the command which detector produced it.

Keep `annotations.json` and `review_manifest.json` together. Leave their
`motion_review_id` fields intact when correcting labels. A crop has its
own review list and ID. If the files are missing or mixed, recover the
matching pair or export again. Exclude older motion sources, including
`t2cal-*`, from training until their labels have been checked.

Recreate old auto-label
crops from the original exports. Earlier crops lost the review list.
`crop_coco_source` now clips boxes at the image boundary and adds newly
clipped auto-labels to the crop’s review list.

`assemble_dataset` stops before writing if any exported image still needs
review. Check the corresponding `frame_NNNNNN.jpg` files for missed balls
and incorrect boxes. Correct `annotations.json` and remove only the frame
numbers you have checked from `review_frames` in that source’s
`review_manifest.json`. Frames without exported images do not block a build.
A missing or empty review list cannot guarantee accurate labels.

To inspect an unverified dataset, use
`assemble_dataset(sources, out, allow_pending_review=True)`. This keeps
all images, warns for each affected source and returns pending frame numbers
by source in `stats["review_frames"]`. Resolve them before training.

`assemble_dataset` splits by
recording and keeps all exports carrying the same recording ID together.
Crops inherit their source’s ID. For older exports that lack this metadata,
supply their common recording ID explicitly, for example
`recordings={"labels-x": "x", "neg-x": "x", "crop-x": "x"}`.
A source with no known ID or mapping uses its directory name. The two verified
Meschke copies `trick_6btransition_id_103` and `trick_6btransition_id_109`
share a recording ID even under their original directory names.

Before writing a dataset with a validation split, the builder decodes the
input images and checks for identical color pixels across the proposed split.
If it finds a match, it reports both paths. Check their provenance and group
related recordings or remove a redundant image before rebuilding. Cropping,
rescaling and lossy re-encoding can conceal duplicates, so keep the original
recording groups even when this check passes. The split uses the recording ID
and seed, so reordering sources leaves their assignment intact. With only one
recording, the validation path points to training for smoke tests.

[Benchmarking and detector experiments](docs/benchmarking.md) describe the
measurement workflow, and [the tuning record](docs/parameter-tuning.md) explains
the duplicate-suppression defaults. Open work is tracked in
[GitHub issues](https://github.com/follperson/juggling-tracker/issues).
`AGENTS.md` holds the working rules for agents. Historical designs and findings
remain in `docs/superpowers/`.
The supported package is `src/juggletrack`; the separate `legacy/` prototype
has its own dependencies and is outside the standard test suite.

## Data credits

Ground-truth validation uses the Stephen Meschke Juggling Data Set
(https://sites.google.com/view/jugglingdataset). The benchmark commands expect
its videos under `data/raw/meschke/videos` and its label files under
`data/raw/meschke/csv`. Training corpora include
Creative Commons–licensed videos (per-directory `MANIFEST.json` files record
sources and licenses).
