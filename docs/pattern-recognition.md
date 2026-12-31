# Review the throw pattern in a recording

With a front-facing view and a fairly stationary juggler, analyze the recording and review the pattern for each detected run.

```bash
uv run juggletrack analyze practice.mp4 --patterns --out practice-review
```

Open `practice-review/overlay.mp4` to see the pattern during each run. Read `practice-review/patterns.json` for the evidence. For an existing analysis, run `uv run juggletrack patterns practice-review/analysis.json`. Add `--details` to see which fitted flights support the result:

```bash
uv run juggletrack patterns practice-review/analysis.json --details --out pattern-evidence.json
```

Seek to a reported time in the MP4 to review the corresponding frame. The
overlay starts at zero and preserves the decoder's frame timestamps, including
pauses between frames on a variable-rate camera. When the decoder has to
estimate timestamps, the overlay follows the same estimate as the analysis.

The detailed view lists each usable arc ID, fitted launch and landing times, normalized horizontal positions, and crossing/same-side/unresolved geometry. It also shows the inferred midpoint and noise margin, and counts the adjacent pairs that pass each rhythm, alternating-landing and overlap gate. The duration ratio compares the 90th and 10th percentiles. The JSON includes the same evidence and the hand-line height. Times and positions come from the fitted arc crossing the estimated hand line; they are not independently observed hand contacts. Geometry stays `not-assessed` when the run fails the minimum usable-flight coverage gate.

The report gives each run's time range, the number of fitted flights with enough observations near launch and landing, and the reason for its verdict. Use the times to find the same run in the overlay. Regular throws that alternate sides and cross are **cascade-like**. Regular alternating throws that return to the launch side are **asynchronous fountain-like**. **Alternating landings** means the landing rhythm is visible but the launch-to-landing geometry is unclear. **Undetermined** covers sparse evidence and unsupported movement, including synchronous and mixed-height patterns.

The command reads the fitted arcs already saved by the analyzer. It requires six usable flights, coverage of at least 65% of the run's arc IDs, similar flight durations, overlap between successive flights, and regular spacing and alternating landings on at least 80% of adjacent pairs. Launch positions set the horizontal midpoint for each run. An endpoint near the midpoint stays unresolved. A named family needs clear geometry on at least 80% of usable flights. A family describes the observed throws. Ball count, exact siteswap, and changes of pattern within a run require additional evidence.

## Watch the directions while you practice

Keep the full throw and both hands in view and try a few high throws in the
same direction with a low return the other way.

```bash
uv run juggletrack live 0 --pattern-motion
```

If the preview says **Recent: High right, low left**, the high throws moved
to the right of the picture and the lower motion went back to the left.
Mirroring the input reverses both directions. A carried ball can produce
the same cue. It cannot tell you whether you released the ball or which
exact pattern you performed.

The cue needs three high throws and two visible returns. It can appear
while the last high ball is still in the air. For that early preview,
the tracker looks for a ball about halfway between the hands, traveling
the same way as the previous high throw. Losing sight of the ball clears
the early cue. Once the exchange is complete, the preview allows one
missed frame. The directions disappear if nothing is clearly above the
estimated hand line for two frames. They can also clear when the high
ball suddenly disappears and the remaining balls barely move above the
hands. To bring the cue back, the tracker checks how far the high ball
traveled sideways in the time between sightings. A spare held right
where the ball should reappear can still bring the directions back
briefly. If the ball moves the right way for just one frame, the
preview checks the next frame before treating the throw as underway
again. This helps when a held ball appears to wobble. Moving your hands
apart during a pause can still keep the old direction on screen.

This experimental option requires the live display. It leaves the catch
count, drop history and saved results unchanged.

## Find a high throw and a low return on replay

When your high throws keep traveling one way and the ball comes back lower,
the short return can be hard to fit. Try the experimental replay cue on the
full recording.

```bash
uv run juggletrack analyze practice.mp4 --pattern-motion --out motion-review
```

Look for `Screen motion` in the terminal. Seek to the printed times in
`motion-review/overlay.mp4`. **High right, low left** means the high throws
travel toward the right of the image and the lower motion travels left.
Mirroring the video reverses the directions. A ball carried by hand can
produce the same cue as a short toss.

The tracker looks for two returns between overlapping high throws. On the
way into the middle, a fast low ball can pass directly below the falling
ball. The tracker checks that it can see both of them and the rising high
ball in that frame. The low ball must then move between the two high balls.

The cue spans the observed returns and can leave gaps. Starting mid-pattern
or hiding a ball behind a hand can remove it. Later frames help establish
the earlier motion, so use this to review a take after practice.

This option includes `--patterns`. During a highlight the directions take
the place of the usual replay label. Add `--no-overlay` for just the times
and reports. Catch counts, drop times and family verdicts in `analysis.json`
and `patterns.json` stay the same.

## Original development recordings

The original 22 saved Meschke analyses under `outputs/meschke-val/combo-0.012` contain 30 detected runs. The command recognized a cascade in three of the five recordings labeled siteswap 3 (`079`, `086`, `987`). It returned undetermined on the two others, including all nine fragmented runs in `016`. Across the 17 other recordings it gave one descriptive alternating-landings result on `ss531_id_005` and 16 undetermined results. None received a named family. These results include recordings used to develop the rule.

We also ran the local v3 detector and the analyzer at the time from raw video on three further Meschke clips using CPU, stride one, confidence 0.05 and input size 640. The five-ball cascade `ss5_id_097` received a cascade-like result (15 of 15 usable flights crossed). The asynchronous six-ball fountain `ss6_id_109` showed alternating landings, with insufficient launch-side evidence for a fountain label. The synchronous fountain `ss(6,6)_id_146` received undetermined. These additional recordings informed the distinction between landing rhythm and launch-side evidence. Asynchronous fountain recognition is covered by a constructed regression test and still needs confirmation on independent human recordings. Cross-performer accuracy remains unmeasured.


## Current production recheck

On November 26, we replayed the same saved detections through the current
production analyzer, rather than reusing the older analyses above. The pattern
rule and thresholds were unchanged. There were 25 detected runs across the 25
recordings: six cascade-like, two alternating-landings and 17 undetermined.
All five `ss3` recordings now received cascade-like results, including `016`
(177/178 usable flights, 172 crossing) and `110` (20/20 usable, 19 crossing).
This difference comes from the newer analyzer's fitted flights and run boundaries.
It is not a recognition accuracy comparison against the older run segmentation.

Before examining the replay, we selected `ss3_id_079` and `ss6_id_109` for
development inspection, with `ss3_id_086`, `ss5_id_097` and synchronous
`ss(6,6)_id_146` reserved for the separate reporting check. The remaining
20 recordings supplied mixed-pattern controls. No classifier thresholds were
tuned in this recheck.

| Recording | Result | Usable / run arcs | Crossing / same-side / unresolved | Regular launch / alternating landing pairs |
| --- | --- | --- | --- | --- |
| `ss3_id_079` | cascade-like | 6/6 | 6/0/0 | 5/5, 5/5 |
| `ss6_id_109` | alternating landings | 39/42 | 3/9/27 | 36/38, 36/38 |
| `ss3_id_086` | cascade-like | 21/30 | 20/0/1 | 16/20, 16/20 |
| `ss5_id_097` | cascade-like | 15/15 | 15/0/0 | 14/14, 14/14 |
| `ss(6,6)_id_146` | undetermined | 39/41 | 3/28/8 | 19/38, 27/38 |
| `ss441_id_013` | undetermined | 136/140 | 0/136/0 | 50/135, 68/135 |
| `ss531_id_005` | alternating landings | 37/39 | 23/2/12 | 31/36, 30/36 |

The same-side `441` control demonstrates why side counts alone cannot establish
an asynchronous fountain. The real six-ball fountain still lacks clear fitted
launch-side evidence, while the synchronous control fails the regular-launch
gate. We retained both abstentions. Across all 25 recordings the detailed report
preserved the existing family, usable-flight count, geometry counts and beat.
The reporting change does not establish fountain recognition on real recordings
or independent cross-performer accuracy.

## Find where the evidence breaks

For a long run, add `--timeline` to locate the fitted flight pairs behind the
aggregate result:

```bash
uv run juggletrack patterns practice-review/analysis.json --timeline --out pattern-timeline.json
```

Each row identifies two successive **usable fitted flights**, with both arc IDs,
launch and landing times, the launch gap, and separate checks for rhythm,
landing sides, landing order and overlap. The JSON adds `pairs` and
`excluded_arc_ids` only with this option. Existing aggregate results and default
JSON stay unchanged. Combine `--timeline --details` to also inspect launch-side
geometry for each flight.

`regular` and `irregular` compare each gap with the existing whole-run median
beat, using the same 65–135% gate as the aggregate rule. They describe the fitted
evidence. An excluded or missed flight can create an irregular gap even when
the performer maintained a regular rhythm. `landing-sides=alternating` describes
sides independently of landing order: check `landing-order=in-order` as well.
An endpoint near the inferred midpoint is `unknown`, not a same-side landing.
Rhythm and side checks remain `unknown` when the corresponding run-level
baseline was not established, including insufficient usable-flight coverage.
Excluded arcs have unknown launch/landing evidence and are listed separately;
there is no timeline coverage for their missing endpoints, run boundaries or
undetected throws. Times are fitted hand-line crossings, not observed contacts.

This view helps select a moment to inspect in the video; it does not label new
pattern families or assert a change point. It uses one whole-run beat and
midpoint, so a moving performer or a sustained tempo change needs video review.

On the same 25 production replays described above, default aggregate JSON was
identical before and after enabling the timeline (after removing only the two
opt-in fields). The clean `ss3_id_079` and `ss5_id_097` controls had respectively
5/5 and 14/14 regular, alternating, in-order pairs. The long `ss3_id_016` run had
176/176, making an empty list of rhythm exceptions meaningful. `ss3_id_086`
retained its cascade-like aggregate result while locating four irregular gaps;
the first is arcs 8→10, launching at 2.90→3.80s. The six-ball `ss6_id_109` first
flags arcs 27→29 at 30.00→31.71s. Both recordings have excluded arcs: those gaps
do not establish actual mistakes or transitions. The synchronous `ss(6,6)_id_146`
control retains undetermined, with 19/38 irregular gaps and seven landing-order
failures. Constructed tests independently cover a late rhythm interruption,
ambiguous versus same-side endpoints, out-of-order landings, synchronous
launches and sparse/missing evidence. These are diagnostics on known
recordings and synthetic controls, not independent transition accuracy.

## Conditional ball candidates for steady throws

For a steady alternating single-height pattern, add `--ball-count`:

```bash
uv run juggletrack patterns practice-review/analysis.json --ball-count --out candidates.json
```

This opt-in view reports the median **fitted flight duration / launch beat** and
an empirical variability interval. When the named-family gates pass, every run
arc has usable endpoints, and every adjacent pair passes the existing rhythm,
alternating-in-order landing and overlap checks, it also lists conditional ball
candidates. Otherwise candidates stay `unknown`; the measured ratio may still
help inspect the recording. Combine it with `--timeline` or `--details` to find
the fitted evidence. Default reports and catch/drop counts are unchanged.

The arithmetic assumes one release each beat and that a caught ball is released
within that hand's next two-beat cycle. Thus `N = flight/beat + dwell/beat`, with
a conservative plausible dwell envelope of **0–2 beats**. A steady cascade uses
odd candidate integers; an asynchronous fountain uses even integers. The lower
ratio bound is the 10th percentile flight duration divided by the 90th percentile
launch gap; the upper bound reverses those percentiles. The dwell envelope is
added before selecting integers. Multiple candidates remain visible, and an
empty list means no integer fits. This is a model for steady throws, not a
measurement of hand dwell or object identity.

The interval describes variability in the fitted evidence, **not a confidence
interval**: fit and hand-line error have no calibrated bound here. The beat
comes from the same fitted clock as the flights. A shared constant clock scale
cancels in the ratio, while bad or changing timestamps can still distort it.
Run-arc coverage cannot reveal wholly undetected releases. For example,
retaining every third flight of a constructed seven-ball cascade leaves a
regular alternating stream compatible with three balls under these assumptions.
Even a singleton candidate is therefore **not a verified ball count**. Review
source footage before interpreting candidates as the actual number of active
balls. Mixed-height, synchronous and unresolved geometry receive no candidates.

The first rule and refusal conditions were frozen before inspecting the timing
scores. On 25 whole canonical saved Meschke detection streams replayed through
the current analyzer, only `ss3_id_079` and `ss5_id_097` passed all candidate
gates; they gave `[3]` and `[5]`. The other 23 streams stayed unknown, including
the asynchronous six-ball source and the synchronous control. Across the seven
recordings with single-digit siteswap labels (five `3`, one `5`, one `6`), a
simple ceiling of the median flight/beat ratio agreed with four source labels;
three of the five `3` sources rounded to `2`. The stricter conditional result
agreed on its two returned candidates, with coverage of 2/7. These filename
labels describe recordings; no finer manually verified steady windows were
used, and the original streams are development diagnostics. Constructed CLI
controls cover 3–7 balls, mixed/synchronous geometry, excluded flights, variable
tempo and the wholly-missing-release alias above. They do not establish accuracy
on other performers or cameras.

Two additional timing-rule filenames, `ss5_id_098` and `ss7_id_102`, were run
from whole raw videos with v3 weights, CPU, confidence 0.05, size 640 and stride
one. Both stayed unknown: the five-ball source had 38/79 usable flights, below
the existing coverage gate; the seven-ball source had 32/47 usable flights and
failed the named-family rhythm gate. Its measured flight/beat was 5.820 with an
empirical variability interval of 2.915–7.739. The unconditional ceiling baseline
returned 4 and 6, respectively, disagreeing with both source labels. Including
these sources gives conditional coverage 2/9 and baseline agreement 4/9 on
single-digit recording labels. These additional filenames were unseen by this
timing rule; detector training overlap was not audited. No thresholds changed
after reading any of these results.

## Mark a change of pattern on the original frames

If you switched patterns during practice, you can record both passages even
when the tracker split the run or missed a throw. Choose a consecutive range
of original video frames, counted from zero. For example, this opens a
240-frame passage for offline review.

```sh
juggletrack source-review practice.mp4 --pattern-intervals --frames 0 239 \
  --max-frames 240 --out pattern-review
```

Open `pattern-review/index.html`. Go to the first frame where you can see the
pattern and choose **Mark first frame**. Do the same for the last frame,
enter the pattern name and choose **Save interval**. You can also mark a
**Pause** or an **Uncertain** passage. Leave frames you have yet to review
empty. They appear as **Unreviewed**. Use **First** and **Last** in the table
to revisit an endpoint, or **Edit** to correct a decision.

Choose **Download JSON** to keep the review. **Import JSON** restores it in
the original gallery or a new gallery of the same frames from a byte-identical
video. The file records both inclusive frame numbers, each frame's original
presentation timestamp and its time since the first source frame. The two
endpoint times describe the frames you marked. A recording gap can still
fall between them. These labels come from the reviewer.

## Compare reviewed frames with fixed-window verdicts

Keep the original gallery's `manifest.json` and download the portable review
from its page. Use an analysis that records the source video's SHA-256. To
regenerate a legacy analysis, run `juggletrack analyze` on the original video
with `--save-intermediates` and a fresh output directory. A replay of loose
detections does not establish this binding.

```sh
juggletrack pattern-review-eval practice.mp4 practice-analysis/analysis.json review.json \
  --gallery pattern-review --window-seconds 12 --out verdicts.json
```

`--gallery` accepts the gallery directory or the manifest path. The evaluator
checks the video and analysis source hashes, the displayed dimensions and the
exact gallery frame ledger, including the PTS of every interior frame. The
report pins the review, gallery manifest and analysis by SHA-256. This command
requires `ffprobe` to read the original source timestamps.

The evaluator runs the same full-session recognizer as
`patterns --window-seconds 12` and looks up its existing windows for each
reviewed original frame. You can repeat `--window-seconds` to compare several
widths in one invocation. Widths must be finite, positive and distinct. The
evaluator verifies the source video, frame clocks, gallery and available detector
stream once per invocation. Each width gets its own complete report.

```sh
juggletrack pattern-review-eval practice.mp4 practice-analysis/analysis.json review.json \
  --gallery pattern-review --window-seconds 6 --window-seconds 12 --out comparison.json
```

One width writes the same `pattern_review_eval` JSON object as before. Multiple
widths write one atomic object with `kind: "pattern_review_eval_batch"`,
`schema_version: 1` and a `reports` list in request order. Each list entry is
the full single-width report, including the analysis hash. The terminal prints
a heading for each width. Before comparing, the evaluator checks that the
current decoder clock and frame count agree with the native clock. The
tolerance is one microsecond. When the named detector stream is still beside
the analysis, it also checks the stream's SHA-256 and the timestamps of its
saved detections. Without that stream, verification covers the current decoder
and the metadata recorded in the analysis. The comparison uses the decoder
time for window lookup, with exact native times retained at each review
endpoint.

Human intervals include both endpoint frames, and model windows include their
left edge. A model window's right edge belongs to the next window, with the
final run endpoint included in its last window. A frame in two run spans is
ambiguous, including an endpoint shared by two runs. Counts are source frames.
Uneven spacing and gaps between presentation timestamps add no inferred frames
or duration.

For a scored **Pattern** interval, enter the exact name `cascade-like` or
`asynchronous fountain-like`. Other names keep their text and receive
`unsupported_human_family`. A named output is `match` or `wrong_family`.
`alternating landings` is a descriptive result and `undetermined` is an
occupied-window abstention. For **Pause**, the report records named output
explicitly and counts occupied windows with only descriptive or undetermined
output as `pause_no_named_output`. It separately records skipped windows,
frames with no detected run, and ambiguous run coverage. **Uncertain** intervals
and implicit unreviewed gaps are excluded from verdict comparisons.

The terminal shows the tracker outcome for each human interval and the total
number of unreviewed frames. In the JSON, each interval has counts and
consecutive segments with the same outcome. The segments retain model coverage, any applicable run and window identifiers, and
the local family and partial-window flag when available. Use these fields to
inspect automatic output even on excluded or unsupported frames. The report is
a comparison to the supplied review over the selected source frames.

## Review a selected passage

When a recording changes tempo, switches pattern or includes a pause, use the
two times you see in the recording. For example, to review the passage from
71 to 82.5 seconds in a saved analysis, run:

```sh
juggletrack patterns practice-review/analysis.json --from-s 71 --to-s 82.5
```

The command shows the verdict and usable-flight count for each detected run
in the selection. When any part of that run lacks a usable fitted flight,
the summary gives the number of gaps and the start and end of the longest.
Seek to those times in the recording to see what happened. A ball can be in
flight during an interval the tracker missed.

Use `--details` to see every gap and the excluded arc IDs, `--timeline` for
adjacent flight pairs, or `--ball-count` for conditional estimates. Add
`--out selected.json` to save the source times. Each run’s `flight_gaps`
covers intervals outside all its usable fitted launch-to-landing times.
The top-level `gaps` lists portions of the selection with no detected run.

Each contributing flight must have both its observed samples and its fitted
launch-to-landing interval inside the selected part of one run. Boundary
flights, overlapping unusable fits and run-referenced IDs with unknown
positions count against coverage. The recognizer estimates rhythm and
alternation from the remaining flights. It reuses the saved analysis and
estimated hand line. It does not redetect balls or fit new trajectories.
Consequently a full-run selection can still exclude an observation that
extends past the fitted run boundary. Times use the saved analysis clock in
seconds from the start of the recording. The analysis alone cannot verify
that a requested time outside the last detected run was recorded.

[Source-checked examples and limits](practice-results.md#pattern-review-on-a-selected-passage)

## Review fixed source-time windows

To see where a pattern holds within a run, choose a window length in seconds.
The overlay displays the local verdict on each original frame. The JSON report
includes both the local evidence and the whole-run verdict. For an existing
analysis, the second command reads the fitted flights directly.

```bash
uv run juggletrack analyze practice.mp4 --pattern-window-seconds 12 --out practice-review
uv run juggletrack patterns practice-review/analysis.json --window-seconds 12 --timeline --details --out windows.json
```

Windows start at the run's first source time, clipped to zero, and do not
overlap. Each arc belongs to the window containing the midpoint of its observed
span. An internal boundary belongs to the following window, and the final
endpoint belongs to the last window. A flight contributes usable evidence only
when its full recorded span and both fitted hand-line crossings lie inside
that window and it passes the usual flight checks. Flights cut by a boundary
and other fragments remain in the denominator. Each window uses the run's hand height and estimates
its own beat and horizontal midpoint.

In `window_review.windows`, each occupied window has source bounds, a
zero-based index, the assigned arc IDs and an `evidence` report. The
`partial` flag identifies a shortened final window. The report lists flights
cut by a boundary in `boundary_excluded_arc_ids`. Its subset
`observed_boundary_arc_ids` identifies arcs with recorded samples outside the
window. Other unusable arcs have their own list. Missing IDs and arcs
whose observed midpoint cannot be assigned appear in `unassigned_arc_ids`.
A skipped index means there was no assignable midpoint there. The overlay
shows the pattern as undetermined in that gap. On variable-frame-rate video,
use the original source clock when comparing a rendered frame with the JSON.

`--details` shows each usable flight. `--timeline` adds the ordered pairs.
`--ball-count` applies the usual conditional ball-count checks to each window.
Any incomplete or ambiguous window can still return undetermined.

### Measured window coverage

We checked the earlier 25 recordings, the two additional five- and seven-ball
recordings and eight further full recordings from the Meschke dataset. Those
eight had fresh v3 detections over 20,888 frames at 640 pixels and stride one.
They include the remaining six single-digit siteswap recordings in the local
collection and two mixed-pattern controls. Each of the 35 saved analyses
contained one run. The whole-run reports agreed exactly with their baselines.

| Review width | Occupied windows | Cascade-like | Alternating landings | Asynchronous fountain-like | Undetermined |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 seconds | 722 | 4 | 0 | 0 | 718 |
| 12 seconds | 252 | 43 | 2 | 0 | 207 |

Four seconds was selected before scoring. Only five of 722 occupied windows
contained the six usable flights needed to attempt classification. That result
motivated a second pass at twelve seconds on all recordings. The rows use
different windows and measure coverage. They do not estimate precision or
locate exact transition times.

An earlier version counted flights whose fitted crossings were inside a window
even when some of the samples used to fit them came from outside it. Requiring
both to fit removed 37 such contributions at four seconds and 32 at twelve
seconds. Three twelve-second verdicts became undetermined. All 35 whole-run
reports stayed identical.

For example, in `ss5_id_412` at 26.26–38.26 seconds, ten fits tracked a
source-labeled ball with median center errors of 1.7–3.1 pixels on 480-pixel-wide
video. One fit drew on samples outside that passage. The nine remaining flights
out of fourteen assigned fall below the required 65% coverage. In
`ss51_id_163`, the window at 4.80–16.80 seconds still identified a cascade-like warm-up with
ten similarly high observed apices. A higher throw was already rising at
the right edge. A later twelve-second window was undetermined and showed
alternating high and low throws in the original ball tracks. The recording's
siteswap label alone would have missed that difference. The samples share
performers or recording conditions to an unknown extent. [Stephen Meschke, Juggling Data Set](https://sites.google.com/view/jugglingdataset)

An experimental check tried using the observed sides of a ball during flight
when its fitted launch side was unclear. With the existing clear launch and
landing evidence retained, it named the one labeled asynchronous fountain
(34 of 39 usable flights returned to the same side). Using the new measure
alone lost all six original cascade labels. Even following the same labeled
ball across successive landings gave 33 same-side pairs out of 33 in the
fountain and 33 out of 34 in the mixed `531` recording. Another independently
reviewed fountain with visible releases is needed before changing the classifier.
