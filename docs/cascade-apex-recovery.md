# Recovering catches in a fragmented cascade

The offline counter matched all 177 complete flights on the long three-ball cascade `ss3_id_016`. It previously matched 40. The CLI now reports one run with 178 catches. One previously counted ball was already in flight when the recording began, so its reception falls outside the complete-flight denominator.

Since 2026-12-21 the extractor seeds each flight from its own apex, which
finds these flights before any recovery pass runs. The sections below describe
the recovery passes and their results when they were added.
[What changed since](#after-flight-seeding) gives the current numbers.

## Where the catches disappeared

All 12,088 labeled airborne centers had a detection within ten source pixels. Of the 137 missed catches, 124 had no fitted arc near the labeled apex. Continuous ball tracks sometimes carried through the hand and into the next throw. Fitting those observations together flattened the parabola enough to lose a flight. Ten further flights had an explaining arc that ended too early to confirm a crossing of the estimated hand line. Three had arcs outside accepted runs. The baseline split the recording into nine runs.

## How the offline counter uses the ball path

When a recording splits into multiple runs with consistent flight heights, a second pass follows individual balls between source frames. It fits the observed rise and fall around an apex, then follows the descent into the receiving area. A sustained change of direction or a hold supports a new reception. An already-counted flight can also supply evidence at the recording boundary.

Replacing the fragmented result requires an uninterrupted sequence of alternating, individually observed flights, agreement with existing counted trajectories and a single recovered run. An ambiguous boundary, a pause, a missing beat or a conflicting drop causes the pass to abstain. In an already established single run, the counter can also recover missing flights from separately fitted apexes that agree with that run's flight heights and curvature. This pass preserves the existing arcs, hand line and run membership. The live sliding-window counter continues to use its streaming estimator.

## Recording comparisons

| Recording or group | Complete flights | Earlier matches | Recovered-counter matches | Newly duplicated or unmatched catches |
|---|---:|---:|---:|---:|
| Long cascade, ss3_id_016 | 177 | 40 | 177 | 0 |
| ss3_id_086 | 27 | 24 | 25 | 0 |
| ss3_id_110 | 21 | 14 | 19 | 0 |
| ss531_id_005 | 72 | 35 | 36 | 0 |
| Other 18 recordings | 1,188 | 903 | 903 | 0 |
| All 22 | 1,485 | 1,016 | 1,160 | 0 |

The published scorer reports ten existing duplicate or unmatched catches both before and after the change. An independent comparison paired events and checked the identity of every previously matched flight. Its stricter common-span rule removed one final CSV row beyond the last available video frame on ss423_id_088. With that policy the result is 1,015 to 1,159 matches out of 1,484, with the same 144 recoveries. Both comparisons use flight references derived from labeled ball trajectories.

Four more full recordings, with four to seven props, were selected from the prior training and evaluation exclusion screen before running the detector. Both counters matched 76 of 139 reference flights and produced two reference extras. Two previously studied recordings outside the 22 also matched 133 of 176 on both counters with four extras.

Replaying all 113 saved detector streams changed 16 results, covering five source recordings and their detector variants. Drop counts stayed the same on all 113 streams. The 1,280-pixel detector variant of the long cascade matched 109 of 177, because its fragmented evidence did not satisfy the complete reconstruction checks. A different detector checkpoint on the same recording improved from 47 to 176 matches.

Model-assisted visual review of three consecutive receptions on the long cascade identified each incoming ball and receiving hand. All three counted events represent distinct receptions. The reported timestamps fell 0.25 to 0.42 seconds after the reviewed first-contact bounds. Ordinary-speed phone and field contact windows showed no change. These measurements support the count improvement on the tested recordings. The [next timing experiment](#first-contact-timing) measured the discrepancy against source-frame brackets.

Three interleaved local timings on saved detections put the long-cascade counting pass at a median of 0.84 seconds, up from 0.21 seconds. The source video lasts 205 seconds. On the short ss3_id_110 cascade the same comparison took 0.026 and 0.021 seconds respectively. These timings exclude video decoding and detector inference.

## After flight seeding

Measured on 2026-12-21 on saved detections, with the recovery passes at their
defaults on both sides.

| Recording or group | Complete flights | Recovery passes alone | With flight seeding |
|---|---:|---:|---:|
| Long cascade, ss3_id_016 | 177 | 177 | 177 |
| The same, 1,280-pixel detector input | 177 | 109 | 176 |
| The same, a different checkpoint | 177 | 176 | 177 |
| All 22 | 1,485 | 1,160 | 1,273 |

With flight seeding, turning off both recovery passes changed no count on the 22
clips or on 18 other saved streams. The regular-cascade pass runs only when a
recording splits into several runs, and the long cascade is now one run from the
start. Both passes remain in place for detections that still fragment.

Live replay of the long cascade went from nine runs, 208 catches and eight
drops to one run and no drops. As of 2026-12-29 it counts 178 catches: each of the
177 complete flights once, and the ball already in the air when the recording
starts.

Contact timing changed on this recording. The recovered cascade used the hand
line of the fragmented result, at a height of 0.705. The hand line estimated from
whole flights is lower in the frame, at 0.765. The estimator accepts a
transition only past the halfway point between apex and hand line, so it now turns
away 43 supported transitions here instead of six, and 128 of the 178 catches
take their time from ball motion instead of 149. Against the same three reviewed
contacts, the reported times moved from 44, 177 and 0 ms to 90, 209 and 441 ms late.
The third falls back to its hand-line crossing. Across all 22 clips, 990 of 1,305
catches take their time from ball motion, against 923 of 1,185 before.

Contact timing also loosened slightly on other clips. Over 1,456 labelled flights that
both versions count on the other labelled clips, the median absolute error of the reported
time went from 105 to 114 ms, and the spread between the 10th and 90th percentiles from
428 to 480 ms.

Scored at the reported times (`--clock reported`), the long cascade keeps all 177
matches. The 22 clips together match 1,275, with one duplicate and 11 unmatched,
against 1,161, one and eight before.

## Reproduce the checks

With the saved streams and source CSV/video directories available, run the same scorer from the integrated checkout. Each output records its configuration, software digest and input hashes.

```bash
uv run python scripts/flight_score.py /tmp/catches-before.json \
  --no-recover-regular-cascades --no-recover-stable-apexes
uv run python scripts/flight_score.py /tmp/catches-after.json --controls
uv run juggletrack analyze data/raw/meschke/videos/ss3_id_016.MP4 \
  --detections outputs/meschke-val/post-hardening-2b/ss3_id_016/detections.jsonl \
  --out /tmp/cascade-replay --no-overlay
```

## First-contact timing

The hand-line crossing occurs at a fixed image height. On three successive
receptions, the hand was already carrying the ball downward by the time the
fitted trajectory reached that height. The saved detections agreed with the
source presentation timestamps to within one microsecond. Timing a supported
change in the observed descent brought all three reports closer to contact.

On the three reviewed contacts, distance to the contact interval changed from
249, 315 and 260 ms to 44, 177 and 0 ms respectively. These are a small,
model-assisted timing sample, separate from the complete-flight denominator.

The estimator follows the observed ball on an existing counted arc and fits a
transition from free descent to slower motion. It requires a distinct track,
support on both sides of the transition, and a narrow interval near the
receiving height. It retains the geometric landing when this evidence is
missing. It moved 149 of 178 replay times on this recording. The three
frame-reviewed receptions are the physical timing sample. On the red
reception the ball continued close to its free-flight path after entering the
fingers. Motion alone supplied weak evidence for the instant of touch.

Scoring the actual replay timestamps preserved all 177 complete-flight
matches, with zero duplicates or unmatched events and one partial flight at
the opening. Across all 22 recordings the historical scorer found 1,161 of
1,485 reference flights, one duplicate and eight unmatched reports. Before
retiming it found 1,160 matches, two duplicates and eight unmatched. An
independent common-span comparison checked every previously matched flight ID
and all nine negative and drop controls. Across 113 saved streams, every
field of the original analysis, including the arc coefficients, run
membership and drops, matched its prior digest. All 5,027 counted events
remained in the replay. This comparison counts detector variants of a
recording as separate streams. Three interleaved offline replays on
saved detections took a median 1.71 s for the 205 s long cascade, compared
with 0.83 s with motion timing disabled.

### Checks on additional recordings

All three alternate detector streams retained their prior matched flights. On
the long cascade these included 109/177 with the 1,280-pixel variant and
176/177 with a different checkpoint. Six other full recordings lost no
previously matched flight. One gained a match on `ss615_id_502`.

One additional unmatched timestamp on an extra public benchmark source came
from moving a terminal partial flight inside the label-coverage boundary.
Source review supported the reception and a smaller timing error. This is a
reference-boundary limitation, not evidence that every unmatched event is valid.

### Transfer limits

The motion timing estimator did not resolve the missing catches on the reviewed
ordinary-speed phone recordings. Several windows had no counted fit to retime.
In a fixed development panel, no paired physical target moved farther from its
reviewed contact bracket, but the ordinary-speed improvement was smaller than
one video frame. Reviewed contacts were model-assisted and await human
adjudication. Audio and color/hand overlap alternatives did not provide a
reliable replacement. See [cumulative results](practice-results.md).
