# Review the throw pattern in a recording

With a front-facing view and a fairly stationary juggler, analyze the recording and review the pattern for each detected run.

```bash
uv run juggletrack analyze practice.mp4 --patterns --out practice-review
```

Open `practice-review/overlay.mp4` to see the pattern during each run. Read `practice-review/patterns.json` for the evidence. For an existing analysis, run `uv run juggletrack patterns practice-review/analysis.json`. Add `--details` to see which fitted flights support the result:

```bash
uv run juggletrack patterns practice-review/analysis.json --details --out pattern-evidence.json
```

The detailed view lists each usable arc ID, fitted launch and landing times, normalized horizontal positions, and crossing/same-side/unresolved geometry. It also shows the inferred midpoint and noise margin, and counts the adjacent pairs that pass each rhythm, alternating-landing and overlap gate. The duration ratio compares the 90th and 10th percentiles. The JSON includes the same evidence and the hand-line height. Times and positions come from the fitted arc crossing the estimated hand line; they are not independently observed hand contacts. Geometry stays `not-assessed` when the run fails the minimum usable-flight coverage gate.

The report gives each run's time range, the number of fitted flights with enough observations near launch and landing, and the reason for its verdict. Use the times to find the same run in the overlay. Regular throws that alternate sides and cross are **cascade-like**. Regular alternating throws that return to the launch side are **asynchronous fountain-like**. **Alternating landings** means the landing rhythm is visible but the launch-to-landing geometry is unclear. **Undetermined** covers sparse evidence and unsupported movement, including synchronous and mixed-height patterns.

The command reads the fitted arcs already saved by the analyzer. It requires six usable flights, coverage of at least 65% of the run's arc IDs, similar flight durations, overlap between successive flights, and regular spacing and alternating landings on at least 80% of adjacent pairs. Launch positions set the horizontal midpoint for each run. An endpoint near the midpoint stays unresolved. A named family needs clear geometry on at least 80% of usable flights. A family describes the observed throws. Ball count, exact siteswap, and changes of pattern within a run require additional evidence.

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

## Review fixed source-time windows

```bash
uv run juggletrack patterns practice-review/analysis.json --window-seconds 4 --timeline --details --out windows.json
```

This opt-in view retains the original whole-run verdict and adds `window_review`
to each run. It applies the existing classifier and unchanged thresholds to
non-overlapping windows aligned to `max(0, run.start_t)` on the original source
clock. A four-second window beginning at source 1.2 s is [1.2, 5.2), then
[5.2, 9.2). The final window ends at the run's end and is marked `partial` when
shorter than the requested duration. These are fixed review intervals, not exact
pattern change points. A short interval may not contain the six usable flights
needed for a verdict; its `undetermined` result and reason remain visible.

Each arc is assigned once by the midpoint of its **observed** `t_start`/`t_end`
span, rather than its extrapolated launch or landing. Midpoints exactly on an
internal boundary belong to the following window; the final run endpoint belongs
to the final window. The denominator is every assigned arc, including fragments.
Only arcs already usable under the whole-run flight rules with **both** fitted
hand-line crossings inside their assigned window can contribute usable evidence.
Crossings exactly on either edge are allowed. `boundary_excluded_arc_ids` lists
otherwise usable flights crossing the assigned window's edge; `unusable_arc_ids`
lists assigned arcs rejected by the original full-run flight checks, including
fragments. Neither kind is removed from the coverage denominator. Missing IDs,
invalid observed spans and observed midpoints outside the run are listed under
`unassigned_arc_ids`; their window assignment is unknown. Windows use the same
run-level hand-line estimate; beat and horizontal midpoint are recomputed locally.

The JSON contains `window_seconds`, `alignment`, source `start_t`/`end_t`, and a
sparse `windows` list. Every listed window has its zero-based `window_index`,
bounds, `partial` flag, assigned/excluded IDs and an `evidence` report with the
usual family, reason, coverage and fitted flights. Only windows containing an
assigned observed midpoint are listed. Skipped indices mean **unknown pattern
evidence**, not verified inactivity. There is no allocation proportional to video
length divided by window duration. Durations must be finite and positive;
durations too small to represent bounds on the source clock are rejected.

`--details` displays local fitted flight geometry; `--timeline` includes local
pair checks and exclusions; `--ball-count` adds the same conditional arithmetic
and refusal conditions within each window. Boundary exclusions can therefore
make candidates unknown even when a local family is named. Candidates remain
conditional and do not establish an actual ball count. Omitting
`--window-seconds` preserves the original report schema and behavior. This view
helps select footage for review; it has no independent transition-accuracy claim.

To include these windows during normal video analysis, use
`juggletrack analyze practice.mp4 --pattern-window-seconds 4 --out practice-review`.
This implies `--patterns`, writes the same window report as the detached command,
and labels the active source-time window in the overlay, including undetermined
windows and sparse gaps with unknown evidence. Lookups use decoded source-frame
timestamps; an exported video's playback wall time may differ on variable-frame-rate
sources. This offline review display makes no live-latency claim.
