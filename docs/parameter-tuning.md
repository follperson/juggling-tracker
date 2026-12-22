# Duplicate suppression: tuning record

This records the reasoning behind the current duplicate-box and parallel-arc
thresholds. These settings were tuned on the same 22 Meschke videos used to
compare them; they are not independent holdout results. The current default
remains `cluster_merge_dist=0.012`, with arc dedup overlap `0.75` and trajectory
tolerance `0.15`.

The [committed validation findings](superpowers/plans/2026-08-03-meschke-validation-findings.md)
contain the final per-video results and corrected denominators. References below
to `.superpowers/` describe historical local notes; use the committed findings
for portable evidence.

## Flight seeding, the witness margin and drop timing

Measured on 2026-12-21. These rules were built against the same 22 Meschke
clips, so the same overfitting caveat applies.

**Flight seeding.** A detector that never loses a ball hands the linker one
fragment per ball: flight, carry, flight. `_split_ballistic` cuts such a
fragment left to right, so a piece can join half a flight to part of a carry. It
then fits too low a gravity and is pruned. In a fragment where one of those pieces
ends inside a flight, `extract_arcs` seeds each flight from its apex instead and
grows it outward while the next point stays on the fit (`_seed_pieces`,
`_grow_flight`). A flight must be seen over its top and keep every x within
`2 * resid_tol` of one line.

With five or more balls, two can pass through one point near their tops, and the
linker can leave one for the other there. The two half flights then grow into one run.
Once four flights have grown, a run whose gravity is more than `_GRAVITY_BAND` off
their median and that turns back in x is left to `_split_ballistic`.

The points between two flights, and those after the last one while the ball sinks
with the hand, stay out of the fits, with three exceptions:

- A stretch where the track tops out but no flight grew goes to
  `_split_ballistic`. Detector noise can hide the curvature at a top.
- Points that fall on one parabola with the flights' gravity become a piece of
  their own (`_keeps_falling`). The hand did not hold that ball.
- A point that a flight in another fragment explains stays in the fits
  (`_in_hand`). The linker gave it to the wrong ball.

**Enclosed flights.** A flight can still vanish when a long carry in the same
fragment flattens the fit. `_restore_enclosed_flights` keeps the flight found at the
apex and restores it once the other arcs have settled. Its points must be
unclaimed, its gravity must agree with at least four other flights, and it must
not cost a catch that already counted. `recovery_mode="off"` leaves this step out.

**Falls past the hands.** The arc of a missed ball can stop near the hands and look
caught, because the points of its fall were set aside as a ball in a hand or because
the fitting passes ended first. `_follow_falls` follows each falling flight along its
own parabola through every detection. It extends the arc when the ball is seen more
than twice `FLOOR_MARGIN` below the median lower end of the flights. At one
`FLOOR_MARGIN`, live replay reported a caught ball as dropped on `ss552_id_091`
(29.7 s) and `ss5_id_412` (9.5 s).

**Witness margin.** A catch counts when its falling hand-line crossing lies within
`catch_witness_margin` of the arc's last detection. The margin is
`max(0.15 s, 0.15 x flight)`, where the flight runs from the rising to the falling
crossing. The video-end check uses the same margin, with
`AnalyzeConfig.video_end_margin` as its floor.

**Hand carries.** `trim_hand_carry` ends a floor-bound arc at the hand when
consecutive observations show the ball turning sideways and falling slower than
the flight predicts. The arc keeps the endpoint heights of the longer fit in
`carry_fit_start_y` and `carry_fit_end_y`, as evidence of hand depth.

**Drop timing.** `detect_drops` times a floor-bound flight against the median of
the lower endpoints of the run's other flights, bounded by the deepest plausible
hand. The flight must descend past that height by more than its fit error.

**Saved results.** Each run in `analysis.json` records the rules that counted it
(`event_rules`), and every command that reads the file applies those. A run without the
field was counted with a fixed 0.15 s margin and drops judged at the session's
hand line.

A version from before this change does not know the field. It stops on most new files
with `derived catch events disagree with the session's run counts` (62 of 111 test
files), and it can derive different drops from a file that it does open. To use an older
checkout, analyze the recording again with it.

`reconcile-prefix` adds catches only when its replay reproduces the saved live session.
Record a session from an older version again before you run the command on it.

### Measured result

Offline figures come from `scripts/flight_score.py`. Live figures replay the whole
clip through `RealtimeAnalyzer` and use the same reference.

| 22 clips, 1,485 flights | Matched | Duplicates | Unmatched | Runs | Drops |
|---|---:|---:|---:|---:|---:|
| Offline, before | 1,160 | 2 | 8 | 22 | 0 |
| Offline, after | 1,273 | 1 | 13 | 22 | 0 |
| Live, before | 1,223 | 64 | 40 | 33 | 33 |
| Live, after | 1,319 | 45 | 42 | 23 | 5 |

On 14 labelled clips outside that set, with 728 flights, offline matches rose
from 476 to 537 with five new unmatched catches and one duplicate. Live matches
rose from 410 to 541 and live drops fell from 71 to 15.

Eight of the 18 unmatched offline catches are on two clips where none were unmatched
before:

- `ss5_id_084`, outside the 22, matches no flight on either side and now counts four
  catches. The estimated hand line is at a height of 0.32, while the labelled hands
  are between 0.66 and 0.78, so these catches are timed while the ball is still high.
- `ss531_id_989` has four of the 13 on the 22 clips. Two of them come from poor fits
  (6.3 to 8.9 s and 39.9 to 42.8 s, rmse about 0.01).

Live replay lost one match on each of two clips:

- `ss8040_id_070`: the earlier match was the second of two reports of one
  landing, 0.17 s apart, credited to another ball's flight. That second report is
  gone.
- `ss75_id_910`: a real catch at 25.0 s is no longer confirmed. Its arc is
  unchanged, but a run needs three arcs in the 8 s window. Two poor fits that
  made up the number before (rmse 0.016 and 0.019) are no longer extracted.

Offline analysis of 111 saved detection streams, which include several copies
of the same recordings, went from 5,013 to 5,592 catches, 147 to 142 runs and 30
to 25 drops. No stream lost a catch overall. Drops at 17.5 and 36.1 s on one field
recording and at 10.4 s on three streams of another are new. Drops on a three-ball
tutorial fell from 15 to seven, but two of the seven, at 296.9 and 297.2 s, are
new, and an earlier frame check found no drop there. A drop at 190.1 s on an older
detector's run of `ss441_id_013` is also new, and the frames show that ball being
caught.

In simulation, a miss is reported more often when the ball ends up lying on the floor.
These clips have throws of 0.5 to 1.6 m and one miss each:

| Mode | Clips | Miss reported, before | After | False drops, before | After |
|---|---:|---:|---:|---:|---:|
| Offline | 1,344 | 1,110 | 1,258 | 33 | 37 |
| Live | 336 | 294 | 313 | 3 | 13 |

**Contribution of two rules.** Each was switched off alone on all 36 labelled clips:

| Rule switched off | 22 clips, offline | 22 clips, live | 14 clips, offline | 14 clips, live |
|---|---|---|---|---|
| None | 1,273 matched, 1 duplicate | 1,319, 45 | 537, 1 | 541, 42 |
| `trim_hand_carry` | 1,273, 1 | 1,317, 41 | 537, 1 | 527, 30 |
| `_restore_enclosed_flights` | 1,270, 1 | 1,318, 43 | 537, 1 | 541, 42 |

Unmatched catches and drops did not change. `_follow_falls` and the split of two balls
that meet near their tops change no total in this table.

### Limits

- A held ball moved up and down is counted as caught at most of its tops, because
  each top of a smooth motion is close to a parabola. On 20 s of a simulated held ball
  at 30 fps, with noise of 0.005, offline analysis now reports catches where it
  reported none. Live replay already counted most of these motions:

  | Motion | Offline, before | Offline, after | Live, before | Live, after |
  |---|---:|---:|---:|---:|
  | 5% of the frame, 1 Hz | 0 | 19 | 18 | 19 |
  | 5% of the frame, 2 Hz | 0 | 33 | 32 | 35 |
  | 3% of the frame, 0.5 Hz | 0 | 8 | 0 | 10 |
  | 10% of the frame, 0.5 Hz | 0 | 10 | 8 | 15 |

  `test_a_held_ball_moved_up_and_down_counts_no_catch` states the wanted behaviour
  as a strict expected failure.
- A missed ball can still be counted as caught, and on two field recordings it happens
  more often than before. Their frames show six misses, and nine saved streams cover
  them 30 times:

  | Mode | Misses | Counted as a catch, before | After | Reported as a drop, before | After |
  |---|---:|---:|---:|---:|---:|
  | Offline | 30 | 10 | 17 | 3 | 8 |
  | Live | 30 | 11 | 17 | 13 | 14 |

  A ball that brushes the hand is split into two flights there, and the first one ends
  close enough to the hand line to count. Some of these misses are reported as both a
  catch and a drop.
- Live replay no longer reports one real drop, at about 9.75 s on one of those
  recordings. It is missing from two of the three streams that reported it before. A
  throw that starts just after the miss counts as the pattern going on.
- Simulated misses are rarely counted as caught when the floor is well below the hands.
  Each clip below has three balls, one miss, and a floor 0.27 of the frame below the
  hands. With other random seeds in half of the clips, the four rows count one, none,
  three and three misses as catches after the change. At a fifth of normal speed most
  misses are also not reported as drops, because the fall curves less than
  `extract_arcs` accepts (a fitted `ay` of 0.04 against at least 0.05):

  | Speed and mode | Misses | Counted as a catch, before | After | Reported as a drop, before | After |
  |---|---:|---:|---:|---:|---:|
  | Normal, offline | 1,440 | 12 | 0 | 1,350 | 1,423 |
  | 1/2 and 1/3, offline | 160 | 2 | 0 | 104 | 149 |
  | 1/5, offline | 80 | 1 | 2 | 20 | 20 |
  | 1/2 and 1/3, live | 160 | 6 | 0 | 127 | 156 |

  Over twelve combinations of hand and floor height at normal speed, misses counted as
  catches rose from 63 to 90 of 768 offline and from 8 to 27 of 192 live. In all but
  seven of those 117 cases the floor is less than 0.2 below the hands.
- A deep hand carry can be reported as a drop. In 512 simulated offline catches at
  normal speed where the hand dips 0.15 to 0.2 of the frame, false drops rose from
  none to five, and matches fell from 508 to 477. Over all carry depths and speeds,
  matches rose from 4,205 to 5,447 of 6,144 and false drops from 22 to 55.
- A dropped ball that lies under a hand can turn the next catch there into a second,
  false drop. With 1.6 m throws, offline false drops rose from 19 to 26 in 192 clips.
- Live replay can report one fall as several drops, and does so more often. On one
  phone recording a single fall gives two live drops instead of one, and five instead of
  three on another saved stream of it.
- At a fifth of normal speed most catches are still missed: 149 of 744 simulated
  catches match, against 140 before.
- Simulated seven-ball patterns still lose catches. Offline matches at noise of 0.002 to
  0.006 and 5% dropout:

  | Balls | Catches | Before | After |
  |---|---:|---:|---:|
  | 3 | 2,400 | 2,234 | 2,338 |
  | 5 | 3,600 | 3,058 | 3,065 |
  | 7 | 1,200 | 1,111 | 1,051 |

  Some five-ball patterns lose catches too. With a beat of 0.4 s and hands 0.22 of the
  frame apart, offline matches fall from 407 to 378 of 480 at normal speed. No labelled
  five- or seven-ball clip matches fewer flights than before at its recorded speed. With
  every second or third frame kept, to stand for faster juggling, `ss5_id_098` matches
  92 of 128 flights instead of 95, and 54 of 192 instead of 62.
- On `ss531_id_005` live replay reports a drop at 6.2 s that it did not report
  before. No ball is dropped there in the labels.
- A point after a catch that belongs to a ball with no grown flight is still left out
  of the fits, as if it were in a hand.
- The contact-time estimator accepts fewer transitions on the long cascade. See
  [the timing change](cascade-apex-recovery.md#after-flight-seeding).

## The upper gravity limit and close cameras

Measured on 2026-12-22. Gravity in frame heights per second squared is 9.81 divided
by the height in metres that the picture shows at the juggler. The upper limit of
`g_range` therefore sets how close the camera may be. The earlier limit of 8 dropped
every flight when the picture showed less than 1.23 m.

The limit is now 16, which is a view 0.61 m high. Four flights lower it to 1.3 times their
median gravity, but not below 8 (`fit_gravity_range`). Where four flights last 0.4 s
(`_THROW_S`), only those count. `extract_arcs` and `recover_local_flights` both use this
rule. A limit that the caller sets is never raised.

When the flights are measured well, the limit is 8 in views of about 1.6 m and more. In
closer views it is 1.3 times the measured gravity, until it reaches 16 at about 0.8 m.
Flights in a crowded pattern can measure too high. With seven balls at gravity 4.5 the
limit reached 10 to 11, and two recordings of 20 throws lost one and two catches.

Simulated three-ball cascades in a 16:9 picture, 30 throws, 30 fps, flights of 0.5 s:

| Visible height | Gravity | Counted, limit 8 | Counted, limit 16 |
|---:|---:|---:|---:|
| 1.25 m | 7.8 | 30 | 30 |
| 1.2 m | 8.2 | 0 | 30 |
| 0.7 m | 14.0 | 0 | 30 |
| 0.6 m | 16.4 | 0 | 0 |

**Why 16.** Limits of 12, 14, 16 and 20 were replayed on the saved close-up
recordings. A limit of 12 misses three live catches that 16 finds, and 14 misses two.
A limit of 20 finds nothing more.

**Why the flights lower it.** On the 36 labelled clips a fixed limit of 20 lost three
matched catches offline, two on `ss441_id_089` and one on `ss5_id_098`. With the measured
limit, no labelled score changes. Simulations favour the fixed limit: in 2,160 runs with
three, five and seven balls at gravity 2 to 6, the measured limit counted more than a fixed
16 in 11 (12 catches) and fewer in 14 (44 catches). The labelled clips decided. Compared
with the old limit, no three-ball count in these runs changed. Of the 1,296 counts with
five and seven balls, 134 rose and 13 fell, by four catches at most.

**Why only flights of 0.4 s count.** A ball that is held and shaken fast also tops out like
a flight, and ten seconds of shaking gives more tops than 20 throws give flights. A limit
that fits the shakes keeps them, and `_gravity_prune` then drops the throws. A thrown ball
that is up for 0.4 s rises 20 cm, whatever the camera distance. A shaken ball seldom moves
that far. These are the real catches found offline when balls are shaken for 10 or 15 s
before 20 clean throws. The first column was used to find the problem. The other two were
simulated afterwards, with other speeds, reaches and views:

| Flights that count | 96 clips, 1,920 throws | 162 clips, 3,240 throws | The same with 0.45 s throws |
|---|---:|---:|---:|
| Old limit of 8 | 1,794 | 2,980 | 2,941 |
| All | 1,294 | 2,640 | 2,600 |
| 0.2 s and longer | 1,414 | | |
| 0.25 s and longer | 1,634 | | |
| 0.3 s and longer | 1,794 | 2,980 | 2,941 |
| 0.35 s and longer | 1,794 | 2,980 | 2,941 |
| 0.4 s and longer | 1,794 | 2,980 | 2,941 |
| 0.5 s and longer | 1,794 | 2,980 | 2,600 |

Values from 0.3 to 0.4 s do equally well here. They differ in two other tests. Compared with
counting all flights, 0.4 s loses nothing in the 2,160 runs above, while 0.3 s and 0.35 s
each lose eight catches in one seven-ball run. After shaking, 0.3 s keeps more runs with
quick throws, as the table under [Limits](#limits-1) shows. The first test decided.

Two other rules were tried. A limit fitted to the flights that the old limit accepts found
1,694 in the first column. A limit that stays at 8 until four flights last long enough lost
one of the five real catches in webcam `175916`.

**Color recovery.** `_verify` drops a whole group of flights for one with the wrong gravity,
so one false curve can remove a real run. Each stretch of flights without a gap is therefore
grouped twice, with the old limit and with the one that fits the stretch. The second result
is kept only if it has more flights. In 576 simulated three-ball cascades this finds the
same 498 runs and 7,053 catches as the old limit, with or without 12 s of shaking before
them. A fixed limit of 16 lost the run in 16 of them. At gravity 9, where the old limit finds
nothing, it finds 26 of 32 runs. On 17 real videos the recovered runs are the same.

**Saved detections.** Of 87 saved detection files, 78 give identical results. This comparison
does not run color recovery. Several files are the same video at another model or input
size. Four of the other nine differ only in live event times or throw counts. These five
changed, with events checked against the frames:

| File | Before | After | In the frames |
|---|---|---|---|
| Three-ball tutorial, offline | 0 catches | 1 run, 8 catches | A steady cascade |
| Three-ball tutorial, live | 0 catches | 1 run, 9 catches | A steady cascade |
| Webcam `175916`, input 640, live | 0 catches | 1 run, 5 catches | All five are real |
| Webcam `174639`, input 640, live | 8 catches | 9 catches | Real |
| Webcam `174719`, input 640, live | 8 catches, 0 drops | 9 catches, 1 drop | The catch is real. The drop is false |
| Webcam `175916`, input 1280, live | 3 catches | 4 catches | False. The detector marked a shirt |

**Simulated recordings.** An independent reviewer designed 1,854 recordings with 32,700 true
catches. They cover three, five and seven balls, 12 to 60 fps, noise, false detections, drops
and a camera that moves. The old limit and the final code both ran on all of them:

| Mode | Better | Equal | Worse | True catches found | False catches |
|---|---:|---:|---:|---:|---:|
| Offline | 166 | 1,671 | 17 | 17,264 to 19,062 | 348 to 395 |
| Live | 224 | 1,605 | 25 | 18,571 to 20,775 | 804 to 797 |

Most of the gain is in views under 1.23 m and where the camera distance changes. Of the 732
recordings at 1.23 to 1.59 m without marked hands, 69 changed: 44 are better and 5 worse
offline, and 50 are better and 10 worse live. The summed error in drops rose from 419 to 433
offline and from 519 to 542 live.

### Limits

- The picture must also be wide enough. `max_abs_bx` drops a flight that crosses more than
  0.6 picture widths in a second. A throw of 0.34 m in 0.5 s needs a picture 1.13 m wide.
  In portrait that is a picture 2.0 m high. The simulated cascade above therefore counts
  nothing in a 4:3 picture 0.8 m high, or in a portrait picture 1.5 m high. This limit also
  stops the count at 0.6 m in the first table. With flights of 0.55 s and no gravity limit,
  all 30 count there.
- Quick throws need more room. With flights of 0.4 s, 20 of 30 count at 0.8 m and none at
  0.7 m.
- A held ball that is shaken fast now counts more often. Ninety-six simulated clips of 8 s,
  with one or three held balls, gave these false catches:

  | Shakes per second | Offline, before | Offline, after | Live, before | Live, after |
  |---:|---:|---:|---:|---:|
  | 1 | 68 | 68 | 118 | 118 |
  | 1.5 | 81 | 81 | 118 | 124 |
  | 2 | 94 | 92 | 138 | 157 |
  | 2.5 | 60 | 98 | 109 | 181 |
  | 3 | 67 | 113 | 105 | 185 |
  | 4 | 52 | 108 | 76 | 162 |

- Fast shaking can still remove a run from the offline count when its throws last 0.4 s or
  less, or when it has fewer than four. These are the real catches found in 24 clips each,
  with 10 s of shaking before the run:

  | Run | Throws | Limit of 8 | Now | With 0.3 s |
  |---|---:|---:|---:|---:|
  | Throws of 0.4 s, view of 1.6 m | 480 | 374 | 374 | 374 |
  | Throws of 0.4 s, view of 2.0 m | 480 | 294 | 195 | 294 |
  | Throws of 0.35 s, view of 1.6 m | 480 | 340 | 221 | 340 |
  | Throws of 0.35 s, view of 2.0 m | 480 | 174 | 58 | 174 |
  | Three throws of 0.6 s, both views | 144 | 111 | 54 | 54 |
  | Four or six throws of 0.6 s, both views | 480 | 376 | 376 | 376 |

  The live count refits only the last 8 s, so it loses less. In 12 clips each, runs of
  three throws in a view of 1.6 m fell from 36 to 24 catches of 36, and throws of 0.35 s in
  a view of 2.0 m from 102 to 93 of 240. Throws of 0.4 s in a view of 2.0 m, and of 0.35 s
  in a view of 1.6 m, lost nothing.

- A detector that marks moving empty hands can cost more in a view of 1.23 to 1.6 m. In 79
  simulated recordings, false catches rose from 55 to 113 offline and from 111 to 146 live.
  Real catches found rose from 1,022 to 1,060 and from 1,101 to 1,134.
- An offline count can fall to zero when the camera distance changes and the near and far
  flights are equal in number. Their median then fits neither, and `_gravity_prune` rejects
  both. It happened in 1 of 170 simulated moves.
- With fewer than four flights, nothing lowers the limit. That includes the first seconds
  of a live session.

## Historical parameter rationale

Per-frame duplicate-box clustering radius (see detect/cluster.py's
module docstring for the full measured justification): a detector
firing 2-3 overlapping boxes for one physical ball mints parallel
"ghost" arcs downstream that inflate catch counts. Applied BEFORE
filter_static_detections/extract_arcs so every downstream stage --
offline and the realtime window path alike -- sees clustered
detections. 0.0 disables clustering entirely (identity passthrough,
see cluster_detections).

0.012, not the earlier 0.023 (Plan 5 task 2) or task 2b's initial 0.0:
box-level clustering at 0.023 could not tell a duplicate echo from a
genuine crossing on REAL footage (real crossing balls almost always
differ in confidence, so the strict-lower-confidence guard doesn't
protect them the way it protects the sim's exactly-tied detections)
-- turning merge_dist up far enough to collapse duplicate storms
regressed real crossings: ss531_id_005 40->16 catches (oracle 63),
ss531_id_989 18->15 (oracle 19), ss50505_id_012 155->151 (oracle 157).
Once arc_dedup_traj_tol below took over most of the duplicate-storm
job at the ARC level, task 2b's own field-gate sweep found 0.0
(clustering fully retired) passed 8/9 required gates -- but a
coordinator-directed full 22-video re-aggregation (task-2b-report.md
§9) showed 0.0 costs spec §6.1 (per-run catch accuracy, the primary
metric) versus the old 0.023 state: 37.5%->28.0% overall,
46.7%->31.2% on the cascade-low family. A combo sweep of
cluster_merge_dist in {0.010, 0.012, 0.015} WITH arc dedup active
(0.75/0.15, unchanged) across all 22 videos, offline only, produced:

  merge_dist | 9-gate | clean(5) | cascade-low §6.1 | overall §6.1 | catch Δ
  0.0        | 8/9 (fails ss3_id_110)         | 5/5 | 31.2% | 28.0% | -71
  0.010      | 5/9                            | 5/5 | 43.8% | 26.9% | -84
  0.012      | 8/9 (fails ss531_id_989: 16<17) | 5/5 | 53.3% | 39.1% | -55
  0.015      | 7/9 (fails ss531_id_989, ss50505_id_012) | 4/5 | 40.0% | 29.2% | -60

ADJUDICATION (controller, task-2b-report.md §10, recorded verbatim):
"the ss531_id_989 >=17 gate was task-dispatch scaffolding, not a
plan-binding constraint -- the plan's Global Constraints clean-video
list (id_013, id_010/011, id_079, id_987, id_012) passes 5/5 at
0.012, and the spec's primary metric §6.1 governs: 0.012 more than
doubles cascade-low §6.1 (31.2->53.3%) and lifts overall §6.1 to
39.1% (best of all four states) at the documented cost of id_989
landing at 16 vs oracle 19 (delta 3, was delta 1)." Shipped value is
therefore 0.012, not 0.0 or 0.023.
[Editorial notes, final review, not part of the verbatim quote above:
(1) the plan's clean-video list actually names SIX videos
(id_013, id_010, id_011, id_079, id_987, id_012 -- id_010/011 are two
entries, not one) and the eval script's "clean(5)" checker above only
tested five of them (ss50505_id_012 is verified separately by its own
153-161 gate in the same script); at 0.012 id_012 lands at 156 vs
oracle 157 (|delta|=1), so the true result is 6/6, stronger than the
quoted 5/5, not weaker. (2) "more than doubles" is 53.3%/31.2% =
1.7x, not >=2x -- doubling would need >=62.4%; in matched-run counts
it is 8/15 vs 5/16. Both corrections leave the adjudication's
conclusion unchanged; see the findings doc PS for the full
k/n-annotated progression.]

OVERFITTING CAVEAT (controller-directed, record verbatim): this
constant is now tuned against the 22-video suite itself -- there is
no held-out set at this granularity. Generalization is deferred to
the spec's never-trained-on holdout set; treat 0.012 as measured on
its own training data, not as validated out-of-sample.

MARGIN CAVEAT (final review, quantified): the 0.012-vs-neighbor
margins on this suite are 2-4 individual matched-run flips (0.012 vs
0.0: +4/-2, McNemar exact p~=0.69; vs 0.010: +3/-1, p~=0.63; vs
0.015: +3/-1) out of 23-26 matched runs -- statistically
indistinguishable, and overall §6.1 is non-monotonic across
{0.010, 0.012, 0.015} (26.9%->39.1%->29.2%), an isolated spike at the
adopted value rather than a monotonic trend. Read 0.012 as the best
TESTED point on this suite, not a robust optimum, on top of (not
instead of) the overfitting caveat above.

KNOWN COST (measured, unchanged by this retune): ss50505_id_093
(high-pattern family, not a required gate) relied on box-level
clustering's PRE-extraction cleanup at the OLD 0.023 -- 0.012 is
still far short of that (raw detection stream is messy enough, 135
post-extraction arcs, that a small merge_dist and arc-level dedup
together do not recover 0.023's 38 catches, oracle 42). The sweep
table and adjudication quote above are the committed record of this
history; see .superpowers/sdd/task-2b-report.md §§3,8,9,10 (untracked
local file -- not resolvable from a fresh clone) only for additional
per-round trade-off detail not already inlined here.
`cluster_merge_dist: float = 0.012`
Arc-level parallel-arc dedup (Plan 5 task 2b, arcs/extract.py's
dedup_parallel_arcs): applied AFTER extract_arcs, BEFORE the
event-derivation tail, offline and realtime alike (same integration
point cluster_merge_dist used). Field motivation: box-level
clustering can't tell a duplicate echo from a genuine crossing on
real footage; full arc trajectories can (see dedup_parallel_arcs's
own docstring) -- a duplicate storm's arcs trace nearly the same
parabola over their WHOLE shared window, while a genuine crossing's
arcs only agree briefly.

traj_tol=0.15, overlap_frac=0.75 (both widened from an initial
0.02/0.5 guess): the field-video evidence alone (ss3_id_086/
ss441_id_089's duplicate pairs top out at mean-diff ~0.097;
ss531_id_989's genuine crossing floor is 0.164 -- the SMALLEST
genuine-crossing pair measured, from a single video; not a population
floor, and the base rate of tighter real crossings elsewhere is
unmeasured) suggested traj_tol could go as high as ~0.10-0.16 with
overlap_frac=0.5. That FAILED the full test suite: two existing sim
fixtures (test_low_gravity_framing_recovers_events's low-g cascade,
whose alternating-hand throws overlap and trace mean-diff as low as
0.093 at overlap_frac=0.5; and
test_left_edge_guard_prevents_phantom_catches_from_truncated_refit's
noisy fixture, mean-diff 0.029 at overlap_frac=0.70) are genuinely
DIFFERENT arcs that a traj_tol wide enough for the field videos would
incorrectly collapse. Raising overlap_frac to 0.75 excludes both
conflicting sim pairs outright (their own overlap_frac, 0.59 and 0.70,
sits below the new threshold) regardless of traj_tol, which reopens
room to raise traj_tol to 0.15 -- verified safe up to 0.18 against the
full test suite, but 0.18 would exceed the measured 0.164 field
crossing floor above, so 0.15 keeps a (thin, n=1-measurement) margin
over it rather than being a suite-safe value with headroom to spare;
do not raise traj_tol toward 0.18 without re-measuring crossing floors
on more footage. 0.15 still collapses the bulk of ss3_id_086/
ss441_id_089's duplicate pairs (most of which sit above 0.75
overlap_frac; see .superpowers/sdd/task-2b-report.md, an untracked
local file, for the measured pair distributions on both sides of this
trade-off -- not resolvable from a fresh clone, but the governing
values are inlined above and in test_extract.py's
test_dedup_parallel_arcs_keeps_both_at_shipped_crossing_floor, which
pins this exact floor against live AnalyzeConfig defaults).

ss3_id_110 is a documented, unresolved exception: its own duplicate-
storm arc pairs measure mean-diff >=0.23 (ABOVE ss531_id_989's
genuine-crossing floor of 0.164), so no traj_tol can collapse them
without also unsafely collapsing real crossings elsewhere -- and
exhaustive merge_dist sweeps (0.001 and 0.0005 steps, 0.000-0.023)
confirm no merge_dist recovers it without breaking ss531_id_989 or
ss50505_id_012 instead. BLOCKED on this one video; the committed
findings doc's "ss3_id_110 -- structural frontier" section
(docs/superpowers/plans/2026-08-03-meschke-validation-findings.md)
carries this same conclusion. .superpowers/sdd/task-2b-report.md §5
has the full per-sweep measurements but is an untracked local file,
not resolvable from a fresh clone.
`arc_dedup_overlap_frac: float = ARC_DEDUP_OVERLAP_FRAC`
`arc_dedup_traj_tol: float = ARC_DEDUP_TRAJ_TOL`

