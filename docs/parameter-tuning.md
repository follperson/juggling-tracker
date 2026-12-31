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

Measured on 2026-12-22. Gravity in frame heights per second squared is 9.81 divided by the
height in metres that the picture shows at the juggler, so the upper limit of `g_range` sets
how close the camera may be. The old limit of 8 dropped every flight in a view less than
1.23 m high. The limit is now 16, a view 0.61 m high. On the saved close-ups, 14 misses two
live catches that 16 finds, and 20 finds no more. Four flights lower it to 1.3 times their
median gravity, but not below 8 (`fit_gravity_range`). Only flights of at least 0.4 s are
measured if there are four, else those of at least 0.3 s (`_THROW_S`). With four flights but
fewer than four that long, the limit is 8. A limit that the caller sets is never raised.

Simulated three-ball cascades in a 16:9 picture, 30 throws, 30 fps, flights of 0.5 s, the same
offline and live:

| Visible height | Gravity | Counted, limit 8 | Counted, limit 16 |
|---:|---:|---:|---:|
| 1.25 m | 7.8 | 30 | 30 |
| 1.2 m | 8.2 | 0 | 30 |
| 0.7 m | 14.0 | 0 | 30 |
| 0.6 m | 16.4 | 0 | 0 |

**Why only long flights are measured.** A held ball that is shaken also tops out like a
flight. A limit that fits the shakes keeps them, and `_gravity_prune` then drops the throws.
But a shake is short. In a view of up to 2.5 m, one seen for 0.4 s has more gravity than a
throw only if the ball moves about 11 cm or more each way, and one seen for 0.3 s from about
6 cm. Of 4,400 simulated scenes, most with shaking, 7 lose a run offline that the old limit
finds. With 0.4 s alone none does, but 4,874 fewer catches are found (58,696 against 63,570).
With 0.3 s alone 50 lose a run, and with all flights 160.

**Other checks.** No score changes on the 36 labelled clips. In 2,160 simulated cascades no
three-ball count changed. Of the 1,296 with five or seven balls, 106 rose, by up to 17, and
10 fell, by up to four. Color recovery tries both limits, and in 576 cascades finds the same
526 runs and 7,053 catches as before. Of 87 saved detection files, 78 are identical. A
three-ball tutorial goes from no catches to 8 offline and 9 live. Four webcam files gain seven
live catches, one of them false, and one false drop.

1,854 simulated recordings with three, five and seven balls, 12 to 60 fps, noise, false
detections, drops and a moving camera have 32,700 true catches. A recording is better when it
has fewer missed and false catches together:

| Mode | Better | Equal | Worse | True catches found | False catches |
|---|---:|---:|---:|---:|---:|
| Offline | 160 | 1,679 | 15 | 17,264 to 19,027 | 348 to 393 |
| Live | 221 | 1,610 | 23 | 18,571 to 20,749 | 804 to 796 |

### Limits

- Quick throws need more room. With flights of exactly 0.4 s, 20 of 30 count at 0.8 m and
  none at 0.7 m.
- A held ball that is shaken fast counts more often. False catches in 16 simulated clips each:

  | Shakes per second | Offline, before | Offline, now | Live, before | Live, now |
  |---:|---:|---:|---:|---:|
  | 2 | 94 | 92 | 138 | 143 |
  | 2.5 | 60 | 65 | 109 | 130 |
  | 3 | 67 | 67 | 105 | 106 |
  | 4 | 52 | 63 | 76 | 102 |

- Waving or shaking a ball costs false catches. In 440 simulated scenes made to provoke
  them, they rose from 1,790 to 2,185 offline and 3,017 to 3,995 live in views of 1.3 m and
  more, and from 660 to 1,995 and 988 to 2,638 in closer ones. There the old limit found 132
  of 3,417 true catches offline, the new one 3,286.
- A close view with four or more flights needs four seen for 0.3 s, or the limit is 8. Of 200
  views of 0.8 to 1.2 m with no shaking and the lowest 5 to 14 cm of each throw hidden, 13
  count nothing offline. At 30 fps, 0.3 s is exactly nine frames, so rounding of the clock can
  decide. When the same views start at another frame, 8 to 14 count nothing.
- Wide waving, 16 cm and more each way, is often seen for 0.3 s and can then remove a run.
  Six of the 7 scenes above have it.
- Where a detector marks moving empty hands in a view of 1.23 to 1.6 m, false catches rose from
  55 to 113 offline and from 111 to 146 live, in 79 simulated recordings.
- When the camera distance changes, the limit may fit neither part. One of 170 such recordings
  lost its whole offline count. Of the other 1,684, one offline and two live counts fell to zero.
- Live counting measures only the last 8 seconds. After 9 to 12 seconds of fast shaking in a
  close view, runs of three throws count 5 of 24 catches live and 23 of 24 offline.

## The sideways limit and narrow pictures

Measured on 2026-12-23. A flight that crosses the picture too fast is dropped. It is a held
ball that swings to the side, or false detections that chain into a curve. The limit was 0.6
picture widths per second. In a picture 1 m wide that is 0.6 m/s, and most throws are faster,
so an upright phone or a close camera counted few or none of the catches of a three-ball
cascade.

A flight may now also cross at up to 1.6 m/s (`crosses_too_fast`). Its own gravity gives the
height of the picture in metres. The ball boxes give the shape of the picture, because a ball
is round (`picture_shape`). If the gravity is measured right, 0.6 widths per second is still the
higher limit in pictures more than 2.7 m wide. If no detection has a box, the picture counts as
16:9.

Simulated cascades in a portrait picture, 30 fps, 40 catches, counted offline before and now:

| Throws | 0.6 m wide | 1.0 m wide | 1.2 m wide | 1.6 m wide |
|---|---:|---:|---:|---:|
| 3 balls, 0.34 m in 0.5 s | 0, 40 | 0, 40 | 32, 40 | 40, 40 |
| 3 balls, 0.50 m in 0.5 s | 0, 40 | 0, 40 | 0, 40 | 8, 40 |
| 5 balls, 0.34 m in 0.8 s | 0, 40 | 40, 40 | 40, 40 | 40, 40 |
| 5 balls, 0.50 m in 0.8 s | 0, 40 | 15, 40 | 40, 40 | 40, 40 |

**Why 1.6 m/s.** The boxes can be wrong. In one portrait file they give 0.69 instead of 0.56.
Three balls thrown 0.6 m in 0.5 s, in 11 pictures 0.9 to 2 m wide, have 660 catches:

| Limit | Shape is right | Shape is 20% too wide |
|---|---:|---:|
| 1.2 m/s | 296 | 89 |
| 1.4 m/s | 656 | 192 |
| 1.6 m/s | 658 | 643 |

**Why not a higher fixed limit.** 480 simulated recordings have 6,512 catches. Half of them
show a held ball that is swung or circled, or a camera that swings. A run is lost if the old
limit finds true catches and the new one finds none, or at least five fewer:

| Limit | Found, offline | False | Runs lost | Found, live | False | Runs lost |
|---|---:|---:|---:|---:|---:|---:|
| 0.6 widths/s | 4,063 | 848 | | 4,397 | 1,321 | |
| 1.6 m/s | 5,599 | 1,163 | 2 | 5,951 | 1,812 | 1 |
| 3 widths/s | 5,467 | 1,512 | 15 | 5,953 | 2,557 | 10 |

**Other checks.** The 1,854 simulated recordings of the section above, now with ball boxes,
lose no run:

| Mode | True catches found | False catches |
|---|---:|---:|
| Offline | 19,027 to 21,691 | 393 to 409 |
| Live | 20,749 to 23,737 | 796 to 754 |

The 4,400 scenes, all 16:9, do not change offline. With a portrait picture of the same height,
250 of them find 4,084 of 4,408 catches offline, not 999, with 2,354 false catches, not 2,518.
No score changes on the 36 labelled clips. Of 87 saved detection files, 80 are identical. The
phone clips gain one true catch and lose one false drop, offline and live.

**What it costs.**

- Three saved files of two videos gain four false live catches: balls that bounce on the
  ground, or are held while the juggler walks or picks one up. One file also loses two true
  live catches.
- A held ball that is swung or circled counts more often. In 480 simulated recordings that
  all provoke this, false catches rose from 1,535 to 2,079 offline and from 2,558 to 3,456 live.
  True catches rose from 2,385 to 2,835 and from 2,735 to 3,201. Four runs are lost offline
  and two live. Most of the rise is in pictures less than 1.7 m wide.
- A wide picture already counted such motions. 120 simulated ones without a throw were
  measured at the same height in a narrow picture and in a 16:9 one. Before the change the 16:9 picture gave
  1,635 false catches offline and 2,102 live. The narrow one gave 723 and 813, and now gives
  1,228 and 1,424. Only a ball carried in arcs from side to side now counts more often in the
  narrow picture: 80 offline and 139 live, against 45 and 127.
- A flight sets its own limit. A false flight whose fitted gravity is too high can pass in a wide
  picture too. Two of the four false live catches above have 1.4 and 1.5 times the median gravity.
  A limit from the median gravity drops them, but it also drops counted catches in a phone clip.
- The shape can be wrong in both directions. Three recordings from one webcam, detected at two
  sizes, give 0.99 to 1.55 instead of 1.78, because many boxes are on clothes, hair and lamps. The limit is then too high.
  With a shape that is 28% too wide, throws of 1.2 m/s to the side and faster can be lost.
- One ball thrown 1 m to the side in 0.6 s still needs a picture 2.8 m wide. In a narrower
  one it moves at more than 1.6 m/s and 0.6 widths per second.
- Without boxes an upright recording gains almost nothing. Three balls thrown 0.34 m in 0.5 s
  still need a picture 1.4 m wide.

## Gravity when false fits outnumber the throws

Measured on 2026-12-23. All throws in a recording share one gravity, so `_gravity_prune` drops
each fit more than 30% away from it. That gravity used to be the median of all fits, which is a
throw only while throws are the majority. With boxes kept from a confidence of .05, one phone
clip has 144 fits at the first check. Their median is 2.3, the throws have about 3.5, and only
35 fits lie within 30% of the median. The check dropped most of the throws, and 14 of 59
catches were found.

If fewer than half of the fits lie within 30% of the median, a whole recording now uses a
gravity that more fits agree on, if there is one (`_shared_gravity`). That clip now gives 48.
Throws lost to hand lifts ([#52](https://github.com/follperson/juggling-tracker/issues/52))
have the same cause.

| Recordings, offline | True catches | Found | False catches |
|---|---:|---:|---:|
| Five phone clips, boxes from .05 | 377 | 313 to 347 | 15 to 18 |
| The same clips, 11 detectors, .05 and .25 | 8,294 | 3,758 to 4,185 | 94 to 133 |
| 36 labelled clips, three detectors, .05 | 6,639 | 3,917 to 4,167 | 118 to 115 |
| 1,854 simulated recordings | 32,700 | 21,675 to 22,297 | 425 to 433 |
| 4,400 simulated scenes, most with shaking | 73,567 | 63,570 to 64,019 | 39,089 to 38,960 |

Of 113 saved sessions, eight change. Frames of three webcam recordings show that all 12 catches
they gain are real. A 13-minute tutorial on three-ball tricks goes from 76 catches to 373, and
the median error of its fits falls from 0.013 to 0.004. Frames of 149 of the 373 show 3 false
ones, each a ball held in the hand while the juggler talks. All 3 are among the 75 flights most
likely to be false, and none among 74 random others. The remaining 224 were not looked at.

**Breaks and recordings without juggling.** Before the first throw, between runs and after the
last catch, the five phone clips have 39 s without juggling, in 12 parts. Counted as recordings
of their own with 15 detectors at .05 and .25, the parts give 2 false catches with either rule,
and joined into one recording per detector 4 with the median and 2 now. The next table joins
each of the five clips with these parts, for 12 detectors at .05 and .25. The labels hold 377
catches, so 24 times 377 make 9,048. For 78 s the same parts are added twice, so each false fit
there agrees with its own copy:

| Breaks added to each clip | Rule | Real catches | Wrong catches | Of these, in a break |
| --- | --- | ---: | ---: | ---: |
| 39 s | median | 3,075 | 64 | 10 |
| 39 s | larger group | 4,866 | 156 | 1 |
| 78 s | median | 2,674 | 90 | 41 |
| 78 s | larger group | 4,879 | 170 | 10 |

The rule isn't better in every case. With 78 s of breaks and v3 boxes from .25, false catches in
the breaks rise from 1 to 6. All six are one motion just before the first throw of a clip, which
this test adds to each recording twice.

In 13 older phone and webcam clips with three detectors, the rule adds 121 catches. Frames show
107 real and 14 false ones. Most of the false ones follow a ball carried down in the hand after
its catch, a sleeve, or the head of a juggler who bends down. They fall like throws, so no gravity
separates them. The rule also loses 4 catches there and adds 9 drops.

**No minimum share.** Random false tracks form a group too, but it holds only a fifth to a third
of the fits. A minimum share stops most false catches in simulated takes without juggling and
none in the real parts. With 78 s of breaks, a minimum of 25% of all fits loses 79 of the 4,879
real catches above, and a third loses 1,029. Asking the group to be 1.5 times the median's loses
370. The rule therefore has no such condition.

**Why the median still decides first.** Always taking the largest group finds two fewer catches
on 14 labelled clips that were not used for tuning, and this rule one fewer. The rule changes
nothing where the median has a majority.

**Why live mode keeps the median.** With the new rule, live mode finds 351 instead of 354 of
the 377 catches at .05, and 342 at .25 either way. In 154 simulated recordings it finds 2,009
instead of 1,981 of 2,753. Without a gain on real clips, live mode stays as it was.

**Reference events.** `oracle_events` fits each ball of a labelled clip on its own with the same
rule. On three of the 36 clips it now finds 15 more true flights and no false one. Of all 157
clips 10 change, and one of them gains an unmatched catch. New scores against it are not
comparable with older ones. `label` uses the rule too. Its output was not compared.

### Limits

- False fits that agree with each other and outnumber the throws still win, such as a ball
  shaken steadily in one hand. In 8 of the 4,400 scenes this loses a run that the median finds,
  and 39 gain one. Two sessions of boxes from motion alone go from 25 catches to 19 and from 11
  to 6.
- A recording without juggling can get more false catches if it is full of random false tracks.
  In 20 simulated takes of 15 s with 150 such tracks each, 46 become 134, and with 60 tracks 21
  become 45. The real parts without juggling show no such rise.
- A cascade that was missed can now be counted with its mistakes. In 18 simulated takes with
  hand lifts and one missed ball, found catches rise from 106 to 194 of 258, and the missed ball
  counts as a catch in 14 takes instead of 7. In the 1,854 simulated recordings, false drops
  rise from 330 to 356.
- The five phone clips were used to choose the rule, so expect less on a new recording.

## A missed ball that touches the hand

Measured on 2026-12-23. A touch changes the speed of a ball and leaves its gravity alone. The fit
of the flight ends at the hand, like the fit of a catch, and the flight used to count as one. The
boxes after the flight now decide (`events/missed.py`). The flight is a drop if the ball
loses speed at the hand, the boxes show a free fall past the hand, and no box shows that the ball
stopped.

On 96 saved detection files, 10 false catches disappear and 7 more drops are reported. Each of the
10 marked flights is a miss that was checked in the video frames. They come from 7 files of 4
recordings, so they are not 10 independent cases. The other 89 files do not change. Live, 94 of
these files were replayed at full length. 7 files change: 11 false catches disappear and 5 more
drops are reported. The other two hold raw motion boxes, which live analysis is too slow for.

Five kinds of catches look almost the same, and each one has its own condition:

- The ball stops in the hand, and the hand sinks out of the picture almost as fast as a ball falls.
  The ball must keep part of its speed. Seen once in the saved files.
- The hand lets the ball sink and brakes it later. A box within 0.14 s after the fall must not show
  the ball held. In slow motion that takes longer, so the time grows with the median flight above
  1 s. Seen in one slow-motion recording, live. The recordings with a missed ball have a
  median flight of 0.8 s or less.
- The flight is split at its top, and its descent ends in a low hand. The flight must end at the
  hand. Seen once in the saved files.
- The fit ends early while the ball flies on to the hand, for example because boxes are missing. The
  ball must be slower at the first box of its fall. The misses have 19% to 49% of the flight's speed
  there. Seen in one webcam recording, live, with 91%, and on simulated flights of 3.6 s.
- The ball is passed down to a lower hand, as in a shower. A ball that crosses to the other side must
  fall 0.10 past the height at which throws start there. The first box of a throw can come late, and
  the hand then looks higher than it is.

Each limit was varied alone on the same 96 files, offline, with 4,500 flights in runs. The chosen
values mark 10 misses and no other flight.

| Limit | Chosen | Tried | Misses marked | Other flights marked |
| --- | --- | --- | --- | --- |
| Speed after the touch, at most | 0.7 | 0.3, 0.4, 0.5, 0.85, none | 4, 8, 10, 10, 10 | 0 |
| Speed kept, at least | 0.15 | 0, 0.1, 0.2, 0.3 | 10, 10, 10, 4 | 1, 0, 0, 0 |
| Gravity of the fall, lower end | 0.7 | 0.5, 0.6, 0.8 | 10, 10, 8 | 0 |
| Gravity of the fall, upper end | 2.0 | 1.4, 3.0 | 8, 10 | 0 |
| Frames of free fall | 5 | 3, 4, 6, 7 | 12, 11, 10, 6 | 2, 0, 0, 0 |
| Duration of the fall (s) | 0.12 | 0, 0.16, 0.2 | 10, 10, 6 | 0 |
| End of the flight before the hand line (s) | 0.25 | 0.15, 0.2, 0.3, 1.0 | 9, 10, 10, 10 | 0, 0, 0, 1 |
| Start of the fall after the flight (s) | 0.18 | 0.1, 0.3 | 9, 10 | 0 |
| Distance of the fall from the flight | 0.12 | 0.08, 0.2 | 10, 10 | 0 |
| Progress that shows a held ball, below | 0.6 | no check, 0.4, 0.8 | 11, 10, 9 | 3, 0, 0 |
| Wait for a held ball (s) | 0.14 | 0.07, 0.2 | 10, 9 | 0 |

The limit on the speed after the touch comes from the live recording above, which these offline runs do
not show. Four frames would mark one more miss, but three already mark two other flights. Without the
check for a held ball, one more miss is marked, and three catches are marked with it. In that miss the
ball falls past a robot's hand and sticks between its arm and a post for 0.7 s before it falls on.

What it does not decide:

- A ball that drops dead from the hand, with less than 15% of its speed, still counts as a catch.
- A ball that comes to rest inside the picture stays undecided. The boxes cannot tell a floor from a
  low hand. `--check-floor-y` checks that with the video. If both see the same ball fall, it is one
  drop.
- A ball that leaves the picture after fewer than five frames still counts as a catch.
- A miss still counts as a catch if no box of any ball follows within 0.14 s after its fall. That can
  be the last throw of a take, when the detector does not see the balls held in the hands.
- An attempt of two throws whose second ball touches the hand is not a run offline, because a run needs
  three throws. A separate fit of the fall no longer counts as the third one, so the attempt
  reports no drop either.
- In simulations, a light touch on a very low flight, under about 0.06 of the picture height, is
  often lost and counts as a catch.
- In simulations, a low pass between hands less than 0.12 apart can look like a miss if the first
  box of a throw comes late.
- A hand that sinks at half of free fall or faster, with a ball that keeps 20% to 50% of its speed,
  can still look like a miss.

## Two balls thrown at the same time

Measured on 2026-12-25. When both hands threw at once, one ball of many pairs was not counted. Three
places caused this:

- `dedup_parallel_arcs` drops one of two flights that stay less than 0.15 of the picture apart. In a
  wide picture that is about 7 ball widths, so it also dropped real balls.
- `_merge_pass` joined two balls from hands up to about 0.08 apart into one flight.
- `estimate_period` took the median time between throws. When both hands throw at once, about half
  of these times are 0. Then every pair was a run of its own, too short to count.

**The rule.** Two flights at the same time are two balls if all of this holds:

- Both show their top, and they are more than 1.5 ball widths apart on average. The ball boxes give
  the width. Boxes on things that stand still do not count for it.
- Both come down at about the same time. The longer flight has to reach the end height of the
  shorter one while the shorter one is still seen, or soon after.
- The detector is about as sure of one as of the other: the lower median confidence is more than 2/3
  of the higher one.

`side_by_side` tests the first two and `equally_sure` the third. `_merge_pass` asks only for the
first. Without boxes only the 0.15 decides, as before. Gaps under 0.07 s between throws do
not count for the period. If fewer than two gaps are left, the period is the median of all gaps,
but at least the default of 0.5 s. This also changes the period of patterns in which the hands alternate
unevenly: in `ss5_id_098`, 12 of 79 gaps are under 0.07 s.

**Where it applies.** Live counting and `label` leave out the flight that the detector is much less
sure of (`without_shadows`), and `dedup_parallel_arcs` then keeps both of the others. A whole
recording is counted first as if there were no second balls. Then `_with_second_balls` adds them and
looks once more for missed flights. Those are frequent when the camera is far away: in 48 simulated
recordings with a picture 4 to 6 m high, this second look finds 24 more of 1,712 catches. The new
count stands only if each earlier catch and drop is still there within 0.07 s and no run is split. So
second balls can add to the count of a whole recording and take nothing from it. The longer period
acts before that, already in the first count.

**Why 1.5 ball widths.** On the 36 labelled clips, `dedup_parallel_arcs` dropped 105 pairs offline
and 713 live that were two boxes on one ball. They were at most 1.05 and 1.18 widths apart. The 207
pairs of one ball that `_merge_pass` joined were at most 1.31 apart. A higher limit loses real
balls. Of the 363 live pairs of two balls that were dropped, 342 were more than 1.5 widths apart,
250 more than 2, and 128 more than 2.5. Whether both boxes are there in every frame does not
separate the two cases. In the median pair, the second box on one ball is there in 83% of the frames
offline and in 78% live.

**Why 0.07 s.** The limit was chosen between 0.07 and 0.1 by a rule written down before the runs,
with the change of the period alone. Part of the result for close hands was known by then. The table
shows right catches in 48 simulated recordings in which one hand throws 70 to 90 ms after the other,
1,728 catches:

| | Before | 0.07 s | 0.1 s |
|---|---:|---:|---:|
| Offline | 535 | 1,255 | 1,471 |
| Live | 1,366 | 1,367 | 1,334 |

The rule asked first how many right catches each limit loses at these delays. That is 5 with 0.07 and
38 with 0.1, all live and with the hands close together. The difference was just under the 1% of the
landings that the rule asked for. So the period decided: 0.07 moves it away from the true beat in 64
runs, 0.1 in 75. The price is 216 offline catches that 0.1 finds, and two false live drops in
`ss441_id_013` that 0.1 removes. At delays of up to 50 ms both limits count the same.

**Why the confidence, and why 2/3.** A shadow moves with its ball and can keep a larger gap. In one
labelled clip, with the boxes of a more sensitive detector, a second flight stayed 1.5 to 1.8 widths
beside the ball, with 8% to 23% of its confidence. The 2/3 lies between that and two equal balls. It
is not a measured limit for real balls. With the default detector, 16 of 39 pairs in the air
together on five phone clips are at 2/3 or less, with the more sensitive one 13 of 321. Such a
second ball is not added.

- In 24 simulated double throws with an unsure detector, 526 of 576 landings count. Without the test
  it would be 574, and 137 without the whole change.
- In 40 simulated cascades with a shadow, offline analysis counts 179 false catches. Without the
  test it would be 218, and 174 without the whole change.

**Copies.** The detector can be as sure of a reflection, or of a sharp shadow, as of the ball. Such
a copy keeps its gap to the ball from the throw to the catch. In the 18 double throws that could be
measured in two saved videos, the gap changed by 1.09 ball widths or more. So a run with at least
three pairs gets no second balls if in half of them the gap changes by less than 0.3 widths
(`shows_copies`). Each run is judged alone. In a long recording, a reflection in one run does not
hide real double throws in another, and real ones do not let the reflection count. The pairs of all
runs together are tested the same way, for runs with fewer than three pairs.

Short runs give few pairs to judge by. In 1 of 288 simulated recordings, a run of real double throws
passed for copies by chance and stayed at the count of before.

`label` has no runs and decides once for the whole recording. If copies make up half of the pairs or
more, only one flight of each pair gets boxes, as before. That can be the copy, and real double
throws in the same recording also get boxes on one ball only. If copies make up less than half, both
flights of each pair get boxes, so every copy is labelled too. Cut such a recording into parts
first.

Live counting has no such test. It has to decide before it has seen enough pairs, and in a trial it
lost real pairs from very even hands.

**Why both must come down together.** A detector can also mark a hand. A hand that swings up under a
ball makes a flight of its own, but it is back while the ball is still in the air. Comparing the
durations of the two flights would not do. When one ball of a pair is missed, it falls on past the
hand, and the ball caught beside it would be dropped.

**A second box beside another ball.** A second box on one ball can lie nearer to the next ball than
its own ball does. If its own ball is in the air together with the next one, but too far from it to
be compared, the box leaves the next one alone. A short piece of a flight is no such ball: it shares
too little time with the next one, and would keep the shadow of its own ball.

**Hand line.** It still comes from one flight of each close pair. A live window cuts flights in the
air, and their ends would move the line.

**What changes.** The table shows catches counted right, with false catches in brackets. The shadows
have a confidence of 0.1 to 0.5.

| Simulated recordings | Catches | Offline before | Offline now | Live before | Live now |
|---|---:|---:|---:|---:|---:|
| 28 of double throws | 1,008 | 396 (0) | 820 (0) | 692 (0) | 814 (2) |
| 384 of 48 kinds, drawn later | 12,960 | 10,954 (464) | 12,433 (469) | | |
| 42 of 14 kinds, drawn later | 1,512 | | | 1,239 (2) | 1,406 (3) |
| 20 cascades, shadow 1.3 to 2 widths beside each ball | 720 | 652 (53) | 652 (55) | 653 (23) | 673 (15) |
| 20 cascades, shadow 2 to 3 widths beside each ball | 720 | 667 (121) | 667 (124) | 664 (94) | 689 (85) |

The 48 kinds are double throws with one and two balls in each hand, cascades, fountains and one ball
alone, each with and without second boxes. The confidences come from real flights. In no recording
does offline analysis count fewer right catches than before. The recordings called later were drawn
when the limit for the gaps was 0.1 s, before the last repairs. No limit was chosen on them.

With the default detector, no catch on the 36 labelled clips is gained or lost. False drops go from
2 to 1 offline and from 17 to 13 live, because two throws at one moment no longer shorten the
period. In the 83 saved files at full length, offline analysis counts six more catches (3,814 to
3,820). Live counting finds five more, loses two others, and drops one false catch (4,337 to 4,339).
The video confirms all of the new ones. False live drops fall by six, and no new drop appears.

Three videos show real double throws. In a long tutorial, live counting finds one more second ball
with the default detector. The lab clip `ss(6,6)_id_146` counts the same with it, and one more with
the more sensitive one. The third is a home video with 21 catches, which chose nothing here.
With the candidate for the next default detector, live counting finds 17 of them, before 14, and
offline analysis 10, before 8.

**What it costs.**

- In live counting, a shadow or a reflection counts as a second ball if the detector is more than
  2/3 as sure of it as of the ball. In 27 simulated recordings of such shadows with 618 catches, the
  false ones rise from 117 to 437. Before, a shadow counted only from 0.15 of the picture on. Two
  shadows of one ball are compared with each other too. In `ss531_id_005`, two lamps throw such a
  pair on the ceiling, and with the boxes of the more sensitive detector one shadow counts.
- In a whole recording, some of these shadows count too. In 40 simulated cascades in which the
  detector is as sure of the shadow as of the ball, false catches rise from 174 to 228 offline and
  from 115 to 234 live. With a weaker shadow they go from 174 to 179 and from 117 to 100.
- Live counting also loses real catches beside a shadow: six in five of these 80 recordings. All 80
  together go from 2,626 to 2,716 of 2,880.
- The longer period can hide a real drop. In 592 simulated recordings, most of them slow throws with
  a drop, two right drops are lost and seven are found that were missing. In the two, pairs are thrown
  together beside a shadow or a reflection. Their catches go from 2 to 13 of 12, and from 2 to 7 of 8.
- In a whole recording, a second image of the ball that lags by 33 to 67 ms counts too. Its gap
  changes with the speed of the ball, like the gap of a real ball. In 20 simulated recordings with
  368 catches the false ones rise from 0 to 169. None of 1,367 pairs of flights in the saved videos
  looks like this.
- If one ball is much larger than the others and has a steady second box, that box can count. The
  width comes from all balls. In 48 recordings this gave 39 false catches, against 4 before.
- Two boxes at the two ends of a long motion streak can count as two balls. So can a hand that the
  detector marks while it swings up. With swings of 15 or 35 cm, the false catches rise from 103 to
  189 in 21 recordings.
- With the boxes of the more sensitive detector on 12 labelled clips, live counting gains two real
  catches and loses one. In `ss75_id_910` it also counts four paths that follow the hands. One of the
  two new catches is the second ball mentioned above. The other changes come from pieces of flights
  that `_merge_pass` now keeps apart. Offline nothing changes.

**What still goes wrong.**

- Two hands that throw with less than about 1% difference in speed look like a ball and its copy. A
  whole recording then counts them as before, usually one of the two.
- Two balls thrown at once to clearly different heights can count as one.
- Offline analysis misses many pairs, or all of them, if the hands throw 0.08 to about 0.2 s after
  each other. At 0.08 and 0.09 s it counts 899 of 1,152 simulated catches, before 361.
- Live counting leaves out a second ball at less than 2/3 of the confidence of the other, as it did
  before. With three balls in columns and one hand's balls at 60%, it counts 289 of 432 catches,
  against 294 before.
- Live counting often loses the second ball if the hands are less than 0.1 of the picture apart and
  throw 0.03 to 0.09 s after each other. The first catch is confirmed before the second ball lands,
  and hides it. In 40 simulated recordings it counts 1,078 of 1,440 catches, before 803. Two of them
  lose five catches that counted before. In a trial, one confirmed catch hid only the nearest
  landing. That found these balls, but it also counted a ball held in the hand and more shadows.
- If a second box takes about half of a ball's boxes and the ball has a shadow too, live counting can
  lose a real catch. In 18 simulated cascades it counts 322 of 324 catches, before all 324. Both lost
  ones are in one recording.
- Balls that cross between hands less than about three ball widths apart count as one. Where two
  crossing balls meet, a path can join them. Offline analysis checks whether a path follows one ball
  (`_follows_a_ball`), live counting does not.
- Of the six new catches in the saved files, none is a second ball. The second look finds single
  flights that were missed before, and one with nothing beside it is added without a check.
- Recordings without boxes gain only from the change of the period.
- With small boxes, the last two flights in the scenes of `tests/test_paired_landing.py` count as
  two balls in every catch mode, without a look at the picture.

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

