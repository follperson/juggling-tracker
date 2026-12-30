# Running on a phone

This plan says what should run on a phone, what should not, and what to measure
next. The target is an Android phone of the Pixel 8 class (Tensor G3). No app
exists, and nothing here has run on a phone. The figures date from December 2026.
"Estimate" marks a figure that nobody measured.

## Recommendation

1. **If you only want the count after practice, copy the recording to a
   computer.** That works today and includes color recovery, a second pass over
   the pictures that finds missed balls. A phone app would save only the copying.
2. **If you want the count while you juggle, run the detector and the counting on
   the phone.** Aim for 30 frames/s, because the counter gets far fewer whole streaks
   right at 15. Use no rented server. If the phone cannot keep up, count after the recording
   instead, which uses every frame.
3. **Time the phone now. Build the app after a detector meets the offline beta
   criteria** in the [product roadmap](product-roadmap.md) on recordings that were
   not used for tuning. An app makes the same mistakes as its detector.
4. **Build in an order that can be checked.** First let the live counter read a
   finished recording on the phone. A computer can count the same file, and the
   two results must agree. Then add the camera.

## Options

| Option | Result | Speed or delay | Video leaves the phone | Work |
|---|---|---|---|---|
| Phone, live | Same boxes expected. At 15 frames/s 0 to 5 of 23 streaks are right, at 30 frames/s 8, with a detector not yet adopted, on tuning recordings | 15 frames/s likely, 30 doubtful (estimate). Catches settle after 1.5 s, drops after 2.5 s | No | App, camera, heat |
| Phone, after recording | Same boxes expected. Color recovery must be moved too for today's result | 1 to 2 minutes for each minute of video, and 2 to 3 more for color recovery (estimate) | No | App |
| Detector on the phone, positions to a computer | As live | 50 to 150 ms more (estimate) | No. Positions need about 50 MB an hour, 16 MB compressed (estimate) | App and server |
| Recording to a rented server | Same as a computer with the same setup | For 1 hour of video, about 20 minutes of upload at home and 2 hours on mobile (estimate) | Yes | Server, upload, deletion |
| Live video to a rented server | Unknown. Compression can remove small balls | 0.2 to 0.5 s more (estimate) | Yes | Most |
| Recording copied to a computer | Today's result | After practice | No | None |

An hour of video costs about $0.03 to $0.26 on a rented graphics chip, and $0.53
to $1.50 when the chip is held for a live hour (estimates from US list prices). So
privacy, the connection and the work decide this, not cost.

## What is known

**The detector exports to Android's LiteRT format.** On a computer, 46 frames gave
the same 259 boxes before and after the full-precision export. The CoreML version
conflict does not affect this export.

**Three smaller exports are worth timing on the phone.** The live counter read saved
boxes of a newer detector, not yet adopted, from 11 recordings with 678 labelled
catches at 30 frames/s. The counter was that of commit 400366a. Later changes to it
were not measured. Time is for one picture on one core of an M4 Pro.

| Export | Catches found | Wrong catches | Time |
|---|---|---|---|
| 640 x 384, full precision, same counts as the original weights | 568 | 26 | 13 ms |
| 512 x 320, full precision | 567 | 24 | 9 ms |
| 640 x 384, 8-bit, last box arithmetic in full precision | 559 | 33 | 8 ms |
| 448 x 256, full precision | 553 | 28 | 6 ms |
| 320 x 192, full precision | 511 | 41 | 4 ms |
| 640 x 384, standard 8-bit | 452 | 61 | 8 ms |

- The last box arithmetic is the network's final step, which turns its outputs into
  positions.
- Use the full size if the phone keeps 30 frames/s with it. If not, try 512 x 320 or
  the 8-bit row, then 448 x 256. No export gets more than one streak right at 15 frames/s
  (next table). Whether 448 x 256 at 30 beats the full size at 20 is open.
  These counts do not rank 512 x 320 above the 8-bit row, and the phone may rank
  their speed differently from this computer.
- Comparing recording by recording, the difference from the full size in catches
  found is -1 ± 4 for 512 x 320, -9 ± 6 for 8-bit and -15 ± 8 for 448 x 256 (one
  standard error). So the first two are not clearly worse than the full size.
- At 30 frames/s each of these exports gets at least one of 7 streaks right, at 15 at
  most one. This is from the five phone recordings with 377 catches, counted on
  2026-12-29 with commit 1328f28. Lower rates were counted from every different starting
  frame. "Right" is defined [below](#right-streaks-by-frame-rate). A catch must lie within
  0.15 s of its label here, so do not compare the catches with those counted at commit
  400366a.

  | Export | Right streaks at 30 frames/s | At 20 | At 15 | Catches found at 30 | At 15 |
  |---|---|---|---|---|---|
  | 640 x 384, full precision | 3 | 0 to 1 | 0 | 335 | 313 to 314 |
  | 512 x 320, full precision | 2 | 1 to 2 | 0 to 1 | 327 | 307 to 314 |
  | 640 x 384, 8-bit, last box arithmetic in full precision | 2 | 1 to 2 | 0 | 326 | 317 to 318 |
  | 448 x 256, full precision | 1 | 1 | 0 to 1 | 325 | 288 to 304 |

  With only 7 streaks this does not rank the exports. At 30 frames/s they also count 40
  to 49 wrong catches, at 15 only 18 to 27.

- Do not use the standard 8-bit export. It moves positions in steps of 2.5 pixels
  of the detector's picture. On the other six recordings, where a ball is 10 to 19
  of these pixels wide, 62 to 97% of its boxes have another box within half a ball.
  In full precision that is 28 to 39%. It found 107 of the 301 catches there, the
  full size 213. On the five phone recordings, where a ball is 17 to 42 of these
  pixels wide, 70 to 91% of its boxes are doubled too, but it loses less: 345 of 377
  catches against 355.
- For whole-recording analysis keep the full size: 547 catches against 520 at
  512 x 320 and 537 in 8-bit. Most of that difference is from one recording, so it
  may be chance, but a computer has no need for a smaller export.
- The five phone recordings were also used for tuning. The other six come from a
  collection that the detector was trained on. None of the six was trained on, but
  four of them served as validation pictures during the training.
- Both 8-bit files were made from the full-precision export with
  [ai-edge-quantizer](https://github.com/google-ai-edge/ai-edge-quantizer), using 96
  training pictures to set the number ranges. It can leave named operations in full
  precision.

### Right streaks by frame rate

**Fewer than 30 frames/s cost whole streaks.** A streak is right when the counter shows
it as one streak, with the number of catches right to within one, and with the right
ending: a drop or no drop. The live counter read saved boxes from 14 labelled practice
recordings, 12 of them at 30 frames/s, one at 28 and one at 24. The boxes come from a
later version of the newer detector, also not adopted, and have a score of at least 0.25.
Leaving out frames stood in for a slower camera. Each rate was counted from two to six
different starting frames. The table gives the average, with the lowest and highest count
in brackets.

| Frames/s | Right streaks of 23 | Catches found of 581 | Drops found of 26 | False drops |
|---|---|---|---|---|
| As filmed | 8 | 539 | 12 | 1 |
| 25 | 6.8 (6 to 8) | 529 (525 to 534) | 11 (10 to 12) | 3 (1 to 4) |
| 20 | 5.3 (5 to 6) | 523 (518 to 529) | 10 (8 to 14) | 3 (3 to 4) |
| 15 | 2.5 (0 to 5) | 487 (485 to 489) | 5 (1 to 8) | 4 (3 to 4) |
| 12 | 1.4 (1 to 2) | 371 (356 to 385) | 5 (4 to 7) | 20 (14 to 23) |
| 10 | 1 (1 to 1) | 254 (249 to 257) | 4 (1 to 6) | 15 (13 to 17) |
| 7.5 | 0.5 (0 to 1) | 34 (25 to 48) | 1 (1 to 1) | 5 (1 to 8) |

- The first row is a single count, so the step from 30 to 25 may be chance. At 20 and 15
  every starting frame gives fewer right streaks than that count.
- At 20 and 15 frames/s most catches are still found, but the endings go wrong first:
  drops are missed or reported where none was.
- At 12 and 10 frames/s the catches go too, and false drops multiply. Why is not known.
  At 7.5 half of the flights have fewer than the six positions that the counter needs.
- On the five recordings that this detector was never trained on, right streaks fall the
  same way: 4 of 8 as filmed, 2 at 20 frames/s and 1 at 15.
- The current detector, with scores from 0.05, gets 1 of the 23 streaks right as filmed
  and 2 at 15 frames/s, too few to compare. Its catches fall from 253 to 169.
- Whole-recording analysis also loses streaks: 6 right as filmed, 4.3 at 20 frames/s and
  1.5 at 15. On a computer, keep analyzing every frame (`--stride 1`).
- A real slow camera was not tried. It can blur the balls more. At 25, 20 and 12 frames/s
  the kept frames are also unevenly spaced, which a steady camera avoids.
- The counter was tuned on these recordings at the rate they were filmed. Compare the rows
  only with each other.

### Speed on the phone and other limits

**We found no published time for this detector on this phone.** The closest is
[YOLOX-Tiny](https://huggingface.co/litert-community/yolox-tiny-litert) on a phone
with the same processor: 24 ms on the graphics chip and 73 ms on four processor
cores. Its authors call the 24 ms a floor from an older tool. An upright recording
enters our detector at 640 x 384, which needs about 60% of that network's
arithmetic (estimate).

**Counting may not keep up at 30 frames/s when there are many boxes.** One core of
an M4 Pro needs a median of 1 to 13 ms for one live analysis with 0.4 to 5 boxes a
frame, and 20 to 41 ms with 5.5 to 10. A phone core is 2 to 3 times slower
(estimate, before heat). An analysis is due every third frame, which is 100 ms at
30 frames/s. The later detector version gives 0.5 to 2.6 boxes a frame on the 14
practice recordings, which leaves room by this estimate. A detector with many false
boxes would not. Dropping every other frame brings the crowded recordings down to 11 to
18 ms, but costs streaks.

**Live counting needs only NumPy and Pydantic.** Neither was tried on Android yet.
The usual tool for Python in an app, Chaquopy, lacks a part that Pydantic needs.
Whole-recording analysis also needs SciPy, and color recovery needs OpenCV.

**The same recording can reach the detector in different colors.** It depends on the
FFmpeg color converter inside the OpenCV package. Before converter version 8.12,
OpenCV always uses the BT.601 formula. From then on it follows the video's color
tags. HDR recordings change most.

| OpenCV package | Mac, Apple chip | Linux, x86-64 |
|---|---|---|
| 4.10 to 4.12 | BT.601 | BT.601 |
| 4.13 to 5.0 | BT.601 | Color tags |
| 5.1 | Color tags | Color tags |

The table follows from the converter in each package. Decoding was tested on a Mac
with 4.10, 4.14, 5.0 and 5.1, and on Linux with 5.0. Windows and Intel Macs were not
checked. [Pull request 182](https://github.com/follperson/juggling-tracker/pull/182)
keeps the BT.601 colors on Apple chip Macs.
[Issue 183](https://github.com/follperson/juggling-tracker/issues/183) covers Linux.
A phone's decoder may give yet other colors. That is not checked.

## Rules that keep the phone possible

- Keep OpenCV, PyTorch and SciPy out of the live counting code.
- Keep the saved ball positions (`detections.jsonl`) as the only thing that passes
  from detector to counter. The same positions must give the same counts on every
  device.
- Score new weights in LiteRT as well as in PyTorch before choosing them.
- False boxes slow the counting and hurt accuracy. Weigh both.
- Convert pictures with one fixed formula on every device. An Android app can get
  the camera's pictures before conversion and apply the formula itself.
- Test new weights on pictures with shifted colors.

## License

The detector uses Ultralytics, which is
[AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE). The
license lets you run and change it privately without publishing. Ultralytics says
that [trained weights fall under it too](https://www.ultralytics.com/license).
Users dispute that, and we found no ruling. Before an app goes to other people,
publish the complete source under AGPL-3.0, buy a license, or train a detector
without Ultralytics code. YOLOX, NanoDet-Plus and PicoDet are Apache-2.0 and none
was tried here. This is not legal advice.

## Next steps

1. Time the full size, the three smaller exports and the live counter on the phone,
   cool and warm, and compare the boxes with the computer's. The phone passes when
   detector and counter together leave room for camera and display at 30 frames/s.
2. Try the live counter on a phone recording that was not used for tuning.
3. When a detector meets the criteria, let the live counter read one recording on
   the phone and compare the catches with the computer's.
4. Add the camera. The whole loop must hold the roadmap's goal of 30 frames/s. Its floor
   of 15 is too low for whole streaks.
