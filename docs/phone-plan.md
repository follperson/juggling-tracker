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
   the phone.** Aim for 15 frames/s. Use no rented server.
3. **Time the phone now. Build the app after a detector meets the offline beta
   criteria** in the [product roadmap](product-roadmap.md) on recordings that were
   not used for tuning. An app makes the same mistakes as its detector.
4. **Build in an order that can be checked.** First let the live counter read a
   finished recording on the phone. A computer can count the same file, and the
   two results must agree. Then add the camera.

## Options

| Option | Result | Speed or delay | Video leaves the phone | Work |
|---|---|---|---|---|
| Phone, live | Same boxes expected. At 15 frames/s 6% to 9% fewer catches than at 30, with one detector on tuning recordings | 15 frames/s likely, 30 doubtful (estimate). Catches settle after 1.5 s, drops after 2.5 s | No | App, camera, heat |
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

**Two smaller exports keep the live count.** The live counter read saved boxes of a
newer detector, not yet adopted, from 11 recordings with 678 labelled catches at
30 frames/s. Time is for one picture on one core of an M4 Pro.

| Export | Catches found | Wrong catches | Time |
|---|---|---|---|
| 640 x 384, full precision, same counts as the original weights | 568 | 26 | 13 ms |
| 512 x 320, full precision | 567 | 24 | 9 ms |
| 640 x 384, 8-bit, last box arithmetic in full precision | 559 | 33 | 8 ms |
| 448 x 256, full precision | 553 | 28 | 6 ms |
| 320 x 192, full precision | 511 | 41 | 4 ms |
| 640 x 384, standard 8-bit | 452 | 61 | 8 ms |

- Take the second or the third row. The phone's speed decides which. About ten
  catches of difference can be chance.
- On the five phone recordings at 15 frames/s, both stay level with the full size.
  Of 377 catches, 512 x 320 found 322 and 318, 8-bit 320 and 331, and the full size
  322 and 333, from the even and the odd frames. But both reported one or two
  streaks too many each time, and the full size none.
- Do not use the standard 8-bit export. It moves positions in steps of 2.5 pixels
  of the detector's picture, so one small ball often gets two boxes. On the six
  recordings that did not come from this phone, it found 107 of 301 catches.
- For whole-recording analysis keep the full size: 547 catches against 520 at
  512 x 320 and 537 in 8-bit.
- The five phone recordings were also used for tuning. The other six come from a
  collection that the detector was trained on, without these six.
- The 8-bit files were made with
  [ai-edge-quantizer](https://github.com/google-ai-edge/ai-edge-quantizer), which can
  leave named operations in full precision.

**Half the frames lose some catches live, but keep the streaks.** The live counter
read saved boxes of the same detector at full size from the five phone recordings,
with 377 hand-labelled catches. Dropping every other frame stood in for a slower
camera. The recordings were also used for tuning, so compare the rows only with
each other.

| Frames | Catches found | Wrong catches | Streaks per recording |
|---|---|---|---|
| All, 30 frames/s | 355 | 22 | 2, 3, 2, 1, 4 |
| Even frames, 15 frames/s | 322 | 9 | 1, 1, 1, 1, 3 |
| Odd frames, 15 frames/s | 333 | 12 | 1, 1, 1, 1, 3 |
| Hand labels | 377 | | 1, 1, 1, 1, 3 |

- A real camera at 15 frames/s was not tried. It can blur the balls more.
- The current detector loses more: 157 catches fall to 100 and 95.
- Drops, where a ball hits the floor, stay unreliable. At most two were reported
  for six labelled ones, at either rate.
- Whole-recording analysis also loses more, 348 catches against 300 and 302. On a
  computer, keep analyzing every frame (`--stride 1`).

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
30 frames/s and 200 ms at 15. With every other frame the same recordings need a
median of 11 to 18 ms, so 15 frames/s leaves room.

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

1. Time both smaller exports and the live counter on the phone, cool and warm, and
   compare the boxes with the computer's. The phone passes when both together
   leave room for camera and display at 15 frames/s.
2. Try the live counter on a phone recording that was not used for tuning.
3. When a detector meets the criteria, let the live counter read one recording on
   the phone and compare the catches with the computer's.
4. Add the camera. The whole loop must hold the roadmap's floor of 15 frames/s.
