# Training data

What the ball detector learns from, how good the labels are, and what a new
list of pictures has to pass. The pictures themselves are local and not in this
repository.

## What the data has to look like

The detector works in three places, in this order of importance:

1. A phone on a stand, upright, 30 frames a second, counted afterwards with
   `analyze`. Living rooms with lamps, pictures and furniture behind the juggler.
2. A laptop webcam, counted live. Weak light, blurred balls, the juggler close
   to the camera, hands often at the lower edge.
3. A phone, counted live.

A source is worth having when it shows something that these recordings show and
the list lacks. More pictures of a room that is already covered add little.

## Sources

`src/juggletrack/data/training_sources.toml` lists the sources of the training
lists in use, with their label audit. The default model v3 also learned from
sources that are not in it: unchecked motion labels (`t2-motion-cal`, 24% of its
boxes), harvested online videos (`turn3-harvest`, 20%) and labels of the first
round (`turn1-appearance`, 10%), as
[its record](superpowers/plans/2026-07-16-plan3-turn3-findings.md) says.

A model, not a person, compared a random sample of pictures with their boxes,
without knowing which sources they came from. Copies with planted errors were
mixed in to measure how many errors it finds: every extra and every missing box,
16 of 17 shifted boxes and 11 of 17 boxes that were too large.

`home` was read later the same way: every extra, missing and shifted box, 4 of 6
too large ones. Of the 288 frames read for it, 140 went into the audit. Most of
the others (119) were left out because a hand or a blur stayed unclear.

The audit of `meschke` read repaired labels: centres shifted to the right frame,
box size fitted for each recording, one box for balls on one spot, only frames
with every ball marked and no two marks on one flying ball.
`export_meschke_source` repairs the labels the same way and names the source in
`manifest.json`. Run it once for each recording, then pass the directories to
`assemble_dataset`:

```python
from juggletrack.data.meschke_import import export_meschke_source

export_meschke_source("<clip>.csv", "<clip>.MP4", "<sources>/<clip>", max_frames=6)
```

It raises `ValueError` for a recording that cannot be used: rows and frames do
not match, fewer than 60 balls could be measured, the repaired marks are still
more than 4.5 pixels away from the balls, or the recording is one of 13 that show
balls without a mark. Leave that recording out. Boxes made from the marks in
another way count as not audited.

The limit of 4.5 pixels is wide for small balls. In the 134 usable recordings a
ball is 7 to 68 pixels across, 16 in the median recording, so the limit is 64% of
the smallest ball. The measured errors are smaller. As a share of the ball's
diameter, the median error of a recording is 6.5% in the middle recording, above
15% in 8 recordings and 29% in the worst, `trick_5bOverhead_id_303` with 4.0 of
14 pixels. The recording with the smallest balls has 0.6 of 7 pixels.

These errors are upper estimates, because some of the moving spots that count as
balls are arms or heads. In the worst recording the spots of the ball's size are
0.7 pixels away from the marks. `mark_fit` in `manifest.json` holds `error` and
`diameter` of each recording.

The exported pictures differ from the audited ones in two ways:

- A detector had looked for balls without a mark in the audited pictures. That
  took out another 162 of 2,986 (5%). The exporter has no such check, so look
  through the pictures before you train on them.
- 53 of the 90 audited pictures were cut-outs. The exporter writes whole frames.

Keep the recordings on which you compare changes out of a training list. The lists
in use leave out 36. Mark such a recording `"test": true` in `recordings.json`, and
the check below refuses a list that contains it.

| Source | Balls without a box | Boxes without a ball | Use |
|---|---|---|---|
| `meschke` | 2.1% | 0% | Yes, at most 6 pictures a recording from the sports court |
| `owner` | 1.7% | 1.2% | Yes, the closest to real use |
| `universe` | 3.6% | 0% | Yes, after undoing the squeezed picture shape |
| `home` | 0% | 0% | Yes, one to three frames a video: the only source with many people and rooms |
| `outdoor` | 0.6% | 0.6% | Yes |
| `tutorial` | 0% | 0% | Yes, thinned: one video |
| `one-cycle` | 5.3% | 10.7% | No. One clip, squeezed, noise burnt in, worst labels |

Known gaps:

- few pictures without a ball: about 45 that really differ. The contamination
  gates pass almost nothing from recordings of practice, so this needs footage of
  empty rooms,
- few webcam pictures with three balls, and no room with only lamps on,
- most `universe` pictures no longer say which clip they came from. They count as
  one recording, so they belong in training only.

## Rules for a training list

`uv run juggletrack check-training-data <data.yaml>` fails when

- a picture cannot be traced to a recording through `recordings.json`,
- the labels of its source were never audited, or the audit rejected them,
- a recording is in both training and validation, or is marked `"test": true`.
  Only a smoke test with a single recording may validate on its training pictures,
- a picture has no label file. The trainer would read that as "no ball here",
- a picture file is missing or empty. The trainer would leave it out without a word,
- fewer than 2% of the different training pictures show no ball. Showing the same
  few more often does not count, it teaches the detector those rooms by heart. An
  altered copy under another file name counts as a different picture.

The 2% is a floor set just below the two lists in use, which have 2.7% and 2.8%.
Nobody has measured what share is enough. More empty rooms are wanted.

`juggletrack train` runs the same check first. `--skip-data-check` trains
anyway, for smoke tests.

`assemble_dataset` writes `recordings.json`. For a list made another way, write
it beside `data.yaml`. It maps the start of a file name to its origin, and the
longest match wins. End each name with the character that separates it from the
frame number, or `clip-1` also claims the pictures of `clip-10`:

```json
{"clip-a_": {"recording": "clip-a", "source": "meschke"},
 "clip-b_": {"recording": "clip-b", "source": "owner", "test": true}}
```

## Adding a source

1. Give each recording one name. Pictures of one recording, or of one evening in
   one room, stay on one side of the split.
2. Draw at least 60 pictures at random and compare every box with its ball.
   Someone who did not make the labels does this. Mix in copies with planted
   errors, so that you know how many errors the reader misses.
3. Write the result into `training_sources.toml` with the date.
4. Name the source in the `manifest.json` of the exported directory. `label` and
   the Roboflow import do not write that file, so create it:
   `{"training_source": "owner"}`. Add `"test": true` for a recording that is kept
   for tests. `review_manifest.json` is not read.
5. Build the set again with `assemble_dataset`, which copies both into
   `recordings.json`, and run the check.

After you correct labels in place, delete the `.cache` files beside the label
folders: the trainer may otherwise go on with the old labels.

Do not add more than the source needs to show. Frames that follow each other are
nearly the same picture. Frames where the current detector is wrong teach more
than random ones.
