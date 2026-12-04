# Fixed-budget synthetic fine-tuning pilot

Retain the existing v3 detector. A sixteen-update real-only fine-tune lost most
reviewed real centers; replacing half its samples with procedural fixtures
lost still more. Neither checkpoint is suitable for deployment. This tests a
small budget and mixture, not whether synthetic data can ever help.

Both arms used the same starting checkpoint, 64 samples per epoch for two
epochs, batch eight, 320-pixel input, one CPU thread, seed 20261126 and SGD
(learning rate .001, momentum .9, weight decay .0005). Warmup and geometric,
color, mosaic and flip augmentation were disabled. Each arm used its fixed
last checkpoint, with no selection based on evaluation results.

The real-only arm contained 202 boxes and zero empty images. The mixed arm
contained 32 real frames and 32 synthetic frames, 135 boxes and sixteen empty
images. Six seeded synthetic scenes covered cascade, held and negative modes.
The sample and update budgets match; positive-instance exposure differs.
This experiment cannot isolate texture realism from class balance.

Two excluded real-video groups supplied 86 reviewed centers across thirty
frames. At a five-source-pixel matching radius, the original detector matched
43/86, real-only matched 10/86 and the mixed arm matched 0/86. Unmatched
predictions fell from 91 to three and zero, accompanying severe recall loss.
In a separate practice window, timed matches fell from 8/17 to zero in both
arms. All three produced zero catches and drops in a brief held-ball control;
this establishes no genuine-drop sensitivity or long-duration false-event rate.

Labels were model-assisted and await human adjudication. Original v3 training
exposure is incompletely known. These are development results, not a holdout
accuracy estimate. Evaluation used identical source frames and clocks,
640-pixel inference, confidence .05 and NMS IoU .7 for all arms.

The historical exact recipe depended on private reviewed inputs and an
unpublished intermediate renderer revision. It cannot be reproduced from a
public snapshot alone. For a new portable comparison, generate fresh fixtures
with the current [synthetic dataset commands](synthetic-data.md), freeze their
seed, settings and source digests, and use independently reviewed real inputs
with explicit training/evaluation separation. Match updates, sample exposure
and class balance; record the source revision and use a fixed checkpoint rule.
A useful next study needs a larger real development set and an independent
evaluation cohort.

## Transfer on two real recordings

On December 4 we compared the shipped detector, both saved fine-tunes and
two copies of those fine-tunes with the shipped batch-normalization buffers
restored. Each copy preserved every learned parameter in its corresponding
checkpoint. This isolated the effect of replacing the stored statistics
after training. The original training arms still had different exposures to
positive examples.

A model-assisted reviewer examined original frames and their neighbors
without seeing predictions. Each development recording contributed six
preselected frames. Center matches used one-to-one assignment with a radius
of six displayed pixels on the 352-pixel-wide archival home video and 18
pixels on the 1,080-pixel-wide portrait phone video. All arms used CPU
inference at 640 pixels, confidence 0.05 and NMS IoU 0.7. The shipped
detector reproduced the saved detection centers on all twelve frames.

| Checkpoint | Home video, known centers matched | Phone, known centers matched | Phone, unmatched boxes |
| --- | ---: | ---: | ---: |
| Shipped v3 | 5/11 | 12/18 | 36 |
| Real only | 0/11 | 8/18 | 9 |
| Real and synthetic | 0/11 | 1/18 | 1 |
| Real only, shipped statistics restored | 0/11 | 7/18 | 6 |
| Real and synthetic, shipped statistics restored | 0/11 | 2/18 | 1 |

The phone reviewer accounted for all visible balls on the six selected
frames. Occluded and uncertain areas on the home video limited scoring to
known centers. Two other readers had independently marked a ball approaching
a hand in each recording. On the five mutually visible positions per passage,
v3 matched 4/5 at home and 5/5 on the phone. Both real-only checkpoints
matched 0/5 and 5/5, and both mixed checkpoints matched 0/5 and 1/5.
These are repeated positions on two flights.

Neither mixed checkpoint earned a replication run. The phone's reduction in
unmatched boxes accompanied a large loss of real balls. These development
samples give no estimate of performance on a new creator. Validation and
final-audit groups stayed closed.
