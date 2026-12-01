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
