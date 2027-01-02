# Practice counter results through December 26, 2026

The counter improved from **40/177 to 177/177 complete flights** on the long
three-ball cascade at 640 pixels. It also recovered **5/5 reviewed catches**
in the normal-speed indoor phone window at both 640 and 1,280 pixels. The
December 4 replay found zero duplicate or unmatched reports on the
complete cascade and zero extras in the indoor window. The cascade ledger
also contains one opening partial flight, which the scorer excludes.
[Cascade recovery and timing](cascade-apex-recovery.md)

The half-rate test replayed the even and odd frames separately at their
original timestamps. The previous approach displaced one genuine catch on
each replay. The new offline review command kept every primary catch.
After source review, the totals rose from 18 to 19 on even frames and from
19 to 20 on odd frames. Without those reviews the automatic totals were 8
and 9. The other tested phones gained zero catches from this change.
[Low-frame-rate evaluation](#low-frame-rate-catch-displacement)

## Live low saves

In one familiar recording a player carried a ball below the estimated
hand height, lifted it and passed it across. The live paired replay
reported a drop during the dip. With `--check-floor-y` it reported zero
drops and kept all 36 catch reports at their original times. A separate
review of the video showed the ball already in the hand. The floor
under the hands was obscured, so 0.90 was a test setting. This checks
one path on one recording.

In 18 simulated low saves at 24, 30 and 60 fps, the optional check
removed 18 false drops. The other 216 variations kept the original
confirmations, including slips, bounces, missing evidence and contact
with the floor before pickup. In two harder tests a ball slipped after
a brief hold or a similar-colored cuff took its place. An earlier
version hid those losses. Following the boxes through the decision
kept both reports. Their estimated times still precede the slips.
These are controlled replays with supplied boxes, not an accuracy
estimate on new people.

The check needs continuous support through a turn and a short hold.
It leaves the original decision alone if the hue history is too short
(32 MiB limit), frames are missing, or saved detections and camera
times disagree by more than a millisecond. This can limit coverage at
high frame rates. It does not restore missed catches or change the
default counter.

### Pausing low before the next throw

A juggler can stop a ball near the knee, then start to lift it just
as the tracker decides whether it fell. With `live --check-floor-y`,
either catch matcher can now recognize this save before the ball
reaches hand height. The incoming ball must slow down, stay within a
radius of its low point longer than a free flight could, then accelerate
upward and rise by a diameter. The check needs continuous color and
box support above the floor. A later throw alone cannot cancel a drop.

At 30 fps both matchers removed one false drop at 8.87 seconds, even
when the replay stopped on that frame. On 24 more simulated lifts
at 24–60 fps, false drops fell from 24 to zero. All 120 matched
controls kept their drop times, including slips and rebounds. Catch
reports, previews and run boundaries stayed the same. The check
still missed the low catch itself.

Rounding box centers to whole pixels used to bring the false drop
back at 8.87 seconds. Two steps can look equally fast even when
the ball is slowing down. If the short speed check fails, the
tracker now looks at seven positions on each side of the pause.
On both sides the middle position must sit more than one pixel
below the straight line between the endpoints at that time. The
other positions must stay on or below the line.

This removed the false drop on the rounded 30 fps paired replay.
Across the same 24 lifts with whole-pixel centers, false drops fell
from 21 to 15. With up to half a pixel of jitter instead, they fell
from 21 to 14. All 120 controls per comparison kept their drop
times. Catch reports, previews and run boundaries stayed the same.

These simulations reuse one throw sequence with supplied boxes.
All 22 familiar recordings gave the same results as before. The
default counter is unchanged. Accuracy on new cameras remains
unmeasured.

## A ball slips after a secure catch

When you use `live --check-floor-y` with flight or paired matching, a
short hold followed by a fall can now count as both a catch and a later
drop. Set the floor to the center of a resting ball, measured as a
fraction of the image height from the top. The experimental check works
best with distinct colors and the floor in view.

The tracker follows the incoming color through the hold, a fall from
rest, a smaller bounce and a stop at the floor. It needs a later catch
back at hand height on the same side. It skips the correction when a
second matching ball is visible, the path breaks or another drop is
already present in the analysis window.

In [two simulated runs](../tests/test_live_held_slip.py), the player
caught the ball at 1.60 s and lost it at 1.81 s. The tracker previously
missed both losses. It dated them to 1.817 and 1.819 s and kept all
catch reports at their original times. The display updated at 4.37 and
5.07 s, after the ball had settled. This delay makes the result useful
for counting losses after the fact.

With the code frozen, 20 more simulated slips across five frame rates
went from zero to 11 reported within 150 ms. The check found one of
four at 24 fps, four at 25, three at 30, two at 48 and one at 60.
It changed no reports in 120 matched variations with a different
color taking over, a low save, a hold, a spare ball, a gap or a
rethrow. The simulations used supplied boxes. A concealed swap between
identical balls or a deliberate release onto the floor can still look
like a slip. There is no evidence yet of a gain on new performers.

## A drop while the other balls keep moving

If you keep throwing after losing one ball, the next throw can hide
the loss from the drop counter. In a saved recording,
`analyze --recover-noisy-flights` can now confirm a drop when the incoming
ball continues below the hands, bounces and settles. The pass checks
that the descent and rebound meet at the same place and height. It
leaves the catch count alone and dates the loss to the original
hand crossing.

In [simulated cascades](../tests/test_bouncing_fall.py) with a known
loss and the other two balls still moving, this option found 52 of 112
drops, up from 48. All four new reports came from sampling every third
frame at 30 fps. Each was within 18 ms of the scripted loss. The same
3,705 catch reports kept their paths and times. No new drop appeared
in 112 corresponding takes without a loss.

A second ball can reach that same hand while the first ball falls.
The offline check can now follow the drop if it also sees the second
ball launch away from the receiving hand and travel back on a
separate path. A gap in the evidence can still hide the loss.

In a second simulation, one of the two remaining balls made a short
throw early or late. With recovery enabled, the tracker found 84 of
216 scripted drops, up from 66. All 18 additional reports came from
the delayed throw and were within 19 ms of the loss. All 9,349 catch
reports kept their paths and times. The 216 matching takes without
a loss produced no drops. The trials varied the missed throw, frame
rate, sampling phase and position noise.

These are repeated views of simulated motion. A single point below
a hand can fit either a falling ball or a different ball rising. That
case remains unresolved. A hidden swap between identical props can
also fool a continuous path. Live and default analysis are unchanged.

## Checking a fall to the floor

An incoming ball can cross the estimated hand height and keep falling
after its last detection. The optional `analyze --check-floor-y` pass
starts from the descending fit. It follows a moving patch of the ball's
color through the hand area and checks for a new resting spot at the
floor level supplied by the juggler. A matching ball still at the hand,
competing centers or a break in the path can prevent a correction.

On eight new simulated takes, the default credited all three missed
receptions. The option corrected both balls that stayed on the floor.
It missed the one picked up after about a quarter of a second. All five
secure receptions kept their credits, including a low save and an
immediate rethrow. The other catch times and trajectories were unchanged.

Development tests covered a separate set of 21 simulations at 24, 30 and
60 fps. All three floor losses were corrected. The other 18 takes kept
their original records. In a harder test a second ball followed the first
ball’s projected path. An earlier version removed secure catches. Checking
for competing detections and a ball remaining near the hand preserved all
15 catches in that test. An identical ball hidden throughout a crossing
can still fool this check. These simulations share a motion model.

A throw from the same hand can briefly hide a falling ball. The check
now looks for a different-colored ball covering the expected position.
It must see that ball rise and the original ball resume its predicted
descent before it can use the later floor rest. In 30 simulated exchanges
at 24, 30 and 60 fps, the check corrected 13 of 15 losses, up from 10.
It kept all 15 secure catches and the other 390 catch reports. A nearby
ball still prevented two corrections.

In a separate 20-scene simulation with different colors and camera rates,
the check corrected five of nine losses, up from zero. All nine catches
stood and two ambiguous exchanges stayed unchanged. Glare, shadows and
partial cover still hid losses. These are scripted checks of the replay
option. They do not measure accuracy on new jugglers.

One familiar practice recording also had a missed reception corrected,
both with full history and after skipping the start. The next two runs
were unchanged. A separate earlier false drop remained. The two replays
are the same performance. There is no result yet on independent jugglers.

Selecting a short attempt can put the estimated hand line near the floor.
If a toss returns to its launch height well above that line, the option
can follow the descent from that height. It needs a visible path to rest
and checks both possible hand heights until rest is confirmed. A similar
background can make it abstain. The original crossing time can still be late.

In one simulated cascade with a higher toss, the check previously credited
the loss at 24, 30 and 60 fps. It now removes that credit at all three
rates and keeps the other 13 catches and their times. An earlier version
mistook a ball already held at the hand for the incoming ball. In 72
simulated exchanges across those rates, the revised check left every
catch intact. These are variations of the same scene.

A corrected run uses `event_rules: 4`. The miss time uses the original
hand-line crossing. The arc retains its measured fit and records the later
confirmation in `floor_rest_t`. The option is for replay and provides no
live warning.

### A quick rethrow while another ball falls

The optional floor check used to look back at the hand only after the
fallen ball settled. By then the juggler could have thrown the caught
ball again. The check now looks for a second patch of matching color
at the hand during the fall. Seeing it on two successive frames can
prevent the check from removing the catch. A ball already separate at
the crossing or a closer color match on the falling path can still
support a loss.

In 30 simulated replays at 24, 30 and 60 fps, the floor check wrongly
removed 11 of 15 catches before this change and none afterward. Both
versions corrected 10 of 15 losses. The five missed losses remained.
The other catches kept the same paths and times. In a separate set of
26 simulations created after the change was frozen, both versions kept
all 12 catches and found 11 of 12 losses. Two exchanges had no unique
visible identity and neither version removed the catch.

A crowded hand can still hide a switch. The results cover the scripted
exchanges. We have no evidence yet of a gain across jugglers. Default
analysis and live counting are unchanged.

### When a later hold hides a drop

A ball held still at the end of practice can make the tracker ignore that
spot throughout the video. An earlier throw can then look caught even
when the ball kept falling. With `analyze --recover-noisy-flights`, a
single run with no reported drops gets one more check. The original
detections must show one path through the gap to a low bounce, with
at least three observations after the gap. A competing ball, even one
back near the body, or a change in box dimensions can veto the correction. The drop uses
the original hand crossing time. The terminal says when a catch changed to
a drop. The default and live paths are unchanged.

On [slow-motion simulations](../tests/test_noisy_recovery.py) at 10 fps,
the option detected **7 of 12 drops before this check and 12 of 12
afterward**. The five false catches disappeared. All 132 other catches
kept their paths and times. These were seeds 0–5 at two noise levels
(0.001 and 0.004), with held balls visible for three seconds after the
last reception. The drop times were about 100 ms early. We required the
right flight and a time within 140 ms. At 15 and 30 fps the option
already detected all 12 drops at each rate.

This is a separate reproduction of [#50](https://github.com/follperson/juggling-tracker/issues/50).
With the bounce removed from 12 simulations, all 12 misses still counted
as catches. Two identical balls changing places out of view can also
look like one continuous path. We have no evidence of improved accuracy
on new performers.

## Checking clearance on a new camera

A small gap above the ball can disappear when a webcam image is reduced to
the 640-pixel setup overview. In `live --check-framing`, press `z` during
warm-up or replay to inspect the highest-scoring detection beside that view.
It can point at the wrong object. The panel does not change the framing advice.

In a scripted camera check, a nine-pixel ball had one or two pixels of
clearance at each edge of 1080p and 4K images in both orientations. The
overview showed a full row or column of background in **0 of 32** positions.
The detail pane showed the gap in **32 of 32**, including during half-speed
replay. Neither view showed a gap in 32 positions where the ball touched or
crossed the edge. The test supplied the ball position. It measures what the
display preserves, without testing whether a detector finds the ball or
whether a juggler needs fewer attempts to set up a camera.

A slow camera read during replay can skip the closest pass to an edge.
Press `j` or `k` to step through the buffered frames and hold one for
inspection. In eight scripted warm-ups at 30 fps, a 133 ms delay made
half-speed replay skip the closest frame at each of four edges in both
portrait and landscape. One step back showed the exact frame in all
eight cases. Zoom showed the matching source crop. This can recover a
frame skipped during playback only if the camera captured it.

### When the detector misses the closest frame

Zoom used to go blank just as the ball reached the edge. After a single
detection disappears, **Last position (no detection)** shows fresh
pixels at the last known position for up to 0.15 seconds. You can also
press `p` to replay the throw, then use `j` or `k` to hold a frame and
`z` to inspect it. Check the overview too. A fast ball can leave the crop.

We hid the detection at the closest approach in 64 scripted camera
sequences. We used all four edges of 1080p and 4K images in portrait
and landscape. The detail pane preserved the exact edge pixels in
**0 of 64 before and 64 of 64 after**, both live and when zoom was
first enabled during replay. It showed one or two clear pixels in 32
cases and no gap in 32 touching or clipped cases. In eight separate
fast passes the ball traveled 84 pixels during four missed detections
and left the original crop every time.

### Reconnecting a camera before the first practice frame

With `live 0 --check-framing`, losing the camera during warm-up or
replay used to end setup. Losing it just after Space could save an
empty session. Press **C** to retry the same camera index. A fresh
preview clears the old replay and advice. Check the view and press
Space again to start. Once practice has started, a disconnect still
ends the take.

We scripted four failed reads at each of those three points, using two
views of one familiar recording and two detector sizes. The first retry
failed and the second succeeded. **0 of 12 starts before and 12 of 12
after** captured all 340 practice frames without relaunching. Each
recovered take matched a clean start at that size and view, including
catch times and drops. All 11 failed or cancelled starts left the prior
session files untouched.

The same 414 framing checks and 22 familiar session replays gave
unchanged results. These checks measure recovery under scripted
failures. We haven't measured recovery time on physical devices.

### Trying a second detector size during setup

A close ball can fill much more of the detector input after a change
of camera or crop. During `live 0 --check-framing`, try **3** for 320
pixels and **6** for 640 when those shortcuts appear. Check the zoom
over several throws. Space starts practice at the selected size.

A scripted webcam using the same practice video needed one camera
restart to try 320 and a second to return to 640. Both changes now
take effect on the next live picture without reopening the camera.
At each size, the detector boxes, catches, confirmation times and
drops matched launching with that `--imgsz` directly. We checked
both views of the drill and six simulated scenes on CPU.

The choice matters. In a familiar eight-throw drill, 640 gave five
catch reports and a false drop. At 320 it gave eight reports and no
drop, but the first confirmation arrived 135 frames later on the
same 30 fps replay. In a portrait crop of that drill, 640 gave no
reports. At 320 it gave five catches and a false drop. On 11 clear frames
from a separate review of that crop, zoom showed the whole ball on
zero at 640 and eight at 320. Small simulated balls often disappeared
at 320. Neither size reliably counted a separate backlit recording.

These differences already existed between the two settings. The
default stays at 640. We have yet to measure setup time or retries
on physical cameras.

### When a fast throw leaves the zoom panel

The warm-up now widens the panel to 1x if the last two positions suggest
the ball could leave the 2x view. The center stays on the last detection.
On the same eight fast passes, the ball and its one pixel of clearance
appeared in **all eight** views, both live and in replay.

In 348 more simulated warm-ups, the camera captured at least part of
the ball in 2,267 frames with no detection. The panel showed all the
available ball pixels in 774 frames before and 1,124 after. Within two
pixels of a camera edge, the panel showed the edge and all the captured
ball pixels in 3 of 34 frames before and 16 after. In 82 frames the ball
already fit and appeared smaller, mostly when it slowed or reversed.

In a portrait crop of one familiar drill, 13 distinct frames changed.
Two reviewers could locate a complete ball in nine. The full ball fit
in the panel in zero of those nine frames before and three after.
Six remained too far from the last detection. All eight marked peaks
still appeared in replay in both the original view and the portrait crop.

Framing prompts stayed the same across 414 simulated warm-ups. The
camera can miss a brief clip between frames. We haven't measured
setup time or retries with jugglers on physical cameras.

### When a faint ball stays in view

During `live --check-framing`, losing the detection near the top twice
can trigger an unnecessary tilt suggestion. The preview now looks for
the same color moving down inside the picture in both of the next two
frames. A possible return can delay a hint by one frame.

In 36 simulated warm-ups where the ball was already descending on the
first missed detection, unnecessary tilt prompts fell from 36 to zero.
The tests varied orientation, frame rate, contrast, grain and compression.
All 72 full and partial top exits still prompted at the original time.
A brief lookalike delayed the warning by one frame in 36 other cases.

The check still prompted on all 36 simulated stalls and all six turns
where the ball was still rising on the missed frame against clutter.
These tests used scripted detections. We haven't measured how many
attempts a juggler needs to set up a physical camera.

### Losing the ball before it turns

A juggler could see the entire throw and still get a suggestion to tilt
up. The preview expected the ball to be on its way down as soon as the
detector lost it. In the optional single-ball warm-up, the preview now
follows a slowing rise or a short sideways movement at the top. It looks
for a fully visible outline moving along the throw. A gap in the camera
frames can hide clipping, so the check can still warn after a gap.

In 72 simulated warm-ups with two fully visible throws, unnecessary tilt
suggestions fell from 46 to four. In each of the four, the ball
moved up by only a pixel on the first missed frame. The same 48 of 72
partial exits and all 72 full exits prompted. Eight prompts came one
frame later, when the ball first reached the edge.

In a separate simulation, ten of 30 fully visible warm-ups prompted
before the change and none afterward. Both versions flagged 16 of 24
partial exits and 16 of 24 full exits. Twenty prompts came one or two
frames later, by the first clipped image. The earlier 36 level paths
were still moving sideways. All 36 now avoid the tilt suggestion. All
six earlier turns against clutter still prompted.

These are simulated camera inputs with scripted detections. The cases
share trajectories across orientations, frame rates and colors. They
don't measure setup time or retries on physical devices. Two similar
balls crossing the same spot can still hide an exit.

### A light or sign behind the throw

The optional `live --check-framing` warm-up can ask you to step back
even when the whole throw fits. A light or a mark on the wall can match
the color of the ball. The preview now ignores a separate patch of that
color if its outline stays fixed. When the ball is rising near such a
patch, the preview checks whether the next frame could cut off the ball
before waiting for it to turn.

In 72 simulated warm-ups with two fully visible throws, unnecessary
prompts fell from 48 to 16. All 16 remaining prompts were beside
moving clutter. In 64 further simulations with small marks, sensor
noise or compression, unnecessary prompts fell from 40 to six.
Both versions warned on the same 96 of 136 partially clipped pairs
and all 136 pairs that went fully out of view. The first warning
stayed on the same frame in every case.

The earlier six turns against a busy background still prompted.
In three of those, the edge of the drawn ball touched the top row.
These checks used scripted detections and repeated trajectories.
Setup time and retries on physical cameras remain unmeasured.

### When only the top of the ball leaves the picture

On a slow rise, the camera can cut off part of the ball while its
center stays in view. With `live --check-framing`, the warm-up now
looks for the ball’s color moving along the top edge when a detection
goes missing. It still takes two exits to suggest stepping back.

In the same simulated warm-ups, warnings for partial clipping rose
from 96 to 136 of 136 pairs. The 40 new warnings split evenly between
portrait and landscape at 50 or 60 fps. They appeared one or two frames
after the second throw began to clip. All 136 full exits prompted on
the same frames. Unnecessary prompts stayed at 22 of 136 clear pairs.

In a further test using boxes cropped to the visible part of the ball,
warnings rose from zero to 22 of 24 partial clips. The two misses were
faint balls moving straight up. A separate 720p simulation still missed
a shallow clip at 60 fps. The familiar webcam replay showed no change.
Across eight starts into practice, the same eight catches and one drop
kept their timing each time.

These tests replayed repeated paths with scripted detections. They
measure the advice shown on screen. We haven’t measured retries or time
to a fully visible run on physical cameras.

### When another object moves beside the ball

A juggler could see the whole throw and still get a “Step back” prompt
because something the same color moved beside the ball. The optional
`live --check-framing` warm-up now follows the ball through a missed
detection if the other shape stays clear of the throw and the top edge.
The other shape must overlap its earlier position. The preview needs
to see the ball still rising after the last detection and then turning
inside the picture. A first sighting on the way down can hide a clip
between frames. The check also uses the recent rise to estimate whether
the peak could cross the top between camera frames.

In the 136 simulated pairs of fully visible throws above, unnecessary
prompts fell from 22 to six. The remaining six showed about one pixel
of upward motion when the detector lost the ball. All 136 partial clips
and all 136 full exits prompted on the same frames as before.

In a further simulation with a moving object beside the throw, false
prompts fell from 12 to one in 12 clear pairs and from 12 to one in
12 pairs with just one bad toss. When the objects passed close together,
nine of 12 clear pairs still prompted. All 24 repeated partial and full
exits kept their warnings. With camera frames missing, both versions
warned on eight of 12 clipped pairs.

These comparisons used scripted detections and repeated paths. The
familiar webcam replay showed no change. We haven't measured setup
time or retries on physical cameras.

### When a moving object passes where the ball was

Two shapes can stay separate in every picture but touch when the
preview combines pictures to follow a missed detection. That could
make the warm-up ask a juggler to step back during fully visible tosses.

The optional framing check now looks for both shapes in each picture.
The other object has to stay behind the throw and overlap its own
previous position. The preview also checks for room above the ball
and changes against the background that could reveal a faint rim.

In 90 simulated warm-ups at 30 fps, unnecessary prompts fell from 16
to 14 in the 45 cases with at most one clipped toss. The two changes
shared the same approach. One had two clear throws and the other had
one high throw. The same 40 of 45 repeated clips prompted on the same
frames. The five misses all clipped between samples.

In a separate test varying the direction, camera orientation and
timing around that approach, unnecessary prompts fell from 92 to 64
in 96 cases. All 96 repeated clips kept their original warning times.
A JPEG version of a smaller test showed no improvement. These checks
used scripted detections and repeated paths. We haven’t measured
setup time or retries on physical cameras.

### When the camera skips frames near the top

If the preview misses frames on the way up, a second moving object
can make a fully visible throw look cropped. The warm-up now checks
the rise over a longer stretch of the throw as well as the most recent
movement. It still needs to see the ball turn. If the first sighting
comes late or the estimated peak could cross the top, the preview
keeps the warning.

In 12 simulated pairs of clear throws with skipped frames, unnecessary
“Step back” prompts fell from nine to two. Landscape went from four
to one in six pairs and portrait from five to one in six. Both versions
warned at the same time on 23 of 24 pairs with a clipped peak and a
missing frame. In a separate stress test where clipping happened
entirely between frames, both warned on only 73 of 280 pairs.

These simulations used scripted detections. The estimate assumes a
parabolic throw and allows for pixel rounding. Larger errors in the
detected positions or ball width can mislead it. We haven't measured
setup time or retries on physical devices.

### A clear toss after one high throw

After a high throw, a nearby object could trigger “Step back” on a
second toss that stayed in view. The warm-up can now follow the ball
past an object moving away from it or just entering the small region
used to check the peak. In these cases it checks the outline against
the last box and looks for a faint rim above the ball’s center color.

In 32 simulated pairs with one high throw, unnecessary prompts fell
from 14 to nine. With two clear throws they fell from nine to eight
in 32 pairs. The gains came from the cases with accurate boxes.
Repeated clips kept the same warning times, including 30 of 32 pairs
with a peak that could be hidden between frames. Two still went
unreported. In eight longer warm-ups with six clear throws, two
prompted, down from four.

With a nearby moving object, rounding two consecutive ball positions
to pixels can make a clear throw look too high. If that estimate is
uncertain and the camera cadence is steady, the warm-up now checks
two earlier outlines spaced farther apart. Both must match the ball’s
color and size. A dim outer rim can blend into a patterned wall, so
the check only uses an earlier outline if the pixels just above it
stay unchanged as the ball moves away. Camera noise can prevent this
second check from helping.

In the same eight six-throw simulations, one still prompted, down
from two. In eight more with a single high throw, unnecessary prompts
also fell from two to one. Both improvements came at 24 fps. The
30 fps failures remained. In two simulations ending in repeated
clipping, the prompt moved from the fourth throw to the sixth, when
the ball had actually left the picture twice.

At 30 fps, the ball and a nearby object sometimes touched at a
single pixel corner. The preview now checks whether the full outline
is visible when it connects pixels only along shared edges. It also
checks two earlier pictures. Both must agree with the ball’s sideways
motion and independently put the peak inside the frame. A single
earlier picture could belong to a different ball and delay a needed
warning.

On the same 32 simulated warm-ups, the last unnecessary prompt
disappeared in both the clear and single-high groups (one of eight
to zero in each). The other two 30 fps warnings moved from throw
four to throw six. All 16 endings with repeated clipping showed the
warning by the second exit. These four changes share one camera
angle and throw timing. A separate 30 fps test still missed five
of 15 peaks that clipped between frames.

These checks use scripted detections. Blurred edges, uneven lighting
or inaccurate boxes can still confuse the preview. We haven't measured
camera adjustments or setup time on physical devices.

## Low saves at the end of a take

On eight new **simulated** endings, the tracker reported a drop every time
the juggler reached low and held on. The offline option
`analyze --recover-low-catches` corrected **3 of 8**. The five other false
drops remained. All 24 simulated losses in the same comparison kept their
drop and catch records, including balls that slipped after briefly coming
back up. The new catch estimates were 94–120 ms before simulated contact.
They use the original hand-line clock.

The test varied frame rate, framing, ball color and position noise.
The inputs share one motion model. They do not establish a gain on
recordings of people. An earlier version stopped checking after two beats
and erased a later slip. The option now follows the ball through the end
of the recording and requires detections to support the final hold.

In development, the option corrected four false drops in six clean
simulations and left all 32 loss controls unchanged. Two other clean
simulations already had the right total but credited the upward return
instead of the original throw. The option leaves those mistakes in place
because there is no drop to check.

A tighter camera view can leave the whole ball visible but cut off some
background around it. The same option now searches the visible area and
checks that the ball stays inside the picture. In seven simulated views of
one low save, it corrected six false drops, up from zero. In the seventh,
the ball touched the bottom edge and the check abstained. The six added
catches used the original flights and were 95 ms early.

Shifting eight simulated views with different frame rates and backgrounds
closer to the bottom edge reduced false drops from eight to six. The
two added catches were 94 and 104 ms early. All 24 paired misses and slips
kept their reports. The check also abstained on eight clipped returns.
These tests reuse the earlier motion model. They do not measure how often
a juggler will see a correction on a phone.

The revised run uses `event_rules: 3`. Its fitted trajectory keeps the
observed depth, and `returned_to_hand_t` records the last source time
checked for continued control. That time is separate from the catch
estimate. Earlier readers cannot interpret the revised run. Ordinary
analyses keep their existing format.

### When a pickup looks like a save

A juggler can drop a ball, pick it up and hold it at hand height before
the recording ends. With both `--recover-low-catches` and `--check-floor-y`,
the low-save check now keeps the drop if the tracked center reaches the
floor row. Set the floor value to the height of the **center** of a ball
resting where it fell, measured from the top as a fraction of frame height.
For example, use `--check-floor-y 0.875` for row 420 in a 480-row video.

Across 12 simulated pickups at 24–60 fps, false catches fell from 12 to
zero. All 12 simulated saves that returned to hand height still counted,
even when the floor setting left just one row of clearance. All 12 saves
that ended lower still showed up as drops. The tests varied one scripted
motion and used saved detections.

The check needs accurate local calibration. A real save that projects to
the same row as the floor can lose credit. A floor set too low can let a
pickup count. Neither option alone has changed. These results cover
offline replay and have yet to be verified on independent jugglers.

### When a slipping ball passes behind another

After a low catch, one ball can stay in the hand while an identical one
slips out of sight. Following the ball in the hand alone can erase the
drop. The experimental `analyze --recover-low-catches` check now looks for
a second ball of the same color below the hand. It uses the gravity of
the incoming flight to trace that fall back to where it started. If the
fall could have started inside the held ball during the final hold,
the tracker keeps the original drop.

In 16 simulated overlaps at 24–60 fps, the tracker credited ten slips as
catches before this check and none after it. The other 120 catch reports
in those ten takes kept their times. Both versions counted 14 of 16 paired
saves. The drop time still estimates the original reception, which can
precede the slip by about a second.

This check needs consecutive detections and visible motion. In 16 more
simulated slips with lateral movement, missing boxes or very short
appearances, false credits fell from 12 to nine. A different ball
released from the same spot can look like a slip. These simulations
share a motion model. The effect on real jugglers is still unknown.

### Throwing the saved ball again

A juggler who immediately threw a low save again could get credit for
the last throw while losing the catch that made it possible. The run
ended with no reported drop, so the low-catch check skipped it.

With both `--recover-low-catches` and a calibrated `--check-floor-y`,
offline analysis can now follow a single low arrival into the last
counted throw of a run that ended normally. It looks for a visible
slowdown and lift well above the floor, then checks the ball against
the outgoing flight through its apex. A second ball appearing below
the lift can block the correction even when the detector misses it.

In four simulated runs at 24, 30, 45 and 60 fps, the count rose from
13 to 14 in each run. All 52 earlier reports kept their trajectories
and times. The added catch estimate was 94–107 ms before simulated
contact. The video evidence arrived about 1.1 seconds after contact.

The same four frame rates share one motion model and scripted detections.
A hidden swap can still look like a save. Clutter, a low camera angle or
a turn close to the floor can prevent recovery. This is an experimental
offline check. Its effect on real jugglers is unknown.

## Missed catches in a steady run

On one familiar 30 fps recording replayed with every second frame, the
experimental `analyze --recover-noisy-flights` option raised the number of
matched complete flights from **23 to 26 of 27**. The same partial flight was
excluded in both runs. The option kept every existing fit and catch time.
It added three distinct landings with no duplicate or unmatched reports.
A reviewer checking the original frames without predictions saw all three
receptions. The count improved, but the reported times were about 0.18 to
0.27 seconds after first visible contact.

Only this replay improved across 22 familiar recordings sampled at the
original rate, every second frame and every fourth frame, starting at frame
zero. Starting on the other half of the frames recovered two high throws
on a second recording. A reviewer saw both receptions. That recording's
reference count varies with the scoring settings, so those two catches
are separate from the 26 of 27 above. All full-rate results stayed the
same. These recordings come from one development source. The result does not establish accuracy on new
performers or devices. Keep the original frames when available.

In 24 fresh simulated cascades of 60 throws each, the option matched 1,386
of 1,440 receptions, up from 1,337. It kept the one existing duplicate.
That run reported 61 catches for 60 throws. No new false or displaced
reports appeared in the comparison or in 144 additional checks covering
held balls, clutter, sparse observations and drops. Earlier versions counted
three hidden drops as catches. The added checks for hand motion and a
continuing fall prevented those errors. A hidden miss can still look like
a successful catch. Default and live counting remain unchanged.

### When a flight ends short of the hand

A camera can pick up the top of a throw and still lose the ball on its
way down. In one [simulated cascade](../tests/test_noisy_recovery.py),
the tracker found 60 throws but credited 59 catches. The experimental
`analyze --recover-noisy-flights` option now follows the missing descent
to the hand and reports all 60. It needs extra observations on the way
down and a distinct rethrow. Two landings that rely on the same rethrow
both stay uncounted.

Across eight simulated 60-throw cascades at each of two noise levels,
correct reports rose from **470 to 475 of 480** at 0.006 and **465 to
475 of 480** at 0.008. A match required a unique incoming flight and a
report within 140 ms of the catch. All previous catch times stayed the
same. The 15 new reports came 10 to 19 ms early.

With the code fixed, 12 more seeds at both noise levels gave **1,405
of 1,440** correct reports, up from **1,385**. One run still included
a duplicate. Recovering two missed landings raised its displayed
count from 59 to 61 for 60 throws. Check the video before relying on a
personal best. These simulations do not show how well the option works
for a new performer. Default and live counting stay unchanged.

### When one landing adds two catches

In the 61-catch example above, the tracker followed a throw over its
peak, lost track of it briefly and fitted another path to the descent.
The two fits took turns following the same ball. Both predicted a landing
within one camera frame of each other.

With `analyze --recover-noisy-flights`, the tracker now checks whether
linking the detections again gives one continuous flight through both
pieces. It checks the original boxes for a second ball and looks for a
rethrow from the same hand. If the evidence agrees, it keeps the catch
from the fit that saw the peak. The command reports the correction.

On the same 24 simulated cascades, the option kept all 1,405 matched
catches and their times. It removed the extra report, so that run now
shows 60 catches. The retained estimate was 30 ms early. The discarded
estimate was closer to the true time but came from a fragment with no
observed peak. The throw count is still one high.

The same run repeated after a pause went from 61 to 60 catches in each
attempt. On 32 more simulated cascades, both versions matched 1,893 of
1,920 catches and had two extra reports. Other duplicates and missed
throws remain. These are simulations with supplied detections. Default
counting and live feedback are unchanged.

### Leaving the camera on between attempts

In a simulated 60-throw cascade, the offline option recovered five missed
catches. Recording a second copy of the same run after a pause used to
disable that recovery for both attempts. The count now goes from **55 to
60 in each run**. The pause, previous fits and reported catch times stay
the same.

Across 24 simulated recordings with a pause, the option matched **2,810
of 2,880** receptions, up from **2,708**. Eighteen recordings improved and
six tied. No new extra or displaced catches appeared. Each match required
a unique flight and a report within 140 ms of its landing. The recordings
reuse eight noisy sequences, each paired with a clean run in both orders
and with itself.

A reported drop used to disable this check for the entire recording.
With a clear pause in ball detections, it can now recover catches in
a separate run. In one simulation the tracker counted **59 of 60**
catches instead of **55**, whether the drop came before or after the
steady run. It counted all 60 when that run was recorded alone.

Across eight simulated steady runs paired with the same dropped attempt,
the tracker matched **461 of 480** catches in the steady runs, up from
**437**. Six improved and two tied. Reversing the order gave the same
results. All existing catch times and drop reports stayed the same.
No new extra catches appeared.

Each added catch needs a distinct rethrow. A hidden slip followed by a
throw from the same spot can still fool the tracker. These simulations
do not establish a gain on new performers. Default and live counting
stay unchanged.

### Two throws mistaken for one

The same offline option can now separate two throws that the tracker
joined into one flight too flat to count. In an eight-throw simulation,
each short throw had 13 observations around its own peak. Joining them
reduced the fitted quadratic coefficient from 0.62 on each throw to 0.023,
below the configured minimum of 0.05. Rechecking the original flights
raised the count from **6 to 8** while keeping all six prior reports and their
times intact. The estimated run boundaries can move inward when the
tracker removes the old flight.

The count stayed unchanged when the tracker saw no hold at the hand
or saw only zero-confidence detections there. A visible fall on either
throw also blocked recovery, including a miss at the end of the run.
A separate set of 24 simulated cascades and 144 controls gave the same
results before and after this change. These checks isolate one failure.
They do not measure accuracy on new jugglers or rule out a hidden drop.

## Reviewing a ball that disappears between detections

During slow playback, `analyze --dots tracked` adds orange rings for estimated
positions between white detector dots. This experimental overlay needs
observations on both sides of a gap of one to three frames. It compares
the ball with both endpoint images and checks for nearby pixels moving
with it on each frame pair. It skips uncertain gaps, including those where
a hand seems to be carrying the ball. It leaves the saved detections and
counter inputs unchanged.

On one familiar phone recording, ten new rings matched previously reviewed
airborne positions. One of the six missed positions selected before this
trial gained a ring. The other nine rings were elsewhere in the take.
Before [flight seeding](parameter-tuning.md#measured-result), two additional
phone replays gained none. Rendering the 753-frame take with saved
detections took 7.2 seconds with default dots and 7.3 with tracking.
All 21 live catch reports kept their estimates, fits and issue times.

After flight seeding, the same ten rings appeared at the same positions.
Both overlay modes produced byte-identical analysis and detection files.
Rendering took 20.0 and 23.9 seconds respectively under concurrent test
load. Load differed between the two pairs of runs.

In portrait and landscape simulations with textured backgrounds, the overlay
filled 24 of 24 missing positions, including crossings. Starting halfway
through these flights removed the earlier observations and filled none.
Across 24 scripted transitions from flight to a held ball, an earlier
whole-gap check added four false rings. Checking adjacent frames added
zero and also skipped the airborne portion of those gaps. It filled none
of 36 missing airborne positions on noisy compressed controls. These
results describe review on development material. Count accuracy and
performance on new cameras remain unverified.

A thin finger can move with a ball while most of the background stays
still. The overlay now skips an estimate when it sees a connected strip
of pixels traveling with the ball from its center into the surrounding
background. An earlier estimate in the same gap can still appear. If the
ball moves by a radius or less between frames, the overlapping images
leave too little evidence for this check.

In 264 simulated clips with three missing detections each, rings on held
balls fell from 88 to 74 across 512 held positions. The overlay kept the
same 74 of 280 airborne positions. All 14 removals came from uncompressed
portrait clips. In a separate simulation with 360 paired throws and
holds, held rings fell from 189 to 127 across 1,080 held positions.
All 279 marked airborne positions out of 1,080 kept their centers.
These tests cover the optional display only. They show no improvement
in catch counts or evidence of transfer to new jugglers.

### The last frame before release

A ring could appear while the ball was still in the hand, just before
release. The experimental `--dots tracked` overlay now checks for a grip
on both sides of each missing position. If a finger moves with the ball
across two consecutive frames, the overlay skips both positions. Checking
across longer intervals hid a real flight in a simulated two-ball crossing,
so we kept the comparison to neighbors.

We replayed the same 64 simulated throws in two orientations, with three
missing detections per throw. Rings on held positions fell from 23 to 18
of 96 in portrait and from 23 to 21 of 96 in landscape. The overlay kept
all 125 previously marked airborne positions out of 192 at the same centers.
All 128 scheduled catch reports kept their paths and times.

In a separate simulation of catches, holds, close passes and releases,
the portrait replay showed a ring just before release on seven fewer
throws. A compressed landscape replay still marked 72 of 112 held
positions. These tests measure the saved overlay. They do not establish
an improvement in counts or performance on new jugglers.

### When compression breaks up the outline of a finger

A few noisy pixels can hide a grip in the middle of a throw. The optional
`--dots tracked` overlay now compares small patches in adjacent frames
when the estimated ball radius exceeds three pixels. If the patches appear
to move together, the tracker checks the original pixels at the rim. They
must match the moving strip farther out. The strip must also stand out from
both the ball and the background. Otherwise two crossing balls can expose
the same background and look like a grip.

On the simulated holds, catches, releases and close passes above, fewer
orange rings appeared while the hand was still touching the ball.

| Simulated video | Held positions marked before | Held positions marked after | Airborne positions marked in both |
| --- | ---: | ---: | ---: |
| Compressed landscape | 72/112 | 67/112 | 54/80 |
| Lossless portrait | 26/112 | 23/112 | 42/80 |

Both replays kept every previously marked airborne center and all 128
catch reports with their original trajectories and times. An earlier
version hid 18 genuine marks in simulated crossings between balls of
different colors. The background check preserved all 1,091 marks across
those 432 crossing variants. These are simulated results for replay.
They do not establish better counting or performance on new cameras.

## Retrying a cascade hidden by a stationary ball

When the tracker finds no flights, try `analyze --recover-noisy-flights`.
The experimental retry leaves the stationary spot masked. It fits the
observations on either side of the gap and looks for a throw from the
receiving hand within one beat. The count stops at the first landing
without that evidence. A same-size spare can still fool this check.

In a [simulated setup](../tests/test_noisy_recovery.py), a ball stayed
still for three seconds before 60 throws. At 30 fps with every third
frame sampled, the retry recovered 57 of 60 catches, up from zero.
All 57 matched distinct scripted flights. Their times matched the clean
replay and were 50 ms early against the script. The last three had no
rethrow. Counting those too gave credit for a missed catch when the
recording ended just below hand height.

Sampling every fourth frame left some throws with only three observations
before the gap. The tracker projected the ball upward past the turn and
lost the descent. When both earlier attempts fail, the retry now uses
those three positions to predict the turn. It needs at least three more
positions on the way down. The descent must end no lower than the
lowest observed launch. Its duration needs support from two rises and at
least one other descent. Later throws from lower down could otherwise
hide an earlier miss.

At all four starting offsets, the retry went from zero to **57 of 60**
distinct scripted catches, 50–67 ms early. A narrower cascade went from
zero to 21 of 24 at each offset. Each match required a unique trajectory
within 12 pixels over at least six frames by median distance and a catch
within 140 ms. These offsets repeat the same two simulations.

The improvement was sensitive to position noise. Only one of 16 separately
scripted cases improved, a 24 fps cascade sampled every third frame
(0 to 21 of 24). The other 15 stayed the same, including all four missed
receptions. Without the stationary ball, that version still gave seven
reports that matched no scripted flight. The next check addresses this
separate failure.

## Following a cascade with skipped frames

In a [simulated cascade](../tests/test_noisy_recovery.py) at 30 fps,
sampling every fourth frame joined pieces of different throws. At the
first sampling offset the apparent hands were at 41% of the frame height
instead of 65%. Even a report near the right time followed the wrong ball.

With `analyze --recover-noisy-flights`, a second pass follows each
ball through the crossing and checks the receiving hand for a rethrow.
It can replace the entire run only when the old paths all mix balls
and the new paths show the hands lower down. When the existing catches
fit the observed paths, the retry keeps their trajectories and times.

| First frame offset | Original matches out of 60 | Retry matches out of 60 | Extra reports before → after | Median retry timing error |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0 | 57 | 7 → 0 | 0 ms |
| 1 | 16 | 59 | 0 → 0 | −83 ms |
| 2 | 16 | 58 | 0 → 0 | −83 ms |
| 3 | 16 | 58 | 0 → 0 | −83 ms |

These are four samples of the same take. Matching required a unique
scripted flight within 12 pixels by median distance over at least six
source frames at 640×480 and a reception within 140 ms. The last three
throws lack rethrows, so only existing catches can count there. The
tracker can still mistake an indistinguishable replacement ball for
a catch. The first version credited a slip past a raised hand. The
retry now checks sideways reach and both box dimensions at contact.
A ball can also fall inside that reach after a higher throw. When the
tops vary more than the vertical fit error, the retry abstains.

The first retry improved five of 48 repeats with position noise
across four noise levels, three seeds and four sampling offsets.
It discarded the whole replacement if one later landing lacked
support. Keeping the verified catches up to that point improved one
more repeat. With noise of 0.0005, seed 2973 and offset zero, the first
48 catches matched instead of none, and all seven unsupported reports
disappeared. The other 47 repeats were unchanged. These are simulations.

Neither familiar recording from [#42](https://github.com/follperson/juggling-tracker/issues/42)
changed at strides one through six. Both still returned zero at stride
six. Use a smaller stride when possible. Default and live counts are
unchanged.

### When mirroring a video breaks the streak

At a crossing, the first ball considered can take the only plausible
match for another ball. Flipping the picture horizontally can change
which ball goes first. In a [simulation with three visible balls](../tests/test_frame_assignment.py),
one view gave 60 catches and its mirror gave zero and a false drop.

For a sparse recording with apparent drops, `analyze --recover-noisy-flights`
can retry the links for a whole frame together. The retry requires
continuous flights, a lower hand line and a separate arrival followed
by a visible hold for each catch. It checks that the earlier catches
and apparent drops correspond to distinct flights. If a ball is
already waiting in the hand at the last landing, that arrival can
remain uncounted.

In 20 simulated views of a 60-throw cascade, we kept every fifth frame
at 50 fps and varied the starting frame, orientation and position noise.
With recovery enabled, matches rose from 1,003 to 1,117 of 1,200 and
false drops fell from five to zero. Two views improved, from zero and
four matches to 59 each. All four earlier matches stayed on the same
throws. Their timing errors shrank from 62–118 ms to under 9 ms.
There were no extra reports. All 20 corresponding views without held
balls were unchanged. These are repeated samples of simulated throws.
The default and live counters are unchanged.

### When every other catch disappears

A sparse recording can show the whole pattern while one set of tracks
ends near the top of each throw. In one [three-ball simulation](../tests/test_held_arrivals.py),
the tracker found 57 flights but counted only 29 catches. All 28
uncounted fits were moving left and ended too soon to confirm a landing.

With `analyze --recover-noisy-flights`, the offline counter can now
try matching the whole frame even when it found no drop. It keeps
the original catches and hand line. Every added arrival needs a
distinct descent into an empty hand and two observations of the
ball staying there. It stops short of extending the streak beyond the
last confirmed landing.

In the same 20 simulated views above, the two unmirrored views
starting at frame 4 improved from 29 and 33 matches to 60 each.
Across all 20, matches rose from 1,117 to 1,175 of 1,200. The 58
added reports were 13–40 ms late. No earlier catch moved, and no
extra catch or false drop appeared. The other 18 views were unchanged.
This does not establish a gain on new recordings. Default and live
counting are unchanged.

### Stopping the camera during a throw

In a [simulated 60-throw cascade](../tests/test_held_arrivals.py) sampled
every fifth frame at 50 fps, ending the recording at 27.81 s erased
the entire streak. The last frame at 27.78 s showed one ball still in
flight. Its partial path prevented the tracker from checking earlier
landings.

With `analyze --recover-noisy-flights`, the last ball can now explain
its own observations without establishing the hand height or counting
as a catch. The tracker still checks every earlier flight and requires
two held samples for a new arrival. When box sizes are available,
the tracker checks for disjoint ranges of width, height or area
from launch through the hold. This helps reject a spare that takes
the place of a dropped ball. It can also prevent recovery when
detector boxes fluctuate. The two examples below use centers only.
The run remains marked `video_end`.

Of 59 scripted arrivals before the cut, the clean replay went from
zero to 58 matches. The 59th ball appeared in the hand only once.
With position noise, the tracker already counted that reception.
It kept all 33 prior reports and their trajectories and reached 59
matches. The 84 added reports across the two replays were 6–40 ms
late. Neither replay gained a false catch or drop. These are two
versions of one simulation. Recording cuts at other points can still
erase a streak. Default and live counting are unchanged.

Stopping one sampled frame earlier can leave **two balls in the air**.
At 27.68 s a ball was still descending and a later throw was near its
peak. The second tracking pass lost that throw where the paths crossed.
It projected a catch just after the recording ended and rejected the
entire retry.

The same option can now use the original fit for the later throw. Both
balls must have distinct observations through the last frame. The later
throw must start where that ball was held. A change of size that suggests
a substitution blocks the retry. Neither unfinished flight earns a catch.

In this simulation the tracker recovered 58 of 58 completed catches,
up from zero with clean centers and 32 with noisy centers. It preserved
the paths and times of all 32 prior reports. The 84 new reports were
6–40 ms late.

At 27.58 s, the last ball was still rising. Both passes missed its
launch, so the run looked like a normal stop. The retry can now
follow the third ball after accounting for the other two. It requires
two held observations before the rise and at least six points on a
path consistent with the preceding flights between the same hands.
To guard against a spare replacing a missed ball, it checks box sizes
across each hold, even when the hold itself has no size readings.

At this earlier cut the same two simulated views again improved
from zero and 32 to 58 of 58. All 32 prior catches retained their
times and paths. No new extra catch or drop appeared. Cuts with
fluctuating box sizes can still lose the streak. Mirroring either
cut left an existing extra catch in each replay. Default and live
counts are unchanged. These checks do not establish a gain on real
recordings.

## Ending before a ball is parked

Holding a ball still after practice can remove earlier detections from
the same part of the image. Choose a pause after the last catch with
`analyze --to-s 33` to exclude observations from 33 seconds onward. The
original clock and full sampled detection stream remain available.

In the [simulated replay](../tests/test_analysis_start.py), the ball
stayed at the apex for three seconds after a 60-throw cascade at 30 fps.
With every third frame sampled, the whole recording yielded zero catches.
Selecting the end restored all 60 with the same fits and times as the
clean take. At stride one both versions counted 60. At stride four even
the clean take yielded only seven.

Across 56 short simulations with the ball parked after the run, selecting
the pause raised one-to-one matches within 140 ms from 199 to 350 of 350.
Extra reports fell from 15 to zero. The tracker identified 14 of 14
scripted drops, up from nine. No existing match was lost, though 23
estimates moved farther from the scheduled time by up to 9 ms. The trials
reuse the setups below with the stationary observations moved to the end.
These results depend on a manually chosen cutoff. Automatic separation of
held and flying balls remains open.

## Starting after camera setup

A ball held still while positioning the camera can cause the background
filter to remove later flights through the same spot. With `analyze --from-s 4`,
the juggler chooses when practice starts. The tracker ignores observations
before four seconds and keeps the original video clock. Choose a pause so a
flight in progress does not straddle that boundary.

In the [setup replay test](../tests/test_analysis_start.py), a simulated
ball stayed at the apex for three seconds before a 60-throw cascade.
Sampling every third frame at 30 fps gave zero catches with setup included.
Starting at four seconds recovered all 60 with the clean replay's fitted
flights and timestamps. At stride four even the clean replay counted only
seven. Skipping setup cannot replace missing samples.

Across 56 short simulated restarts with five camera and motion settings,
a start in the pause gave 350 of 350 scheduled catches versus 199 with
setup included. Extra reports fell from 15 to zero. The comparison matched
reports one-to-one within 140 ms and included cropped endings, drops and
a missing final throw. No previous match was lost. Individual times shifted
by up to 51 ms. Fifteen previously matched catches moved farther from
their scheduled time by up to 8 ms. All 56 selected results matched the
corresponding simulations without setup. These trials test a user-selected
start. [Automatic background filtering](https://github.com/follperson/juggling-tracker/issues/50)
still needs a way to distinguish real crossings from intermittent clutter.

## Earlier feedback while catches are pending

Use `juggletrack live 0 --preview-catches` to see pending catches on a
separate line. The option waits for two successive analyses to support
a landing. It also waits until the estimated catch time has arrived
and the flight no longer extends to the latest frame. If the ball
continued below hand height, the preview also waits for the next
analysis after the crossing. A missing detection during a fall can
otherwise look like a catch. Previews can disappear. They never add
to a streak or change the saved session.

Before flight seeding, I replayed the three single-run examples from [issue #10](https://github.com/follperson/juggling-tracker/issues/10)
with `live --detections --catch-events` on the recorded clock. For each
catch in order of estimated landing time, I measured the wait until the
confirmed total first reached that number. For the preview comparison
I added the separate pending count for the calculation only. Both columns
use the same positions reached before the replay stopped. Finalization
added three, one and one more confirmations respectively.

| Replay | Paired positions | Median wait, confirmed | Median wait with preview | Pending decreases / analysis cycles | Combined decreases |
| --- | ---: | ---: | ---: | ---: | ---: |
| ss3_id_086 | 24 | 1.55 s | 0.14 s | 20/133 | 3 |
| ss42_id_010 | 88 | 1.56 s | 0.08 s | 90/1,900 | 5 |
| ss50505_id_012 | 146 | 1.56 s | 0.18 s | 149/2,400 | 27 |

The three replays retained all 263 confirmations, including the same
fits, estimates and issue frames. A pending count often falls as a catch
confirms. A decrease in the combined number shows how often the apparent
progress went backwards. Feedback was less stable on the multi-run
ss3_id_016 replay. Its session-wide median fell from 1.93 s to 1.54 s
and the combined number fell in 130 of 2,050 cycles. During an active run
the HUD shows the current streak, so this session-wide measure only
approximates what a juggler sees across breaks.

### Brief gaps during a fall

After [flight seeding](parameter-tuning.md#measured-result), I repeated
the comparison on the same recorded clock with the preview enabled
both times. The new check waits once after the crossing. Extending a
fit later does not restart the wait. The count still moves only when
a catch confirms.

| Replay | Paired positions | Median preview wait before | After | Combined decreases before / after |
| --- | ---: | ---: | ---: | ---: |
| ss3_id_086 | 25 | 102 ms | 120 ms | 3 / 3 |
| ss42_id_010 | 88 | 95 ms | 97 ms | 0 / 0 |
| ss50505_id_012 | 163 | 85 ms | 98 ms | 2 / 2 |
| ss3_id_016 | 180 | 64 ms | 71 ms | 1 / 1 |

All 463 catch confirmations kept their fits, estimates and issue frames.
The four replays come from one familiar performer. These waits use the
tracker's own landing estimates. A different ball can supply the same
position in the count.

At 30 fps, a simulated miss briefly appeared as pending in 7 of 45
noisy replays before the change and 0 afterward. On 60 additional
seeds, the same comparison gave 11 and 0. Both versions previewed
1,351 of 1,365 scripted catches and confirmed none of the misses.
These runs repeat one throw sequence with different detection errors.

Longer gaps still fool the preview. In 24 simulations at 15 to 60 fps
with varying tempos, start points and occlusions, 9 of 20 missed balls
appeared as pending before the change and 8 afterward. Both versions
incorrectly confirmed four. Both previewed 273 of 289 catches. Median
time from the scripted landing to the first preview rose from 62 to
105 ms. Readability during practice on a new camera remains untested.

### One pending catch at a crossing

With `live --preview-catches --catch-matching paired`, a rising ball
can cross a descending one and make the same landing appear twice
on the pending line. The extra hint can disappear before confirmation,
leaving the saved count correct even though the display jumped.

When a short fit contains both centers at the crossing, the preview
can now use throws seen on both sides of their peak and one preceding
landing observed across the hand line. The flights must still show
one descent, a single return and a regular alternating rhythm. The
extra evidence affects only the preview.

In a [simulated cascade](../tests/test_realtime_flight.py) at 30 fps,
one landing appeared twice for 18 of the 45 frames before confirmation.
It now appears once throughout. The first hint still arrives on
frame 143 and the catch still confirms on frame 188. Only this replay
changed in 24 noisy simulations. Frames showing duplicate hints fell from
90 to 72. All 1,353 matched catches kept their paths, estimated times
and confirmation frames.

Two visible simultaneous catches kept both hints in a separate control.
A completely hidden second ball can produce the same observations as
one catch. In that case, the preview loses the second hint and the
tracker still confirms only one catch. The default display is unchanged.
These simulations do not measure readability during practice.

## Repeated catches when the same flight is fitted again

Live mode fits the last eight seconds again about ten times a second. The
estimated landing of one flight moves as the hand line and the start of the fit
move, but the top of the flight barely does. By default, `--catch-matching flight`
counts two landings as one when they agree within 0.15 s and 0.1 of the frame
width, or when their flights have the same top and put the ball in the same place
as it lands. Throws follow the same rule.
`--catch-matching time` compares landing times alone, as earlier versions did.

I replayed the 36 labeled clips on the recorded clock and scored each version
against 2,213 labeled flights.

| Live result | `time` | `shared` | `flight` |
| --- | ---: | ---: | ---: |
| Catches matched to a labeled flight | 1,860 | 1,857 | 1,865 |
| Catches counted twice | 87 | 15 | 5 |
| Catches with no labeled flight | 55 | 48 | 52 |
| Throws reported | 3,022 | 3,022 | 2,422 |

`time` missed a landing when the other hand caught a ball within 0.15 s. Three of
its extra matches on ss90501_id_145 and ss534_id_125 were a second report of a
landing that `flight` also reports. Halving or doubling any one limit of the
comparison changed the matches by at most three.

Two flights can still merge when their tops nearly coincide. These simulated
recordings compare the two modes where balls fly close together:

| Simulated recordings | Landings | `time` found | `flight` found |
| --- | ---: | ---: | ---: |
| 50 of two balls thrown from one hand 0.05 to 0.4 s apart | 1,600 | 1,244 | 1,243 |
| 36 of two balls thrown together, slowed four or eight times | 834 | 419 | 408 |
| 18 of seven balls seen from the side | 1,120 | 721 | 712 |
| 30 of nine balls in a frame 7 to 14 m wide | 2,088 | 1,232 | 1,195 |
| 6 of two jugglers side by side | 572 | 389 | 563 |

`flight` gains most with two jugglers because balls that land at the same moment
in different places count separately. Throw totals can run high in either mode
when throws go far above the top of the frame, because the rise and the fall are
fitted separately. In six simulated recordings whose throws reached at least 1.6
times the visible height, `time` reported 275 throws, `flight` 332, and there
were 252.

The experimental option `--catch-matching shared` keeps the time check and compares
the actual observations used in successive fits. A strict majority of each
fit must agree on time and position. Shared points must cover both sides
of both apexes and meet the configured minimum duration and point count.
Only earlier confirmation cycles can suppress a catch. The observations
stay in memory and are omitted from saved reports.

On five familiar detector replays from four recordings, time matching issued
544 confirmations and shared matching issued 477. Two replays used the
same long cascade. All 477 retained reports kept their original fits,
event times and issue times. Run and drop totals were unchanged.

| Recording | Time | Shared |
| --- | ---: | ---: |
| ss3_id_016 | 208 | 176 |
| Same recording with alternate detections | 202 | 176 |
| ss8040_id_070 | 30 | 26 |
| ss90501_id_145 | 15 | 11 |
| ss42_id_010 | 89 | 88 |

The one-to-one scorer credited one fewer reference flight on each of
8040 and 90501. Comparing the curves to the labeled ball positions showed
that the scorer had assigned two reports of one ball to different balls.
These replays informed development. Performance on new jugglers is unknown.

A scripted 194 ms repeat disappeared while distinct crossing balls stayed
separate, including when visible on alternate frames. Two catches confirmed
in different cycles only 50 ms apart still counted as one in both modes.
A sequence of refits can still count twice when the last fit shares too
few points with the first confirmed fit. A slip can still receive credit.

### When a ball in the hand earns another catch

If the counter jumps twice as one ball lands and another leaves the same
hand, try `juggletrack live practice.mp4 --catch-matching carry --out review`.
This experimental mode starts with `flight` matching. It checks whether
a fit joins a single frame of another ball's rise to a slowing descent
at a recent landing, with a gap across the top. It can exclude that fit
from pending and newly confirmed events. A throw confirmed before that
evidence arrives stays in the total.

On one reviewed exchange the default reported a catch at 8.318 s and
another at 8.510 s as the same ball moved with the hand. The option
kept the first and removed the second. The full replay went from 20
to 19 confirmations. The next ball's 8.954 s catch kept its timing.

Across 22 familiar recordings of one performer, that was the only catch
change. All 1,382 retained reports kept their fits, event times and issue
times. The reference scorer matched 1,320 of 1,485 complete flights in
both modes and flagged two duplicate assignments before and one after.
It had paired the wrong report with the labeled landing in the reviewed
exchange. This smaller replay set differs from the 36 clips above.

A real low throw with an obscured rise and a noisy descent can resemble
hand motion. Keeping the source points for each fit also costs processing
time. The default remains `flight` pending checks on other jugglers.

### When the live count jumps by two for one catch

With `--catch-matching paired`, the live counter checks whether two
landings in one update come from a single throw. A short fit to the
descent can predict a landing either before or after the fit that
includes the apex. The samples must interleave and fit one continuous
path. When the descent predicts an earlier landing, the counter also
checks that the longer fit continues a regular sequence of six
alternating catches. Two separate positions at the same instant can
indicate two balls. The tracker normally keeps both reports unless
it sees the balls separate as described below.

In one simulated 60-throw cascade, the counter missed one catch and
counted another twice. Frame 674 confirmed both 20.9174 and 20.9428
seconds for the same flight. Paired mode now reports 59. The missed
catch remains.

In another cascade the short fit predicted the earlier landing.
Frame 350 confirmed both 10.1413 and 10.1620 seconds for one catch.
Paired mode now reports 53 catches instead of 54. It kept the fit
that includes the apex, which followed the ball more closely across
29 frames. The short fit was slightly closer to the scripted catch
time of 10.1500 seconds. All 53 distinct matches kept their trajectories
and confirmation times. Seven catches are still missing.

In a third simulation, the fit that saw the apex ended five frames
before the hand. A shorter fit included the two positions on either
side of the hand line. Both fits put the catch between those same
frames. Paired mode now keeps the observed crossing when the throws
follow a regular beat and every frame of the shared descent shows
one position consistent with both fits.

At frame 338 the count went up by one instead of two. That left 55
matches in 60 throws. All five misses remained. The retained estimate
of 9.6876 seconds was about 12 ms early and kept its confirmation
time. Before confirmation the preview could still show two pending
catches.

In a fourth simulation, two balls crossed. One rose away while the
other fell into the hand. The two fits took turns following the falling
ball. Paired mode now checks for one continuous descent that agrees
with both fits and follows the rising ball separately. It keeps both
reports if it loses sight of the other ball during this check.

At frame 554 the live count went up by one instead of two. The total
fell from 58 to 57, with all 57 matched catches and their times intact.
Three catches were still missing. The retained fit followed the ball
across 30 frames and placed the catch about 6 ms late. The shorter fit
was about 6 ms early. The preview could still briefly show two pending
catches. A hidden second arrival can be hard to distinguish from one
ball seen twice.

In a fifth simulation, neither fit reached the hand line. The two
estimates fell on either side of the last observed position. During
a regular cascade, paired mode now checks for one continuous descent
followed by a throw from the same hand. If a second ball was visible
earlier on the short fit's path, or the next launch is missing, it
keeps both estimates.

At frame 566 the counter credited one catch instead of two. It kept
the longer fit, which followed the ball more closely but put the
catch about 25 ms early. The discarded estimate was about 2 ms early.
All 57 matches kept their confirmation times. Three catches were
still missing and the preview could show two pending catches until
the next throw became clear.

In a sixth simulation, the shorter fit reached the hand while the
longer fit still put the ball just above it. A second ball crossed
the descent on its way to the other hand. Paired mode follows that
ball separately through every frame of the crossing and checks for
one rethrow at the original hand. Losing sight of either the crossing
ball or the release can leave both estimates in the count.

At frame 809 the counter credited one catch instead of two. All 59
matched catches kept their fits and confirmation times. The retained
estimate was 1 ms late and the discarded estimate was 17 ms early.
One catch was still missing. Both estimates could appear in the
preview before the rethrow became clear.

In another simulation, three late reports each joined one ball's rise
to a different ball's descent. The tracker had the right hand at about
the right time, but the wrong path. In paired mode it can now follow a
clear descent back through the crossing. It uses earlier confirmed
flights to guide the search, then fits the observed points again.
If two balls are too close to tell apart at the hand, it keeps the
original report.

The counter still showed 57 catches. Of those, 56 followed distinct
scripted flights, up from 53. All three corrections appeared at frame
938, the same time as before. Their estimates changed from 31–37 ms
early to 23–29 ms early. The reports still arrived about five to seven
seconds after the catches. That change left a duplicate at frame 755
and four missed catches.

At frame 755 two fits traded the same falling ball back and forth
after another ball rose past it. Paired mode now checks that both
centers are visible through the crossing and that only one path
continues down to the hand. It keeps the fit that includes the apex.
If the other ball disappears or a second arrival is visible, it can
still report both.

On seed `85701` the count fell from 57 to 56. On `85703` it fell
from 58 to 57 at frame 269. Each lost one duplicate. All 113 distinct
matches kept their trajectories and confirmation frames. The retained
estimates were 36 and 24 ms early. The discarded ones were closer in
time (17 ms early in both cases), but followed the scripted flights
less closely. Four and three catches respectively were still missing.

On two more simulated runs, a fit claimed both balls in the frame
where a descending ball crossed a throw. Paired mode checks the
alternating launches, traces the two balls on either side of that
frame and looks for a single return from the catching hand. On
`62814` the count fell from 57 to 56 at frame 701. On `62822` it
fell from 56 to 55 at frame 473. Each lost one duplicate. The 111
distinct matches kept their estimates and confirmation frames.
Four and five catches were still missing. A second arrival hidden
all the way to the hand can still look like a single catch.

To reproduce, replay detections from
`simulate_cascade(n_throws=60, noise=.008, seed=31092)` and repeat with
seeds `31138`, `41208`, `41216`, `51709`, `73916`, `85701`, `85703`,
`62814` and `62822`. Use `live --detections` with
`--catch-matching paired --catch-events` against a
1,800-frame, 640×480 video at 30 fps. The default `flight` mode still
reports duplicates. These simulations do not establish an
improvement on new jugglers.

### A crossing split between two fits

In a simulated cascade, a rising ball crossed a descending one. For
one frame the tracker assigned both centers to the incoming ball, one
to each of two fits. The fits kept trading the same descent. At frame
392 the optional live paired mode counted two catches, 13 ms apart.

The tracker now checks both paths through that frame. It can follow
one small wobble if the ball keeps descending over two frames. If the
last sighting is already below the hand, both predicted catches must
agree with the observed crossing between frames. A separate approach, a hidden
rethrow or a release away from the observed landing kept both reports
in the controls.

With 60 throws, noise 0.008 and seed 208007, the paired live replay
went from 59 to 58 catches. All 57 matched flights kept their original
fits and timing. Three misses and a different duplicate remained.
These results describe a simulation. The default mode did not change.

A crossing can also split a descent after the shorter fit has
already started. In this case, the experimental paired matcher checks
for both centers on each side of the crossing and a single return
from the same hand. If an earlier throw was seen only on the way up,
the catch rhythm must also agree.

With the same settings and seed 208016, the live replay went from 58
to 57 reports. Two fits counted throw 13 twice. Keeping just the
longer fit preserved all 53 matched catches and their confirmation frames, including
the estimate at 7.453 s for a 7.450 s landing. Seven misses and four
unsupported reports remained. An extra ball hidden until the landing
could look the same.

On the earlier landing in seed 208007, the short fit took both
centers at the crossing. The paired matcher can now follow the rise
and fall through that frame. It checks the rhythm of both throws
and catches and looks for a release from the same hand. The ball
can be visible on its next throw before the tracker can predict
where it will land.

This took the replay from 58 reports to 57. All 57 matched catches
kept their estimates and confirmation frames. Three catches were
still missing. For the 4.750 s landing, the longer fit gave 4.723 s.
The discarded copy was closer in time at 4.742 s, but it included a
point from the rising ball. A second incoming ball hidden behind the
first could still lose a catch. These results are from simulation
with experimental paired matching. Default matching is unchanged.

### One catch after two balls pass between frames

With `live --catch-matching paired`, a rising ball can come close
enough to a falling ball to make one landing look like two. When
the tracker can follow both centers through the crossing, it can
show a single pending catch. To count just one, it also checks the
confirmed throwing rhythm and looks for a release from the same hand.

On a simulated 60-throw cascade at 30 fps with noise 0.008 and seed
426212, the tally fell from 57 to 56. All 56 matched catches kept
their original times and paths. The 15.550 s landing kept the
15.546 s estimate at frame 512. Its duplicate disappeared from
42 preview frames. Four catches were still missing.

Across 12 simulations (seeds 426201–426212), this was the only
confirmed change. All 672 matched catches stayed in place. Seven
controls with two visible arrivals kept both catches.

Stopping one frame before confirmation used to turn one pending
catch into two on the final score. Paired mode now applies the same
crossing check to catches that become eligible when recording stops.
It still needs the throwing rhythm and the rethrow. At frame 511,
the final score fell from 35 to 34. All 34 matched catches kept
their paths and times. An earlier catch was still missing.

We stopped that same simulation at each frame from 480 through 512.
The duplicate appeared at 22 of the 33 stops, down from 32. At the
ten stops that improved (502–511), the longer fit kept its original
estimate. Earlier endings can leave too little of the rethrow in view.
All 11 reports on unfinished flights were unchanged. A completely
hidden second arrival can still go uncounted. These results cover
one simulated exercise. Default matching is unchanged.

### When the tracker starts a second path near the peak

In experimental `live --catch-matching paired`, one throw can look
like two catches if another ball crosses it on the way up. Paired
mode now checks for a continuous descent, a separate rising ball
and one rethrow from the receiving hand. Keep filming through the
rethrow. Stopping early can still leave both reports in the score.

In a simulated cascade (60 throws, 30 fps, noise 0.008, seed 831022),
the score fell from 58 to 57. All 57 matched catches kept their
original paths and times. Three were still missing. For the 20.050 s
catch, the longer path kept its 20.024 s estimate at frame 647.
The discarded estimate of 20.040 s was closer in time. Two pending
catches appeared for 30 frames instead of 42, so the preview can
still overcount before it corrects itself.

Across 24 simulations (seeds 831001–831024), duplicate reports fell
from three to two. All 1,341 matches and 10 unsupported reports were
unchanged. A second arrival hidden throughout the crossing could
still be missed. This result covers simulated throws in paired mode.
Default matching still counted this landing twice.

### When a crossing mixes two balls in one frame

A ball on the way up can pass close enough to a falling ball that
the tracker assigns both centers to the incoming paths. Experimental
`live --catch-matching paired` now checks the two balls on both sides
of that frame. It looks for a single approach to the hand, an observed
rethrow and the expected number of balls in view through the return.
The preview waits for another landing to earn its own hint before
removing the extra one.

In 24 more simulated cascades (60 throws each, 30 fps, noise 0.008,
seeds 831025–831048), two duplicate catches disappeared. All 1,336
matches kept their paths and confirmation times. There were still
104 misses and three reports without enough evidence to match.

| Seed | Reports before and after | Scripted catch | Kept estimate | Frames with two hints before and after |
| --- | --- | --- | --- | --- |
| 831038 | 54 → 53 | 18.250 s | 18.219 s | 42 → 24 |
| 831040 | 58 → 57 | 12.400 s | 12.379 s | 42 → 27 |

Both discarded estimates were closer in time. The retained estimates
followed the ball over more frames with smaller position errors.
The default still counted both landings twice. A fully hidden second
arrival can still go undetected. These simulations establish no gain
on a new camera or performer.

### When the longer fit reaches the hand too soon

In experimental `paired` mode, a ball can switch between two fitted
paths several times on the way down. The longer fit can put it below
the hand while the camera still shows it just above. The tracker now
checks for an uninterrupted path, follows the other ball through the
crossing and waits for the next ball headed to that hand to land.
It also checks for a single throw back from the hand. If that evidence
agrees, it keeps the catch from the longer fit.

In 24 simulated cascades (60 throws each, 30 fps, noise 0.008,
seeds 831049–831072), one duplicate disappeared. All 1,348 matches
kept their trajectories, estimates and confirmation frames. There
were still 92 misses and three unsupported reports. A further 24
simulations (seeds 831073–831096) were unchanged, including one
duplicate in 831078.

In seed 831070 the counter went from 53 to 52 and the extra preview
lasted 24 frames instead of 42. Both estimates referred to the same
15.550 s landing. The retained path was closer to the scripted flight
(1.7 vs 3.6 pixels median error), but its time was 34 ms early.
The discarded estimate was only 6 ms early. The default still counts
both. No counts changed on 22 familiar recordings in either mode.

### A hand dips before the next throw

In experimental paired mode a single catch could count twice when the
juggler lowered the hand before throwing again. The first point on the
way back up was too far from the last point on the way down. When the
two fits share one continuous descent, the tracker now checks where the
next throw actually crosses hand height. It also has to follow the
opposing ball through the crossing and the following ball to its own
landing. A visible fall or a second arrival can block the correction.

On 24 simulated cascades at 30 fps (seeds 831073–831096, 60 throws
each, position noise 0.008), one duplicate fell to zero. The 1,347
matched reports kept their paths, times and confirmation frames.
There were still 93 misses and one unsupported report.

In seed 831078, [the 15.550 s landing](../tests/test_realtime_flight.py)
now brings the final count to 58 instead of 59. The longer fit stayed
closer to the scripted path, with a median error of 2.4 versus 5.0
pixels at 640 × 480. Its time was 20 ms early. The discarded estimate
was 11 ms early. The extra preview lasted 30 frames instead of 42.
Only the pending count fell when that hint cleared. Stopping at frame
495 still counted twice. The default and 22 familiar recordings in both
modes were unchanged. A further 24 simulations (831097–831120)
already had zero duplicates. The same 108 misses and two reports
without a matching trajectory remained.

Stopping the 831078 replay early exposed another double count.
The previous catch was still pending, so the gap between confirmed
catches looked twice as long as usual. Paired mode now uses that beat
when it has seen the throw and observed the ball cross hand height.
It still needs to follow the next ball to its own landing.

On the same simulated take, stopping at any frame from 494 through
499 now counts the 15.550 s catch once. At frame 498 the total fell
from 34 to 33. All 33 matched catches kept their paths and times.
The duplicate had masked a miss at 3.850 s, so the old total happened
to equal the 34 scripted catches. The extra preview cleared six frames
earlier (200 ms), just as the next preview appeared. Stops through
frame 493 can still count twice.

In 24 more simulated stops (seeds 901401–901424, end frames 494–499
in rotation), both versions matched 744 of 816 catches, with two
duplicates and one unsupported report. The default mode is unchanged.

The original 48 full cascades exposed a different problem on the first catch.
On seeds `831082` and `831119`, the saved path started with the second
ball going up and finished with the first ball coming down. The counter
still ticked once. In paired mode the tracker now checks the launches
it has already confirmed. If both balls stay visible through the
crossing and the descent reaches the hand alone, it can use the first
throw's path for that catch.

Across those 48 simulated cascades, 2,681 of 2,880 scripted catches
matched a reported flight, up from 2,679. The two estimates went from
25 and 29 ms early to 21 ms early each. The reports still arrived on
frames 95 and 98, about 1.6 and 1.7 seconds after contact. All other
reports and the displayed counts stayed the same. The default mode
kept both errors. No change appeared on the 22 familiar recordings
in either mode.

### When a rising ball contributes one point to a catch

One frame can put a rising ball on the fitted path of a falling
ball. The experimental live paired matcher checks both balls for
two steps on each side of that frame. The rise must pass above the
descent. The two incoming fits must keep switching along one
uninterrupted approach and predict the catch in the same interval
at the hand. A gap in the rise or a continuation below the hand
leaves both reports in place.

In a 60-throw simulation (seed 901411, 30 fps, noise 0.008), the
counter used to add two catches at frame 350. It now adds one.
The final total fell from 56 to 55. All 55 matched flights kept their
paths and confirmation times. Five catches were still missing.
The extra hint disappeared from all 33 frames that showed it.

For the 10.150 s catch, the retained fit had a median position error
of 1.1 pixels over 28 frames at 640 × 480. The discarded fit had
4.9 pixels over 12 frames. The retained estimate was 28 ms early,
compared with 18 ms early for the discarded estimate.

The same correction removed one of the two duplicates in the 24
early stops above (seeds 901401–901424). The other, in 901418,
remained. A further 24 full simulations (916525–916548) kept
1,326 of 1,440 matches, two duplicates and six unsupported
reports. The default matcher and both modes on 22 familiar
recordings were unchanged. These tests used supplied detections.
Accuracy on new jugglers remains unmeasured.

### When two catches go missing while juggling continues

The same simulated run, `901411`, briefly showed a pending catch at
11.04 s. By frame 338 the estimate was gone. The next catch never
appeared. Experimental `live --catch-matching paired` now checks the
gap when the next ordinary catch confirms. This works with the
preview on or off.

The tracker must have seen the first ball reach the hand. It then
relinks unused centers between two confirmed catches in the same run.
Each missing flight needs its own path through the apex, a descent
ending at the hand and a separate rethrow. A further center below the
hand can veto the whole recovery, even when it falls outside the fit.
A previously confirmed throw keeps its ordinary matching path.

On frame 404 the counter added the two missing catches together with
the next one. The estimates were 11 and 5 ms early, confirmed 2.42 and
1.97 s after the scripted arrivals. The full run went from 55 to 57
matches out of 60. Stopping at frame 498 gave 34 of 34, up from 32.
All earlier matches kept their fits, times and confirmation frames.

Across 48 other simulated cascades (`916501`–`916548`), matches rose
from 2,644 to 2,646 of 2,880. Two duplicates and 21 unsupported reports
remained. In 24 further simulations after the change was fixed
(`929001`–`929024`), both versions matched 1,333 of 1,440 with two
duplicates and three unsupported reports. In two variations of
`916524` with one visible deflection and a spare, the ordinary matcher
still credited the slipped ball. The default mode and the 22 familiar
recordings were unchanged. These gains used simulated detections.
Performance on new jugglers remains unmeasured.

### When the tracker sees the throw but loses the last few frames

In the same simulated cascade (`901411`), the tracker confirmed a
throw and stopped following it six frames short of the hand. The
ball was still visible. Experimental `live --catch-matching paired`
can now follow that throw through a single missing beat. It requires
one unused center in each remaining frame, a finish just above the
hand and a separate rethrow. A reversal or evidence that the ball
kept falling can veto the catch.

Matches rose from 57 to 58 of 60. The estimated catch at 19.144 s was
6 ms early. The counter updated 2.02 s after the catch, on frame 635
with the following confirmation. All 57 previous matches kept their
paths, times and confirmation frames. Throws 42 and 47 (counting from
zero) still went uncredited. Starting the replay at frame 500 also
left the new catch uncredited.

Across 48 other simulated cascades (`916501`–`916548`), matches rose
from 2,646 to 2,647 of 2,880. Two duplicate and 21 unsupported reports
remained. Across 24 simulations run after the final change was fixed
(`982601`–`982624`), both versions matched 1,357 of 1,440 with two
duplicates and seven unsupported reports. The 15 simulated losses and
withdrawals added no credit for the missing ball. The default mode
and both modes on 22 familiar recordings were unchanged. These tests
used supplied detections. Gains on new jugglers remain unmeasured.

### When a catch falls between frames

In simulated cascade `831113`, two balls passed each other near the
end of the run. The last visible center of the incoming ball was just
above the estimated hand height. The live counter recorded a catch,
but its saved path followed the other ball on the way up.

Experimental `live --catch-matching paired` now checks whether the
incoming path reaches the hand by the next frame. It needs a separate
confirmed flight for the rising ball, two consecutive observations of
the descent near the hand and a clear view of the other ball in the
next frame. If a ball continues below the hand, the tracker keeps the
original decision.

On [that crossing](../tests/test_realtime_flight.py), the recovered
path followed the incoming ball alone. The median position error was
1.6 pixels over 30 frames at 640 × 480. The estimated time went from
25 to 16 ms early. Confirmation still came 6.52 s after the catch.
All 56 reports now match a scripted flight, up from 55. Four of the
60 catches remain missing. Across the same 48 runs above,
matches rose from 2,681 to 2,682 of 2,880.

Across 307 earlier simulations, five reports gained a matching
trajectory. Three came from timing shifts of the same run. No existing
match moved, and the displayed counts stayed the same. After freezing
the change, 24 more simulations kept the same 1,321 matches out of
1,440. All 22 familiar recordings were unchanged. These tests establish
a correction to the saved path on specific simulated crossings. The
default mode still has the original error.

### Stopping just after a crossing

In experimental paired mode, the final count can now include catches
that disappeared when the tracker mixed up balls at a crossing. When
you end the recording, it checks whether two parts of the same cascade
fit together. Each missing catch needs its own observed flight and a
separate throw back up from the receiving hand. The tracker leaves the
gap alone if it sees motion below the hands or cannot account for every
beat. A low detection from an unrelated object can also block recovery.

In the [simulation above](../tests/test_realtime_flight.py), stopping
on the first frame after the last catch gave 58 matches out of 60,
up from 55. All 55 original reports kept their trajectories and times.
The three new estimates were 2 to 20 ms early. Those catches appear in
the final count only. The 6.52 s delay during longer recordings remains.

On 24 more simulated stops tested after freezing the change, one went
from 51 to 54 matches. The other 23 were unchanged. Across the 24,
matches rose from 1,334 to 1,337 of 1,440. Two unsupported reports
remained. These results apply to simulated three-ball cascades.
The default matcher and the 22 familiar recordings were unchanged.

If you wait before stopping the camera, earlier throws can slide out
of the analysis window. Paired mode can now use confirmed flights
from the same streak to check for consistent flight shapes and heights.
In the first simulation, waiting 1.2 seconds after the last detection
used to reduce the count to 55. The final count now stays at 58,
with the original 55 reports unchanged.

The exact stop time still matters. Across 76 consecutive stop frames
on that same take, 45 gave 58 matches, up from 33. The remaining 31
gave 55. All 24 additional simulated takes tested after this change
gave the same results as before, including three duplicate reports.
This check runs only when you stop while the streak is still open.

### When two different colors land close together

If the last throw of a streak disappears into a neighboring flight, try
`juggletrack live practice.mp4 --catch-matching paired --catch-events --out review`.
Use a video where both props are easy to see and keep filming for a few
seconds after the catch. This experiment starts with `carry` and checks
for [short falls after contact](research-plan.md#a-short-fall-after-contact-133)
just as `persistent` does. At normal streak closure it can add one landing
if the video shows two different colors rising together, then the last prop
changing direction in the hand.
The catch record identifies that evidence as `paired_landing`. The estimate
is still a hand-line crossing. The color check alone leaves throws, drop
decisions and run boundaries unchanged.

The video decides only when the two flights are less than 1.5 ball widths
apart or have no boxes. Flights that are farther apart
[count as two balls](parameter-tuning.md#two-balls-thrown-at-the-same-time)
from the boxes alone, in every catch mode. The record then does not name
`paired_landing`.

In 12 scripted 24 and 25 fps clips with known fourth catches, the count
went from 2 to 8 correct fourths. The six additions were estimated 28–33 ms
early and appeared 1.90–2.03 s after contact. All 80 earlier confirmations
kept their fits and timing. There were no extras on 12 negative clips and
no additions on two hidden endings. The check missed both occluded
receptions and both low saves. In 30 further clips with
a delayed start or earlier throws, every result stayed the same, including
ten false confirmations on cold starts.

On four longer positive replays, the earlier matcher reported the last
landing about 9.4 seconds into the video, after the streak had closed.
Paired issued it at closure around 4.8 seconds and counted it once.
The subsequent streak retained its catches. Two additional scenes
showed the ball reversing sideways before it fell. Following that motion
beyond the initial turn avoided giving credit for either deflection.
That holds when the ball boxes are at least 0.03 of the picture wide, which
puts the two flights 1.4 widths apart. With boxes of 0.022 or less, the last
flight counts without the video, and so does a deflection.

These are rendered scenes with scripted detections. There is no measured
gain on new jugglers. The option needs matching source frames even when
replaying saved detections. A legacy replay can be unbound, so check that
the video and detections belong together. The rolling hue maps take up to
32 MiB. Busy backgrounds, color changes, high frame rates that exhaust the
history and footage that ends before the streak closes can prevent recovery.
The default remains `flight`.

### When a missed catch falls through the bottom of the picture

With a steady camera and a distinct ball color, `live --catch-matching paired`
can withhold a catch if the ball glances off the hand and falls out of view.
The color must stay visible along a single falling path to the bottom edge
and stay out through confirmation. A moving hand, a second patch of the same
color or a ball coming back into view can rule out the correction. A save
below the camera or a hidden exchange of identical balls can still fool it.

In a simulated 30 fps video this removed one false catch, from 56 to 55.
With identical detections and a different ball falling while the juggler
held the first, all 56 remained. The next ten catches after pickup kept
their estimates and confirmation times.

In 24 more simulations at 24–60 fps, all ten false credits remained. In a
follow-up at 30 fps, false credits fell from 20 to 17 in 32 simulations.
Matched controls kept all 30 credited holds and still missed 26. These
tests used rendered video with supplied detections. The change adds no
drop, leaves the default `flight` mode alone and needs testing on jugglers.

The detector can lose the ball just above the hand. Paired mode now
checks the video through that gap when the fit already shows a descent
and ends less than 0.15 seconds before the crossing at default settings.
The color must remain visible in every frame through the exit. A faint
hand moving with the ball can also keep a low catch from being erased.

On the same 24 and 32 simulated misses above, false credits fell from
10 to 3 and from 17 to 5. On 24 additional simulated misses at 24–60 fps
they fell from 12 to 7. Across the 80 matched saves, all 42 previously
credited catches remained and 38 were still missed. The 24 corrected paths
showed no switches over 406 visible positions. Decisions came 1.52–1.57
seconds after contact. One pickup replay kept all ten subsequent catches
at their original times. These simulations reuse the same throw geometry
and supplied boxes. They give no estimate of accuracy on new jugglers.

One noisy detection just before the hand can break the color trace
even when the ball is visible all the way to the bottom. Paired mode
now checks whether the same patch of color contains the measured center
and reaches the fitted path within the usual tolerance. It can do this
once, between two frames whose centers already agree with the fit.
Seeing the same color at the bottom alone is insufficient. A spare ball
can leave a similar patch while the juggler keeps the incoming ball.

On the same 80 simulated misses, false credits fell from 15 to 10.
All five corrections came from the 30 fps set of 32. On 36 additional
simulations at 24, 30 and 60 fps, false credits fell from five to three.
Both corrections came at 60 fps. Across both sets, all 63 previously
credited holds remained and 53 still went uncounted. The seven corrected
paths had no identity switches across 132 visible positions. Decisions
came 1.52–1.53 seconds after contact.

In five replays with a pickup, the next ten catches kept their original
times. Immediate rethrows and low returns kept their credits. The default
matcher and drop scores stayed the same. These tests used rendered video
and supplied boxes. The 22 familiar recordings showed no change.

Sometimes a ball reaches the bottom edge in one frame and a small part
remains visible in the next. Paired mode can follow that last patch when
it shrinks along the predicted path. If it sees hand motion near the edge as
the ball disappears, the tracker keeps the catch. Watching only the
remaining color lost a simulated low save when a hand covered the ball.

In a [50 fps simulation](../tests/test_paired_landing.py), the false
catch disappeared and the count went from 16 to 15. A hold with a
falling spare and identical detections kept all 16. The next ten catches
after a pickup kept their estimates and confirmation times.

Across the 116 simulated losses above, false credits fell from 13 to 12.
On 48 more they fell from eight to seven. On another 36 tested after
freezing the hand check, they fell from 11 to 10. All three corrections
were at 50 fps and came 1.53 seconds after contact. The tracker kept
the 99 holds it already credited across the 200 matched controls and
still missed 101. Drop reports and the 22 familiar recordings stayed
unchanged. These are variations of one scripted throw with supplied
detections. We have no evidence of a gain on new jugglers.

A second ball rising past a slip can look like a moving hand. In
`live --catch-matching paired`, the tracker can now follow that second
color separately. It must stay clear of the falling ball and keep rising
until the falling ball reaches the bottom edge. A brief upward movement
wasn't enough. It cost a simulated catch when a colored fingertip pulled
back while the hand carried the ball out of view.

In the [50 fps example](../tests/test_paired_landing.py), the count went
from 16 to 15. The next ten catches after a pickup kept their times.
On 16 rendered close passes with supplied boxes, false credits fell from
five to two. On 16 more after freezing the change, they fell from four
to three. The tracker kept all nine matched holds it had counted across
both sets and still missed the other 23. A three-frame obstruction still
hid a slip. The earlier 200 pairs, the 22 familiar recordings and the
default matcher showed no change. We haven't verified a gain on new
jugglers.

A ball that glances off a hand between frames can change direction
before the next picture. Extrapolating its fall back to hand height
can make it look like a different ball. In paired mode the two paths
can also meet on the first picture at or below hand height. The incoming
fit must use a detection inside the one visible patch of the right color.
Both fits, the detection and the patch center must agree within the usual
distance limit. Even a thin moving finger beside the ball can rule out
this extra check. The ball must still fall out of view and stay out.

In [a simulated restart](../tests/test_paired_landing.py) at 30 fps,
one of three glances had earned a catch. None did after this change.
All three matched saves kept their catches. The corrected streak went
from 14 to 13. The extra catch would have appeared 1.57 seconds after
contact. In a longer version the ten catches after pickup kept their
estimates and confirmation frames.

These are variations of one throw. An earlier point from another
ball still appears in the incoming fit. With the full lead-in, both versions
missed all three saves. On twelve more simulated pairs both credited
three slips and nine saves. The default matcher is unchanged. We have
no evidence of a gain on new performers.

### When the ball falls out of the side of the picture

A throw can look complete to the detector even as the juggler watches the
ball fall past the hand. Try `live --catch-matching paired` with a fixed
camera and a dark ball against a lighter background. Keep filming after
the miss. The preview can show a pending catch until confirmation.

The experimental matcher looks for a moving patch on the incoming flight,
then follows it frame by frame. The ball must keep falling under the fitted
gravity, travel well below the hand and reach the side of the picture.
The hand and edge must clear and the scene must stay steady. This can
prevent a false catch. It doesn't add a drop or end a streak.

On six simulated misses with a narrow view, the tracker reported 13
catches instead of 14 each time. All 78 other reports kept their fits,
estimates and confirmation times. These were mirrored views and frame
rates of one throw. All 30 secured controls kept their catches, including
low saves, immediate rethrows and a spare ball below the hand.

The same misses still counted in the wider view. So did six steeper
falls in the narrow view. A hidden exchange of two identical balls
can still fool this check.

### When a ball glances off the hand

A deflected ball can leave the camera's view between frames. Even when
its predicted center is outside, the last visible part can reach the
edge. Paired mode now checks for that contact. If the strongest edges
move with the juggler, the tracker can use faint detail spread across
all four corners to verify that the camera stayed still. It also checks
for the ball coming back up from the edge in a last-second save.

On a simulated throw with three deflections, two directions and three
frame rates, false catch credits fell from 18 to 12. Only the deflection
that kept most of its downward speed improved. In those six replays the
count went from 14 to 13. The other 78 reports kept their trajectories
and times. All 36 immediate rethrows and low saves kept their catches.
These are variations of one throw with scripted detections.

A brush against the hand can slow the ball's descent and send it
sideways faster. Paired mode now checks whether the ball still falls
under the same gravity after contact. The path must fit a fall better
than a steady carry. If the tracker sees two plausible paths, it keeps
the catch.

On the same simulations, false credits fell from 12 to six. The middle
deflection no longer earns a catch in either direction at 24, 30 or
60 fps. Each replay kept its other 13 catches at the same times. All 36
rethrows and low saves still counted. The slowest deflection left the
picture before the ball fell far enough below the hand. It still earned
a catch.

A second ball near the edge can look like the first ball returning.
If it only brushes the cleared strip at the end of the check, paired
mode traces it back through the video. It needs three frames showing
both balls separately before it will withhold the catch. A gap in the
second path, two plausible matches or a possible quick save leaves
the catch in place.

In one simulated 30 fps miss beside a spare, the count fell from 14 to
13. The other catches kept their exact trajectories and confirmation
times. All six scripted saves in the same test kept their catches,
including a save while the other ball left the picture. These tests
do not establish how often two similar balls can be distinguished
in real practice.

The spare can also hide detail in the corner before the first three
shared sightings. Paired mode can now use the earlier view of that
corner if the other three stay fixed. When a sliver of the falling
ball remains, it must shrink and keep moving down and out. In these
new cases even a faint change where the ball disappeared can indicate
a hand covering it. The tracker checks for that and for a later return
at the border before withholding the catch.

Across two backgrounds and both directions, the same simulated miss
earned 23 false catches in 24 replays before this change and eight
afterward. The remaining errors were at 24 and 25 fps, where the
tracker could not rule out a save or follow the spare reliably.
All 72 simulated saves and rethrows kept their catches. These are
different views of one exercise. A catch entirely outside the frame
can still look like a miss.

At 24 fps, the slipping ball can disappear between two frames while
the spare is still falling. The experimental paired matcher now
checks whether the last visible edge of the slipping ball was moving
fast enough to clear the picture. It follows the spare until it can
leave through the bottom. A ball that comes back higher up the side,
even between two views of the border, can still be a save.

Replaying the same 24 views reduced false credits from eight to four.
All four corrections were at 24 fps. At 25 fps the remaining ball was
close enough to be the original coming back, so the tracker kept the
catch. All 72 saves and rethrows kept their confirmation times.
These are simulated results. Default matching is unchanged.

A brush against the hand can slow a falling ball. Its original path
can point below the picture while the ball is still visible at the
side. Paired mode follows the slower fall to the edge. It checks a
wider strip for a hand or a quick return before withholding the catch.
If another sliver appears, it must shrink and keep falling along the
same path.

In 72 simulated slips at 25 fps, false credits fell from 67 to 59.
All eight corrections came in views without a nearby spare. In those
views the count went from 14 to 13 and the other catches kept their
times. The tracker still credited all 36 slips beside a spare. These
are variations of one exercise, with no measured gain on real footage.

Keep recording after a miss. In the corrected replays, the tracker
would have credited the miss 1.52 to 1.61 seconds after contact. A shorter
clip, a slower descent or a wall without visible detail can leave the
outcome uncertain. The check withholds a catch without declaring a drop.
Paired mode uses up to 32 MiB for contrast alongside its 32 MiB of hue
maps. At high frame rates the contact can age out before confirmation.
There is no accuracy estimate for new jugglers. The default stays `flight`.

### When a save comes back into view higher up

A low save can take the ball past the edge of the picture. Sometimes
the juggler brings it back above the spot where it disappeared. The
experimental paired mode used to see an empty strip there and remove
the catch.

It now looks for a ball entering from the same edge between the exit
and hand height. The ball must move up and in. The tracker follows
nearby balls from hand height so a spare that turns around or briefly
disappears cannot by itself establish a return.

In a separate simulation at 24 and 25 fps, paired mode kept four of
eight high saves, up from zero. Both directions improved at one
camera phase. At the other phase a nearby ball could explain the
return. All eight saves hidden by a pale hand still went uncounted.
The other 16 visible saves kept their catches. All 88 scripted losses
remained uncredited, including cases with another ball moving near
the edge. These are camera views of scripted paths. A return from
outside the picture cannot prove which ball came back.

## Accounting for catches confirmed during a break

On the same outdoor replay used for the correction test below, the first
streak closed at three. A fourth confirmation arrived 63 frames later,
before the next streak began. After two streaks, the live window showed
three and five in history and nine in the automatic total.

The window now shows one other catch during the break. The displayed
breakdown accounted for the automatic total on all 60 affected idle
frames, up from zero on the previous version. This was one replay with
a simulated window. The tracker still reports the same nine events.
A later change, described next, gives such a catch to its streak.

## Giving a late catch to its own streak

A catch can be confirmed after its streak closed. The saved streak then
missed it, although the session total was right. A start could also lie
seconds too early. A fit that saw only the fall places the throw before the
ball was in view, and the window can still hold throws of the last streak.

We replayed 63 saved recordings with the default counter on the recorded
clock and gave each confirmed event to a streak by its own time. Before, 76
of 102 streaks held exactly their own catches, and 21 of 2,824 catches were
in no streak. Eighteen streaks started before the first detection and 15
inside the streak before them. Now all 102 streaks hold their own catches
and drops, and no start has either fault. Two catches are in no streak. They
are lone tosses before a streak. Session totals, event times and confirmation
times did not change.

That count uses each streak's own start, so it cannot show a wrong start. We
also compared the streaks with the runs found in the whole recording. On the
same 84 runs, the first streak now starts 0.53 seconds from the run at the
median, from 0.59, and 1.42 on average, from 1.71. Where one streak matches one
run, 21 of 64 hold the same number of catches, from 18 of 63. Most others hold
more, because live mode confirms catches that the whole-recording analysis
leaves out.

A number in `history` can now rise after its streak closed, during a break or
while the next streak runs. On nine labelled phone recordings the first saved
streak of a run still starts about 0.6 s from the true first throw at the
median, because the tracker misses early flights. A start can also be a few
tenths of a second later than before when the first ball was seen late in its
flight. The tracker finds no more catches than it did.

## Keeping the last and best run when practice stops

A scripted two-run replay with a three-second break previously saved only
the session totals. It now keeps both ten-catch streaks, including the one
still active when the video ended. With a one-second break the tracker
still treated the same attempts as a single twenty-catch streak.

On the familiar long cascade, the recorded-clock live replay kept nine
primary streaks. The last had 21 catches and the best had 49. All 208
automatic confirmations kept their fitted paths and issue times. A
half-rate phone replay had 12 confirmations, but only six belonged to
streaks at close. These checks measure what the tracker retains. They
do not establish the true streak lengths.

## Correcting a streak after a slip

The `-` key lowers the practice total but leaves an inflated streak in
history. Pressing `s` during a break now also lowers the last completed
primary streak in the practice score. It leaves the automatic record intact.

We replayed two familiar phone recordings with scripted keys. On the outdoor
take, the first practice streak changed from three to two. The next streak
started at zero and finished at six. A later confirmation outside the first
streak stayed separate. On the other take, the final practice streak changed
from three to two at both the original rate and one half-rate sampling phase.
The half-rate practice best fell from three to two. At full rate an earlier
best of four stood.

Across those three replays, all 1,140 frames kept the same automatic counts
and history. All 34 confirmations kept their trajectories and issue times.
Undo restored the unedited score. A correction changes a count without
identifying which ball slipped. These tests exercise a manual control on
one person's recordings. Automatic slip recognition remains unresolved.

## Correcting a practice total between runs

On one familiar outdoor phone replay, the tracker credited a dropped ball
as the third catch. With the live window focused, pressing `-` during the
first break changed the displayed practice score from three to two.
The next streak began at zero. The saved practice total ended at eight,
alongside all nine automatic confirmations. Pressing `u` in a separate
replay restored the original total and left no adjustment in the file.

The test used scripted keys and the same saved detections on both versions.
The previous version ignored the key. All 353 frames retained the same
automatic counts and run history, and every confirmation kept its fit and
issue time. This changes the session score only. The tracker still credits
the dropped ball, and a subtraction does not identify an individual event.

## Correcting a false drop between runs

During a break, press `d` once for each extra drop. The practice score
updates on the next frame. Press `u` to undo the last edit. The automatic
total and drop timeline stay intact.

In 80 simulated live replays, the second set of throws started higher
in the picture. The counter reported 136 drops for 80 scripted losses.
Previously, 38 of 80 sessions ended with the right total. The live window
ignored `d`. With the shortcut, scripted keys corrected 28 sessions with
one press and 14 with two. The other 38 needed no edit. Both versions
issued the same 560 catch confirmations with the same fits and timing.

The script knew which drops were false. This measures how much work
it takes to correct a known error. Automatic drop detection is unchanged.
A drop that first appears when the session ends cannot be corrected
during that session.

## Counting a fitted flight once when the hand line moves

In the default live counter, a change in the estimated hand height can
move the estimated catch time by more than the 150 ms matching tolerance.
The same fitted flight could then add a second catch to the streak. The
counter now remembers the observed time span and all five coefficients
of a confirmed flight. If exactly that fit returns in a later update, it
keeps the first confirmation. Distinct fits in the same update still count
separately. Persistent matching is unchanged.

On one familiar phone recording at 1,280 pixels, the live total fell from
16 to 14. Updates at frames 254 and 320 had repeated the flights already
reported at frames 98 and 245. The remaining reports retained their exact
paths, catch estimates and issue times. The previously reviewed slip at
the end still received a catch. Eliminating repeated fits does not verify
the physical outcome of every flight. The historical totals below describe
the versions tested at the time.

## Recovering a take after a camera reader error

The [webcam recorder](../README.md#record-a-practice-take) recovered both
playable files in two simulated reader failures. The default command left
both as partial files without receipts. With `--recover-reader-error`,
the three-second take kept all 90 frames. A single reconnect recorded
the remaining 60 frames on a separate clock. The five-second take kept
all 150 frames without reopening the camera.

Across those files and two clean-reader controls, all 536 decoded frames
and their presentation times matched the original outputs. The control
with a timestamp gap still reported it. The tests used recorded synthetic
inputs and real FFmpeg encoding. Physical webcam behavior remains untested.

## Timing repeated drop signals

On ten synthetic replays, six reviewed loss trials contained nine provisional
episode starts. The earlier JSON summarized the first start in each trial.
The detailed review now shows the delay range for each of the nine starts
in both the terminal and JSON. All nine ranges matched the source timestamps.
In one replay that started just before the loss, the first diagnostic was
33–133 ms early. Three later diagnostics arrived after the onset bracket.
The third diagnostic contradicted the marked trajectory.

The matched recovery controls also triggered diagnostics at both tested
cadences. Intentional stops and the quiet cascade produced none. These
diagnostics remain separate from live counter changes. The trials test
the review workflow and provide no evidence of earlier warnings on people.

[Review the timing of each issue](drop-audit.md#measure-when-a-signal-reached-the-live-tracker)

## Timing after a correction

On the same phone replay described below, the [ledger comparison](benchmarking.md#compare-saved-live-catch-ledgers)
now shows the change in estimated catch time alongside the change in
confirmation time for all nine retained fits. The first estimate moved
48 ms later while the live counter updated 252 ms earlier. Two added
reports remained unpaired. The previous comparison listed issue times
but omitted catch estimates.

Across 20 saved replay configurations, 529 of 533 confirmations had
a unique matching fit. Four shared repeated geometry in one familiar
phone recording. The report now compares their estimates at the four
distinct counter updates without requiring a manual lookup. All four
estimates were unchanged. The repeated fits remain ambiguous as physical
catches. A constructed variable-rate
case also covered a refit, simultaneous confirmations and a finalization.
These checks measure what a reviewer can recover from the report. The
tracker and its catch decisions are unchanged.

## Reviewing corrected detections

On one familiar 683-frame phone recording, a reviewer added 12 ball
positions to investigate a restart. Saving those edits also changed the
order of existing proposals on 107 other frames. The previous warning
scorer rejected the edited stream. The [assisted comparison](drop-audit.md#score-a-replay-after-correcting-detections)
now records all 119 changed frames and distinguishes the 107 order-only
changes. The original detector score remained byte-identical.

Both builds reported the same nine catches on the original stream and
the same eleven on the edited stream, including fits and confirmation
times. The edits themselves shifted other reported catches. This test
measures the ability to audit a correction. It provides no evidence of
better automatic counting or advance warnings.

## False detections on frames with no visible juggling balls

Two independent source-only reviewers examined 33 frames sampled across three
familiar recordings. They identified at least one ball on every frame. Six
additional frames at the start and end of another phone take also contained
balls, including one resting in the grass after the juggling stopped. The
false-detections-per-empty-frame rate was undefined on all four recordings.

In a separate 11-frame sample of tethered poi practice, both reviewers
confirmed seven frames contained no visible toss-juggling ball. Four frames
with unresolved hand visibility stayed outside that denominator.

| Detector at 640 pixels | Confirmed empty frames with a proposal | False proposals | False proposals per confirmed empty frame |
| --- | ---: | ---: | ---: |
| Shipped | 1/7 | 1 | 0.14 |
| Real-only checkpoint | 0/7 | 0 | 0.00 |
| Synthetic-hand checkpoint | 1/7 | 2 | 0.29 |

Both positive results came from the same frame. On the original 33-frame
sample, the shipped detector matched 21 of 46 held centers, the real-only
checkpoint matched 18, and the synthetic-hand checkpoint matched three.
These are sparse development-frame measurements. Continuous idle time and
false catch events require their own reviewed exposure.
The reviewed detection report now prints the affected-frame count alongside
the total proposals and rate. [Scoring reviewed frames](benchmarking.md#reviewed-frames-from-practice-recordings)

## Comparing two review windows on the same recording

On one familiar 753-frame phone recording, running 4-second and 12-second
pattern reviews separately took 47.6 seconds per pair. Repeating
`--window-seconds` in a single command took 23.7 seconds. These are the
medians of two warm, serial comparisons on the same machine, with execution
order reversed for the second pair. The batch verified the complete source
clock once and returned identical per-width reports for all 72 gallery frames.

On a 500-frame constructed variable-frame-rate recording, the two widths
assigned different categories to 182 gallery frames. Each batch entry
reproduced its corresponding standalone report, including source timestamps
and input hashes. These measurements cover review latency and report parity.
[Compare reviewed frames at multiple window widths](pattern-recognition.md#compare-reviewed-frames-with-fixed-window-verdicts)

## High and low directions in the live preview

On simulated 30 fps detections, we switched from regular throws to high
throws with lower returns in the opposite direction. We ran each switch
through `live --detections` twice, once with its full history and once
starting at the switch. We measured time from the switch to the start of
the first half second of uninterrupted correct screen directions.

| Simulated switch | Full history | Fresh start |
| --- | ---: | ---: |
| High right | 2.73 s | 2.67 s |
| Faster high left | 2.57 s | 2.57 s |
| High right followed by a pickup | 2.67 s | 2.67 s |

The default preview had no direction cue. With `--pattern-motion` the cue
appeared in all six playbacks, always inside the switch windows with the
expected directions. Each fresh start had a brief gap after the first
sustained label. There was no cue on a single high correction, moving idle
hands or the return to regular throws. In a separate short exchange before
a pickup, the cue appeared for only 0.20 s and missed the half-second goal.
Carried returns also triggered it.

Catch confirmations, issue times and drop histories matched with the
option on and off across 27 simulated playbacks. These are controlled
checks of the display. They do not establish recognition accuracy on
new performers.

### Earlier live feedback during a short exchange

We repeated the same switches with `live --pattern-motion` enabled in
both versions. Once the second low return has crossed, the preview can
use a high throw that is still in progress. On the short exchange before
the pickup, the cue started at 2.87 s instead of 3.17 s. It still ended
at 3.37 s. That gave the juggler half a second to read it, up from 0.20 s.

| Simulated switch | Full history | Fresh start |
| --- | ---: | ---: |
| High right | 2.43 s | 2.47 s |
| Faster high left | 2.27 s | 2.37 s |
| High right followed by a pickup | 2.37 s | 2.47 s |

The table uses the same half-second criterion as above. The three
fresh starts still blinked later. In three abrupt stops with a moving
hand, the early cue cleared on the first frame without the high ball.
The display can also come on earlier for a carried return. These
simulations measure when the directions appear on screen. They cannot
establish accuracy on a new performer.

### Pausing after a completed exchange

We replayed six scripted interruptions at 30 fps in both directions,
with and without a preceding cascade. The live directions used to stay
on screen for five frames after the last throw disappeared. Checking
for two frames with no ball clearly above the hands cut that to one
frame in 18 of the 24 replays.

Checking for a raised hold after the high ball vanishes helped in four
more replays. The old direction cleared after one frame instead of five
on fresh starts with either raised hands or a carried return. Across
the 24 stops, stale frames fell from 48 to 32. In two replays with a
preceding cascade the hands moved far apart and the cue still lasted
five frames.

All 260 catch confirmations kept their original times. The six switch
times above were unchanged. The optional preview also kept the same
directions through 18 simulated two-frame gaps in the high throws
during ongoing motion. A slow return can still resemble a hold. These
tests do not establish how well the cue works on a new performer.

### A spare held near the last throw

In a separate simulation at 30 fps, the directions cleared after two
empty frames. When a spare appeared near the expected high throw, the
old directions came back for 16 frames. Checking horizontal travel
along the fitted path cut that to zero. When the throw actually
continued, the directions returned on the first frame back.

We then replayed eight more stops at 24 and 48 fps, with both directions,
two gap lengths and small position errors. Across the 232 frames from
the spare's appearance to the end of the clips, the old directions
appeared on 24 frames, down from 105. Seven stops improved. In the
eighth, the spare still looked like a moving ball and the directions
stayed on for 18 frames. Eight continuing throws kept all 218 displayed
frames. Catch reports and times were identical throughout. These are
simulations of the optional live preview.

In the remaining 48 fps case, a small position error made the spare
look like it moved right for one frame. It moved back on the next
frame. Rechecking that step cut the 18 stale frames to zero. Across
the same eight stops, stale directions fell from 24 to 6 of 232 frames.
Two stops at 24 fps still showed the old direction for three frames
each. All 218 frames showing a genuine return kept their original
direction and timing. This test used simulated detections.

### Changing direction after a brief interruption

With `live --pattern-motion`, the next high throw used to bring back
the old direction even when it went the other way. The preview now
checks that a high throw moves in the direction it would display.

We switched directions after two or three empty frames in 16 simulated
replays. Half started the new exchange at launch and half picked it up
in midair. The old direction appeared on 257 frames after the switch
before the change and on none afterward. The new direction kept all
1,720 of its original frames. In 32 replays where the exchange continued,
including cases with another ball moving the other way, all 580 correct
frames stayed in place.

In a separate test where just one high ball changed direction, three
stale frames remained out of 147. The first sighting can look the same
as a returning throw. These tests measure the optional display. They do
not establish accuracy on new performers.

### Showing the new direction before the high throw lands

When a juggler reverses the high and low throws, the low ball can
be in the hand just as the high ball crosses the top. Previously
`live --pattern-motion` waited for another low throw to move before
showing the new direction. After two distinct low returns cross,
the preview can now follow the high throw through that gap. It
checks two consecutive steps against the flight and waits at most
one beat for the next launch. The cue describes recent motion on
screen. It does not name an exact pattern or change the catch count.

In 32 simulated switches, the correct direction stayed visible for
at least half a second starting 0.32–0.38 s earlier. Median time
fell from 2.48 to 2.13 s for 16 switches starting at launch and
from 1.67 to 1.34 s for 16 first seen in flight. The same 264 of
7,560 frames still showed the old direction. All 392 catch
confirmations kept their original timing.

The cue initially blinked. In 32 more simulations with a faster, varying
rhythm, the sustained label started 0.09–0.11 s earlier. In all
32 it first appeared briefly, went blank for one or two frames,
then stayed on. Fresh starts were unchanged. With up to one pixel
of jitter in eight other simulations, the sustained label arrived
only 0.02–0.05 s earlier. A level camera pan can match a throw for
one frame at its apex. The familiar recording still had no cue on
the 26 marked mixed-height frames. Faster recognition on new
performers remains unverified.

### Keeping the direction visible as the low return reaches the hand

In the faster rhythm above, the low ball reached the hand just as the
high ball crossed its apex. Only the high ball was visible for the
next few frames. The preview briefly went blank while the juggler
kept going.

With `live --pattern-motion`, the preview now checks the last step of
the low return into the hand and the continuing vertical motion of
the high ball. The deadline for the next launch stays the same.
The cue still describes the last two exchanges. At this point a
juggler who is about to stop can look identical to one who will
throw again.

In the same 32 faster switches, the new direction stayed visible
from its first appearance in all 32. The first half-second of
uninterrupted feedback started 0.15–0.22 s earlier. The preview
showed the correct direction on 2,968 of 6,360 frames, up from
2,916. The same 216 still showed the old direction. Starting
at the switch gave the same results as before.

In 48 further simulations after the change was fixed, interruptions
fell from 48 switches to four. All four were at 58 fps, where two
samples straddling the apex had the same height. A horizontal camera
pan can look the same. The eight earlier jitter tests still blinked.
In 48 tests replacing the high throw with a level pan as the low
ball arrived, both versions stayed blank after the stop. These
simulations used supplied detections. The familiar recording still
had no cue on the 26 marked mixed-height frames. The effect on
other performers remains unknown.

### Clearing the old direction during a switch

With `live --pattern-motion`, the preview can now go blank when it
sees a high throw and a low return moving against the old direction.
The low ball must travel from the middle toward the other hand.
The preview waits for two distinct returns to show the new direction.
Requiring movement from both balls helps keep the cue visible when
one crossing throw briefly hides another.

We simulated 32 switches without a pause at 29, 47, 53 and 60 fps.
The old direction disappeared sooner in all 16 switches that revealed
an exchange already in flight. The other 16 began with a single new
launch and showed no change. Across all 32 the median time from the
switch to the end of the last wrong cue fell from 0.60 s to 0.18 s.

Of 7,560 frames after the switch, 696 showed the wrong direction
before and 360 after. Those 336 frames went blank. All 3,644 correct
frames stayed in place. The new direction still took a median 2.08 s
to stay visible for half a second.

These replays reused one throw schedule with scripted detections.
We have yet to measure the effect on new performers.

### When the switch begins with one throw

Sometimes the old exchange disappears and the only ball in view
rises from the receiving hand in the opposite direction. With
`live --pattern-motion`, the preview can now go blank while that
ball continues along its fitted path. It must be the only detection
in every frame from the hand through a sustained rise. If another
ball comes back into view, the preview immediately checks the
original direction again. Showing a new direction still takes two
low returns.

In the 16 simulated switches that began with one launch, the old
direction appeared on 134 of 3,780 frames, down from 226. Eight
switches had fewer wrong frames. The last wrong cue disappeared
earlier in four. The median time to clear fell from 0.30 s to 0.18 s.
All 1,904 correct frames stayed in place. The new direction still took
a median 2.48 s to stay visible for half a second.

The 16 switches that began in midair were unchanged. A second ball
can still bring back the old cue for a frame. A correction can also
leave the preview blank while other balls are hidden. In 132 simulated
interruptions, every cue after the original exchange came back matched
the previous display. These checks used scripted detections.

### When a second ball appears at the launch hand

In the optional `live --pattern-motion` preview, the old direction
could flash back for one frame when a second ball appeared at the
hand that launched the first. The preview now stays blank for that
frame if the reversed high throw is still moving down its path toward
the other hand. A second ball elsewhere can still restore the cue.

On the same 16 simulated first-launch switches, that removed four
flashes, one per affected switch. At 29 and 60 fps in both directions,
the last wrong cue ended about 0.30 seconds earlier in those four
cases. The median across all 16 stayed at 0.18 seconds. Wrong frames
fell from 134 to 130 of 3,780. The four became blanks. All 1,904
correct frames stayed visible, and the median wait for a sustained
new direction remained 2.48 seconds. The 16 switches in midair
were unchanged.

Across another 24 simulated switches with different timing, wrong
frames fell from 372 to 366. Two switches cleared earlier. In four
others the old cue still returned later. If the second ball stays by
the hand, the next frame can still show the old direction. All cues
in 236 simulated interruptions matched the previous display, including
when the original throws came back into view. These simulations reuse
one throw schedule. They do not establish accuracy on new performers.

### When the second ball rises

After a reversal, the old direction could return while the first
ball was falling and a second high throw was rising from the same
hand. The optional `live --pattern-motion` preview now checks both
paths at every frame. After two rising steps it hides the old cue
while both throws still fit. Waiting for the second step lets a low
return with one misplaced detection keep its cue.

The original 32 simulated switches were unchanged. In the 24
switches with different timing above, the old direction cleared
0.10–0.16 seconds earlier in four cases. Wrong frames fell from
366 to 339 out of 4,720. All 2,376 correct frames stayed visible.

After fixing the code, we tried 48 more switches in both directions
at six other frame rates. The old cue cleared 0.06–0.19 seconds
earlier in 18 cases. The other 30 stayed the same. Of 9,920 frames,
wrong directions fell from 828 to 722, blanks rose from 4,084 to
4,190 and all 5,008 correct frames stayed in place. The median time
to clear was still 0.56 seconds. The median wait for half a second
of correct direction was still 2.48 seconds. A brief flash can remain
while the second throw is ambiguous. These are variations of the same
simulation. We still need switches recorded by other jugglers.

## Comparing marked pattern changes with the tracker

On a familiar mixed-pattern recording, the reviewer had marked 19 frames as
“Regular crossing” and 26 as “Mixed-height throws.” Using the full recording
and 12-second windows, the tracker reported cascade-like on the first 19
frames and undetermined on the next 26 marked frames. The other 159 frames in
the gallery were unreviewed. Both reviewer labels were free text, so neither
passage contributed to the exact-family score.

The new comparison reproduced the same frame assignments as a separate join
between the exported review and the tracker's window report. Running the old
selected-passage command at the four annotated endpoints instead gave two
undetermined verdicts because too few complete flights fit inside those short
passages.

On a constructed variable-rate recording, substituting the wrong family and
inserting throws during a reviewed pause produced 20 wrong-family frames and
five frames with a named pattern during the pause. These were deliberately
injected errors. The experiment measured whether a reviewer could see what
the tracker reported on the marked frames.
[Compare reviewed frames with fixed-window verdicts](pattern-recognition.md#compare-reviewed-frames-with-fixed-window-verdicts)

### High and low motion on replay

On the same full recording with 12-second windows, the experimental
[`--pattern-motion` option](pattern-recognition.md#find-a-high-throw-and-a-low-return-on-replay)
showed **High right, low left** on all 26 mixed-height frames. Source review
confirmed the directions. The 19 earlier marks still showed cascade-like.
A separate phone replay stayed silent at all 39 reviewed pause frames.

Those 26 frames cover one familiar passage. The first highlight began at
18.17 s and used a high throw with a fitted landing at 22.87 s, after the
last marked frame at 22.50 s. Starting analysis at that passage's first
mark missed all 26 frames. The family verdict stayed undetermined. The cue
cannot establish a release, count an extra catch or identify a siteswap.

In a fast simulated switch, the low ball entered the middle of the image
just as a rising ball passed halfway to its peak. The replay used to show
**High left, low right** for two 0.60-second stretches. Following the low
ball into the middle on consecutive frames gave one continuous highlight
from 7.53 to 11.13 seconds. It began 1.43 seconds after the switch, down
from 2.63. Two other switches still took 1.47 seconds. No highlight crossed
a pickup or appeared during an isolated correction or idle hand motion.

The camera can catch the low ball directly below the falling ball as it
approaches the middle. Requiring space between them horizontally broke
the highlight even when both were clearly visible. At 24 fps in one
simulation, using the vertical separation joined two short highlights
into one from 1.88 to 5.50 seconds. Hiding the falling ball at that
crossing kept the first highlight from starting until 3.08 seconds.

Across 50 versions of the same fast switch with different frame rates,
offsets and directions, the number with a single highlight rose from 26 to
38. Requiring that highlight to last at least three seconds gave 22 before
and 38 after. Across 40 further versions, 20 met the three-second mark
before and 34 after. The intervals stayed the same on 160 simulated
hand transfers. A carry can still show the same directions as a toss.
These results describe a finished replay of scripted movement. They
do not measure live latency or accuracy on new jugglers.

## Keeping edge marks visible after zooming

A click near the right or bottom edge of a magnified image could disappear
when the reviewer returned to the full frame. The editor still saved the
center. Its cross rounded past the last display pixel.

A scripted review placed four marks per video at the right edge, bottom
edge, bottom right and top left. Across three synthetic videos (640×360,
720×1280 and 1920×1080), the full view showed **12 of 12 crosses**, up
from 3 of 12. All 18 frame records were unchanged, including one partial
review and one confirmed empty frame per video. This measures whether
reviewers can see their marks. Human labeling time remains unmeasured.

## Checking the whole frame after zooming

A scripted reviewer pressed E on an empty crop and Enter on a crop with
one marked ball. In both frames another ball was outside the crop. The
old editor saved both reviews as complete. The evaluator then counted
two correct proposals as false positives.

The editor now keeps the crop open until the reviewer presses Z to
return to the full frame. On the same six-frame simulation, the reviewer
could then mark both missing balls. All three known centers matched on
the four complete frames, including two genuine empty frames. A partial
ambiguous mark stayed partial and the skipped frame stayed unreviewed.
The proposals were identical in both runs. This test measures a labeling
safeguard using scripted controls.

[Review centers and save partial marks](center-review.md)

## Correcting a frame marked empty

On a six-frame variable-rate recording, a scripted reviewer reopened one frame
marked empty and saved the missing ball. The corrected review retained the other
four confirmed frames, including a genuine empty frame and a partial review
with a bounding box. The skipped frame stayed unreviewed.

With the previous commands, reviewing that same frame separately and merging its
label by hand produced the same result. Repeating the full selection opened all
six frames and lost the partial review's bounding box, which the point editor
cannot enter. The new command saves the combined review directly.

On one previously reviewed phone recording, the same scripted interaction
restored all three marked balls at 7.907 s. It preserved the two other
reviewed frames and the skipped frame. The full-selection workaround reopened
all four frames. Both comparisons measured correction effort using prescribed
clicks on the source images.
[Correct a confirmed empty frame](center-review.md#correct-a-confirmed-empty-frame)

## Saving a pattern change on the source clock

A reviewer can now mark each pattern they see within a run, along with an
uncertain transition or a pause. The earlier frame gallery exposed the source
timestamps, but recording those decisions required a separate ledger and a
manual lookup when reopening it.

On a constructed variable-rate recording, the new gallery saved and reopened
all four prescribed intervals. All eight boundary frames matched on both
clocks. The five frames deliberately left between the pause and the next
pattern stayed unreviewed. A fresh gallery generated from a renamed copy of
the video accepted the review. A different file with identical timestamps
was rejected.

On a familiar mixed-pattern recording, the reviewer reopened both a
regular-crossing passage and a mixed-height passage. On an owner-contributed
phone recording, they reopened a recovery pause and an uncertain passage.
All eight marked endpoints returned to their original frames and times.
These were previously reviewed intervals. Automatic recognition of transitions
on new performers remains open.
[Mark a change of pattern](pattern-recognition.md#mark-a-change-of-pattern-on-the-original-frames)

## When a two-second timing error keeps the same catch count

On the familiar 1,280-pixel cascade replay, the scorer matched 109 of 177
complete flights. Moving every catch two seconds later still produced 109
matches. Comparing the same catch before and after the shift showed that
108 went to different reference flights and one lost its match. A previously
ignored catch gained a match. Zero retained their original flight.

At 640 pixels, all 177 complete flights matched before the shift. Afterward,
144 original catches matched other flights, 33 lost their matches and one
previously ignored catch gained a match. Both comparisons use the same
recording and the crossing clock. The per-catch assignments are now available
when checking for regressions. [Flight reference check](benchmarking.md#flight-reference-check)

## Saving a take when the camera stalls

A camera can stop delivering frames while its connection stays open. In a
controlled replay, the previous recorder was still waiting fifteen seconds
after a five-second recording request. It left a 48-byte file that could
not be played. This happened on each of two familiar practice recordings.

The recorder now lets the encoder finish writing the available frames even
when it has to stop the camera reader. On the same two replays it saved all
119 and 60 offered frames. Each MP4 matched a direct encode of the available
input byte for byte, including frame times. Stopping manually with one
Ctrl-C also preserved both prefixes. The next recording on each input kept
all 357 and 300 frames, respectively.

These tests emulated an open connection with a stalled input. Physical camera
startup and disconnect behavior still need a device trial.
[Recording practice on macOS](../README.md#record-a-practice-take)

## Finding the first catch after a pickup

On a familiar phone recording, a source reviewer marked frame 198 as the
last frame where the juggler held the balls before throwing again. The
first resumed ball reached the receiving hand between frames 211 and 215.
The hand and ball overlapped there, and the floor pickup itself was off
camera. The reviewer marked the interval before inspecting the catch ledger.

The earliest estimated contact in the ledger after frame 198 was 8.791 s,
at least 0.778 s after that reception. The live counter showed it on frame
278. The default index-based review contained 20 source frames and none of
the five frames in the reception bracket. After looking through the nine
confirmations and manually widening the window, a reviewer could recover all
five. Starting the new review at frame 198 shows all five directly. It
includes frames 198–245 and the issue frame, for 49 original frames.

This makes the missed catch visible for review on this take. The automatic
count stays the same. On a generated variable-rate recording with delayed
updates, the lookup also selected the correct contact when the counter had
reported a later contact first. [Review from a pickup frame](live-catch-review.md#find-the-first-reported-catch-after-a-pickup)

## Reviewing a warning during a deliberate collection

On one familiar recording, a juggler deliberately collected all three balls.
At 640 pixels the tracker logged a diagnostic at native frame 368, 6.196 s
into the take. Its estimated event time was 5.632 s. The live drop counter
stayed at zero. At 1,280 pixels the same passage had zero diagnostic starts.

The reviewer marked the final collected ball on three original frames.
Previously the scorer rejected such marks on a no-loss trial at both
resolutions, and the editor could not reopen that review. Both scores and
the reopened review now preserve those marks. All three marks came after
the first fit ended at 5.677 s, so the diagnostic's ball identity remains
unknown. The two reviewed intervals contributed the same 4.424 seconds of
quiet exposure before and after the change. Their boundaries and counter
results also stayed the same.

The issue-frame listing now shows the diagnostic, any live counter change
and the frames outside the review. These observations measure review
capability on one recording. The source marks were model-assisted and the
reviewer already knew the issue time. [Warning review instructions](drop-audit.md#measure-when-a-signal-reached-the-live-tracker)

## Scoring identity when two balls share a labelled center

On a three-frame control, reordering two observations at the middle frame
changed the old score from zero identity switches to four. The tracker and
all six ball positions were identical in both runs. The revised scorer
counts all six localized matches, marks two as ambiguous and reports zero
observed switches in either order. If the two track IDs really do exchange
balls between the clear frames, it counts both switches.

On 21 previously studied Meschke recordings, five contained spatial ties.
Each tracking method had 739 ambiguous matches on the same 443 frames.
All 185,609 localized matches remained in the count. The other 16 recordings
kept their earlier identity scores. In the first 450 frames of each recording,
reordering observations, labels or track IDs left the revised aggregate scores
unchanged in all 126 checks. Every ambiguous frame in those shorter passages
had duplicate labelled coordinates. Those centers alone cannot establish
which ball a track followed at the tie. Performer overlap is unknown.

For a recording with ambiguous matches, the report gives source frame
numbers, the count of resolved comparisons and conservative IDF1 bounds.
The change measures the evidence available to score the tracker.

[Track identity score definitions](offline-track-ids.md#independent-identity-diagnostic)

## Following a ball through hand contact

On a familiar recording, two tracks fell within six pixels of the reviewed
ball on consecutive frames while it was held. The previous per-frame report
showed only the nearest ID on both frames. The updated report lists both,
so a reviewer can inspect the competing tracks directly. In a full-history
replay it surfaced all three frames with competing tracks, up from one.
Replaying from a later start surfaced both such frames, up from one. The
two replays overlap on the same recording. On a second creator’s recording,
the tracker still had no ID on the starting mark.

On a third person’s phone recording, a reviewer marked the ball entering
the hand, six frames of occlusion and its visible return. At 640 pixels the
old report showed one nearby track just before contact. The new report
showed all three. All three centers were within 11 original pixels of the
mark. At both 640 and 1,280 pixels the tracker missed the starting mark and
all five visible marks after the ball reappeared.
[Reviewing a track across contact](offline-track-ids.md#follow-a-reviewed-ball-through-contact)

## Scoring conflicting drop reviews

A constructed review marked the same trial both `loss` and `no_loss`.
The previous scorer used the last label and reported 6.468 seconds of quiet
practice and counted one provisional signal against that interval. The
scorer now flags the conflict before writing a report. In a paired CLI check it rejected all ten
malformed review or timeline inputs. The previous scorer accepted all ten.
[Scoring a reviewed trial](drop-audit.md#measure-when-a-signal-reached-the-live-tracker)

## Seeking to the reported moment on a variable-rate phone

On two familiar portrait recordings from one juggler, the old MP4 overlay
placed frames up to 1.114 seconds and 0.327 seconds away from their original
playback times. The analyzer had read the camera timestamps correctly. The
overlay writer spread frames evenly across each video.

The updated overlay preserved the measured playback times of all 1,500 and
1,225 frames to the nearest microsecond. The analysis and pattern reports
matched their originals byte for byte. On a control with a two-second camera
stall, the frame after the stall first appeared at 2.600 seconds in the source
and updated overlay. It had appeared at 1.600 seconds in the old overlay.
A constant-rate control kept its original timing throughout.

## Finding a gap in a full-length recording

A five-second camera simulation saved 90 frames and reached its requested
duration. The old receipt gave no location for the interruption. The new
receipt identified the interval from 1.000 to 3.033 seconds, and the terminal
showed where to check the video. The same test after a reconnect identified
both long intervals on the continuation's own clock.

Across twelve files from synthetic camera inputs, the recorder identified all
five intervals of at least 100 ms. Eight files had no qualifying interval
and produced no notice. All 1,134 decoded frames and their timestamps
matched the baseline. The cases included a manual stop during a stall,
a timeout with a successful reopen and a pause in delivery that left the
video timestamps intact. These tests used real FFmpeg with simulated inputs.
They do not establish performance on a physical webcam.

## Finishing a recording after a mistake

Pressing Ctrl-C during webcam capture now finishes the take and writes its
measured duration and frame count to `capture.json`. In a paired replay of
two familiar phone recordings from one person, the previous recorder left
two readable partial files. Both could be submitted directly to practice
intake, but neither had a capture receipt. The updated recorder saved both
takes under the usual filename with accurate receipts. Both passed through
practice intake with their bytes and native playback timestamps intact.

The comparison sent a terminal interrupt at the same encoder-progress
threshold using FFmpeg with recorded video in place of a webcam. The stopped
takes differed from the baseline by one frame apiece, in opposite directions.
A timed take completed normally with byte-identical video, and interrupting
before the first frame produced no finished take. Physical webcam operation
and catch accuracy on new performers were outside this workflow test.

## Recording after a camera disconnects

On two familiar practice recordings from different creators, we used a
camera substitute that ended the input at two seconds and made later frames
available from three seconds onward. The original recorder saved the first
two seconds in both trials. With one opt-in reconnect, the helper also saved
179 later frames (3.00 seconds) of the first recording and 210 later frames
(7.01 seconds) of the second. Every decoded frame and presentation timestamp
in the saved segments matched a direct encode of the available input.
Both uninterrupted controls opened the camera once. Each pair of files
passed practice intake under one session alias.

A separate transport test supplied 40 distinct frames. When the connection
closed after frame 10, the resumed take saved the 20 later frames the camera
offered. When the camera stayed unavailable, the first 10 frames remained
readable and the command reported the failed reopen. A live connection
that supplied frames again after a timestamp gap used its original clock.
A connection that stayed open and blocked on a read required a manual
abort. These tests exercised FFmpeg with substituted inputs. Physical
webcam behavior through unplug and replug remains unverified.

## Resuming a catch review after moving a session

On two previously studied phone recordings, moving the files and regenerating
the replay-linked review caused the page to reject saved decisions. The path
to the live ledger was the only reported difference. In each browser test,
recreating one unfinished contact mark and the viewing position took seven
actions.

The updated page restored the mark, suggested catch, exact source frame and
guide setting in both recordings with zero repair actions after import. A
third test repeated one recording with a differently named file and folder.
A changed ledger still triggered a rejection. Older downloads can be carried
forward by reopening them with the original report and downloading them again.
These scripted tasks measure recovery effort for the review workflow. The
recordings came from the same owner's collection.
[Move a replay-linked review](center-review.md#review-a-suggested-catch-and-save-its-contact-interval)

## Can local contrast recover a ball near the hand?

At 640 pixels, local contrast enhancement reduced near-hand matches from 4/5
to 3/5 on one development recording and from 2/10 to 0/10 on another. Both
comparisons used the same frames, detector weights and confidence. The
production detector retains its existing preprocessing. These two performers
have appeared in earlier experiments.

The frame reviewer now lets someone save the centers they can identify when a
complete inventory is uncertain. On eight frames from the same recordings,
a prediction-blind reviewer marked 17 visible centers. The current detector
matched 14. Four fully labeled frames had 20 extra detections. The other four
had 14 unmatched detections whose status the review could not establish.
The evaluator now reports those two quantities separately.
[Collect and score partial frame reviews](center-review.md)

## Reviewing a missed loss on the original recording

The offline warning review page lets a reviewer select frames for a visible
loss or a quiet interval and click the ball to record its position. It writes
a review that the warning scorer can read directly. A second window can
extend a saved review from the same recording.

A scripted browser check recreated one previously labeled loss on a home
recording. All four trial and onset bounds and all five ball centers and radii
matched the hand-authored reference. On a second creator's recording, the
reviewer added an intentional collection as a quiet interval and retained a
previously reviewed active interval outside the open window. The warning
scorer produced identical measurements for both pairs of reviews. These
checks verify label entry and preservation. Human labeling time and warning
accuracy on new performers remain unmeasured.
[Review a recording and score the exported labels](drop-audit.md#measure-when-a-signal-reached-the-live-tracker)

## How certain is the starting track at hand contact?

On one historical reception, two track IDs fell inside the six-pixel
radius of the first marked ball. The nearest ID matched only **1 of 14**
later visible centers. The other matched **13 of 14**. Moving the starting
mark one pixel as a sensitivity check changed which ID was nearest. The
evaluator now reports both outcomes alongside its existing nearest-ID score.
A shorter replay had one possible starting ID and matched 6 of 7 later
centers. A second creator's recording had no ID inside the starting radius
in either replay, so its fixed-ID coverage remains unavailable.

This measures uncertainty in scoring the hand contact. No tracker change
or improvement on new performers was established.
[Scoring a ball through contact](offline-track-ids.md#follow-a-reviewed-ball-through-contact)

## Did the drop diagnostic follow the lost ball?

A timing match can come from a different ball. A loss trial can now include
source-pixel marks on the ball the reviewer saw escape. The warning report
compares those marks with the trajectory available when each provisional
diagnostic first appeared. On the previously reviewed home recording, the
1,280-pixel diagnostic arrived 0.10–0.33 seconds after the loss began. Its
first fit missed all five marks by 18.3–161.7 pixels. Each mark had a six-pixel
uncertainty radius. At 640 pixels there was no diagnostic in this trial.
Neither replay issued a live counter confirmation for the loss.
[How to supply and read source marks](drop-audit.md#measure-when-a-signal-reached-the-live-tracker)

Five additional historical recordings supplied 61.39 seconds of reviewed
footage with no definite loss. Model-assisted reviewers examined consecutive
original frames before seeing predictions. Four recordings came from one
owner's collection and one from another creator. The reviewed time included
active juggling, a single-ball drill, idle setup and an intentional collection. At 640 pixels
there were two provisional diagnostic starts and one visible counter
confirmation in those intervals. The counter increment occurred during the
single-ball drill. The other diagnostic occurred during collection. At 1,280
pixels the same reviewed footage produced eight diagnostic starts and one
counter increment, all during active juggling in one phone recording. Both
resolutions therefore added one visible counter increment during the 61.39
reviewed seconds. In a separate 640-pixel replay started halfway through a
short collection clip, a delayed counter increment appeared during collection
that had been absent when the full history was available. Ambiguous
endings and escapes that left the camera view were excluded. These recordings
measure false alarms over reviewed time. They supply no additional confirmed
losses for estimating warning recall.

A separate rotated, variable-frame-rate test exposed a clock error. The file
started at 4.0 seconds, but OpenCV reported elapsed time from zero. The live
timeline now records the native timestamp for the same decoded frame. In
the test, the provisional signal at 4.893 seconds of elapsed time was
correctly recorded at 8.893 seconds on the source clock. This lets the same
marked-trial command score recordings with a nonzero first timestamp.

## Pattern evidence at a window boundary

Fixed-window review now requires the observations used to fit a flight to lie
inside the displayed time window, along with its fitted launch and landing. On
35 historical recordings, this removed 37 out-of-window flight contributions
across 722 four-second windows and 32 across 252 twelve-second windows. Three
twelve-second verdicts became undetermined, including one on a three-ball
cascade. All whole-run reports matched the previous version. [Window coverage and individual changes](pattern-recognition.md#measured-window-coverage)

An independent reviewer marked two changes in one six-ball recording, from
alternating releases to paired releases at 21.70–22.80 seconds and back at
36.90–38.50 seconds on the source playback clock. Neither change could be timed
from the pattern reports. All 13 short reviewed passages across four recordings
returned undetermined. In the six-ball example, each reviewed passage was 3.9
seconds long. The median fitted flight took 5.05 playback seconds; replaying
the published ball centers gave 5.11 seconds and the same six abstentions.
These estimates use fitted crossings of a hand-height line. A second source-only
reviewer followed an individual ball from release to reception in 3.83–4.13
playback seconds. The capture-to-playback speed factor is unknown.

The second reviewer also marked three longer, continuous six-ball passages.
In order, the recognizer could use 5 of 15 assigned flights, 8 of 20 and 5 of
16. It abstained on all three. In a separate four-ball alternating fountain,
two of the three twelve-second windows contained entirely within the marked
steady passage correctly named the fountain. The third abstained.
The six-ball recording and the three-ball control also appear in the historical panel,
one under another catalog ID. Results describe these takes from a single
publisher. [Stephen Meschke, Juggling Data Set](https://sites.google.com/view/jugglingdataset)

## Training data and synthetic transfer

On 16 labeled frames from four development sources, the shipped detector
found 24 of 37 known balls. A real-only fine-tune found 17. Replacing half
of its training frames with synthetic images containing the same number of
balls reduced that to six. The mixed model emitted fewer extra boxes, and
it recovered more timed catches than the shipped model in one 23-catch
phone passage. It still missed one of the five manually tracked flights that
the shipped model recovered in that passage. We kept the shipped weights.
[Training comparison by recording](synthetic-finetune-pilot-2026-11-26.md#december-5-comparison-with-equal-object-exposure)

Two Meschke source IDs in the historical v3 detector training set contain the
same performance. Training included 40 sampled images from one copy, and
validation included 40 from the other. Five sampled JPEGs were byte-identical
across the split. Their original movies contain 1,800 common frames, of which
1,725 decode to identical pixels. The longer copy continues for 90 frames.

Dataset assembly now keeps the two IDs together and checks decoded images
for duplicates before writing a training/validation split. We rebuilt all
12,772 historical v3 images from their 134 original source directories.
Four tested split seeds kept the copies together, with no identical decoded
image across either side. All emitted JPEGs and labels kept their original
file hashes. We also rescored the shipped v3 weights on the original 818 validation images
and on the 778 left after removing the entire duplicated recording. Detector
mAP at 50% intersection-over-union fell from 81.96% to 81.09%, a difference
of 0.87 percentage points. Across overlap thresholds from 50% to 95%, mAP
fell from 61.26% to 60.26%. Predictions on every retained image were
identical between the two batch-size-one runs. This measures the effect of
excluding that recording from the historical evaluation. The smaller set
still comes from the same corpus.
[Source overlap investigation](https://github.com/follperson/juggling-tracker/issues/38)

## A run beginning at the recording boundary

Color-based recovery discarded a complete six-catch run when fitting put
its first launch a fraction of a picosecond before the start of the video.
We reproduced the failure on macOS. The fix recognizes floating-point
roundoff at the start of a recovery window. A landing at a cutoff shared
with the next run remains excluded. A landing on the final decoded frame
can still count.

We rendered the same six-flight pattern at eight vertical positions and
ran the public analysis command on each video with an enrolled ball color.
The previous release recovered all six catches on four of the eight videos
and zero on the other four. The fix recovered six on all eight. A delayed
start still yielded six catches, and a descent-only control yielded zero.
These deliberately constructed videos reproduce the numerical failure.
On the original recordings, the long cascade remained at 177/177 and the
indoor window at 5/5 at each resolution. Neither indoor recovery run
started close enough to the boundary to reproduce the defect.

## Tracking the same ball into a hand

One reviewer marked the incoming ball on nine successive source frames for
each of two development creators. With the shipped detector at 640 pixels
and its default confidence of 0.05, a detection was within 10 native pixels
of the ball on 7/9 frames for Michael Paule and 8/9 for Mike Moore. When we
required the original incoming track ID, coverage fell to 5/9 and 7/9.
Paule’s incoming track moved onto the receiving hand while a different
track stayed near the ball. Moore’s incoming ID followed the contact, with
duplicate detections near the held ball.

The offline tracker started fresh in each nine-frame window. At the
initially specified confidence of 0.25, incoming-ID coverage was 5/9 and
6/9. We added the 0.05 comparison after checking the product default.
The ball remained at least partly visible in both windows. Recovery after
complete occlusion still needs a separate test.

### Testing color continuity through contact

We tested whether a ball’s color across consecutive boxes helped preserve its
incoming track ID. We fixed the method before scoring and compared it with the
shipped motion tracker on identical detector boxes. On a freshly labeled
16-frame passage from Moore, replaying from the start of the recording extended
the original ID from two frames to eleven. The eleventh frame was the contact
boundary. Both methods missed the ball at the first definite contact and lost
its original ID after contact. On the nine-frame replay started just before
the same catch, the color method fell from eight matched frames to four.

On the earlier contacts with full replay history, Paule improved from 4/9 to
5/9 while Moore fell from 5/9 to 3/9. On a new Paule passage, neither tracker
could establish the incoming ID on the first labeled frame. The archival home
and phone passages gave the same results at both detector sizes. On the phone,
both methods followed a different ball in the 640-pixel replay started shortly
before contact.

Across the first 450 frames or less of 21 aligned Meschke recordings, the
color method improved identity F1 on four clips and lowered it on seventeen.
Pooled identity F1 fell from 0.402 to 0.342 across 9,115 frames. These clips
were already used in development, and clips can share a performer. We kept
the shipped tracker. The eight-group development, validation and audit split
was preserved throughout this comparison.
[Scoring reviewed empty frames](offline-track-ids.md#scoring-a-recording-with-reviewed-empty-frames)

### Additional ball and hand labels

We acquired 90 published frames and their source labels from three sequences
in Rasmus Åkerlund’s *Balls and Hands in Videos of Juggling*. The sample has
30 frames each from an outdoor doorway, seated juggling and a circus training
space. Each image is 256 × 256 pixels, with positions for the three balls and
both hands. The frames support localization checks. They have no native
capture timestamps for measuring catch delays or warning lead time.

We kept the three sequences together as one unassigned collection. Performer
identity across sequences is undocumented. Six sampled views per sequence,
including mirrored comparisons, raised no overlap flags against 424 archived
source hashes. The files remain available for future experiments without any
model having been scored on them in this evaluation.
[Åkerlund dataset, version 4](https://www.kaggle.com/datasets/rasmuspeterakerlund/balls-and-hands-in-videos-of-juggling/versions/4) ·
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

## Resuming a catch correction

On two normal-speed phone recordings, we interrupted a review after marking
the last frame where the ball was free. A fresh browser tab restored that
mark, but the previous page opened at the first suggested catch with the
guide on. The updated page reopened the selected catch at the exact source
frame with the guide off in all four trials.

| Development recording | Suggestions | Actions to find the saved place on the first catch | Actions to find the saved place on the last catch |
| --- | ---: | ---: | ---: |
| Paired detector runs | 11 | 6 → 0 | 7 → 0 |
| Indoor fitted flights | 2 | 6 → 0 | 7 → 0 |

Each trial saved a position five frame steps from the default. The earlier
page needed those five steps and a guide toggle. The last catch also needed
a selection. Both versions used the same import and final correction steps.
Chromium reopened the downloaded reviews and verified the decisions, totals
and original frame timestamps. These were scripted correction tasks on
familiar footage. Catch accuracy and human review time were outside the
measurement. [How to resume a review](center-review.md#review-a-suggested-catch-and-save-its-contact-interval)

## Synthetic fine-tuning on two real recordings

A reviewer marked visible balls in six preselected frames from a home video
and six from a portrait phone recording, before seeing predictions. The
shipped detector located 5 of 11 known balls in the home video and 12 of 18
on the phone. The real-only fine-tune located 0 and 8. The mixed real and
synthetic fine-tune located 0 and 1. On the six fully reviewed phone frames,
the three detectors also produced 36, 9 and 1 unmatched boxes respectively.
Hidden and uncertain balls in the home recording prevented a comparable
false-positive count there.

Restoring the shipped detector's batch-normalization statistics to the mixed
checkpoint recovered one additional phone ball. It still missed every known
home-video ball. The shipped weights remain the baseline. Both recordings
have been used in development. The next training comparison needs equal
positive-example exposure across arms and replication on additional people.
[Training comparison and contact results](synthetic-finetune-pilot-2026-11-26.md#transfer-on-two-real-recordings)

### Independent video coverage

We collected six more ball-practice and instructional recordings from four
creator groups, including home practice, outdoor drills and a teacher's
progression from one ball to three. We grouped these with an earlier
unassigned multiplex demonstration before running a detector on any of them.
Across both collection batches, the bank now has ten recordings from eight
creator groups. Three groups are available for development, three for
validation and two for a sealed release check. A group's related lessons and
alternate encodes stay together.

On December 5 a reviewer watched the original frames from three development
videos by two creators. Seven fully inspected passages contained 15.38 seconds
of footage without a loss, including a deliberate final collection. The next
warning experiment needs continuous practice takes with genuine drops and
pickups. A staged performance, newsreel and published research visualization
are available as separate controls.

We also acquired a 237-second school tutorial published under CC BY-SA 4.0.
Its edited demonstrations and overlaid arrows require shot-by-shot selection.
It remains outside the ten assigned recordings. [Andreas Maier and the Celtis-Gymnasium school project, via HubbS](https://hubbs.schule/mediathek/tutorial-jonglieren-mit-drei-baellen)

The official UCF101 recognition file lists identify 121 distinct juggling-ball
clips across 25 source groups. A group can share actors or scenery. Treat
the collection as a source of candidate footage and check creator overlap
and prior use before choosing evaluation sessions. [UCF101 and its split lists](https://www.crcv.ucf.edu/research/data-sets/ucf101/)

## Pattern review on a selected passage

We selected 13 passages in four development recordings before looking at the
pattern reports for those selections. Two reviewers independently inspected
original frames from a home video and a phone recording. Two Meschke clips
had published per-ball positions. The two Meschke clips come from one dataset
with unverified performer overlap. The comparison used the same saved analysis
for the whole-run, 12-second window and selected-range commands.

| Selected passage | What the selected-range review returned |
| --- | --- |
| 71.00–82.50 s of a long cascade | Cascade-like, with eight usable flights. All eight fits matched a labeled ball with median center error of 1.0–4.0 pixels in a 480-pixel-wide image. The overlapping fixed windows included seven of those flights and ten others outside the selection. |
| Opening and closing regular throws in a mixed-pattern recording | Five usable flights in each passage, below the six required. The overlapping fixed windows returned cascade-like and alternating-landings verdicts using evidence extending outside the selections. |
| Two-height section of that same recording | Undetermined. Nineteen flights fell entirely inside the selection. The overlapping fixed windows contained thirteen of those and nine others outside. |
| Sustained crossing throws in the home video | Undetermined. The tracker split the passage into two runs. The first had an irregular fitted rhythm and the second had only three usable flights. Both source reviewers saw crossing throws. |
| Phone setup, recovery and two active passages | Setup and recovery had no detected run. Both active passages remained undetermined. The reviewers could not establish one steady family across either full active passage. |

Across all 13 selections the command returned 67 usable flights wholly
inside the selected parts of runs. The overlapping fixed windows presented
63 inside the requested times and 28 extending outside. Those 28 are valid
candidates for their own windows; the comparison measures how many flights
a reviewer has to sort through for a specific time range. Six selections
had no detected run, six had insufficient evidence for a verdict and one
received a named family. These results establish more precise interval
review. They leave automatic recognition on other performers, including
asynchronous fountain recognition, open.

On those same 13 selections, eight runs intersected seven passages. All eight
had time outside their usable fitted flights. The default report now gives the
longest such interval for all eight, up from zero. All 25 intervals in the
JSON matched an independent calculation from the flight endpoints. The other
six passages contained no detected run.

On a different development performer, reviewers saw staggered high throws
on alternating sides as well as shorter movements near the hands. The
recognizer abstained on the whole passage. It had 14 usable flights from 21
assigned arcs. The report now directs the reviewer to 4.32–4.92 seconds, the
longest interval without a usable fitted flight. On the first 12 seconds of
the earlier home recording, both reviewers saw holding and preparation, and
the analyzer found no run. These checks measure what a reviewer can locate.
Automatic recognition of pattern changes remains open.

[Review a selected passage](pattern-recognition.md#review-a-selected-passage)

## Drop signal timing on reviewed losses

A newly collected home recording contained two visible misses by the primary
juggler. Two model-assisted reviewers independently watched original frames
before seeing detector output. They agreed on an orange ball that passed the
receiving hand and bounced off a table, and on a dark ball that escaped a
second attempted reception. They also identified deliberate placement and
successful collection. An ambiguous bounce and the other person's reception
were excluded. This was one development session. Validation and final-audit
recordings stayed closed.

Each loss trial began about one second before the earliest plausible loss and
continued about three seconds after definite escape. The seven no-loss trials
covered 21.22 seconds of controlled juggling, collection and deliberate stops.
Both resolutions used the same source frames, model, confidence and live settings.

| Detector size | First diagnostic during orange-ball loss trial | First diagnostic during dark-ball loss trial | Diagnostic starts during no-loss trials | Visible drop confirmations during all nine trials |
| --- | --- | --- | ---: | ---: |
| 640 | None | None | 1 | 0 |
| 1,280 | 0.10–0.33 seconds after loss onset | None | 0 | 0 |

At 640 the engine sampled the two loss trials 43 and 45 times. Its only
diagnostic start in the reviewed windows occurred during controlled juggling
and was later retracted. At 1,280 the diagnostic in the orange-ball trial
also retracted. Neither resolution produced an advance signal. In a separate
check against visible ball centers marked from the source, increasing the
resolution raised the matches from 3/5 to 4/5 for the orange ball and from
0/4 to 1/4 for the dark ball. Those nine positions measure localization on
selected frames. We also projected the 1,280 diagnostic's fitted trajectory
onto the five marked orange-ball frames. It missed the marked ball on all
five, by 18–162 pixels in a 352-pixel-wide image. A signal close in time
would have given this tracker credit for the wrong flight. The next
comparison needs other performers and source-marked ball identities.

On an earlier phone recording, the first provisional signal arrived on the
last frame of the reviewed loss-onset bracket. The visible drop counter
changed **2.37–2.41 seconds after onset**. On a second previously reviewed
phone, two losses had no signal in the selected windows. These measurements
describe when the tracker could react to particular events. A candidate
appearing before a counter update can still be too late to warn a juggler.

The home recording has 12 missing presentation timestamps in its first
2,400 displayed frames. For replay, a lossless copy retained all 2,400
decoded pictures, preserved every available timestamp relative to the
first frame and used decoder best-effort timestamps for those 12 frames.
All marked boundaries had original timestamps. The replay container reported
2,399 frames, and the 1,280 detector found a ball on the 2,400th frame.
Saved-detection replay now checks an apparent overrun by decoding the video.
It accepts this last frame and rejects a detection beyond the actual end.
The trace, detector stream, review and timing report are bound to the exact replay file.
[Run the source-bound evaluation](drop-audit.md#measure-when-a-signal-reached-the-live-tracker)

## Following a ball across five frames

On a newly marked phone flight, per-frame contrast put a different region
first on every frame. The highest-ranked five-frame path followed the
descending green tennis ball on **all five frames**. It also followed a dark
ball on all five frames of a July recording, up from one first-ranked
position. The path search links observed component centers and ranks their
fit over the recorded time intervals. A reviewer can inspect all five
original crops and compare competing paths.

| Phone window | First-ranked individual regions on target | First-ranked unseeded path on target | With a reviewer-selected component |
| --- | ---: | ---: | ---: |
| Newly marked bright flight | 0/5 | **5/5** | 5/5 |
| July dark ball | 1/5 | **5/5** | 5/5 |
| Earlier bright tennis-ball flight | 0/5 | 0/5 | **5/5** |
| Earlier red-ball window | 0/5 | 0/5 | 2/5 |
| Second red-ball window | 0/5 | 2/5 | 2/5 |

The earlier tennis ball ranked 30th, 45th, 57th, 64th and 9th on individual
frames. The unseeded search kept the top 32 components per frame and
therefore could not recover the whole flight. Selecting the ball’s first
component allowed the local search to follow it on all five frames. In
the first red-ball window two frames lacked a component within the marked
radius. In the second window a visible red fragment lay outside the tight
center tolerance on the early frames. Those misses alone cannot establish
an identity switch.

On a synthetic camera pan, correcting for translation raised the ball from
first place in 15/28 windows to first in **28/28**. On a plain background
the translation estimate followed the only moving ball. Correction then
lost it in all 28 windows, while the fixed-camera search recovered it in
all 28. A moving face-like patch produced paths in every fixed-camera
window. Two objects taking over each other’s motion produced a first-ranked
identity switch in four windows. These are review proposals.

The marked phone windows became available **0.299–0.374 seconds** after
their first observation. The new bright flight was marked from source
pixels before scoring. It came from a different recording than the earlier
tennis ball and shares a recording with the second red-ball window. The
five selected windows are diagnostic examples.

We replayed the automatic counter separately. On the outdoor original at
640, the packaged tracker retained the eight pre-fix flights and the
recovered reception. Its one previously reviewed false catch was still
present. The cascade retained 177/177 complete flights, and the indoor
window retained 5/5 at both detector sizes, with zero extras in those
scored windows. On four other phone replays, all 66 confirmations
retained their trajectories and issue times. Fresh inference on two
phone originals also reproduced the previous detector rows and counts
(11 and five).
[Outdoor fragment and transfer checks](#checking-that-a-catch-survives-a-fragment-merge) ·
[Inspect paths or select a component](center-review.md#compare-five-frame-motion-paths)

## Distinguishing a ball from the background it uncovers

On a phone recording of a bright tennis ball, a motion component landed
near the marked ball on **all five frames** around its apex. None ranked
first. On one frame the highest-ranked region was on the juggler’s nose,
while the ball ranked 45th. The offline reviewer can now open either rank
and compare the same patch on the preceding, observed and following frames
with the background estimated from four surrounding frames. The original
color frames are available alongside those grayscale crops.

The tested score favors boxes whose pixels stand out more against their
immediate surroundings in the observed frame than in the estimated
background. All candidates are available for review, including negative
scores. The recording’s fifth subsequent frame supplies the final background
input.

| Test | Measured result |
| --- | --- |
| Abrupt move on flat background | On both the bright and dark scripted moves, the score ranked the occupied box ahead of newly exposed background on 12/12 frames. Ranking by brightness change alone won four and tied eight in each case. |
| Smooth gray prop over a checkerboard | For the known full prop boxes, the score favored newly exposed texture on all 12 frames. The actual component generator found a center near the prop on 4/12 frames. None of its boxes covered the full prop well enough to meet the 0.30 intersection-over-union criterion. |
| Three previously marked phone windows | The highest-ranked component missed the target at all three starting frames. It matched on 2/10 later marked frames. The ordinary tracker recovered no later marked positions from any of the six first-ranked seeds across the two tested proposal banks. |
| Additional phone with a bright tennis ball | The target appeared among 60–87 components per frame. It ranked 30th, 45th, 57th, 64th and 9th. The first-ranked regions were on the juggler’s clothing, face, fingers or footwear. |

These tests support inspection of occupied and newly exposed regions on
original footage. The score supplies no automatic catch or ball identity.
Across three complete phone videos, the default proposal bank reproduced
all 30,337 prior candidates over 1,929 frames. The phone positions were
marked on source footage with model assistance.
[Open a contrast comparison](center-review.md#inspect-a-changed-region-against-its-background)

## Starting a track from two motion fragments

A red ball on a November phone recording was visible on three marked frames.
Neither detector size put a box over its center. On the middle frame, two
nearby dark regions moved together. Their area-weighted center was **6.63
native pixels** from the ball, compared with **14.97 pixels** for the closest
eligible single region. The pair ranked first on this frame. The rule
produced no pair on either adjacent marked frame. It ran over the whole
video using the same settings and no spatial seed.

We started the pixel tracker from the box enclosing both regions. Its
ordinary track stopped on the next frame. The optional foreground preview
suggested four positions within **2.38, 2.73, 1.86 and 9.45 pixels** of the
frozen marks. Centering a box of the same size on the weighted center
increased the last error to 14.52 pixels. The proposal on frame 91 used
pixels through frame 96, **166 ms later**. All four positions (92–95)
were retrospective. The preview stopped at 96.

| Check on the same pairing rule | Result |
| --- | --- |
| Full first phone recording | 569 pairs on 293 of 740 frames. All six top-ranked proposals sampled across the recording were on clothing or hair. |
| Second phone recording | No pair on any of three preselected ball frames. A face-only region produced a false first-ranked pair on all three negative frames. |
| One striped synthetic prop | The pair center was within 0.07 pixels on all 20 scored frames. The closest individual component was about 11 pixels away. |
| Two separate props moving together | Both props were joined into one false first-ranked pair on all 20 frames. |

A further test compared the color between the two regions with their
surroundings. It rejected the true phone pair and every striped synthetic
prop. A small patch in the gap had identical original pixels in the striped
prop and separate-prop recordings on all 20 frames. The test also accepted
two regions of hair as a connected foreground object. We kept this filter
out of the proposal bank.

The optional bank preserves the original individual regions alongside the
pairs. The inspection shows when each seed and subsequent position becomes
available. The automatic detector and catch counter do not consume these
review proposals.
[Inspect a motion seed on original frames](center-review.md#find-a-starting-box-from-moving-fragments)

## December 3 comparing first-step candidates on the following frame

On a July phone recording, the ordinary tracker selected foliage. From the
same single starting box, three color regions qualified on the next frame.
The new review command showed what happened when each was followed for one
more original frame. Both foliage paths stopped. The second-ranked region
followed the ball to within **1.03 and 4.09 native pixels** of its two marked
positions. The extra evidence became available **41.6 ms** after the first
choice. It helped identify the ball with one starting mark.

We froze six starting boxes on three previously studied videos and compared
all twelve first-step candidates, seven of which belonged to other objects.
In four of six starts, exactly one path continued. Three of those paths
matched the marked ball on both frames, including the July foliage case.
The fourth picked the ball ahead of a face and a hand on the first frame,
but the next position overlapped the hand and remained uncertain. Two
starts on a July ceiling approach yielded no continuing path despite a
visible ball. Several of the six starting boxes cover overlapping frames
on that recording.

One further phone video was selected and marked before running the tool.
The ball was visible on both frames but its color joined the face, leaving
zero eligible first regions. All 709 marked interior pixels belonged to an
11,799-pixel component that exceeded the size limits and touched the search
boundary. The existing foreground preview suggested positions within
2.6 pixels of both marks. That test supplied a starting box. Without the
box, neither detector resolution proposed a region containing the ball's
center on any of the three marked frames. The unseeded temporal search
produced 7, 7 and 5 candidates, including pieces of the ball. The closest
centers missed by 13, 15 and 17 native pixels against a 10-pixel tolerance.
Each temporal measurement used about 166 ms of later footage.

In generated clips, one path continued after a competing square left the
frame. It also continued when a square *replaced* the target and when a
pixel-identical ball replaced it. A shape check caught the square in the
generated examples but could evaluate only one of the six field seeds.
The gallery therefore displays conditional paths for source review. The
automatic tracker and counter continue to use their ordinary decisions.
[Open the three-frame comparison](center-review.md#compare-a-choice-against-the-following-source-frame)

## December 3 previewing a ball merged with the background

The November clip that stopped before reaching the image edge failed because
the ball joined the background under the tracker's actual color mask. All
3,096 conservatively labeled ball pixels passed color filtering and the
3 × 3 opening. They belonged to a 139,885-pixel component that touched the
search boundary and exceeded the maximum area and side length. Comparing the
ball label's area with the minimum gate had missed this cause.

Separating the fixed seed color from its sampled surroundings produced a
5,422-pixel component on the ball. A broad trial used that separation on every
frame. It gained positions but lost two previously supported positions on
another clip, so that replacement was rejected. A narrower rule tries the
split only when the ordinary first successor has no usable component. It
requires one eligible separated region whose center belongs to an oversized
original component.

The public `--preview-merged-seed` option leaves the primary track and its
terminal stop unchanged. A separate, initially hidden overlay shows the
unconfirmed path. On the first November clip it proposed five supported
positions before stopping at the first clipped frame. On another November
clip it proposed one supported position, then stopped before the ball left
view. Native source pixels and original timestamps were checked. There were
**six supported provisional positions and zero clipped positions gained**.
Neither clip establishes an automatic catch or drop.

The narrower tracking trial preserved every one of 89 prior observations
across 36 original and synthetic windows, including their centers, times and
source-pixel hashes. It retained the known ceiling switch and other suspect
positions. The ordinary December flight stayed at eight supported
successors. Two prospectively selected windows on one additional original
phone video added no positions. One retained five supported positions and
one uncertain hand-overlap position. The other kept its initial ambiguous
stop. This is limited transfer evidence, with no new qualifying merged
first-step case.

The standard disappearance pairs at all four borders and the 16
reversal/re-entry scenes across two background seeds were unchanged. A
separate first-step adversary exposed the identity limit: after removing the
original prop, a source-identical replacement produced three false proposed
positions. The matched blank scene produced none. In a second pair, the
original was removed after two supported positions. The preview stopped at
removal and stayed stopped when the prop reappeared. Substituting an identical
prop instead produced three wrong-identity positions. The gallery exposes
these paths for review. Only primary observations feed the automatic counter.
[Use the optional source overlay](center-review.md#inspect-an-unconfirmed-path-after-a-merged-first-step)

Fresh 640-pixel inference with the release package preserved all eight
pre-fix outdoor trajectories and the one recovered reception. The original
failure reproduced on the old counter. It joined a ten-point flight to a
nearly stationary fragment, then discarded the merged fit at the gravity
check. The recovered fit follows the ball through all eleven marked positions.
The separate known false catch remained. The long cascade matched 177/177
complete flights with zero duplicates or unmatched catches, excluding its
opening partial. The indoor window matched 5/5 at both 640 and 1,280, with
zero extras. Four other phone replays preserved all 66 confirmation objects,
including their issue times.
[Outdoor source review and trajectory comparison](#december-3-outdoor-fragment-recovery-on-the-original-phones)

## December 3 tracking a ball at the image edge

On a November phone video, an experimental appearance tracker selected
**36,684 pixels on the first frame after the ball left view**. Its mask
had already spread beyond the ball. The tracker began with an outward
speed estimate of 60 pixels per frame. Its next two masks moved only
11 and 4 pixels sideways as the ball continued out of shot. A rule that stopped the track when its previous
mask was projected fully outside the image never triggered. Across 73
successor frames its output was identical to the appearance tracker.
On another July recording both versions followed 11/11 visible positions,
including eight frames where the bag clipped the top edge and turned back.
The July control came from the same outing as the earlier outdoor clips.
Source pixels and native timestamps were checked by decoding from frame zero.

Two new commands generate and score matched recordings of a reversal and
an exit followed by re-entry. In each pair the first **six frames are
identical**. A second prop of the same color stays visible in both clips,
and a screen later hides the focal ball inside the image. Each visible
pixel carries its scripted identity. We tested the released seed tracker
on eight pairs across four borders and two background seeds.

| Seed tracker on generated clips | Positions correct / visible | Out of view, any center | Fully occluded, any center |
| --- | ---: | ---: | ---: |
| Reversal, eight clips | 18 / 216 | No exit | 0 / 16 |
| Exit and re-entry, eight clips | 18 / 176 | 0 / 40 | 0 / 16 |

The seed frame is excluded. All **56 clipped positions** and all **136
visible positions after re-entry** went untracked. The 36 reported centers
landed on the focal prop. A trial allowing a clipped color component added
one correct position on each of eight scripted clips but changed none of
the eight original-phone cases with their preselected seeds. On the
previously examined July reversal, refining an earlier seed rectangle
allowed that same rule to follow three extra source-confirmed positions,
two of them clipped. The first rectangle at that earlier frame followed
the ceiling. The refined track still stopped before the bag reversed.
This result depends on the starting rectangle and came from a recording
already used to investigate the rule. On a further November phone clip
with six frames of visible approach before clipping, both trackers stopped
on the first successor, before reaching the edge.

A matched disappearance test exposed the cost of accepting the clipped
component. After three correct positions, the target was removed. With a
blank border both trackers stopped. When another prop of the same color
occupied the predicted position, the trial reported its center as the
original ball. The standard tracker abstained. The public benchmark
includes that replacement and its blank control. The tracking rule
remains experimental.
[Generate both clips and score a track](synthetic-data.md#follow-a-ball-at-the-image-boundary)

Fresh 640-pixel outdoor inference retained all eight pre-fix trajectories
and the previously recovered reception. A separate known false confirmation
remained. The long cascade matched 177/177 complete flights with zero
duplicates or unmatched reports. Both indoor sizes matched 5/5 with zero
extras in the reviewed interval. Replaying saved detections for four other
phone configurations preserved all 66 confirmation objects and issue times.

## December 3 verifying movement against original phone frames

An imported July review assigned eleven images to source indices **11 frames
too late**, about **0.446 seconds** on that recording. Seeking by frame number
on the variable-rate video returned a different part of the clip. The review,
its timestamps and its PNG checksums agreed internally. Decoding from frame
zero recovered every reviewed image byte-for-byte at its correct index.
The other two recordings kept their original indices. The pixel evaluators
now offer this original-video check, and the comparison below uses corrected
source indices. The discrepancy was in the imported evaluation data.

Across 20 phone frame pairs from three recordings and one synthetic
disappearance, a new review tool followed individual features drawn from the
marked ball and wrist. The comparison leaves the same features stationary.
On a July approach to the hand, optical flow landed **14 of 88** starting
ball features on marked ball pixels, compared with **11 of 88** if left
stationary. Five accepted endpoints landed on unmarked pixels. The other
69 failed the tracking checks.

| July source frames | Ball features sampled | On marked ball, stationary | On marked ball, optical flow | Ball movement relative to forearm |
| --- | ---: | ---: | ---: | --- |
| 155–156 | 27 | 8 | 6 | Insufficient hand support |
| 156–157 | 20 | 2 | 4 | 23.1 native pixels |
| 157–158 | 18 | 1 | 4 | 38.3 native pixels |
| 158–159 | 23 | 0 | 0 | Insufficient ball support |

Those were the only two pairs with at least three same-class endpoints for
both ball and hand. Occlusion prevented a firm judgment about sustained
retention on this reception. The recording was new to the pixel-mask study
but came from the same July outing as the earlier outdoor example. The
labels are model-assisted marks on visible interiors.

We also tested a tracker that required reliable optical flow before
continuing a segmented ball. On a November slip the previous appearance
tracker returned **36,684 pixels** after the focal ball had left the camera
view. The stricter tracker suppressed that false continuation but had already
stopped on the first of two still-visible frames. It also lost all three
visible falling positions before a July exit. On a synthetic disappearance
it eliminated 836 false wrist pixels. We kept the new comparison and
original-video verification in the review tools. The candidate did not
qualify for automatic counting or drop warnings.
[Inspect features on two original frames](center-review.md#check-where-ball-and-hand-features-move)

Fresh outdoor inference at 640 preserved the eight pre-fix trajectories and
the recovered ninth reception. The known false confirmation also recurred.
The long cascade retained 177/177 complete flights with zero duplicate or
unmatched catches, and both indoor resolutions retained 5/5 with zero extras
in the reviewed window. Four other phone replays retained all 66 individual
confirmations and their issue times.

## December 3 separating the bag from the wrist

We reran the outdoor phone video at 640 on the parent of the fragment fix and
on current main. The old linker combined the airborne observations with a
near-stationary fragment and lost the flight. The fix preserved the eight
original fitted trajectories and recovered just the bag visibly caught between
2.454 and 2.496 seconds. Its fitted trajectory passes within 8 native pixels of
all 11 marked airborne positions. A separate bag that fell past the hand had
already been counted on the old version. The other seven outcomes did not
receive a new visual review. [Original counter fix](https://github.com/follperson/juggling-tracker/pull/63)

We then marked visible bag, hand and background pixels on **six frames from two
recordings**. This lets us measure when a track lands near the bag but includes
the wrist. One experimental GrabCut tracker used a source box and an estimated
starting velocity per ball, then froze its appearance model. The ordinary
track's selected regions were reconstructed from its saved component areas and
centers. The source marks were model-assisted, drawn before scoring, with prior
center marks already known. The counts below cover marked interiors only.

| Source frame | Bag pixels covered, ordinary → experimental | Hand pixels included, ordinary → experimental |
| --- | ---: | ---: |
| Outdoor catch, first held frame | 0 → 1,110 of 1,154 | 0 → 252 of 725 |
| Outdoor catch, three frames later | 0 → 0 of 836 | 0 → 0 of 200 |
| Outdoor escape, first marked falling frame | 0 → 0 of 2,597 | 0 → 0 of 173 |
| November held ball, first mark | 5,701 → 6,231 of 6,231 | 222 → 1,123 of 1,123 |
| November held ball, two frames later | 4,228 → 4,710 of 4,710 | 46 → 313 of 1,452 |
| November falling ball, first mark | 2,929 → 2,962 of 3,004 | No hand pixels marked |

The experimental tracker followed the caught outdoor bag within 20 pixels on
three of four held frames. Ordinary tracking missed all four. But the new
method missed both outdoor falling positions and three of the six November
falling positions. Removing the target from a synthetic scene left the tracker
following 836 wrist pixels. We shipped the labeling and comparison tools.
This candidate did not qualify for automatic catch decisions or drop warnings.
[Label and compare prop masks](center-review.md#label-visible-prop-and-hand-pixels)

The cascade replay matched **177/177 complete flights**, with zero duplicates
and zero unmatched catches. Fresh detector runs on the original-speed indoor phone
matched **5/5** at both sizes, with zero extra eligible catches in the reviewed
window. Rerunning the detector on four other phone configurations preserved
**66/66 individual confirmations** with identical issue times. The indoor and outdoor source reviews cover selected intervals.

## December 3 following the ball through a receiving hand

The outdoor counter's recovered catch and its known false catch give us two
different outcomes on the same original recording. We checked whether the
pixel tracker could follow the specific bag far enough to tell them apart.
Source positions were marked or frozen before comparing tracker suggestions.
The radius for this check was 20 native pixels.

| Recording and reviewed outcome | Subsequent automatic positions |
| --- | --- |
| Outdoor, bag caught and carried | After a box drawn just before contact, all four carried positions landed on foliage, 65–152 pixels from the bag. Drawing a fresh box on the first held frame still yielded zero matches on the next three frames. |
| Outdoor, bag fell past the hand | The tracker missed both falling positions. A reviewer restarted on the first falling frame, and the tracker stopped on the second. |
| November indoor, ball already held | Ordinary tracking matched 4/4 marked positions. Selecting the first successor by hand matched the same three remaining positions. |
| Same November recording, different ball falling | Ordinary tracking matched 6/6. After one selection, all five remaining positions matched in both tracks. |

On the outdoor catch, the first held frame contained a dark region connecting
the bag to the hand and wrist. It exceeded the tracker's size limits and
touched the edge of the search area. The foliage passed the same checks.
Once the tracker chose it, the search area on each of the next three frames
ended above the carried bag. On the indoor recording both balls were already
visibly separated when tracking began. The outdoor evidence does not support
using this tracker to cancel a catch or issue a drop warning.

A new evaluation command compares successive reviewed restarts on the same
frames. It keeps ordinary errors made before each correction and records the
boxes used even when a reviewer declines every suggestion. On the previously
reviewed July foliage switch it credited three subsequent automatic matches
and retained the earlier wrong position and missing observation. In a
synthetic disappearance control it also identified the two frames where the
tracker kept reporting a position after the target disappeared.
[Score a sequence of restarted tracks](center-review.md#measure-what-a-restarted-track-actually-followed)

## December 3 outdoor fragment recovery on the original phones

Fresh 640-pixel inference on the outdoor phone confirmed the recovered catch
and retained all eight trajectories that the pre-fix live counter had reported.
The added flight passed through all 11 marked positions within 8 native pixels.
The bag was last seen free at 2.454 seconds and first seen held at 2.496.
The counter issued the confirmation at 3.951 seconds. A separate bag fell past
the hand and still counted as a catch, just as it did before the fix.

The live linker regression reproduced the lost flight on the revision before
the fix and passed on the current counter. We also ran the detector on four
other original recordings and compared individual live confirmations. The two July
640-pixel runs retained 9 and 17, the July 1,280-pixel run retained 26, and
the December 640-pixel run retained 14. All 66 matched the previous release
in full, including issue time. Replaying the pre-fix engine on the same
detector inputs also found all 66 fitted trajectories. These comparisons
check for newly introduced errors on recordings used in development.

The long cascade matched **177/177 complete flights** with zero duplicates or
unmatched catches. Its opening partial flight was excluded. At both 640 and
1,280, the indoor counter matched **all five reviewed trajectories**, with zero
extra eligible catches in that window. The five also matched the source
reception times within 0.14 seconds. Wider indoor intervals still had misses.
[Original fragment fix](https://github.com/follperson/juggling-tracker/pull/63)

## December 3 reviewing a ball that the tracker lost in foliage

On another July recording, the tracker's first step picked foliage 40.12
native pixels from the marked ball. The ball itself was the second candidate
in the same search. Using two source-drawn boxes to project the ball's motion
put that candidate first, 1.03 pixels from the independent visual mark.
The gallery lets a reviewer compare both candidates on the original frame
and select a box for the next track. Selecting the ball corrected that frame.
On the following frame the restarted tracker found two plausible regions and
stopped. The reviewer selected the ball a second time. From that second box,
the tracker followed it through all three remaining marked frames, within
2.4 native pixels each. Those three matches exclude both reviewer selections.

The other five usable starting pairs
kept their original first choice. Three further windows on a fourth recording
had too much occlusion to place the earlier box.

An experimental tracker that automatically continued from the two marked
positions recovered all five visible July positions and took the nine-window
total from 27 to 32 matches out of 47. In a controlled reversal, however,
it followed a decoy for four frames where the ordinary tracker kept the ball.
An automatic image-matching estimate also missed the July correction.
Motion ranking therefore requires a reviewer to choose the ball.
[How to compare and select candidates](center-review.md#choose-the-ball-when-the-first-step-follows-another-object)

## December 2 correcting the detector's starting box

Two agents marked nine ball boxes across four normal-speed phone recordings
and followed the same ball over the next five or six frames. They recorded
its visible center or its uncertain or occluded state before replaying
either track. Three other detector seeds landed on shirt folds or a ceiling
lamp. All three stopped before reporting a subsequent position.

On the 47 visible positions, using the reviewed box raised the number of
centers within 15 native pixels from **9 to 27**. All nine original matches
survived. The tracker also emitted five new out-of-radius positions where
it had previously stopped. Four were on the intended prop but away from
the marked center. The fifth landed on foliage about 40 pixels from a dark
airborne ball. The references are model-assisted visual marks. Some
November reference centers have 8–10 pixels of estimated uncertainty.

| Recording | Visible positions | Within 15 px, detector → drawn | Outside 15 px, detector → drawn | Missing, detector → drawn |
| --- | ---: | ---: | ---: | ---: |
| First July phone recording | 5 | 0 → 5 | 0 → 0 | 5 → 0 |
| Second July phone recording | 15 | 0 → 5 | 2 → 1 | 13 → 9 |
| First November phone recording | 9 | 1 → 5 | 0 → 2 | 8 → 2 |
| Second November phone recording | 18 | 8 → 12 | 4 → 6 | 6 → 0 |
| **Total** | **47** | **9 → 27** | **6 → 9** | **32 → 11** |

The source gallery now lets a reviewer confirm an observed center on one
frame or replace it on the image. In the first July window all five
confirmed positions survived export and import with their tracker origin.
The new comparison command excluded all five when they were supplied back
as reference marks. In scripted browser verification, placing a new center
on the ball replaced the foliage position and cleared the copied-center tag.
The export retained the overlay evidence and the Synthetic review method.
Each of the nine corrected boxes took an additional annotation. Elapsed
reviewer time was not measured.
[Review workflow and scoring command](center-review.md#confirm-a-tracked-center-and-compare-starting-boxes)

A separate trial measured the offset between the initial color region and
the center of the drawn box, then applied that same offset to later
positions. It gained two November matches and lost two others. The July
total also stayed unchanged.

The catch counter kept all 533 confirmations and their issue frames across
20 saved-input live replays. The long cascade matched 177/177 complete
flights. The indoor window matched 5/5 at both resolutions, with zero extras
in each scored interval. On the outdoor recording, the earlier fragment
recovery and the separate known false confirmation remained in the ledger.

## December 2 stopping a switch from a ball to a branch

On the outdoor phone a detector box covered the middle of a dark bag. In the
next frame the color region at its predicted center covered 3,824 pixels and
exceeded the size limits. The ordinary tracker then followed a smaller patch
on a branch. The optional color-conflict check stopped on that frame before
recording the branch as the ball. Two other known switches, to skin and
foliage, still occurred because their predicted pixels fell on background.
[How to inspect a color conflict](center-review.md#stop-when-the-predicted-pixel-and-the-selected-color-region-disagree)

Redrawing the seed around the visible ball on the starting frame corrected
two of the three first wrong positions. The outdoor branch case and a
December held-ball case came within four native pixels of the marked ball
center. The third outdoor case still switched to a different region. This
comparison used a reviewer-selected box and the existing tracker.

Across 24 detector seeds, that branch was the only observation the option
removed, with fixed or adaptive area. The labelled panels retained 55/119
correct positions with fixed area, 57/119 with adaptive area and 35/63 in
both modes on the second panel. Another 60 detector seeds across two
November recordings and a three-ball cascade preserved all 200 subsequent
observations per size mode. Seventeen of the 20 cascade seeds stopped before
another observation, which limits what that recording tests.

In a paired synthetic check, a small ball moved while a matching patch
occupied its old position. The ordinary tracker found the ball, and the
optional check stopped at the patch.

Fresh 640-pixel inference on the original outdoor video retained all eight
pre-fix flights and the recovered arrival. It also retained the separate
known false confirmation. Fresh detector runs on the July and December
phones reproduced every raw detection and all 17 and 14 live confirmations,
respectively. The July total still includes two previously reviewed escapes.
Across 20 saved-detection live replays, all 533 confirmations
kept the same trajectory and issue frame. The long cascade again scored
177/177, and the indoor window scored 5/5 at both detector sizes, with
zero extra catches in those scored intervals.
[Outdoor flight and source review](#december-2-outdoor-fragment-recovery-recheck)

## December 2 native crops from reviewed regions

A second panel followed 24 detector-selected seeds spread across three of the
same recordings. One new region showed a dark outdoor bag. Another showed
a green ball mixed with a hand. Twenty-one inspections stopped without a
proposal and one reached the end of the recording. Checking the intervening
frames also exposed three tracking errors before the tracker stopped. It
followed a branch, skin, or foliage beside a shirt while the ball was
elsewhere. These errors are distinct from judgements about the stopped frame.

Together the two panels supplied **seven distinct reviewed regions on six
recordings** from 51 inspections. The export command generated seven pairs of
lossless seed and proposal crops. Four regions contained an isolated ball
core, two contained both a ball and background or hand, and one remained
uncertain. A separate synthetic export yielded two known ball regions and
one containing a similarly colored background patch. Each saved PNG matched its native source rectangle pixel for pixel.
[Export commands and output](center-review.md#export-native-crops-with-their-reviewed-judgements)

## December 2 foreground review across recordings

Of 27 inspections on 16 original recordings, 15 stopped with no foreground
proposal and six reached the end of the requested window. Six inspections
showed a proposal. Two of them used the same starting ball region and showed
the same box on the same July frame. That left **five distinct regions on
four recordings**. Source review identified three isolated ball cores, one
ball mixed with fingers at release and one uncertain orange region against a
forehead. These were model-assisted judgements on selected recordings. An
empty proposal list supplied no evidence about whether the ball was visible.
[Source gallery and cohort command](center-review.md#review-a-collection-of-foreground-proposals)

A trial used forward and backward optical flow to check whether points on
the seed moved together before extending its track. It recovered three
visible ball positions across two synthetic controls. On the separate
119-position and 63-position panels it matched the existing tracker
at 57/119 and 35/63 respectively. It also missed all five marked positions
after the outdoor ball escaped the hand. The original videos supplied no
additional tracked positions to justify enabling this rule.

A second trial let a reviewer select the same ball at both ends of a short
interval. Reversing the tracker from the later selection added five wrong
interior positions and recovered zero additional correct ones across 48
scored marks in seven sequences. On the outdoor escape, it followed the
background as the ball moved away. The gallery uses the seed crop as a visual
reference while the reviewer decides what the original frame shows.

## December 2 collecting foreground proposal judgements

The source gallery now lets a reviewer record what a proposed region contains
on the frame where color tracking stops. On the indoor recording, the red
proposal enclosed the visible ball core. The blurred orange proposal above
the forehead was too hard to distinguish from skin. On a July phone, a third
proposal isolated the dark ball core but missed some motion blur. These were
model-assisted judgements on selected frames. [Collection and summary commands](center-review.md#review-foreground-proposals-at-a-stopped-frame)

Across 23 test cases with fixed and adaptive area tracking, the preview
preserved all 296 existing tracking rows. Fourteen of the 38 stopping rows
offered a region for review, with 16 boxes in total. On a synthetic clip,
one box contained the ball and a second contained a similarly colored patch.
An experimental tracker that automatically accepted a box followed the patch
after the ball disappeared. Restarting the tracker from four reviewed boxes
also recovered zero of 15 subsequent marked positions. The released preview
records the reviewer's judgement and ends the track at the original stop.

## December 2 outdoor fragment recovery recheck

Fresh 640-pixel detector inference on the original outdoor video reproduced
all nine live confirmations. Eight fitted trajectories matched those from
before the fragment fix. The sole addition followed the ball through all 11
marked positions with a median error of 2.55 native pixels. It was free on
frame 59 and held on frame 60. A different ball fell past the hand and still
received confirmation 3, leaving eight catches after the supplied reviews.

Across 20 live replay configurations, all 533 confirmations matched the
previous release in fitted trajectory and issue frame. All 57 whole-recording
results and event ledgers also matched. The long cascade scored 177/177 complete
flights, and the normal-speed indoor window scored 5/5 at both 640 and 1,280.
Each scored interval had zero extra catches. On the separate July recording,
all four additional automatic catches introduced by the fragment fix still
matched their source-reviewed flights. [Original fragment diagnosis and recovery](#recovering-a-flight-lost-in-a-fragment-merge)

## December 2 inspecting rejected color regions

Two indoor phone tracks stopped with the ball still visible. On red frame
714, the color mask connected the ball to skin. The resulting 15,117-pixel
region touched the bottom of the search area and exceeded both the area and
side-length limits. On orange frame 226 the 6,019-pixel region passed the size
checks but touched the bottom edge. Its center was only 24 pixels from the
marked ball, close enough to pass the 58-pixel scoring tolerance while still
including the face.

The source gallery now shows the actual search area, up to three rejected
color regions and the checks each failed. In 34 replays across 17 source
sequences it explained all 26 stops where no region passed. Each of the
260 tracker rows retained its original decision, position and time.
[Source review instructions](center-review.md#inspect-the-tracker-from-a-selected-ball)

## December 2 following a ball as its visible area shrinks

On one November phone recording a ball was still visible when its track
stopped. The starting rectangle included motion blur, so the tracker required
a color component of at least 2,392 pixels. The ball occupied 2,232 pixels
on frame 1017. With the new optional `inspect-seed-track --adapt-area`, the
reviewer can use recent measured component sizes to follow the ball. The
tracker recovered frames 1017 and 1018, within 2.6 and 8.9 native pixels of
the marked centers, then stopped on frame 1019.
[Source review instructions](center-review.md#inspect-the-tracker-from-a-selected-ball)

| Reviewed source positions after the starting frame | Fixed size | Adaptive size |
| --- | ---: | ---: |
| Original 12 sequences across nine recordings, including the November fall | 55/119 | 57/119 |
| Five additional sequences across four other recordings | 35/63 | 35/63 |

The two November frames account for the entire gain on these source-rectangle
tests. All other scored positions kept the same outcome and neither method
placed a center outside the 3%-of-image-height tolerance. A separate check
started from 86 detector boxes across three phones. Eight extra positions
appeared on one December recording. On visual review six followed a ball
at the hand and two followed a ball rising near the face. Some starting
points covered the same episode.

A controlled video showed why this option needs source review. When the
target disappeared and a separate, smaller spot of the same color remained
nearby, the adaptive tracker followed the spot for two frames. The fixed-size
tracker stopped immediately. Fixed size remains the default. The adaptive
gallery identifies the first frame where the tracker accepted a smaller
component so the reviewer can check ball identity. Catch counting uses its
existing logic.

## December 2 tracking a ball from a source rectangle

On a November phone recording, the detector missed a falling ball at the
start of its descent. Drawing a rectangle around it in the source gallery
let the pixel tracker follow it on all three subsequent reviewed frames.
Its centers were 3.8, 6.4 and 9.6 native pixels from the source marks.
For the December slip, selecting either the rectangle or the correct raw
detector row found all nine subsequent marked positions.
[Source rectangle instructions](center-review.md#inspect-the-tracker-from-a-selected-ball)

We compared the two ways of starting the same tracker on 12 short sequences
from nine recordings. Each rectangle was selected on the starting frame
before running the tracker. The detector comparison used the highest-confidence
proposal near the starting mark, when available. A match required the predicted
center to be within 3% of the source image height of a definite reviewed mark
after the starting frame.

| Initialization | Matched positions | Outside tolerance | Missing positions |
| --- | ---: | ---: | ---: |
| Detector proposal | 51 | 0 | 68 |
| Source rectangle | 55 | 0 | 64 |

Six positions became trackable across the November fall and a cyan ball moving
into a hand. On a different November fall, the rectangle lost two positions
that the detector seed tracked. Its larger box included motion blur, raising
the minimum component area above the size of the ball on the first lost frame.
Of the 69 marked positions where a ball was held, the rectangle tracked 15.

In a separate catch-counter replay all 533 confirmations across 20 live
configurations kept their fitted trajectories and issue times. At 640 the
outdoor phone retained all eight pre-fix trajectories plus the recovered
catch. The existing source review still removes a different false confirmation.
The long cascade again scored 177/177, and both indoor sizes scored 5/5,
with zero extras in each scored interval.

## December 2 carry and escape benchmark

A ball moving down in the image can still be in the juggler's hand. We compared
two ways to flag a fall on **45 source reviews from 15 recordings**. The first
measured the ball's downward movement. The second required the ball to move
down relative to the receiving palm and farther away from it. The new
`reception-benchmark` command scores both on the same marked positions and
reports every frame it could not assess. [Benchmark instructions](center-review.md#compare-falling-balls-with-balls-carried-downward)

The November phone recordings were grouped together for evaluation. In the
table, each observation is one marked ball in one source frame. A single fall
or carry can contribute several observations.

| Motion rule on the November recordings | Held frames flagged / assessed | Falling frames flagged / assessed |
| --- | ---: | ---: |
| Ball moves down, with a visible ball and palm | 5 / 15 | 15 / 15 |
| Ball moves down and away relative to the palm | 0 / 15 | 1 / 15 |
| Ball moves down, with ball positions alone | 7 / 17 | 15 / 15 |

There were 25 held and 19 falling target observations. Missing positions or
insufficient continuous history account for the remaining observations. The
palm rule removed five flags on retained balls but missed 14 of 15 assessable
falling positions. Using half or double the assumed position errors moved its
falling result to 2/15 and 0/15 respectively. For the primary comparison older
reviews used an assumed radial error of 1% of display height for each object.
New reviews used the estimated center errors recorded by their reviewer.

Six new model-assisted reviews cover four original phone recordings. On one
November recording absent from the earlier paired-review set, two independent
model-assisted reads identified the same falling ball and a later retained
ball. Their shared center marks agreed within the first reader's stated bounds
on five frames. The readers differed on when the fall first became clear.
These recordings share a practice day with other November cases.

We also tested how much of the motion an image tracker could observe from one
marked starting ball. Across six recordings the detector returned a proposal
near the marked center on 24 of 74 subsequent reviewed positions. The tracker
followed the intended position within the scoring radius on eight. Suppressing
overlapping detector boxes increased that to eleven on the same development
data. It recovered none of the ten positions on the newly reviewed November
recording. These results support keeping source review for escape decisions.

The automatic counter reproduced all 533 confirmations and issue clocks across
20 saved live configurations. The cascade matched 177/177 complete flights
and the indoor window matched 5/5 at both detector sizes, with zero extras in
all three scored intervals.

## December 2 outdoor replay and false catch corrections

Replaying the outdoor phone at 640 pixels reproduced eight live catches before
the fragment fix and nine after it. Both live matching modes kept all eight
original fitted trajectories. The added throw followed the ball within 2.55
native pixels at the median across eleven marked frames. The ball was free on
frame 59 and in the hand on frame 60. The counter issued this catch on frame 95
at 3.951 s. Whole-recording analysis still counts four automatically and credits
this particular reception after source review. [Fragment recovery](#recovering-a-flight-lost-in-a-fragment-merge)

A different ball in the same recording fell past the hand and also received a
live confirmation. A new command compares source-marked descents against every
confirmation in the saved session and returns a corrected total. At the default
20-pixel radius it produced the following results with existing model-assisted
source reviews. Other catches in each session still await full adjudication.
[Recorded-session review instructions](live-catch-review.md#correct-a-saved-live-session-total)

| Recording | Automatic live total | After supplied reviews | What changed |
| --- | ---: | ---: | --- |
| Outdoor, 640 | 9 | 8 | Removed confirmation 3. The recovered catch on frame 95 stayed. An earlier escape had no matching confirmation. |
| Separate July phone, 640 | 17 | 15 | Removed confirmations 15 and 17 for two different balls that fell. Reversing the reviews or repeating one produced the same total. |
| December phone, 1,280 | 16 | 15 | Removed confirmation 16 for the marked slip. |
| Same December phone, 640 | 14 | 14 | The same marked slip had no matching confirmation. |

Two attempts to recognize escapes automatically fell short. An extra detector
pass on a fitted 640-pixel crop found neither of the two marked falling positions
in each of the outdoor and late July escapes. An appearance tracker followed the
July ball for the first falling frame and lost it at the second. It missed both
outdoor frames. Both trials used fits from the saved session. Their results
support keeping the removal in retrospective source review.

The automatic counter reproduced all 533 saved confirmations across 20 live
configurations and all 57 offline results across 14 original recordings and
synthetic controls. Comparison used fitted trajectories as well as counts. The
long cascade scored 177/177 complete flights, and the original-speed indoor
window scored 5/5 at both 640 and 1,280. All three scored intervals had zero
extra catches. The separately documented four automatic July additions since the
fragment fix still match their source-reviewed trajectories.

## December 2 reception review

Matching live confirmations to uncounted offline flights identified **five
additional source-reviewed catches** across two phone recordings. On each
recording one of the matching live confirmations followed a ball that fell
past the hand. Treating every match as a catch would have added both misses.

| Recording at 640 pixels | Automatic offline | Uncounted fits also confirmed live | Saved outcome after source review |
| --- | ---: | ---: | --- |
| Outdoor | 4 | 4 of 5 candidates | 7 total. One earlier acceptance carried over. Two more balls were visibly retained, one escaped, and one candidate remains pending. |
| Separate July phone | 11 | 4 of 11 candidates | 14 total. Three additional balls were visibly retained, one fell in front of the performer, and seven candidates remain pending. The automatic baseline includes a previously documented false catch. |

Across ten replay configurations, 23 of 39 uncounted candidate fits matched a
live confirmation exactly. The comparison used the observed flight interval
and fitted trajectory, so a window-local ID change could not swap in another
ball. These configurations include two detector resolutions and two half-rate
replays of the same December performance. The eight matched flights in the
table received model-assisted visual review on original frames; the other 15
matches were outside that review. [Review procedure](center-review.md#review-a-suggested-catch-and-save-its-contact-interval)

Measuring the receiving hand explained why the offline counter missed the
earlier outdoor catch. At the earlier successful reception, the receiving palm was about
405 pixels below the whole-recording hand line in the 1,920-pixel image. An
automatic pose estimate put the palm within about 10 vertical pixels of the
visual mark on the last free frame. On a separate December slip, the prop came
within about 11 pixels of the marked palm center and then fell. A ball reaching
the hand is compatible with either outcome.

The long cascade still matched 177/177 complete flights. The original-speed
indoor phone still matched 5/5 at each resolution. Neither scored interval
gained an extra catch.

## December 1 evaluation

| What changed | Measured result | What the evidence covers |
| --- | --- | --- |
| Catch reconstruction | Across 22 recordings, matches rose from 1,016 to 1,160 of 1,485 complete flights. Duplicate or unmatched reports stayed at ten. | Track-derived references from the development corpus. The 177/177 cascade is one of these recordings. |
| Contact timestamps | On three reviewed cascade catches, errors fell from 249, 315 and 260 ms to 44, 177 and 0 ms. Since flight seeding they are [90, 209 and 441 ms](cascade-apex-recovery.md#after-flight-seeding). | These are distances to the first-contact interval. The gain on the ordinary-speed development panel was smaller than one frame. |
| Half-rate catch review | Source review retained the genuine catch displaced on each replay. The gallery now shows 137 original frames omitted from the even sample and 123 from the odd sample. | Both samples use the same performance. Other phones gained zero catches, and the December and July recordings retained known false catches. |
| Dark-prop localization | On one indoor flight, the v3 detector missed all eight marked positions at both sizes. A new offline motion method returned a candidate near the ball on all eight frames. On a second phone clip it covered 21/23 airborne marks. | This provides positions to inspect. The method also selected hair, clothing and moving held props. Neither detector size reported the marked reception on either clip. |
| Fragment merging | The 640-pixel extractor now follows the missed outdoor ball on 11/11 marked frames. Live replay counts it automatically (8 → 9); full-video analysis credits it after source review (4 → 5). A different phone gained four automatic catches, all four visibly retained. | The original-speed indoor window remains 5/5 at both sizes and the complete cascade remains 177/177, with zero extras in those scored intervals. [Fragment merge evaluation](#recovering-a-flight-lost-in-a-fragment-merge) |
| Pattern recognition | On 35 recordings, twelve-second windows identified cascade-like passages in two runs whose whole-run pattern was undetermined. | Of 252 occupied windows, 45 were cascade-like, three showed alternating landings and 204 were undetermined. Advance drop-warning accuracy remains unmeasured. |

The phone annotations are model-assisted and await independent human review.
The measured catch gains apply to the scored recordings and intervals.
[Integrated counter update](https://github.com/follperson/juggling-tracker/pull/58) ·
[Source-reviewed recovery](https://github.com/follperson/juggling-tracker/pull/59) ·
[Original-frame gallery](https://github.com/follperson/juggling-tracker/pull/60) ·
[Pattern-window evaluation](pattern-recognition.md#measured-window-coverage) ·
[Dark-prop measurements](#dark-prop-localization-and-catch-recovery)

## Offline defaults and opting out

`analyze` now enables regular-cascade reconstruction, stable-apex recovery and
motion-based contact-time estimation. Disable them independently with
`--no-recover-regular-cascades`, `--no-recover-stable-apexes` and
`--no-estimate-contact-times`. Contact timing changes the replay clock while
retaining the counted arc and its original crossing time.

Full-frame, stride-one fresh detector analysis also learns prop appearances
from counted flights and examines source pixels for additional color-supported
runs. This adds video passes and can change counts. Use
`--no-recover-color-runs` to skip it. Saved-detection and strided runs require
explicit `--recover-color-runs` to request that source-pixel work. Replaying
saved detections alone therefore does not reproduce an analysis that used it.

Across 22 Meschke development recordings, geometric complete-flight matches
rose from 1,016/1,485 to 1,160/1,485. Both versions produced ten duplicate
or unmatched reports. An independent comparison over the shared recording span
found the same 144 recoveries with one fewer reference flight. Seeding each
flight from its own apex later raised the matches to 1,273, with 14 duplicate or
unmatched reports. [Results after flight seeding](cascade-apex-recovery.md#after-flight-seeding)
Before that change, detector choice mattered on the long cascade. The
1,280-pixel variant matched 109/177, and a different checkpoint matched 176/177. [Detector comparison](cascade-apex-recovery.md)

Motion-based timing brought three reviewed cascade events closer to first
contact. Their distances from the contact intervals fell from 249, 315 and
260 ms to 44, 177 and 0 ms, respectively, while the count stayed at 177/177.
Since flight seeding they are [90, 209 and 441 ms](cascade-apex-recovery.md#after-flight-seeding).
On the ordinary-speed development panel the timing gain was smaller than one
video frame. These measurements concern the timestamp assigned to a catch.
The counter can issue the confirmation later. [First-contact timing](cascade-apex-recovery.md#first-contact-timing)

Recovery has a compute cost: three interleaved saved-detection runs of the
205-second long cascade had median counting times of .21 seconds before and
.84 seconds after reconstruction. Adding motion timing raised the later pass
from .83 to 1.71 seconds. These timings exclude decode and inference. Automatic
color recovery reads source pixels and incurs additional unmeasured work here.

## Practice-video tradeoffs

Automatic offline color recovery restored a five-contact indoor diagnostic
window and added further visually confirmed receptions across the recording.
Explicit profiles and source-motion support also recovered catches from an
otherwise empty phone analysis. Gains transferred unevenly: nearby recordings,
dimmer props, lower frame rates and moving hands still produced misses, early
timestamps and ambiguous ball identities. The receipt and review commands
make those failures inspectable; color alone cannot establish a retained catch.

Live color enrollment remains opt-in with `--learn-colors-for`. A separate
`--color-calibration-imgsz 640` can support a primary 1,280-pixel detector that
otherwise abstains during calibration. On an indoor development replay this
recovered eighteen source-reviewed receptions, including all five in the marked window.
The long cascade retained 177 complete flights. Other phone replays gained no
confirmed catches, so this does not establish cross-session transfer.
`--preview-color-catches` shows tentative cues that may later be withdrawn.
See [enrollment and source-binding requirements](flight-color-enrollment.md).

Persistent live catch matching remains experimental with
`--catch-matching persistent`. In a 22-recording diagnostic against time
matching, it reduced duplicate confirmations from 76 to two while net matched
references fell from 1,223 to 1,222. It also retained false catches on occluded
losses. Provisional drop traces can describe successful catches, and a fitted
crossing may precede physical loss and actual confirmation by seconds.
Use [source review](center-review.md) and the live confirmation ledger to
separate estimated event time from when the counter issued it.

A simulated cascade exposed a second failure. With detections every other
frame and four seconds of idle time, persistent matching reported 11 catches
and a drop for ten catches and a slip. The ball fell past the hand after
contact, so the fit of the incoming flight never grew longer. Persistent
matching now discards the pending catch on that exact fit. If the free fall
is still evident at the usual catch deadline, the same fit cannot restore
the catch when a later window loses sight of the fall. The simulation now
reports ten catches and one drop. An early descent that clears before the
catch deadline still allows a subsequent observed catch.
This does not retract a catch already issued, match a changed fit, or change
the default matcher.

The opt-in `balls propose --ballistic-apex` command exports candidate ball
positions around the top of a throw. Both camera motion and a carried prop can
produce a plausible trajectory. The offline review command can use these
positions to propose an earlier catch. [Review workflow](../README.md#review-a-missed-brightly-colored-ball)

## Reproducible public controls

Tracking tools measure how long the detector follows a ball through one
flight and where its assigned identity changes. A fitted path can still
switch to a different prop near a hand. That matters for both the catch count
and any warning that the ball is about to drop. [Within-flight continuity](tracking-continuity.md),
[track identities](offline-track-ids.md), [merging color profiles](registered-profile-merge-study.md)

On the original 25-recording panel, six whole runs were cascade-like, two
showed alternating landings and 17 were undetermined. All five labeled
three-ball cascades were in the cascade-like group.

The December 1 version located regular throws inside a run whose overall
pattern was undetermined. On 35 recordings, four-second windows yielded four
cascade-like verdicts among 722 occupied windows. At twelve seconds, it
reported 45 cascade-like and three alternating-landings verdicts among
252 windows. The December 5 boundary correction revised those totals to 43
and two. In the earlier version, two recordings gained a local cascade-like
verdict despite an undetermined whole-run result. In one, the original ball tracks showed a
steady warm-up followed by high and low throws. The real six-ball fountain
still lacked enough release evidence for a fountain label. Recognition on
new performers and advance drop-warning accuracy remain unmeasured.
[Window coverage and source checks](pattern-recognition.md#measured-window-coverage)

[Seeded synthetic controls](synthetic-data.md) expose physical IDs, masks,
occlusion, carried props, drops and continued juggling. Their truth supports
reproducible failure probes from this snapshot. They do not establish realistic
hand-contact accuracy. A [small fine-tuning pilot](synthetic-finetune-pilot-2026-11-26.md)
lost real center recall in both real-only and mixed arms, so neither fine-tuned
checkpoint replaced v3. Private recording registers, source hashes, per-frame
annotations and experiment receipts are outside the public release.

## Low-frame-rate catch displacement

Merging color positions into the primary detector changed the fit of an
existing catch on the even-frame indoor replay. A single added position was
sufficient to remove it. On the odd-frame replay the flight still fit, but
observations earlier in the run shifted the estimated receiving height. Its
projected contact moved from 137 to 163 ms beyond the last observed point,
crossing the counter's 150 ms limit.

The experimental offline `reconcile-prefix` command preserves the primary
replay and looks for earlier flights in a separate replay with color positions.
The two replays must agree on two consecutive primary flights. A proposed
earlier flight needs supplemental positions on both sides of its apex. The
report records the estimate, the later frame when the two replays agreed, and
the supporting frames. The detector uses future frames. These times measure
recorded-video reconstruction.

The two rows below sample the same indoor performance. “Whole replay” counts
every report. The five-catch window has source labels for individual receptions.

| Half-rate replay | Previous mixed detector, whole replay | Current automatic, whole replay | Current after source review, whole replay | Five-catch window, automatic → reviewed | Extras in reviewed window |
| --- | ---: | ---: | ---: | ---: | ---: |
| Even frames | 18 | 8 | 19 | 0/5 → 1/5 | 0 |
| Odd frames | 19 | 9 | 20 | 0/5 → 3/5 | 0 |

All eight even-frame and all nine odd-frame primary confirmations kept their
fitted flights, estimated times and issue frames. On each replay, eleven
additional flights matched eleven previously reviewed retained receptions.
The one-catch gain over the previous mixed detector came from keeping the
genuine later catch it had displaced. The eleven additions in each row can
overlap across rows because both sample the same recording.

### Original-speed checks and transfer

With the saved calibrated live session supplied via `--baseline-session`,
the command preserved all 30 indoor confirmations at 640 pixels and all 23
at 1,280. At each size, five landed in the marked window and all five matched
distinct reviewed receptions. Supplying 194 additional color positions mapped
back to the original frames added zero confirmations. Replaying the primary
detector alone missed all five at both sizes.

| Other phone replay | Primary reports before and after | Matched retained receptions | Newly confirmed |
| --- | ---: | ---: | ---: |
| December, original rate, 640 pixels | 13 | 3/6 | 0 |
| December, original rate, 1,280 pixels | 14 | 5/6 | 0 |
| December, half rate, 640 pixels, even frames | 12 | 4/6 | 0 |
| December, half rate, 640 pixels, odd frames | 11 | 3/6 | 0 |
| July, original rate, 1,280 pixels | 23 | Whole recording partially labeled | 0 |

The December 1,280-pixel and both half-rate replays still counted a known
slip. The July replay also kept a known false catch. Two source-reviewed
setup and held-prop windows yielded zero reports. Neither generated
supplemental color positions. On a separate native 15 fps archive recording,
the earlier mixed replay emitted three ambiguous reports. The new command
added zero and still missed the marked green reception.

### Why source review is required

In a synthetic pair, the released props and the continuously held props
followed nearly identical paths. Each sequence produced twelve candidates.
A slipped prop also produced a candidate at 15 fps, and both the slip and
the floor bounce produced candidates at 24 fps. Without source review, these
controls contributed zero additional confirmed catches.

A reviewer can mark a candidate retained after following the released prop
into the receiving hand on the original frames. The decision is tied to the
video, detector inputs and fitted trajectory. The command preserves a saved
calibrated baseline when supplied and withholds candidates if raw replay
produces a different primary sequence. [Implementation and regression tests](https://github.com/follperson/juggling-tracker/pull/59/files)

### Reviewing the frames that sampling omitted

The new offline `prefix-review` gallery shows consecutive original frames
around estimated contact and identifies the later frame when the counter
issued the proposal. On the indoor recording, each half-rate sample kept
453 of 906 frames. The odd sample started 33.28 ms after the original.
The exporter verified every sampled frame against the original pixels and
timestamps before displaying the missing context. A reviewer can toggle a
fitted-position overlay. On an omitted frame that position is interpolation.
[Gallery command and review workflow](../README.md#review-a-missed-brightly-colored-ball)

| Indoor replay | Candidates | Distinct original frames shown | Of these, omitted from the detector input | Automatic catches | Catches with prior reviews restored |
| --- | ---: | ---: | ---: | ---: | ---: |
| Even frames | 11 | 275 | 137 | 8 | 19 |
| Odd frames | 11 | 247 | 123 | 9 | 20 |

Each gallery shares frames across overlapping candidate windows. Every exported
image matched the corresponding original frame pixel for pixel. In a browser
round trip, changing one retained decision to uncertain reduced the reviewed
totals to 18 and 19. Loading a decision file from the other sampling phase
was rejected. These checks reused the existing model-assisted decisions.
Independent adjudication and whole-video precision remain open.

### Can nearby pixels tell whether a ball is held?

A three-frame rule looked for foreground touching the edge of a ball. In two
synthetic sequences with identical ball paths, the rule called 18 of 156 held
windows free and 69 of 156 airborne windows attached. On ten previously marked
airborne paths in the indoor phone video, it called 67 of 107 windows free,
16 attached and 24 uncertain. At least one false attachment occurred on five
of the ten flights. Moving the marked center by 12 native pixels in each of
four directions changed the outcome for 65 of 107 windows in at least one
direction. These overlapping windows came from one recording and used
model-assisted center marks. The cue remains experimental.


## Dark-prop localization and catch recovery

A reviewer marked one retained reception and a separate carried interval on
the original frames before inspecting predictions. Both v3 resolutions missed
the reception and localized the incoming prop on **0 of 8 marked frames**.
Neither counted a catch during the eleven-frame carry. The marks come from
an earlier development recording and await independent human review.

Supplying only those eight marked centers let the 640-pixel replay fit the
flight within a median 3.31 native pixels. Its estimated hand height still
prevented a catch. At 1,280 pixels the fitter linked all eight centers and
then rejected the arc because its acceleration differed from the other fitted
flights. These interventions locate failures after detection. They use
reviewer-supplied information and contribute zero automatic recoveries.

The existing motion detector also returned zero proposals on the eight marked
frames. An experimental filter for small dark regions produced 227 proposals
across those frames. Its two candidates near the marked ball both merged the
ball with the juggler’s hair. The experiment produced no isolated track of
the ball.

### Locating the prop in original phone frames

The offline `balls propose-temporal` command compares each frame with four
nearby frames to find small regions that darkened. It needs five future
frames, about 0.21 seconds on these July recordings. It exports source
timestamps and candidate boxes for review. [Command and output format](center-review.md#offline-temporal-silhouettes)

On the eight indoor frames, the method returned **206** candidate regions.
Source crops showed some of the moving ball on all eight frames. One image
split the ball into two pieces, and several boxes also included hair or face
pixels. On two of those frames alone, visual review identified 38 boxes on
the juggler’s checked shorts. The method also returned 283 boxes in an
eleven-frame carry. This volume of unrelated motion makes it unsuitable for
issuing catch confirmations on its own.

A second recording from the same day showed two dark props outdoors against
foliage. The reviewer marked their airborne centers and followed the first
prop into and through a retained catch before viewing predictions. The
matching radius was 37.8 native pixels. A candidate could match only one
mark per frame, including during the overlap between the two flights.

| Method | First flight | Second flight | First prop carried after contact | All boxes across 19 marked frames | Boxes without a matching mark |
| --- | ---: | ---: | ---: | ---: | ---: |
| v3 at 640 | 11/11 | 9/12 | 0/3 | 71 | 51 |
| v3 at 1,280 | 7/11 | 5/12 | 0/3 | 41 | 29 |
| Temporal regions | 9/11 | 12/12 | 1/3 | 622 | 600 |

Before the fragment merge fix, neither v3 run reported a catch in the two-second review window. At 640,
all eleven observations on the first flight survived initial filtering. The
fitter built an accurate ten-point arc, then merged it with a later
near-stationary group of points. The merge reduced its estimated vertical
acceleration below the accepted range, and the extractor discarded it. At
1,280, the seven-point arc fit the marked ball to a median 1.38 pixels, but
the estimated receiving height was above the apex. The event logic therefore
found no crossing. These are two distinct ways that accurate ball positions
can still yield a missed catch.

The 600 unmatched temporal boxes give a sense of the
review workload. Only two flights and three carried positions were labeled,
so whole-frame precision cannot be calculated. Both July clips had prior
development exposure. A new performance with independently labeled flights,
hand contacts and non-ball movement is needed to measure transfer.

### What color and tracking controls explain

In 21 synthetic scenes, changing the ball color preserved every instance mask,
annotation, scripted event and trajectory in each paired comparison. Across
three cascade seeds, the 640-pixel detector matched **249/394** visible centers
for charcoal props versus **159/394** for the default palette. These scenes
made the dark props easier for v3 to locate. The missing ingredient in the
phone recording remains open. [Paired synthetic controls](synthetic-data.md#paired-ball-color-measurement)

On the charcoal scenes the temporal method matched 369/394 centers in flight
and 442/558 centers while the balls were carried. Both methods returned zero
boxes on 186 frames of static, ball-free backgrounds. The real phone frames
with moving clothing were a harder control.

A separate tracker initialized with a manually supplied center followed four
of seven subsequent indoor positions before losing the prop. Outdoors it
followed one of ten subsequent positions on the first flight and six of
eleven on the second. A different tracker that checked its motion in both
directions followed stationary foliage through all eleven labeled positions
of a missed flight. These trials gave no basis for adding a catch from a
tracked patch alone.

## Recovering a flight lost in a fragment merge

In the first outdoor flight above, the 640-pixel detector saw the same prop
rise and descend. Its ten-point fit was accurate until the extractor joined it
to a later, nearly stationary fragment. The joined path had too little vertical
acceleration to survive the gravity check. Simply rejecting more merges made
a known December slip count as a catch. In the original frames, that ball
passed below the hand and fell to the grass.

The extractor now keeps a supported constituent when a joined fit distorts
its observed trajectory and then fails the recording's gravity check. It
also recognizes two successive, separately witnessed apexes. Each restored
flight must pass the original fit-quality and gravity limits. The outdoor
fit now follows all eleven marked positions through the final free frame,
with a median error of 2.55 native pixels.

| Recording or panel | Before | After |
| --- | --- | --- |
| Target outdoor recording, 640 pixels | 4 automatic catches, marked reception missed | Same 4 automatic catches with identical times and fits. Reviewing the marked reception brings the total to 5. |
| Separate July phone, 640 pixels | 7 automatic | 11 automatic. Source review confirmed all four additions and all seven original fits were preserved. A previously counted slip remains. |
| Normal-speed indoor phone with color recovery | 5/5 in the labeled window at each size | 5/5, zero extras at both sizes. The complete analysis is identical at 640 and 1,280. |
| Long cascade, 640 pixels | 177/177 complete flights | 177/177, zero duplicates or unmatched reports. One opening partial flight is excluded. |

The marked outdoor reception still sits below the counter's estimated hand
height. Neither detector size followed the ball reliably after contact.
The review command places the fitted flight alongside the original frames.
The last free frame was 59, the first visibly retained frame was 60, and
the ball stayed in the hand through frames 61–63. Accepting only that
reception yields four automatic catches plus one reviewed catch. Reopening
the saved decision preserves the total. [Reviewing an uncounted fitted flight](center-review.md#review-a-suggested-catch-and-save-its-contact-interval)

Across 57 replay inputs, the other 55 produced identical complete results.
The panel includes phone recordings, alternate detector inputs and controls.
On the 22 recordings with track-derived flight references, the scores for
each recording matched the baseline. These are development recordings with
model-assisted review of the phone contacts.

A separate replay of 113 saved detector streams found zero changes in run,
catch or drop totals. Four streams changed fitted geometry or timing. Two
were versions of the target outdoor clip. The other two were webcam recordings
where all six and all five previously counted fits survived, respectively.

In live file replay the whole-recording rule initially exchanged one real
outdoor reception for another, leaving the total at eight. Retaining both
fitted throws across all windows recovered the missing ball but displaced
two genuine receptions on the July transfer recording. The released live
rule follows the specific flight that survived the bad stationary-fragment
merge. If a later fit tries to combine it with a separately witnessed throw,
both constituents must pass the fit and gravity checks.

On the target, live replay went from **8 to 9 automatic catches** at 640.
All eight original counted trajectories remained, including the reception
immediately following the recovered ball. The new report estimated contact
at 2.413 seconds. Source review placed it between 2.454 and 2.496 seconds.
The counter issued the report at 8.318 seconds, about 5.8 seconds after
contact. The issue frames for the existing catches stayed the same and their
estimated times moved by at most 25 ms. The time-based matcher, which was then
the default, and the opt-in persistent matcher both gave this result. On the six other tested
live replays, each matcher preserved its complete baseline confirmation
ledger. The whole-recording analysis continues to use its separate receiving
height and supports the fifth outdoor catch through explicit source review.

A synthetic 25 fps regression now exercises the stationary-fragment failure
through the live analyzer, including its normal fragment linker. The scene
has six genuine flights and a stationary group of detections near the second
flight. The pre-fix analyzer issued five catches and lost the first flight.
The current analyzer confirmed each of the six once and reported zero drops.
The test checks the fitted trajectory for each confirmation, including the
neighbor that a count-only check could miss. The separate outdoor replay
covers the later merge of two flights with distinct apexes.

### Measuring the wait for a live catch

The recorded-source catch ledger now gives the delay between each fitted
catch time and the video frame on which the live counter issued it. It also
identifies the slowest catch by its one-based review index. Before the
streaming change below, catch 1 was the slowest on the outdoor 640 replay. The difference from its fitted estimate
was 5.905 seconds. Review of the last free frame and first retained frame put
the wait from physical contact between 5.823 and 5.864 seconds.

Across 20 replays of 11 distinct source videos, all 533 confirmations kept
their original fitted flights, event times, issue frames and phases. The new
report measured 532 feed confirmations. The remaining catch was added when
the long replay closed, so it has no live issue delay. Both runs of the slip
control had zero confirmations and an empty delay summary.
See [recorded replay commands](../README.md#usage) for the ledger and review steps.

### Reporting the outdoor catch earlier

Live replay used to wait until frame 200 to confirm the first outdoor catch.
At frame 83, one fitting pass had already recovered its trajectory using four
or more arcs to estimate gravity. In the next pass, the fit joined two
separate throws, leaving only three arcs. The tracker discarded its earlier
gravity estimate and accepted the combined path. An unrelated later flight
briefly supplied enough evidence to separate the throws again.

The tracker now reuses gravity measured within the same live window when a
later merge would erase that previously recovered flight. The earlier
estimate applies only to the affected trajectories. Each restored throw
must still pass its own fit and gravity checks.

| Outdoor recording at 640 | Previous | After |
| --- | ---: | ---: |
| Frame on which the counter issued the catch | 200 | 95 |
| Video time of confirmation | 8.318 s | 3.951 s |
| Wait from the reviewed contact interval | 5.823–5.864 s | 1.456–1.497 s |
| Automatic catches | 9 | 9 |

Fresh v3 inference on the original video reproduced the saved-detection
result. All nine counted flights kept their fitted trajectories. Two
subsequent catches also appeared earlier, by 3.993 and 3.244 seconds. The
counter recognized the first juggling attempt before the performer stopped
to pick up the props. Completed runs rose from one to two, and throws from
nine to ten. Frame review supported the additional launch. A brief middle
attempt makes the exhaustive run count uncertain. Both versions reported
zero drops on this recording.

Across 18 other live replay configurations on the original test panel and 22
additional comparisons on ten recordings, all prior catch estimates, fits,
issue frames, phases and final counters were identical. The 177 complete
cascade flights and five indoor catches at each detector size retained zero
extras in their scored windows. The 22-recording flight-reference results
and the offline outputs on all 113 saved detector streams matched the
previous release.

### Checking that a catch survives a fragment merge

An early candidate and its baseline each reported eight outdoor catches.
Comparing the two saved live ledgers found seven identical flight fits. The
unmatched fit in each ledger was its first confirmation. Source frames showed
two different receptions on opposite hands.

On December 4 we checked the fix on main at `a18f72b`. In fresh 640-pixel
inference on the same outdoor original, the version before the fix issued
eight confirmations. Current live replay kept all eight of those fitted
trajectories and added the reviewed reception. The ball was last free on
frame 59 (2.454 s) and first visibly held on frame 60 (2.496 s). The counter
estimated contact at 2.423 s and issued the confirmation on frame 95
(3.951 s). A different confirmation, number 3, still counted a slip. The
complete-recording analysis kept its four automatic catches. Accepting the
marked reception in source review brings that total to five.

| Transfer check | December 4 result |
| --- | --- |
| Two other phone originals, fresh 640-pixel inference | July reproduced 11 automatic catches, including the four additions previously verified on video. December reproduced five. Detector rows and every reported catch and fit matched the fragment-fix reference for each phone. |
| Long cascade and normal-speed indoor phone | 177/177 complete flights on the cascade, with zero duplicates or unmatched reports. The indoor window retained 5/5 reviewed trajectories at both 640 and 1,280, with zero extras. |
| Four other phone recordings, saved detections on their original clocks | All 66 live confirmations matched the release reference, including their fitted trajectories, estimated catch times and issue times. |
| 57 offline replays, saved detections | Every complete result matched the fragment-fix release. Only the outdoor target and July transfer clip differed from the version before the fix. |

The phone comparisons establish which events changed on these recordings.
Only the marked intervals and individually reviewed receptions have source
judgments. Across the wider panel of 20 live replays, all 533 confirmations
matched the release that shortened the wait for confirmation. The panel
includes both half-rate phases and both live matching modes.

The saved-ledger comparison reports old and new confirmation indices for each
exactly matching trajectory. This makes a catch swap visible even when both
totals agree. A refit can also produce an unmatched trajectory, so the original
frames settle whether the two reports describe different receptions.
[Compare saved live catch ledgers](benchmarking.md#compare-saved-live-catch-ledgers)

## Auditing losses that produced no drop report

Frame-by-frame review of the outdoor recording showed the same prop arriving
at an open hand and then falling clear of it at 3.33–3.41 seconds. A later
attempt showed another escape at 6.36–6.41 seconds. Both were saved as
source-reviewed losses. A third prop also fell during the first interruption,
but the performer may have let it go after the initial miss. That descent was
left unscored. Ground contact was outside the picture.

At 640, live replay kept its nine automatic catches and reported zero drops.
Its diagnostic trace contained **118 analysis snapshots and zero provisional
drop candidates**. The first incoming flight had evidence of descent below
the hands. A subsequent throw from a different prop kept the pattern active,
and the drop classifier lacked a second signal. On the later escape, too few
detector observations formed a flight. Shortening the confirmation delay
would not recover a candidate in either case.

An interval audit can now start from any pair of native frame numbers. It
shows the original frames, detector boxes and recorded drop estimates in the
interval. With a bound live trace it also shows which frames the engine
sampled and when a candidate or confirmation appeared. On a separate phone,
the recorded drop estimate was 22.460 seconds and its live confirmation was
issued at 25.042 seconds. The report preserves both times.
[Interval audit instructions](drop-audit.md)

| Fresh outdoor detector replay | Raw boxes on the video | Visible marks matched out of 19 | Automatic offline catches | Live drop confirmations |
| --- | ---: | ---: | ---: | ---: |
| 640 pixels, confidence 0.05 | 335 | 3 | 4 | 0 |
| 640 pixels, confidence 0.01 | 7,699 | 6 | 1 | 1 |
| 1,280 pixels, confidence 0.05 | 368 | 3 | 8 | 0 |
| 1,280 pixels, confidence 0.01 | 10,688 | 9 | 1 | 0 |

The 19 model-assisted marks follow the three visible descents. A match means
a proposed center fell within 40 native display pixels of the marked prop.
The lone low-confidence live confirmation was issued at 10.814 seconds with
an estimated event time of 4.259 seconds, outside both reviewed brackets.
The detector settings and automatic counter were retained. Replays verified
the 177 complete cascade flights and five indoor catches at each detector
size, with zero extras in those scored windows.

### Following the prop through a miss

On the earlier of the two reviewed outdoor losses, extending a detector box
using the prop's color put its center within 40 native pixels on all six
marked frames. The detector alone covered two. At one frame the extended box
also included fingers and fence and covered 4.7 times the marked area.

Two separate phone sequences tested whether that improvement transferred.
A model-assisted reviewer marked the visible prop before viewing predictions.
On a December slip, the detector located the ball on all 16 marked frames
through approach, hand contact and escape. The tracker returned zero positions.
On a July reception, the detector located all four incoming positions. The
tracker located one, then followed foliage. On the next nine frames the incoming
and held props overlapped, so the reviewer left the individual ball's extent
unscored. These failures kept the color extension out of automatic counting
and drop warnings.
