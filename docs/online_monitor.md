# The online SOP monitor, as state machines

`src/sop_monitor/online.py` turns two per-frame label streams (one per hand) into deviations at
the earliest frame each one is knowable. This page draws the two machines the code keeps and says
when each kind of deviation can fire. The frame-by-frame replay of a real recording is
`docs/assets/sop_timeline.gif`; the equivalence with the offline checker is tested in
`tests/test_online.py`.

## 1. Per hand: the run-length segmenter

A label has to last `min_frames` frames before it counts. Shorter blips are absorbed into the label
that was confirmed before them, which is the online form of `smooth_segments`. The first frame of a
recording is the exception: its label is confirmed at once, so a wrong first frame counts as a step.

```mermaid
stateDiagram-v2
    [*] --> Confirmed: first frame
    Confirmed --> Candidate: a different label appears
    Candidate --> Confirmed: the confirmed label returns (blip absorbed)
    Candidate --> Candidate: same new label, fewer than min_frames so far
    Candidate --> Confirmed: min_frames reached (transition emitted, start = first candidate frame)
```

## 2. Per step: open, joined, closed

A transition on one hand opens a step. If the other hand is inside a step with the same label, the
new segment joins it instead of opening a second step (the online form of `step_sequence`). Steps
that start on the same frame are simultaneous: neither precedes the other, on this monitor and in
the offline checker alike (`check_step_order`).

```mermaid
stateDiagram-v2
    state "open, one hand" as One
    state "open, both hands" as Both
    state "closed" as Closed
    [*] --> One: a hand confirms a step label
    One --> Both: the other hand confirms the same label while it is open
    Both --> One: one hand moves on
    One --> Closed: the last hand moves on (end = its previous frame)
    Closed --> [*]
    note right of One
        at confirmation: order check against the steps
        seen before this frame; an unknown step is
        reported once per recording
    end note
    note right of Both
        while open: too_long on the first frame past
        the step's upper duration bound
    end note
    note left of Closed
        at close: too_short if the step ended below its lower bound
        at finish(): omission for every mandatory step never seen
    end note
```

## 3. When each deviation is knowable

| deviation | fires | latency after the step starts |
|---|---|---|
| unknown step | at confirmation | `min_frames − 1` frames, plus the recogniser's output delay `L` |
| order | at confirmation | same |
| too_long | while the step is still running | its upper bound, plus `L` |
| too_short | when the step closes | its length, plus `L` |
| omission | when the recording ends | not knowable earlier |

With `min_frames = 1` the set of findings on a finished recording equals `check_sequence`'s, with
one documented exception: two adjacent segments with the same label are one step online, because a
frame stream cannot separate them (149 of 5,871 annotation boundaries; a recogniser's output never
contains them).

### Known defect: extra `too_long` alarms when `min_frames > 1` (found 2026-12-23)

While a new label waits for confirmation, its frames still count towards the previous step. A step
that ends just inside its upper bound can therefore raise `too_long` during the confirmation window,
and the alarm is not withdrawn when the step is closed with its earlier end frame. `min_frames = 1`
is not affected. The code and the published reports are left as they were run. A replay of the
committed predictions with only this counting corrected gives:

- Test at m = 8: ground truth raises 2.1 instead of 2.3 alarms per recording and flags 21 instead of
  23 of the 34 recordings without `w`; L = 45 raises 9.6 instead of 9.7; L = 90 stays at 9.7. Every
  predicted recording is still flagged.
- Dev, at the pre-registered selection of m\*: ground truth at m = 15 flags 8 instead of 11
  recordings, which is within the limit of 10. The rule would then have chosen m\* = 15 instead of 8.
  The test split was never replayed at m = 15, and it is not re-selected now that the test results
  are known.
