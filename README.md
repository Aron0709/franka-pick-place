# Vision-Guided Pick-and-Place with a Franka Panda (MuJoCo)

**A Franka Emika Panda finds coloured cubes with an overhead RGB-D camera and stacks them into a tower. Everything runs in MuJoCo: perception, inverse kinematics, trajectory generation and task logic, all written from scratch in about 1,200 lines of typed Python.**

![demo](media/demo.gif)

*Showcase camera, 2x speed. The label shows the active state-machine phase. The full-resolution video is produced by `scripts/demo.py`.*

![perception](media/perception.png)

*Left: the overhead RGB image with each detected cube's estimated pose re-projected as an outline. Right: the depth image back-projected into a world-frame height map (0–10 cm).*

The robot never reads cube poses from the simulator. Every grasp is planned from the camera image. Ground truth is used only to score the evaluation.

---

## Results

These numbers come from `scripts/evaluate.py`: 50 seeded episodes per condition (100 is the default; I ran 50 to fit the time budget on a shared, heavily loaded machine), 4 cubes per episode, randomized cube positions and yaws. In the **randomized** condition, each episode also samples cube mass (20–250 g), friction (μ 0.5–1.2) and scene lighting (×0.6–1.3), and adds Gaussian sensor noise (RGB σ = 6 levels, depth σ = 2 mm).

| Metric | Nominal | Randomized |
|---|---|---|
| Episodes x cubes | 50 x 4 = 200 | 50 x 4 = 200 |
| Pick success (up to 2 attempts) | 100.0% | 100.0% |
| Pick success (first attempt) | 100.0% | 100.0% |
| Place success (cube ends inside target zone) | 100.0% | 100.0% |
| Stack success (cube at its correct tower level) | 100.0% | 100.0% |
| Full 4-cube tower | 100.0% | 100.0% |
| Mean cycle time per cube (sim) | 6.19 s | 6.19 s |
| Perception error mean / median / max | 0.50 / 0.43 / 1.27 mm | 0.57 / 0.50 / 1.61 mm |
| Episodes with simulator divergence | 0 | 0 |
| Failure modes | none | none |

All 400 cubes across both conditions were stacked. This suite does not separate configurations: no failure appeared in 200 cube picks per condition. Before the two fixes described below (stiffer gripper and `mj_setConst`), the randomized condition scored 63% pick success on 30 episodes. Harder conditions are covered in [Edge cases](#edge-cases-cluttered-bins-failed-grasps-transparent-and-soft-objects) below: a cluttered bin, injected grasp failures, a transparent jar and a soft sponge. There the original pipeline does fail.

*Cycle time is simulated time per cube, from DETECT to the end of RETREAT, including the move to the observation pose. Perception error is the 3-D distance between the estimated and true cube centres when the grasp is planned.*

Raw per-episode data: [`results/metrics.json`](results/metrics.json) and [`results/metrics_randomized.json`](results/metrics_randomized.json).

---

## Architecture

```mermaid
flowchart LR
    subgraph Sim["MuJoCo simulation (500 Hz)"]
        P[Panda + table + cubes]
        C[Overhead RGB-D camera]
    end
    C -- "RGB + metric depth" --> PER["perception.py<br/>HSV segmentation<br/>pinhole back-projection<br/>minAreaRect yaw"]
    PER -- "cube xyz + yaw (world)" --> TASK["task.py<br/>state machine"]
    TASK -- "Cartesian goal" --> CTRL["controller.py<br/>min-jerk + slerp<br/>(100 Hz set points)"]
    CTRL -- "TCP pose" --> IK["ik.py<br/>damped least squares<br/>+ null-space posture"]
    IK -- "q_cmd" --> CTRL
    CTRL -- "joint position ctrl<br/>gripper ctrl" --> P
    P -- "finger opening<br/>(proprioception)" --> TASK
```

```mermaid
stateDiagram-v2
    [*] --> DETECT
    DETECT --> APPROACH: cube found
    DETECT --> [*]: not found / all done
    APPROACH --> DESCEND
    DESCEND --> GRASP
    GRASP --> LIFT
    LIFT --> DETECT: fingers closed on nothing (retry, max 2)
    LIFT --> MOVE: cube held
    MOVE --> PLACE
    PLACE --> RELEASE
    RELEASE --> RETREAT
    RETREAT --> DETECT: next cube
```

```
src/pickplace/
  scene.py        model loading (MjSpec tweaks), episode randomization, domain randomizer
  perception.py   overhead RGB-D rendering, colour segmentation, back-projection
  ik.py           damped-least-squares differential IK on the TCP site
  controller.py   minimum-jerk Cartesian trajectories -> joint position commands
  task.py         DETECT ... RETREAT state machine, stacking logic
  bin_scene.py    cluttered bin: procedural YCB-like objects, pile settling, failure-injection specs
  grasping.py     depth -> height map, invalid-depth holes, antipodal top-down grasps, naive baseline
  bin_task.py     depth sensor model, bin clearing with verification, slip detection and recovery
  soft_grasp.py   flexcomp sponge, force-limited vs position-controlled closing
scripts/
  evaluate.py           headless Monte-Carlo evaluation -> results/
  demo.py               MP4/GIF recording or interactive viewer
  evaluate_clutter.py   bin-clearing evaluation (baseline vs recovery) -> results/clutter/
  evaluate_soft.py      deformable-object evaluation -> results/soft.{json,md}
  demo_clutter.py       before/after GIFs and the clutter perception figure
tests/            pytest: IK, camera geometry, end-to-end episode, height map, grasps, recovery
assets/
  pick_place_scene.xml        table, cubes, target pad, cameras
  bin_scene.xml / soft_scene.xml   source bin + drop tote / bin + flexcomp sponge
  franka_emika_panda/         MuJoCo Menagerie model (vendored, unmodified)
```

## How it works

### Perception: from pixels to metres

The overhead camera is a plain MuJoCo `<camera>`. `mujoco.Renderer` produces an RGB image and a metric depth image. The intrinsics come from the model's vertical field of view (square pixels, principal point at the image centre):

$$f = \frac{H/2}{\tan(\text{fovy}/2)}$$

MuJoCo cameras look down their local −z axis, with +x pointing right and +y pointing up in the image. A pixel $(u, v)$ with depth $d$ is lifted to the camera frame and then to the world using `cam_xpos` / `cam_xmat`:

$$
p_c = \Big[\tfrac{(u+\frac12-c_x)\,d}{f},\; -\tfrac{(v+\frac12-c_y)\,d}{f},\; -d\Big]^\top,
\qquad p_w = t_{cam} + R_{cam}\, p_c
$$

For each colour, an OpenCV HSV threshold and a morphological opening produce a mask. Every pixel in the mask is back-projected. Blobs whose median height is above 20 cm are rejected, because they belong to the robot. Only pixels within ±6 mm of the top-face height are kept: in perspective the camera also sees a sliver of the side faces, and those would bias the centroid. The cube centre is the mean x/y of the top face, with z equal to the top height minus half the cube size. The yaw comes from `cv2.minAreaRect` on the top-face points in world coordinates, wrapped to ±45° because of the cube's 90° symmetry.

Detection runs from an *observation pose* that tucks the arm next to its base. The pose was chosen with a parallax check: the hand, projected through the camera centre onto the table, lands outside the cube workspace.

### Inverse kinematics: damped least squares

`ik.py` solves for the 7 joint angles that put the TCP site at a goal position with a top-down orientation (gripper z pointing down, yaw matched to the cube). It works on its own `MjData`, so IK never disturbs the simulation. Each iteration does the following:

$$
e = \begin{bmatrix} p^* - p \\ \log(R^* R^\top) \end{bmatrix},\quad
J = \begin{bmatrix} J_p \\ J_r \end{bmatrix}_{6\times7}\ (\texttt{mj\_jacSite}),\quad
\Delta q = J^\top (J J^\top + \lambda^2 I)^{-1} e + (I - J^+ J)\,k\,(q_{rest} - q)
$$

The damping (λ = 0.05) keeps steps bounded near singularities. The null-space term uses the Panda's redundant 7th DoF to stay close to a comfortable elbow-up posture. Each step is capped at 0.2 rad, and joints are clipped to the model limits. Warm-started from the previous set point, IK converges in 1–3 iterations per control tick.

### Trajectories and control

Every motion is a straight Cartesian line with a **minimum-jerk** time scaling, $s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5$. Velocity and acceleration are zero at both ends, so a grasped cube is never jerked. Orientation is interpolated along the geodesic (slerp) with the same $s$. At 100 Hz the set point goes through IK and the resulting joint vector is sent to the Panda's position actuators. Move durations scale with distance (0.5 m/s nominal). Detection uses a joint-space min-jerk move to the observation pose.

### Task logic

`task.py` implements DETECT → APPROACH → DESCEND → GRASP → LIFT → MOVE → PLACE → RELEASE → RETREAT for each cube and **stacks** the cubes on the target pad. The robot re-detects before every pick (closed loop), so a cube that was nudged earlier is still picked from where it actually is. Grasp failures are detected from **proprioception**: if the fingers close past 3 cm, the cube is not between them. In that case the robot opens the gripper, re-detects and retries once. Detections that already sit on the pad are ignored.

---

## What failed, and how I fixed it

These are the actual problems I ran into while building this, in order.

1. **The arm hid the cubes from the camera.** In the first overhead render, the arm in Menagerie's `home` pose covered most of the workspace. I added a dedicated observation pose (TCP at 0.10, 0, 0.42 m, arm folded beside its base) and checked it by projecting the hand through the camera centre onto the table.
2. **The table colour collided with the colour thresholds.** The first table material was a warm wood tone, close in hue to the red and yellow bands, and the headlight washed it out. I switched to a neutral grey and lowered the headlight.
3. **About 5 mm of TCP sag.** The Menagerie actuators are stiff position servos without gravity compensation, so the hand settled roughly 5 mm low and 5 mm short of every target. The real Panda compensates gravity in firmware. Setting `gravcomp=1` on the robot bodies (applied at load time through `MjSpec`) brought the tracking error from ~5 mm to < 0.5 mm.
4. **Heavy cubes crashed the simulator.** The first domain-randomized run reported 63 % pick success and negative cycle times. The cause was MuJoCo detecting NaN accelerations and silently resetting `data.time`. I had changed `body_mass` at runtime without recomputing derived constants such as `dof_invweight0`, which the contact solver uses. Calling `mj_setConst` after randomizing fixed it. `evaluate.py` now counts divergences (`mjWARN_BADQACC`) and reports them instead of letting them pass silently.
5. **The gripper was too weak for 200 g cubes.** Even with stable physics, cubes heavier than about 0.1 kg slipped. Menagerie's gripper actuator is a position servo with kp = 100 N/m on the finger tendon, so fully closing on a 4 cm cube squeezes with only ~2 N. I raised kp to 1000 N/m at load time, keeping the 0–255 control range. That gives ~20 N, still well below the real Franka Hand's 70 N.
6. **Scene plumbing.** Including Menagerie's `panda.xml` from a scene file in another folder broke the mesh paths, because `meshdir` resolves relative to the top-level file. I re-declared `<compiler meshdir>` in the scene. Menagerie also already defines a material named `green`, so the cube materials are prefixed `cube_`.

Known limitations, stated plainly:

- On macOS the offscreen OpenGL context lacks `ARB_clip_control`, so MuJoCo warns that depth precision is reduced. Measured perception error is still about 0.6 mm, because the camera is only 0.9 m away.
- Stacking is open loop. The tower position is the known pad location and is not re-observed.
- Perception assumes uniquely coloured cubes on a neutral table. A real cell would need a learned detector or fiducials.
- The gripper servo, gravity compensation and contact parameters are simulation choices, not identified from hardware.

---

## Edge cases: cluttered bins, failed grasps, transparent and soft objects

The cube-stacking pipeline above never failed on its own benchmark, which mostly means the benchmark was easy. This section stresses it with the conditions that break real bin pickers:

1. **Clutter.** 8-15 mixed objects (boxes, cylinders, spheres and capsules sized like YCB cracker/sugar boxes, cans, balls and markers) dropped into a bin so that they pile up and occlude each other.
2. **Failed grasps.** Injected failures: two heavy, low-friction objects per bin (μ = 0.12, 0.3-0.4 kg), a 2 cm calibration error on 30 % of grasps, and a shove that knocks the target over or away on 15 % of descents.
3. **Transparent and deformable items.** A glass-like jar that the depth camera barely sees, and a soft sponge (MuJoCo `flexcomp` FEM).

![clutter before and after](media/clutter_before_after.gif)

*Same seed, same pile, same injected failures. Left: the original pipeline's behaviour (naive grasp, no checks). Right: depth-based antipodal grasps, grasp verification, slip detection and recovery. Showcase camera, sped up. The "in tote" counter is ground truth, shown for the viewer only.*

### Problem

The original pipeline relies on assumptions that a pile breaks:

- **Colour segmentation of known cubes.** Objects in a pile have unknown shapes, touch each other, and some are not visible in depth at all.
- **A free approach.** Fingers that land on a neighbour, on the bin wall, or on top of a ball do not grasp anything.
- **A single grasp check.** "Fingers closed past 3 cm" catches an empty grasp. It does not catch an object that slips out during the lift or the transfer.

### Approach

```mermaid
flowchart LR
    OBS[OBSERVE<br/>depth -> height map] --> G{antipodal grasp<br/>found?}
    G -- strict, then relaxed --> APP[APPROACH +<br/>guarded DESCEND]
    G -- none --> STIR[STIR the pile<br/>max 6] --> OBS
    APP -- early contact --> COL[collision:<br/>block spot] --> OBS
    APP --> CLOSE[force-limited CLOSE] --> VER{both fingers<br/>loaded?}
    VER -- no --> EMP[empty: block spot] --> OBS
    VER -- yes --> LIFT[LIFT + TRANSFER<br/>slip monitor]
    LIFT -- slip --> SLIP[mark spot: next grasp there<br/>firmer, deeper, slower] --> OBS
    LIFT --> REL[RELEASE in tote] --> OBS
```

**Perception from depth only** (`grasping.py`). The overhead depth image is back-projected into a 3 mm world-frame height map of the bin. RGB is not used. The map is segmented at depth edges. For every segment, top-down grasp candidates (centres x 16 yaws x 3 depths, including a *mid-height* grasp halfway between the object top and its support) are scored:

- The height profile along the closing axis gives the object's span at fingertip height. The grasp is re-centred on that span and across it.
- **Antipodal test:** the span at the upper half of the finger pad must be as wide as at the fingertips (within 5 mm), so the pads meet near-vertical walls. A ball grasped near its top fails this: the fingertips would press down on its bulge. The height-map gradients at both contact edges add an antipodality score.
- **Collision checks** use finger and hand dimensions measured from Menagerie's collision meshes: the fingertip column (1 cm thick, 9 mm below the TCP), the flared upper finger, the sweep corridor to the object, and the 20 cm hand housing, 3.9 cm above the TCP. The bin walls come from the cell's known geometry.
- The score prefers high objects (the top of the pile), deep grasps, antipodal edges, clearance, and grasps close to the segment centroid (less torque).

If no grasp passes, a relaxed pass splits spans at depth edges and lets the fingers push into lower neighbours by up to 1.5 cm.

**Execution and verification** (`bin_task.py`). The gripper is force-limited, like a Franka Hand `grasp(force=...)` call: a stiff finger servo whose tendon force is capped at 24 N. Robot-side signals only:

- **Guarded descent.** A robot contact force above 12 N more than 1.5 cm above the grasp height aborts the descent (collision). Contact closer to the grasp height is accepted, and the gripper grasps from there.
- **Grasp verification.** Finger opening > 4 mm, and fingertip contact force > 0.8 N on *both* fingers. The fingertip forces stand in for tactile pads: one loaded finger means the gripper landed on top of something.
- **Slip detection** during lift and transfer. The fingers close by another 6 mm, or the total grip force drops below 0.8 N, for 4 consecutive 10 ms ticks.

**Recovery** (in the spirit of RecoveryChaining (Vats et al., 2024), each failure mode is routed to a primitive that leads back to a state from which the nominal skill can run again):

- Every failure re-perceives first, because the scene has usually changed.
- **Collision / empty grasp:** the spot is blocked for the next one or two observations. Repeated failures at the same spot block it for longer.
- **Slip:** the next grasp within 4 cm of that spot is *escalated*: firm grasp (100 N tendon force limit), 8 mm deeper, lift at 0.15 m/s. If the escalated grasp slips too, the spot is blocked.
- **Nothing graspable but the bin is not empty:** a *stir* primitive sweeps the closed gripper through the stuck spot towards the bin centre (at most 6 per episode). Then the robot gives up.

**Transparent objects.** The depth sensor model (`DepthCamera`) renders depth twice, with and without the transparent geoms. On pixels that see glass, 70 % return no depth (0) and the rest return the depth of whatever lies behind the glass, which is how structured-light and ToF sensors fail on glass. The height map therefore shows nothing there. The handling uses the cell's known geometry: the bin floor is matte and always returns depth, so *invalid* pixels inside the bin mean "something is here". Their rays are intersected with a plane 3.5 cm above the floor and clustered into blobs. Each blob becomes a 10 cm tall obstacle for every other grasp's collision check, and gets its own grasp from the blob's footprint (`minAreaRect`). A compact footprint is grasped high (upright jar) and an elongated one low (lying jar).

![perception](media/clutter_perception.png)

*Left: overhead RGB (not used by the planner). Middle: depth with the glass jar's missing returns in magenta. Right: world-frame height map with the best antipodal grasps (white) and the baseline's naive grasp (red). The magenta cells are the invalid-depth blob that becomes an obstacle and a grasp target.*

**Deformable objects** (`soft_grasp.py`). A 5.6 x 5.6 x 4 cm, 40 g sponge (`flexcomp`, trilinear FEM, Young's modulus 5-30 kPa) is located with the same depth-only detector. The original gripper is a position servo commanded fully closed, so it keeps squeezing until it saturates. The force-limited grasp instead caps the tendon force at what the payload needs: `F = safety x m g / mu` (safety 6, about 2.4 N). If the fingers collapse on the way up, the robot re-grasps once with twice the limit.

### Results

**Bin clearing** (`scripts/evaluate_clutter.py`, 20 seeds per row, same seeds for every method; each seed fixes the pile, the injected failures and the sensor noise). The attempt budget is 40 grasps and 300 s of simulated time. *Baseline* is the original pipeline's behaviour transplanted to the bin: grasp the highest point of the height map, yaw from `minAreaRect`, fixed 2 cm depth, full opening, no collision check, no grasp verification, no slip monitoring, no failure memory. Like the original, it re-observes before every attempt. Both methods use the same force-limited gripper.

| Condition | Method | Episodes | Objects | Bin cleared | Objects cleared | Picks / attempt | Recovery rate (objects) | Sim time / pick | Transparent cleared |
|---|---|---|---|---|---|---|---|---|---|
| clutter | baseline | 20 | 248 | 35.0% | 62.1% | 0.21 (665 att.) | 47.7% (65) | 24.8 s | n/a |
| clutter | recovery | 20 | 248 | 85.0% | 98.8% | 0.74 (307 att.) | 63.3% (49) | 7.6 s | n/a |
| failures | baseline | 20 | 250 | 0.0% | 42.0% | 0.12 (800 att.) | 40.7% (81) | 43.7 s | n/a |
| failures | recovery | 20 | 250 | 60.0% | 95.6% | 0.49 (441 att.) | 71.6% (102) | 10.7 s | n/a |
| transparent | baseline | 20 | 247 | 0.0% | 52.2% | 0.17 (714 att.) | 47.5% (59) | 30.6 s | 5.0% |
| transparent | recovery | 20 | 247 | 65.0% | 97.2% | 0.77 (297 att.) | 72.7% (44) | 7.1 s | 75.0% |
| transparent | recovery_no_holes | 20 | 247 | 0.0% | 89.1% | 0.60 (353 att.) | 79.3% (58) | 8.7 s | 0.0% |

- *Bin cleared*: every object that started in the bin left it. *Objects cleared*: the fraction of objects that left the bin. *Picks / attempt*: objects delivered to the tote per grasp attempt. *Recovery rate*: of the objects involved in a failed attempt (ground truth: no new object reached the tote), the fraction that were delivered later in the episode. The number of such objects is in brackets. *Sim time / pick*: simulated episode time per delivered object.
- `recovery_no_holes` is the recovery pipeline with the transparent-object handling switched off: the ablation for item 3.

What the numbers show:

- **Clutter alone already breaks the original pipeline.** The baseline clears 35 % of bins and needs about 5 attempts per delivered object. Its typical failure is visible in the GIFs: nothing tells it that an attempt failed, so when the highest point is something it cannot hold, the next observation proposes the same grasp again.
- **Plain clutter.** With no injected failures, the recovery pipeline delivers 0.74 objects per attempt (baseline 0.21) and clears 85 % of bins. Robot-side outcomes over 307 attempts: 239 success, 24 slip, 18 empty, 14 collision, 12 dropped in transit.
- **Under injected failures, recovery is what keeps it going.** 109 off-centre and 54 knock-over injections hit the recovery runs (the baseline got 209 and 120, because it made more attempts). The recovery pipeline still clears 60 % of bins and 95.6 % of objects. 71.6 % of the objects involved in a failed attempt were delivered later (baseline: 40.7 %).
- **Transparent jar.** Without hole handling (`recovery_no_holes`) the jar is never picked (0/20), so no bin is ever fully cleared. Collisions jump from 10 to 95, because the hand repeatedly runs into an object it cannot see. With hole handling, the jar is picked in 75 % of episodes and 65 % of bins are cleared. The baseline picked it once in 20 episodes.
- **Slip detection is noisy.** The ground-truth check (target object more than 4 cm from the TCP when the slip fired) confirms 21 of 36 slip detections in plain clutter and 55 of 116 under injected failures. I did not classify the unconfirmed ones. Plausible causes are objects that rotated in the grasp without falling, and cases where the scorer's "target" (the top-most object near the grasp) was not the object actually held. A false slip costs one re-grasp, not the object.
- No episode diverged (`mjWARN_BADQACC`) in any condition.


**Deformable object** (`scripts/evaluate_soft.py`, 5 random sponge positions per stiffness):

| Closing | Young's modulus | Lifted | Attempts / trial | Mean compression while held | Mean peak finger force |
|---|---|---|---|---|---|
| position | 5 kPa | 5/5 | 1.0 | 86% | 124.1 N |
| position | 10 kPa | 5/5 | 1.0 | 82% | 124.6 N |
| position | 30 kPa | 5/5 | 1.0 | 71% | 138.7 N |
| force_limited | 5 kPa | 5/5 | 1.2 | 27% | 9.9 N |
| force_limited | 10 kPa | 5/5 | 1.2 | 20% | 20.6 N |
| force_limited | 30 kPa | 5/5 | 1.0 | 21% | 11.3 N |

Compression is measured from the finger opening while the sponge is held, relative to its rest width along the grasp axis. The force-limited rows needed the escalated re-grasp (2x force limit) in 2 of 15 trials, and those re-grasps dominate the mean peak force at 5 and 10 kPa. Both closing modes lifted every sponge. The difference is how much they crushed it: about 20-27 % compression instead of 71-86 %, at roughly a tenth of the contact force.

![soft grasp](media/soft_before_after.gif)

*Left: position-controlled closing squeezes the sponge to a fraction of its width. Right: force-limited closing (2.4 N tendon force limit) lifts it with little deformation.*

![transparent](media/transparent_before_after.gif)

*Pile with a glass-like jar (seed 4 of the transparent condition). Left: the baseline repeatedly grasps the same spot and delivers 1 of 13 objects. Right: the recovery pipeline delivers 12 of 13 to the tote within the same 16-attempt budget.*

### What failed, and how I fixed it (bin edition)

1. **The detector found almost nothing.** The first antipodal sampler returned 0-2 grasps in a 14-object pile. I had modelled the fingers as 2.2 cm thick blocks reaching 1.2 cm below the TCP. Measuring Menagerie's collision meshes showed the fingertip is about 1 cm thick up to 1 cm above the TCP and reaches only 7 mm below it. The hand housing starts 3.9 cm above the TCP and is 20 cm long. With the measured geometry (plus 1-2 mm margins), most piles have several feasible grasps.
2. **8 cm bin walls were incompatible with the hand.** With a 20 cm hand housing only 3.9 cm above the TCP, any grasp within about 10 cm of a wall, along the closing axis, put the housing into the wall. I switched to a 5 cm tray, which is what Panda bin-picking setups typically use.
3. **Balls were "grasped" by one finger.** Verification kept reporting one loaded finger (30-50 N) and one empty finger. The fingertips were closing 1.3 cm above the ball's equator and pressing it into the floor. Two fixes: a mid-height grasp candidate (halfway between the top and the support), and the antipodal test comparing the span at pad height with the span at the fingertips.
4. **Phantom objects.** Some grasps closed on empty space at the exact spot where the camera had seen a ball. The balls were still rolling, at about 9 cm/s, when the image was taken: with `condim=4` MuJoCo has no rolling friction, so a nudged ball rolls for seconds. `condim=6` with a small rolling friction fixed it.
5. **Walls merged into objects.** An object touching the bin wall formed one contiguous "span" with the wall in the height map, so a finger was planned *on the far side of the wall*, over the table. In one debug episode that produced 11 failed attempts in a row on the same can. Fix: everything outside the bin's inner walls (known cell geometry) is an obstacle at least as tall as the wall.
6. **The glass was invisible in both depth passes.** Transparent geoms were in geom group 3, which `MjvOption` hides by default. So the "with glass" and the "see-through" renders were identical, and no pixel was ever corrupted. Moved to group 4 and enabled it explicitly for the sensor and the GIF renders.
7. **A tall tilted box was skipped.** I first marked invalid-depth blobs by filling them with a 10 cm "unknown height", then skipped every segment taller than that. A cracker box leaning on a ball was 11 cm tall and was silently ignored, so the robot declared the bin empty. Now hole cells are tracked in an explicit mask.
8. **Infinite retry loops.** When nothing passed the checks, the first version fell back to the naive grasp, which hit the same wall 20 times. Now failures are counted per spot (blocks get longer), there is a stir primitive with a budget, and the robot gives up when the budget is spent.
9. **Delivered objects bounced out of the tote.** All drops went to one point of a small tote, and objects spilled over its rim. Drops now cycle through 6 slots in a larger tote with 8 cm walls, released from 13 cm.
10. **Slip false positives.** Momentary losses of contact force during fast transfers looked like slips. The slip signal must now persist for 4 control ticks (40 ms).
11. **The sponge would not compile.** MuJoCo 4.x no longer integrates flex elasticity implicitly, and Menagerie's Panda sets `integrator="implicitfast"`. The soft scene switches to semi-implicit Euler at load time.
12. **A force-limited grasp that was too gentle.** With a safety factor of 4 (1.6 N), the softest sponge slid out of the fingers. Safety factor 6 plus one escalated re-grasp (2x force) lifted every sponge.

### Limitations

- Ground truth is used for scoring and for the failure injection only. The robot's own success signal (tactile-like fingertip forces) is idealized: real tactile pads are noisier.
- The transparent-object model is a sensor model, not optics. Dropping 70 % of the pixels and letting the rest see through is typical for glass, but real sensors also produce spurious mid-air returns. The upright/lying height prior from the footprint is a heuristic. A second view or a learned depth-completion model would be the next step.
- Grasps are top-down only. Objects lying flat against each other or against a wall (a common end state) need pushing, suction or 6-DoF grasps.
- The deformable experiment is a single sponge on its own, not inside the clutter benchmark.

---

## Running it

Requires Python 3.10+ (developed on 3.12, macOS arm64). Everything installs into a local virtualenv.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                                      # IK, camera, end-to-end episode, bin perception/recovery (~15 s)
python scripts/evaluate.py --trials 100        # nominal evaluation   -> results/metrics.{json,md}
python scripts/evaluate.py --trials 100 --randomize   # stress test   -> results/metrics_randomized.{json,md}
python scripts/demo.py --seed 3                # media/demo.mp4, media/demo.gif, media/perception.png

# Edge cases (cluttered bin, failures, transparent and soft objects)
python scripts/evaluate_clutter.py --condition failures --method recovery --seeds 0 20
python scripts/evaluate_clutter.py --summarize     # results/clutter/*.json -> results/clutter.md
python scripts/evaluate_soft.py --seeds 5          # results/soft.{json,md}
python scripts/demo_clutter.py --what clutter --seed 0 --max-attempts 20   # media/clutter_before_after.gif

# Interactive viewer. On macOS, MuJoCo's passive viewer must run under `mjpython`,
# which is installed with the mujoco package:
mjpython scripts/demo.py --viewer              # macOS
python   scripts/demo.py --viewer              # Linux / Windows
```

For headless Linux (CI, servers), set `MUJOCO_GL=egl` (GPU or Mesa) or `MUJOCO_GL=osmesa`. The GitHub Actions workflow runs ruff, mypy and pytest on Ubuntu with EGL (Python 3.12).

## Next steps

- **Learning baseline.** Record the scripted policy as demonstrations and train a [LeRobot](https://github.com/huggingface/lerobot) ACT or diffusion policy from the camera images. Compare success rate and cycle time against this classical pipeline on the same seeds.
- **Sim-to-real on an SO-101 arm.** Swap the Panda for the low-cost SO-101 (also available in MuJoCo), calibrate a real RGB-D camera (intrinsics plus hand-eye calibration), and run the same perception → IK → state-machine stack on hardware.
- **Closed-loop placing.** Re-observe the tower before each place, and use the wrist camera for visual servoing in the last few centimetres.
- **Beyond top-down grasps.** The bin experiments end with objects lying flat against each other or against a wall. Pushing primitives chosen from the height map, suction, or 6-DoF grasps would clear them.
- **Better transparent-object perception.** A second camera view or learned depth completion instead of the footprint-based height prior.

## Credits and license

- Robot model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) `franka_emika_panda` (Apache-2.0, see `assets/franka_emika_panda/LICENSE`), vendored unmodified. Gravity compensation, the TCP site and the gripper gain are applied at load time in `scene.py`.
- Simulator: [MuJoCo](https://mujoco.org).
- Everything else: MIT (see `LICENSE`).
