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

All 400 cubes across both conditions were stacked. This suite does not separate configurations: no failure appeared in 200 cube picks per condition. Before the two fixes described below (stiffer gripper and `mj_setConst`), the randomized condition scored 63% pick success on 30 episodes. Harder conditions (clutter, occlusion, camera miscalibration) are the obvious next stress tests.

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
scripts/
  evaluate.py     headless Monte-Carlo evaluation -> results/
  demo.py         MP4/GIF recording or interactive viewer
tests/            pytest: IK, camera geometry, end-to-end episode
assets/
  pick_place_scene.xml        table, cubes, target pad, cameras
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

## Running it

Requires Python 3.10+ (developed on 3.12, macOS arm64). Everything installs into a local virtualenv.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                                      # IK, camera geometry, end-to-end episode (~10 s)
python scripts/evaluate.py --trials 100        # nominal evaluation   -> results/metrics.{json,md}
python scripts/evaluate.py --trials 100 --randomize   # stress test   -> results/metrics_randomized.{json,md}
python scripts/demo.py --seed 3                # media/demo.mp4, media/demo.gif, media/perception.png

# Interactive viewer. On macOS, MuJoCo's passive viewer must run under `mjpython`,
# which is installed with the mujoco package:
mjpython scripts/demo.py --viewer              # macOS
python   scripts/demo.py --viewer              # Linux / Windows
```

For headless Linux (CI, servers), set `MUJOCO_GL=egl` (GPU or Mesa) or `MUJOCO_GL=osmesa`. The GitHub Actions workflow runs ruff and pytest on Ubuntu with EGL.

## Next steps

- **Learning baseline.** Record the scripted policy as demonstrations and train a [LeRobot](https://github.com/huggingface/lerobot) ACT or diffusion policy from the camera images. Compare success rate and cycle time against this classical pipeline on the same seeds.
- **Sim-to-real on an SO-101 arm.** Swap the Panda for the low-cost SO-101 (also available in MuJoCo), calibrate a real RGB-D camera (intrinsics plus hand-eye calibration), and run the same perception → IK → state-machine stack on hardware.
- **Closed-loop placing.** Re-observe the tower before each place, and use the wrist camera for visual servoing in the last few centimetres.
- **Clutter and occlusion.** Same-colour cubes, piles, and grasp selection from depth alone (for example, a top-down antipodal grasp sampler).

## Credits and license

- Robot model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) `franka_emika_panda` (Apache-2.0, see `assets/franka_emika_panda/LICENSE`), vendored unmodified. Gravity compensation, the TCP site and the gripper gain are applied at load time in `scene.py`.
- Simulator: [MuJoCo](https://mujoco.org).
- Everything else: MIT (see `LICENSE`).
