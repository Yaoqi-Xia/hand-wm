# hand-wm: a learned world model for five-finger hand–object interaction

![demo](docs/demo.gif)

*Held-out test clip, 10 s rollout. **Solid** blocks: the learned world model (no physics engine
involved). **Translucent** blocks and hand: MuJoCo ground truth for the same hand commands.
Full-quality video: [docs/demo.mp4](docs/demo.mp4).*

**hand-wm** trains an action-conditioned world model that replaces MuJoCo's hand–block contact
physics for a five-finger hand. The model is driven by the same 9 control numbers a camera or a
sensor glove produces (palm x, y, yaw, roll and one bend value per finger) and predicts how up to
8 blocks on a table move when the hand pushes, pokes, sweeps or pinches them. MuJoCo generates
the training data and serves as the answer key: every prediction is graded against the true
physics with a collision-based checker (position error, hand-through-block, block–block overlap,
teleporting).

## Real-hand control

The world model only ever sees the 9 control numbers (turned into 21 hand keypoints by a
block-free replay of the hand), so any input device that produces them can drive it.

| input | provides | status |
|---|---|---|
| webcam + MediaPipe hand landmarks | all 9: palm x, y (palm centre in the image), yaw (wrist→middle-finger direction, 2× gain), roll (palm normal), 5 finger bends (joint curls); calibrated to an open hand with `C` | working (~30 fps): `6_hand_camera.bat` (MuJoCo) and `11_play_learned_world_camera.bat` (learned world) |
| wearable glove: BNO085 IMU | wrist yaw and roll | hardware acquired, being integrated |
| wearable glove: 5 flex sensors via MCP3008 ADC on a Raspberry Pi Pico | 5 finger bends | hardware acquired, being integrated |
| (glove mode) webcam | palm position | camera stays in the loop for x, y |

The model was trained only on scripted random hands in simulation, so real-hand control is also a
test of generalisation to human motion. Planned evaluation: record real-hand control sequences,
replay them in MuJoCo for ground truth and report the same metrics as below.

## Method

**Simulation and data.** A free-floating Shadow Hand ([MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie))
whose finger joints are coupled so that one bend value drives each finger, plus 1–8 coloured
blocks in a walled arena. A scripted random hand (random pushes and wandering, four labelled hand
shapes plus 30 % freely bending fingers, palm roll from −100° to +100°) produced 30,000 clips of
12.8 s (256 steps of 0.05 s). Contacts were tuned so that true MuJoCo contacts overlap by at most
1.45 mm (hand–block) and 1.11 mm (block–block) at the 99.99th percentile; the 9 clips with any
anomaly are excluded. The model's hand input is a *block-free replay* of the commands, so it
cannot read block positions off a hand that was pushed back by them.

**Model.** An object-level Transformer encoder (4 layers, width 128, 4 heads, ≈0.8 M parameters).
Tokens: one per block (position, orientation quaternion, linear and angular velocity, in the table
frame) and 21 hand-keypoint tokens (each keypoint's position and its displacement over the step,
with a learned keypoint-index embedding). There is no positional encoding across blocks, so the
block count can vary. Each block token predicts its own change over 0.05 s (position delta and
rotation vector); hand tokens produce no output.

**Training.** Stage 1: one-step prediction from noisy inputs (GNS-style input noise, target = true
next state), 30k steps. Stage 2: rollout fine-tuning, feeding the model's own predictions back for
8, then 16, then 32 steps, 15k steps. Loss: squared block position error (in 5 mm units) plus
rotation error (in 0.05 rad units), averaged over blocks. Only clips with 1–5 blocks are used for
training; clips with 6–8 blocks are a held-out generalisation test. One model trains in about
27 min on a laptop RTX 4060 (the training step is replayed as a CUDA graph).

**Comparisons.** Baselines "blocks don't move" and "constant velocity"; an MLP over all object
slots with the same data and training; the same Transformer with the hand given as one token of
the 9 raw numbers instead of 21 keypoints; and the stage-1 "one-step only" checkpoint.

## Results

Position error of blocks that moved (cm) and violation rates (% of blocks), mean ± std over 3
training seeds, 150 held-out clips × 2 start points per test set, 200-step (10 s) rollouts.
Baselines are deterministic (seed 0 only).

**Test set: 1–5 blocks (same as training)**

| method | error @10 | error @50 | error @200 | hand-through @50 / @200 | block overlap @50 / @200 |
|---|---|---|---|---|---|
| **Transformer + 21 keypoints** | **0.29 ± 0.00** | **1.51 ± 0.02** | **4.43 ± 0.04** | 8.0 ± 0.5 / 6.7 ± 0.7 | 5.9 ± 0.3 / 12.2 ± 1.1 |
| same, one-step training only | 0.30 ± 0.01 | 1.89 ± 0.02 | 5.48 ± 0.09 | 10.3 ± 1.0 / 5.9 ± 0.3 | 4.9 ± 0.4 / 13.2 ± 0.8 |
| Transformer, hand = 9 numbers | 0.54 ± 0.01 | 2.31 ± 0.04 | 6.06 ± 0.09 | 13.0 ± 0.3 / 11.7 ± 1.1 | 1.9 ± 0.6 / 7.0 ± 1.2 |
| MLP | 0.52 ± 0.00 | 2.62 ± 0.01 | 6.28 ± 0.08 | 12.9 ± 0.8 / 13.1 ± 0.5 | 0.2 ± 0.2 / 1.2 ± 0.9 |
| blocks don't move | 0.37 | 2.68 | 6.82 | 17.2 / 19.3 | 0 / 0 |
| constant velocity | 0.53 | 3.88 | 12.48 | 15.8 / 17.2 | 0.6 / 0.1 |

**Test set: 6–8 blocks (never seen in training)**

| method | error @10 | error @50 | error @200 | hand-through @50 / @200 | block overlap @50 / @200 |
|---|---|---|---|---|---|
| **Transformer + 21 keypoints** | **0.35 ± 0.00** | **1.56 ± 0.02** | **4.29 ± 0.05** | 6.5 ± 0.2 / 4.7 ± 0.3 | 14.9 ± 0.5 / 34.2 ± 1.4 |
| same, one-step training only | 0.37 ± 0.01 | 1.82 ± 0.01 | 4.91 ± 0.04 | 6.5 ± 0.4 / 4.1 ± 0.1 | 14.7 ± 0.4 / 36.1 ± 0.5 |
| Transformer, hand = 9 numbers | 0.53 ± 0.01 | 2.17 ± 0.02 | 5.58 ± 0.07 | 9.5 ± 1.2 / 8.7 ± 1.7 | 9.5 ± 1.2 / 27.2 ± 3.0 |
| MLP | 1.13 ± 0.14 | 5.58 ± 0.88 | 20.5 ± 4.2 | 10.2 ± 1.6 / 6.6 ± 3.0 | 20.4 ± 2.4 / 11.2 ± 4.6 |
| blocks don't move | 0.41 | 2.26 | 5.89 | 12.0 / 12.1 | 0 / 0 |
| constant velocity | 0.58 | 3.92 | 13.67 | 10.8 / 10.5 | 2.3 / 1.2 |

MuJoCo ground truth itself scores 0 on every violation metric (thresholds: 5 mm overlap,
5 cm per step for teleporting); no method teleports blocks. Error bands over seeds:

![seed curves, 1-5 blocks](docs/results/seed_curves_1to5_blocks.png)
![seed curves, 6-8 blocks](docs/results/seed_curves_6to8_blocks.png)

Takeaways:
- The object-level Transformer has the lowest position error at every horizon on both test sets
  and keeps it on unseen 6–8-block scenes, where the MLP collapses (20.5 ± 4.2 cm at 10 s).
- Rollout fine-tuning helps on every seed (5.48 → 4.43 cm and 4.91 → 4.29 cm at 200 steps).
- Giving the hand as 21 keypoints beats the 9 raw numbers by 25–30 % in position error.
- Results are stable across seeds (std of the main model's 200-step error ≈ 0.04 cm).

## Analysis: where the model breaks physics

The main weakness is **blocks sinking into each other** in long rollouts (12 % of blocks at
10 s with 1–5 blocks, 34 % with 6–8). Diagnosis on the seed-0 model
([details](docs/results/overlap_diagnosis.md)):

- **Push chains.** 81 % (1–5 blocks) / 72 % (6–8 blocks) of overlap events start while the true
  hand is pushing one block into another; only 5–8 % are blocks drifting together on their own
  (for the MLP, 54 % are drift).
- **The hit block under-moves.** In push chains the block being hit moves > 0.5 cm too little in
  37 % / 42 % of events, more often than the pushed block overshoots (24 % / 26 %).
- **Already present in one step.** Starting from the true state, a single prediction overlaps by
  more than 5 mm in about 2.1–2.2 % of block-contact frames; rollouts compound it. Onset is rarely
  in the first 10 steps (median ≈ 75 steps) and is usually deep (> 2 cm in over half the events).
- **Crowding.** With 1–5 blocks, overlap events per rollout rise from 0 (closest blocks > 15 cm
  apart at the start) to 1.0 (< 7 cm apart).

| model (left) vs MuJoCo (right) at an overlap onset | |
|---|---|
| ![](docs/results/overlap_example_1.png) | ![](docs/results/overlap_example_2.png) |

### Error by what happens to each block

Seed-0 models, same test clips. **(a) One step from the true state** (what the training loss
sees), per block-step: *contacted* = touches the true hand, or touches another block while either
moves > 0.5 mm in that step; *moving* = otherwise moves > 0.5 mm (e.g. sliding after a push);
*static* = the rest. Mean position error in mm ([full tables](docs/results/error_breakdown.md)):

| 1–5 blocks (share of block-steps) | static (80.3 %) | moving (1.8 %) | contacted (17.9 %) |
|---|---|---|---|
| Transformer + 21 keypoints | 0.18 | 4.37 | 1.80 |
| same, one-step only | 0.10 | 4.15 | 1.78 |
| Transformer, hand = 9 numbers | 1.26 | 4.96 | 2.88 |
| MLP | 0.32 | 5.15 | 2.07 |
| blocks don't move | 0.00 | 6.50 | 3.00 |
| constant velocity | 0.03 | 6.33 | 2.07 |

**(b) Rollout error** (cm), each block grouped by its true history up to that step; at 200 steps
(10 s) with 1–5 blocks, 9 % of blocks never moved, 6 % moved without being touched by the hand,
85 % were touched by the hand:

| 1–5 blocks, @200 | never moved | moved, not hand-touched | hand-touched |
|---|---|---|---|
| Transformer + 21 keypoints | 0.68 | 2.27 | 4.46 |
| blocks don't move | 0.00 | 2.56 | 6.62 |
| constant velocity | 0.00 | 4.44 | 12.22 |

The model is most accurate on blocks at rest and in direct contact, and weakest on blocks that slide
freely after a push (a rare case: under 2 % of block-steps), where it is only about a third better
than predicting no motion. The 6–8-block test set shows the same pattern.

## Improved models: fixes 1–3

Three follow-up models target the weaknesses above. Each adds to the previous one and is trained
from scratch on the same data with the same two-stage schedule (code in `improve_blocks/`).

| model | adds | parameters | training |
|---|---|---|---|
| main (above) | – | 0.80 M | 27 min |
| **fix 1** | contact-weighted loss (blocks moving > 0.5 mm or 0.5° ×5, still blocks within 6 cm of a hand keypoint ×2); stage-2 penalty on block–block penetration deeper than 1 mm (exact cube–cube separating-axis test); stage 1 doubled to 60k steps | 0.80 M | 36 min |
| **fix 2** | relative geometry: each block token gets its nearest hand keypoint and nearest other block (position in the block's own frame + distance); every layer turns the pairwise relative position of all 29 tokens into a per-head attention bias and extra per-pair message content (GNS-style) | 0.82 M | 91 min |
| **fix 3** | signed *surface* distances (cube–cube via separating axes, keypoint–cube exact) in the token and pair features, so that orientation decides whether two blocks touch; blocks that the hand never touches in a stage-2 window weighted ×5; width 256, 8 heads | 3.21 M | 204 min |

**Finger-only test** (`pretrain_balls/finger_test_*.py`, launcher 16). A block rests next to a
hand whose palm is held completely still; only the fingers curl for 1 s and open for 1 s
(40 steps). 6 finger motions (each finger alone, fist) × 4 palm poses (vertical, palm down, palm
up, tilted 45°) × 30 random block positions = 720 MuJoCo scenes, 240 of which actually push the
block more than 5 mm. A control run freezes the whole hand: MuJoCo's block then stays put, so
any predicted motion is drift.

Seed 0 for every model; 10 s columns use the same 150 held-out clips × 2 start points as above.

| metric | main | fix 1 | fix 2 | **fix 3** |
|---|---|---|---|---|
| finger push: predicted ÷ true block travel (100 % = right) | 43 % | 89 % | 112 % | **107 %** |
| finger push: direction error (median) | 69° | 41° | 19° | **16°** |
| finger push: block error after 2 s (blocks-don't-move: 4.08 cm) | 3.72 cm | 3.47 cm | 2.35 cm | **2.10 cm** |
| hand frozen: block drift in 2 s (median, truth = 0) | 5.3 mm | 6.5 mm | 5.5 mm | **2.5 mm** |
| untouched blocks the model moves > 5 mm | 42 % | 60 % | 44 % | **23 %** |
| block overlap @200, 1–5 / 6–8 blocks | 10.9 / 33.0 % | 8.7 / 20.3 % | 9.6 / 19.7 % | **4.3 / 10.3 %** |
| hand-through-block @200, 1–5 / 6–8 blocks | **5.9 / 5.0 %** | 10.3 / 6.3 % | 9.4 / 5.7 % | 8.8 / 6.3 % |
| error of moved blocks @200, 1–5 / 6–8 blocks | 4.43 / 4.26 cm | 4.38 / 4.31 cm | 4.48 / 4.33 cm | **4.25 / 4.25 cm** |

Takeaways:
- Reweighting the loss (fix 1) makes the model respond to the fingers (43 → 89 % of the true
  push) but also more restless near the hand (drift 5.3 → 6.5 mm).
- Relative geometry (fix 2, +2 % parameters) is what fixes the *direction* of finger pushes
  (41° → 19°); with the palm tilted 45°, the index finger goes from 126° (pushing the wrong way)
  to 16°.
- Fix 3 is best on 7 of the 8 rows: drift and false alarms are halved and block–block overlap at
  10 s is less than half the main model's. Its three changes were made together, so their
  individual shares are not separated (in particular, the width increase has not been tested on
  its own).
- Hand-through-block is still worse than the main model for all three fixes; none of them
  penalises hand–block penetration. The thumb remains the weakest finger (direction error about
  50°, only 24 pushed scenes).

## Limitations

- Simulated data from a scripted random hand only; no real-human test set yet.
- Block–block contact in push chains is not physically consistent over long horizons (above);
  fix 3 halves the overlap rate but does not remove it.
- Fixes 1–3 are single-seed results.
- Hand–block penetration in long rollouts is higher for fixes 1–3 than for the main model.
- In the live demo the drawn hand is the block-free replay; when the true hand is stopped or lifted
  by a block the two differ (the translucent ghost hand shows the true one).

## Roadmap

- Penalise hand–block penetration during rollout training (e.g. capsules along the keypoints).
- Separate the effect of width from the other fix-3 changes; more seeds for fixes 1–3.
- Use the model for planning (push a chosen block to a target) and verify in MuJoCo.
- Finish the glove integration (BNO085 IMU + 5 flex sensors on a Pico, camera for palm position)
  and evaluate on recorded real-hand sequences replayed in MuJoCo.
- An image-based world model on the stored 64×64 top-down frames, graded the same way.

## Install

Windows 11; an NVIDIA GPU is recommended (developed on a laptop RTX 4060).

```bash
conda env create -f environment.yml
conda activate handwm
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
```

Camera control also needs MediaPipe's hand landmark model (about 8 MB):

```bash
curl -L -o assets/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

The `.bat` launchers find the `handwm` Python automatically (`tools/find_python.bat`). To point
them at a specific interpreter, put its path in a file `local_python.txt` in the repository root
or set `HANDWM_PYTHON`.

## Run

Double-click a launcher in the repository root, or run the script with `python`:

| launcher | script | what it does |
|---|---|---|
| `5_hand_keyboard.bat` / `6_hand_camera.bat` | `scripts/teleop_hand.py [--camera]` | drive the five-finger hand in MuJoCo with keyboard/mouse or your real hand (MediaPipe) |
| `2_hand_tracking_preview.bat` | `scripts/hand_preview.py` | webcam hand-tracking preview |
| `7_generate_dataset.bat` | `gen_dataset.py`, `prep_hand_only.py`, `physics_report.py` | generate the 30k-clip dataset (resumable, ≈15 GB) |
| `8_view_dataset.bat` | `scripts/view_dataset.py` | browse generated clips |
| `12_train_models.bat` | `scripts/train_wm.py` | train the main model and the two comparison models, then evaluate |
| `13_train_extra_seeds.bat` | same, seeds 1–2 | extra seeds and the mean ± std summary (`scripts/aggregate_seeds.py`) |
| `9_evaluate.bat` | `scripts/eval_wm.py` | grade models and baselines against MuJoCo |
| `10_play_learned_world_keyboard.bat` / `11_play_learned_world_camera.bat` | `scripts/play_wm.py [--camera]` | play inside the learned world (solid) with MuJoCo truth as translucent ghosts |
| `16_pretrain_finger_test.bat` | `pretrain_balls/finger_test_{make,score,render}.py` | build the finger-only test scenes (once) and grade the main model |
| `17_`/`18_play_fix1_*.bat`, `19_`/`20_play_fix2_*.bat` | `scripts/play_wm.py`, `improve_blocks/play_any.py` | play inside fix 1 / fix 2 (keyboard / camera) |
| `21_`/`22_play_compare_*.bat` | `improve_blocks/play_compare.py` | one hand drives main, fix 1 and fix 2 side by side |
| `23_`/`24_play_compare4_*.bat` | `improve_blocks/play_compare.py --models main,fix1,fix2,fix3` | the same with fix 3 added (four panels) |
| `14_glove_setup_pico.bat`, `15_glove_test.bat` | `glove/setup_pico.py`, `glove/glove_test.py` | set up the glove's Raspberry Pi Pico and test the sensors |
| `25_hand_glove_keyboard.bat` / `26_hand_glove_camera.bat` | `scripts/teleop_hand.py --glove [--camera]` | drive the hand in MuJoCo with the glove |
| `27_glove_vs_camera_compare.bat` | `glove/compare_camera_glove.py` | compare glove and camera readings |

`play_wm.py` uses the newest trained model in `runs/`, or the bundled seed-0 model in
`models/main_seed0/` on a fresh clone (evaluation and analysis need the dataset from launcher 7).
Analysis: `scripts/analyze_overlap.py`, `scripts/error_breakdown.py`; README media:
`scripts/render_demo.py`. `legacy/` holds the launchers of the first single-finger prototype (`1_finger_keyboard.bat`, `3_finger_camera.bat`, `4_finger_replay_latest.bat`).

## Layout

```
handwm/          scene, hand environment, scripted hand, data loading, world model,
                 predictors, grader, camera input
scripts/         data generation, training, evaluation, analysis, play, demo rendering
models/          bundled seed-0 main model (3.1 MB)
improve_blocks/  fixes 1–3: losses, models, training, evaluation, split-screen play, trained models
pretrain_balls/  finger-only test (scenes are regenerated by launcher 16) and its results
glove/           sensor-glove setup, test and comparison scripts (Pico code in glove/pico/)
docs/            demo media, result tables and plots
third_party/     MuJoCo Menagerie Shadow Hand (Apache-2.0)
```

## License and credits

The project code is released under the [MIT License](LICENSE). The Shadow Hand model files in
`third_party/menagerie/` come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
and remain under the Apache License 2.0 (`third_party/menagerie/LICENSE`).
Simulation with [MuJoCo](https://mujoco.org), hand tracking with [MediaPipe](https://developers.google.com/mediapipe).
