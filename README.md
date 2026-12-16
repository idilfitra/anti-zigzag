# Anti-Zigzag Regularization for Mapless Robot Navigation

Code for the paper *Anti-Zigzag Regularization for Mapless Robot Navigation Using Deep Reinforcement Learning*
(2026 3rd BTS-I2C).

A PPO policy drives a TurtleBot3 Burger in MuJoCo with 5 Hz control, a ray-cast 2D lidar and a dense reward.
The anti-zigzag (AZ) term goes into the policy loss. It penalizes two consecutive angular-velocity outputs of the
policy mean when their signs differ, scaled by a context gate built from obstacle clearance, heading error and
distance to the goal. AZ is trained alone and on top of three smoothness regularizers: CAPS-L2, Grad-CAPS and
Action-Jacobian.

The repository contains:

- training (301,056 PPO steps per run) and the 300-episode test on each map;
- the ablations from the paper (gate factors, thresholds, penalty form, penalty moved into the reward);
- the robustness test on frozen policies (lidar noise, action delay, low wheel-floor friction, 10 Hz control);
- `runs.csv`, the list of all 593 runs with their weights, maps and seeds;
- two scripts that draw a test episode: a MuJoCo animation and a trajectory plot (see Example).

## Example

Map `hard79`, training seed 167, test episode 213. All eight policies below start from the same pose and reach the goal
in 101 to 107 steps (20.2 to 21.4 s). Episode 213 is one of the 73 test episodes that all eight policies finish, and
the one whose sign-change counts are closest to the median of each policy over those 73 episodes. The PPO policy flips
the sign of its steering command 33 times. With the AZ term alone (no smoothness backbone) it flips 7 times.

The animation is the MuJoCo simulation itself: the policies run again in the simulator and every frame is rendered by
MuJoCo. The top panels look straight down at the map, the bottom panels follow the robot. The trail color is the
steering command ω (blue: turn right, red: turn left). Playback is twice real time.

![PPO and PPO + AZ (no backbone) in MuJoCo](figures/mujoco_ppo_az.gif)

![Trajectories colored by the steering command, and the command over time](figures/trajectories_ppo_az.png)

### On top of the smoothness baselines

The same episode with AZ added to each smoothness baseline.

**CAPS-L2**: 13 sign changes without AZ, 7 with AZ
([trajectory plot](figures/trajectories_capsl2_az.png))

![CAPS-L2 and CAPS-L2 + AZ in MuJoCo](figures/mujoco_capsl2_az.gif)

**Grad-CAPS**: 13 sign changes without AZ, 5 with AZ
([trajectory plot](figures/trajectories_gradcaps_az.png))

![Grad-CAPS and Grad-CAPS + AZ in MuJoCo](figures/mujoco_gradcaps_az.gif)

**Action-Jacobian**: 7 sign changes without AZ, 5 with AZ
([trajectory plot](figures/trajectories_jacobian_az.png))

![Action-Jacobian and Action-Jacobian + AZ in MuJoCo](figures/mujoco_jacobian_az.gif)

### Drawing your own runs

To draw your own runs after training them (for example `M0672` = PPO and `M0558` = AZ):

```
python plot_trajectories.py --npz results/dense01/eval/PPO_hard79_s167_C.npz results/dense01/eval/AZ-z2p6_hard79_s167_C.npz --label PPO "PPO + AZ (no backbone)" --map hard79 --episode 213
python render_mujoco_gif.py --model results/dense01/run/PPO_hard79_s167/models/PPO_PPO_dense01_hard79_s167_final.zip results/dense01/run/AZ-z2p6_hard79_s167/models/AZ_AZ-z2p6_dense01_hard79_s167_final.zip --label PPO "PPO + AZ (no backbone)" --map hard79 --episode 213 --compare results/dense01/eval/PPO_hard79_s167_C.npz results/dense01/eval/AZ-z2p6_hard79_s167_C.npz
```

Without `--episode`, `plot_trajectories.py` picks an episode that both runs finish, closest to the median
sign-change count of each run. `--compare` makes
`render_mujoco_gif.py` check that the replayed poses equal the stored test trajectory at every control step.
Both scripts write to `figures/`. `render_mujoco_gif.py` renders with OpenGL, so it needs a desktop session.

## Setup

Tested on Windows 11 (64-bit) with Python 3.14.4, CPU only.

```
python -m pip install -r requirements.txt
```

Each run uses one CPU core (torch and BLAS run single-threaded), so you can start several runs side by side.

## Repeating a run from the paper

Pick an `id` from `runs.csv` and start it from the repository root:

```
python run_experiment.py --id M0606
```

The script trains the policy and then tests the final model on the 300 fixed episodes of that map
(episode seeds 777000 to 777299). `M0606` is AZ + CAPS-L2 on the hard map with training seed 167. The file names
call this nominal test `C`; it is unrelated to robustness condition `C` below. Outputs:

```
results/<reward>/run/<tag>_<map>_s<seed>/        final model, checkpoints every 10k steps, training logs
results/<reward>/eval/<tag>_<map>_s<seed>_C.json  test metrics: success, collision, timeout, zigzag index, jerk
results/<reward>/eval/<tag>_<map>_s<seed>_C.npz   per-step trajectories of the test
```

Training took 15 to 35 minutes per run on one core of an Intel i7-1255U laptop.
Options: `--out <folder>` writes the results elsewhere, `--no-eval` skips the test, `--no-train` tests an existing
final model, `--steps <n>` changes the number of training steps, and `--dry-run` prints the commands without running
them. If the final model of a run already exists, training is skipped and only the test runs, so give short test
runs (`--steps`) their own `--out` folder; otherwise a later full run finds the short model, skips training and
stops at its step check.

The zigzag index in the test JSON is `Z_sign_100`: sign changes of the steering command ω per 100 control steps,
pooled over the successful episodes. `Z_gap_100` counts only sign changes where both commands are at least 0.2 of
the maximum (normalized), and the `_all` variants pool over all episodes.

On our machine, runs repeated with the versions in `requirements.txt` gave checkpoints and test results identical
to our original runs. Other library versions or CPUs can change the numbers slightly.

Before the test episodes start, the test also checks that the simulator reproduces the stored initial lidar
observations (within 1e-6) and the wheel-command table. The results of these checks are stored under `checks`
in the test JSON. If one fails on your machine, the metrics are still written and `run_experiment.py` reports which
file to inspect.

### Columns of `runs.csv`

| Column | Meaning |
|---|---|
| `id` | run id |
| `group` | batch the run was trained in: `main_table`, `weight_sweep` or `ablation`; use `paper_label` to find the runs behind each result |
| `reward` | reward scheme; every run uses `dense01` |
| `method` | method (table below) |
| `tag` | run name built from the weights |
| `weights` | method weights (JSON) |
| `map` | map: `env60` (easy), `hard71` (medium), `hard79` (hard) |
| `seed` | training seed |
| `entry` | entry script: `default`, or `k01` / `k01b` (AZ penalty in the reward, Zou form) |
| `steps` | requested training steps (300,000; PPO trains 301,056 = 147 × 2048); informational, `--steps` sets the value |
| `paper_label` | paper result that uses the run (empty if the run is not in the paper); every result uses 8 training seeds per map |

| `paper_label` | Result |
|---|---|
| `PPO`, `CAPSL2`, `GCP`, `JACX` | baselines |
| `AZ` | AZ alone (λ = 2.6) |
| `AZCAPS`, `AZGCP`, `AZJACX` | AZ on CAPS-L2 (λ = 1.75), Grad-CAPS (λ = 2.6), Action-Jacobian (λ = 1.5) |
| `G1` | gate off, λ rescaled to the mean gate value of the gated run |
| `G1b` | gate off, λ = 1.75 |
| `G2`, `G3`, `G4` | gate without the clearance, heading, or goal-distance factor |
| `G5`, `G6`, `G7` | heading threshold 45°, goal-distance threshold 3 m, clearance threshold 0.375 m |
| `G8` | magnitude form (w<sub>t+1</sub> − w<sub>t</sub>)² instead of the sign form |
| `R1`, `R1b` | CAPS-L2 with the sign penalty moved into the reward (K = 0.03719 and K = 0.1116) |
| `R2` | AZ+CAPS-L2 with the Zou form in the policy loss |

G2 to G8 and R2 also rescale λ<sub>zig</sub>; the `weights` column holds the value of each run.

## New runs

```
python run_experiment.py --reward dense01 --method AZCAPS --map hard79 --seed 7 --weights "{\"lambda_t\": 0.02, \"lambda_s\": 0.02, \"sigma\": 0.05, \"lambda_zig\": 1.75}"
```

The quoting above is for `cmd.exe`. In bash, wrap the JSON in single quotes instead. In Windows PowerShell 5.1, use
`--weights '{\"lambda_t\": 0.02, \"lambda_s\": 0.02, \"sigma\": 0.05, \"lambda_zig\": 1.75}'`. Runs with the penalty in the
reward or with the Zou form need `--entry k01` (R1, R2) or `--entry k01b` (R1b), and their K (`rz_K`) or λ must equal
the value in `K01_FACTORS.json` of that folder.

| `--method` | Method | Weight keys (paper values) |
|---|---|---|
| `PPO` | PPO | none |
| `CAPSL2` | CAPS-L2 | `lambda_t` 0.02, `lambda_s` 0.02, `sigma` 0.05 |
| `GCP` | Grad-CAPS | `lambda_gc` 0.05, `eps` 0.01 |
| `JACX` | Action-Jacobian | `w` 0.0014 |
| `AZ` | AZ alone | `lambda_zig` 2.6 |
| `AZCAPS`, `AZGCP`, `AZJACX` | AZ + backbone | backbone keys + `lambda_zig` |

`PPO` is the plain stable-baselines3 PPO without a KL target. The other methods, `AZ` alone included, use the
repository's PPO subclass (`PaperVariantHERPPO`, HER off with `dense01`) with `target_kl` 0.05.

Optional AZ keys: `gate`, `f_clear`, `f_bear`, `f_goal` (true/false), `clear_thr`, `bear_thr`, `goal_thr`, and `form`
(`sign` or `magnitude`). The thresholds act on normalized observations:
`clear_thr` 0.3 × 2.5 m = 0.75 m clearance, `bear_thr` 0.5 × 180° = 90° heading error, `goal_thr` 0.3 × 5 m = 1.5 m
to the goal. The paper's G5, G6 and G7 runs use 0.25 (45°), 0.6 (3 m) and 0.15 (0.375 m).

## Robustness test

```
python run_robustness.py --model results/dense01/run/AZCAPS-t0p02-s0p02-sg0p05-z1p75_hard79_s167/models/AZCAPS_AZCAPS-t0p02-s0p02-sg0p05-z1p75_dense01_hard79_s167_final.zip --reward dense01 --method AZCAPS --map hard79 --seed 167 --condition A B C F10
```

| Condition | Change from the nominal test |
|---|---|
| `A` | lidar noise, σ = max(1 cm, 3.5 % of the measured distance), on rays that hit an object |
| `B` | 0.1 s action delay |
| `C` | wheel-floor friction 0.6 (nominal 1.0) |
| `F10` | policy called at 10 Hz, same 40 s episode limit |

Each condition uses the same 300 episodes as the nominal test. Results go to `results/robustness/<model name>/`
unless you pass `--out`.

## Motor energy

```
python measure_energy.py --model <..._final.zip> --reward dense01 --method AZCAPS --map hard79 --seed 167 --condition nominal A B C F10
python measure_energy.py --model <backbone ..._final.zip> --reward dense01 --method CAPSL2 --map hard79 --seed 167 --condition nominal A B C F10
python analyze_energy.py
```

`measure_energy.py` runs a final model on the 300 test episodes, in the nominal test or in a robustness condition
(the disturbances come from `run_robustness.py`), and reads both wheel motors after every 1 ms physics step. The
energy per metre of one model is

E_m = Σ max(τ ω, 0) Δt / Σ L

summed over both wheels, all steps and all 300 episodes, failed episodes included. τ is the net motor torque (servo
torque minus the back-EMF damping), ω the wheel speed, Δt = 1 ms, and L the path length of an episode. Work with
τ ω < 0, when the motor holds the wheel back, counts as zero: no energy returns to the battery.

`analyze_energy.py` pairs each AZ + backbone model with its backbone model of the same map, condition and training
seed, and prints the mean over the seeds of 100 (E_m,AZ − E_m,backbone) / E_m,backbone with a 95 % t interval. This is
the ΔE_m column of Table III (nominal test) and the energy result of Section V-E (conditions A, B, C, F10). Results go
to `results/energy/<model name>/<condition>.json` (summary and per-episode values) and `.npz` (per control step).
One condition of one model takes 5 to 10 minutes on one core.

Motor model values, all in `src/sim/tb3_mujoco/`:

| Quantity | Value | Source |
|---|---|---|
| Motor | XL430-W250 at 12 V | Table I |
| Stall torque, stall current | 1.5 N m, 1.4 A | XL430-W250 datasheet (`tb3_specs.py`) |
| No-load speed | 61 rpm = 6.39 rad/s | datasheet |
| Back-EMF damping b | 1.5 / 6.39 = 0.235 N m s/rad | the two datasheet values |
| Servo gain kv | 0.2 N m s/rad | simulator setting (`DEFAULT_KV` in `tb3_world.py`) |
| Rotor inertia at the wheel | 5 × 10⁻³ kg m² | estimate (`DEFAULT_ARMATURE` in `tb3_world.py`); not in the datasheet |

The wheel command is multiplied by (kv + b) / kv, so the wheel reaches the commanded speed at steady state.
E_m leaves out the copper loss of the windings and the driver losses. Each JSON also holds a copper-loss estimate
k Σ τ² Δt with k = V I_stall / τ_stall² = 12 × 1.4 / 1.5² = 7.47, which assumes a current proportional to the
torque; `analyze_energy.py --copper` repeats the comparison with this estimate added.

The rotor inertia changes the absolute energy but hardly the comparison. `--rotor-inertia 1e-3` and `--rotor-inertia 1e-2`
rerun a model with 0.2 and 2 times the value. In our runs (first 100 test episodes, five seeds, nine AZ + backbone
pairs), E_m changed by factors of about 0.33 and 1.84, while ΔE_m moved by at most 0.9 percentage points.

On our machine, `measure_energy.py` with the versions in `requirements.txt` gave per-step energies identical to the
values behind the paper.

## Layout

| Path | Content |
|---|---|
| `run_experiment.py` | train and test one run |
| `run_robustness.py` | robustness test |
| `measure_energy.py`, `analyze_energy.py` | wheel-motor energy and the AZ + backbone versus backbone comparison |
| `plot_trajectories.py`, `render_mujoco_gif.py` | trajectory plot and MuJoCo animation of one test episode |
| `runs.csv` | the 593 runs |
| `figures/` | the figures shown above |
| `src/backbone/` | training and test entry points (`train_backbone.py`, `eval_backbone.py`), method builder (`methods.py`), AZ term (`antizigzag.py`), dense reward (`reward_shaping.py`) |
| `src/base/` | training runner (`train_lf.py`); `lib/algo/paper_variants.py` holds PPO with the smoothness terms; `lib/core/` holds the environment wrappers and metrics; `lib/env/` holds the maps |
| `src/sim/tb3_mujoco/` | MuJoCo world and TurtleBot3 Burger environment |
| `ablation_k01/`, `ablation_k01b/` | the K01 ablations: AZ penalty in the reward (R1 in `ablation_k01/`, R1b in `ablation_k01b/`) and the Zou form (R2, `ablation_k01/`) |
| `data/` | the 300 test episodes of each map and their initial lidar observations |

## License

MIT, see `LICENSE`. The TurtleBot3 Burger dimensions, inertias and firmware limits in
`src/sim/tb3_mujoco/tb3_specs.py` come from the ROBOTIS TurtleBot3 sources
(https://github.com/ROBOTIS-GIT/turtlebot3, Apache-2.0). No ROBOTIS files are included.
