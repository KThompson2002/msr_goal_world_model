# Dreamer-style world model on hardware: port status

Branch `two_encoders_dreamer` (from `two_encoders` @ `daa0be1`). Nothing committed yet.
Ported from `origin/claude-dreamer` (commits `dae1c4b`, `88717cd`), which built the model for Meta-World;
this port adapts it to the episode libraries and the Stretch.

## Why

`half_gap` (and every latent goal test: `kl`, `mu_ratio`, `mu_progress`) did nothing on the robot with the
CVAE models. The cause was posterior collapse, not the goal code:

| Run | Posterior std | Image MSE: true z / z = 0 / z shuffled |
|---|---|---|
| `hardware_cvae_4` (cond y, z) | ~1.0 | 0.0422 / 0.0438 / 0.0422 |
| `hardware_cvae_2` (cond y, z) | ~1.0 | 0.0514 / 0.0514 / 0.0514 |
| `hardware_stretch_1` (no cond) | 0.06 | 0.0336 / 0.0440 / 0.0351 |

The CVAE decoder drew the image from the measured (y, z) condition and ignored z, so consecutive goals 3–4 cm
apart differed by ~0.004 in latent space, at the noise level of a still robot. The goal planner cost is
computed from the same latent, so it was likely affected too.

The Dreamer model gives the robot state to the model as an *observation* (encoded, then reconstructed from the
latent) instead of a decoder condition, so the latent has to carry it.

## The model (`trans.model: dreamer`)

- Recurrence: `h_t = GRU(h_{t-1}, [z_{t-1}, a_{t-1}])`.
- Prior: `p(z_t | h_t)`.
- Posterior: `q(z_t | h_t, Enc(o_t), Enc(s_t))`, so it sees the history.
- Image decoder: `Dec(h_t, z_t)`. It never sees the robot state `s_t`.
- Robot-state head: reconstructs `s_t` from `(h_t, z_t)`.
- Training data: whole real sequences, with h carried across steps and reset at episode starts. No 3 + 4-frame
  windows.
- Std: `softplus(raw) + min_std` (0.1).
- Loss (`DreamerLoss`), with constant beta:
  - unit-variance image log-likelihood, summed over pixels;
  - KL balanced 0.8 on the prior side (DreamerV2);
  - 1 free nat per step;
  - robot-state reconstruction;
  - goal-head readout.
- **Goal embedding** `g(o, s)`: the posterior mean at the fixed initial state h₀ (one GRU step from zeros), i.e.
  what the model infers from a single frame with no history. Goals, the reached tests and goal selection will
  compare in this space.
- **Goal head** `goal_head(h, z)`: reads an imagined state out into goal space, for the planner cost. Its
  inputs and target are detached, so it doesn't shape the world model.

## Changes

### Phase 0: KL balance direction (`src/model/loss.py`)
- `RSSMLoss` gains `loss.kl_balance_side: posterior | prior`:
  - `posterior` (default) is the first port's behaviour, which put `kl_balance_mix` on the posterior-side term.
    Existing `kl_balance: True` configs train exactly as before.
  - `prior` matches DreamerV2.
- `kld_anneal_mode` is now validated at construction, so a typo (`lkinear`) fails at startup.

### Phase 1: model and wiring
- **`src/model/dreamer_rssm.py` (new):** `DreamerRSSM` and `DreamerLoss`.
  - Robot state: `trans.proprio_obs_fields` (indices into `[x, y, z, finger, effort]` of `cond_state`), normalised
    to [-1, 1] with `trans.proprio_low/high`.
  - Single-camera RGB only.
  - The window-model API (`encode_posterior`, `rssm_step`, `sample_traj`) raises `NotImplementedError`.
- **`src/main.py`:**
  - `is_dreamer_config` and `_check_dreamer` enforce: `loss_type: dreamer`, `vae.conditional: False`, one camera,
    a `data:` block, a hardware policy, and `past_length`/`pred_length` = 1.
  - `_build_model` builds `DreamerRSSM`.
  - `_build_trainer` routes `hardware_offline` to the Dreamer trainer; other policies raise "not ported yet".
- **`src/trainer.py` (`BaseTrainer`):** `loss_type: dreamer` and `trans.adam_eps` (default 1e-8 as before).

### Phase 2: sequence data and offline training
- **`src/dataset.py` (`SequenceDataset`):**
  - Keeps every episode's full robot state (`robot_state`), whether or not the model is conditional.
  - New `episode_sequences(split, proprio_fields)` returns `(frames uint8 [N,3,h,w], prev_actions [N,A],
    is_first [N], proprio [N,P])`, with the train/test/all episodes laid end to end.
  - `prev_actions[k]` is library action k-1, and zero at an episode start.
  - Frames with a failed robot-state read are dropped and the next frame starts a new episode. None were
    dropped in v6.
- **`src/replay_buffer.py`:** `SequenceReplayBuffer`.
  - A step-wise ring buffer with uint8 frames and length-L sequence sampling; every sequence starts with
    `is_first`, and sequences never cross the write head.
  - `add` / `add_many`, plus `state_dict` / `load_state_dict` for resuming.
- **`src/dreamer_trainer.py` (new):** `DreamerHardwareOfflineTrainer`.
  - Buffer: all training episodes.
  - Update: `batch_size` × `seq_len` sequences, fp32, gradient clip `train.grad_clip`.
  - Each epoch it computes the loss on the test episodes and writes:
    - `test_loss.png`: held-out loss terms per epoch;
    - `train_pred.png`: real frames, filtered reconstruction, and open-loop prediction from step `train.context`
      under the recorded actions.
  - Resumable: the held-out history is saved in the checkpoint.
- **`config/configs_final/hardware_dreamer_yz_0.yaml` (new):**
  - data: `stretch_yz_3hz_v6`, 2 of 20 episodes held out;
  - robot state: EE (y, z) with the CBF box as bounds;
  - model: z 30, h 200;
  - optimiser: lr 3e-4, eps 1e-5, weight decay 1e-6;
  - batch: 16 sequences × 32 steps;
  - training: 100 epochs × 100 updates;
  - output: `runs/hardware/hardware_dreamer_0`.

Run: `python -m src.main --config configs_final/hardware_dreamer_yz_0` (about 50 min on the laptop GPU).

## Results: `runs/hardware/hardware_dreamer_0`

Diagnostic script, kept in the scratchpad (not in the repo; copy it in to keep it): `dreamer_diag.py <config> <run> [goal dirs]`.

**The latent is used.** Image reconstruction error (MSE):

| | true z | z shuffled | z = 0 |
|---|---|---|---|
| Held-out, filtered | 0.0033 | 0.0074 | 0.0051 |
| Held-out, at h₀ (goal embedding) | 0.0031 | 0.0237 | — |
| Training, filtered | 0.0008 | 0.0074 | 0.0036 |

**Other measures:**
- Posterior std: 0.11 (CVAE: about 1.0).
- Robot state reconstructed to 2–3 mm, also from a single frame's goal embedding.
- Goal-head readout error: 0.24 (posterior) / 0.81 (prior mean) held out, against a median distance of about
  10 between frames' goal embeddings.

**Goals separate.** On `cup_task_{2..12}`:

| | Value |
|---|---|
| Consecutive-goal gap in goal space (goals 3–5 cm apart) | 2–5 (CVAE: about 0.004) |
| Correlation with EE distance | 0.91 |
| Stationary noise, median / 90th percentile | 0.14 / 0.51 |
| Median `half_gap` radius | 1.33 |
| Radii above the noise | 72% |

**Open issues:**
1. **Goals the EE doesn't separate.** The 28% of radii below the noise are goal pairs with about 0 cm EE change:
   gripper or object changes, or repeated snapshots. The goal embedding depends about 3× more on the robot state
   than on the image: swapping the robot state shifts it by 12.6, swapping the image by 3.7.
   - Options: add finger (field 3) to `proprio_obs_fields`; it's recorded in v6, but the `cup_task` goal files
     have no `finger` key and would need re-making. And/or give `half_gap` a radius floor, or skip near-duplicate
     goals.
2. **Overfitting on 1,800 training frames.**
   - Held-out reconstruction is best around epochs 30–55; held-out KL climbs from 4 to 25 nats; the held-out
     goal-head loss doubles.
   - Only v7 can be combined with v6 (same 0.25 s, 0.05 m/s, latched gripper; 13 more episodes). v8/v9 use the
     velocity gripper and v10 has no dz.
   - Proposed next run: `hardware_dreamer_yz_1` on v6+v7, about 40 epochs, then rerun the diagnostic.

### Phase 2b: playback of an online run (`closed_loop.replay_log`)
- **`src/dreamer_trainer.py`:** the offline trainer replays an online run's `state_log.pt` like
  `HardwareOfflineTrainer`: a FIFO of `buffer_capacity` *steps* seeded with the library, then per epoch the
  `demo_every` demo, training, and that epoch's logged rollout(s) (one episode per `split_segments` segment).
  The buffer is checkpointed, so playback resumes. Held-out scoring tiles every test episode.
- **`src/dataset.py`:** the per-episode part of `episode_sequences` is now `step_sequence` / `cat_sequences`, shared
  with the replay; `episode_sequences(episodes=[...])` picks episodes (used for demos).
- **`config/configs_final/hardware_dreamer_yz_1.yaml`:** playback of `hardware_cvae_13` (v8 seed + 100 logged
  rollouts), robot state (y, z, finger), all of v9 held out. Output: `runs/hardware/hardware_dreamer_1`.

### Phases 3–4 (eval only): robot eval
- **`DreamerHardwareTrainer` (`src/dreamer_trainer.py`):** a `ClosedLoopHardwareTrainer` subclass, `policy: hardware`
  with `train.eval_only: True`. Env, goal sequences / collections, `eval_goal_path` and videos are reused.
  - `plan(h, z, mu, sigma)`: CEM with the window model's settings and warm start; `score`: minus the distance from
    `goal_pred` of the imagined prior means to the goal's embedding, `closed_loop.goal_reduce: mean | min | last`
    over the horizon (`goal_next_step` scores step 1).
  - Goals, latent reached tests (`kl`, `mu_ratio`, `mu_progress`, `half_gap`) and `goal_select` use the goal
    embedding `goal_embed_stats(frame, robot state)`; goals need EE position (+ finger / effort if used).
- **`Evaluator._collect_dreamer_hardware_rollout` (`src/eval.py`):** same timing and returned dict as the window
  model's. Step k plans from `img_step(s_{k-1}, a_{k-1})` (the action still running), so CEM doesn't delay the
  action; after frame k, `obs_step` with its robot state. No image or a failed robot-state read restarts the filter
  (`observe_first`) at the next good frame. Objective plot: "Goal-space distance".
- **`src/trainer.py`:** the frame encodings for the goal tests go through `_frame_posterior` (CVAE behaviour
  unchanged), which the Dreamer trainer overrides.
- **`config/configs_final/hardware_dreamer_yz_1_eval.yaml`:** `hardware_cvae_multiview_14`'s robot setup without
  the wrist camera; `stretch_yz_v16` goals, `goal_reached_by: ee`.
- Tested offline against a fake env playing back a v9 episode: CEM about 0.02 s per action (CVAE: 0.2 s), goal
  selection (mu, kl), `ee` and `half_gap` switching, dropped frames, failed EE reads, all video layouts.

## Remaining phases

3. **Robot trainer, rest:** `informative`, `maxdyn` and `goal_informative` scores; the `half_gap` radius floor.
4. **Eval:** the teleop monitor (`eval_teleop`).
5. **Online training loop on the robot** (`learn` / `collect_rollouts` adding to the sequence buffer), resume.

Not planned for now: multi-view, `pixel` / `goal_pixel` / `goal_mse` objectives, demos on the robot
(`demo_every` online; playback replays them).
