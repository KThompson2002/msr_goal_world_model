"""
Training diagnostics for data4wm: live loss plotting and closed-loop planner
visualization/video rendering.

Authors: Jared Berry, Ayush Gaggar
"""
import time
from contextlib import nullcontext

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FFMpegWriter, FuncAnimation
from tqdm import tqdm

from src.data_gen.gen_fetch import (
    get_mujoco_geom_keys_index,
    is_robot_contact_geometry,
    process_image,
)
from src.multiview_dataset import config_views
from src.remote_env import move_to_random_start
from src.utils import cond_fields, cond_state


class Plotter():
    """Simple class for visualizing training progress."""
    def __init__(self, render, plot_freq):
        """Initalize figure for live plotting."""
        self.num_steps = 0
        self.render = render
        self.plot_freq = plot_freq
        self.plot_history = None
        self.fig = None
        self.colors = ['blue', 'orange', 'green', 'red', 'purple', 'black', 'pink']
        self.twentyfifth = []
        self.seventyfifth = []

    def log(self, lr):
        """Update live training plot logs, and plot at frequency ``self.plot_freq``."""
        self.num_steps += 1
        if self.plot_history is None:
            self.plot_history = {}
            for key in lr.keys():
                self.plot_history[key] = []
            self.plot_history['obj'] = []

        for key in lr.keys():
            if key == 'obj':
                # 'obj' is the full (steps, samples) CEM cost tensor; summarise
                # with median + 25/75 quantiles for a compact training plot.
                data = lr[key].cpu()
                med_vals = torch.median(data, axis=1).values
                twofive = torch.quantile(data, 0.25, axis=1)
                sevenfive = torch.quantile(data, 0.75, axis=1)
                self.plot_history[key] = []
                self.twentyfifth = []
                self.seventyfifth = []
                for val in range(len(med_vals)):
                    self.plot_history[key].append(med_vals[val].item())
                    self.twentyfifth.append(twofive[val].item())
                    self.seventyfifth.append(sevenfive[val].item())
            else:
                self.plot_history[key].append(lr[key])

        if self.num_steps % self.plot_freq == 0:
            self.plot()

    def plot(self):
        """Update live plot."""
        if self.fig is None:
            self.fig, self.axs = plt.subplots(len(self.plot_history), 1, figsize=(8, len(self.plot_history)*3))
            if len(self.plot_history) == 1:
                self.axs = [self.axs]
            for ax, key in zip(self.axs, self.plot_history.keys()):
                ax.set_title(key)
                ax.set_xlabel("Step")
                ax.grid(True)
            plt.tight_layout()
            if self.render:
                plt.ion()
                plt.show()
            else:
                plt.ioff()

        for i, key in enumerate(self.plot_history.keys()):
            self.axs[i].cla()
            if key == 'obj':
                self.axs[i].plot(self.plot_history[key], label='median obj', color='darkorchid')
                self.axs[i].fill_between(range(len(self.plot_history[key])), self.twentyfifth, self.seventyfifth, color='darkorchid', alpha=0.1)
                self.axs[i].set_ylim([0., 1e4])
            else:
                self.axs[i].plot(self.plot_history[key], label=key, color=self.colors[i])
            self.axs[i].legend()

        plt.tight_layout()
        if self.render:
            plt.pause(0.001)

    def save(self, run_path, timestamp=None):
        """Save live training plot."""
        if self.plot_history is None:
            return
        self.plot()
        fig_name = 'loss_fig.png'
        try:
            filepath = run_path / fig_name
            print(f'\nSaved loss figure to {filepath}')
            self.fig.savefig(filepath)
        except Exception as e:
            print(e)
            print('\nException occured, saved loss figure to current directory')
            self.fig.savefig(fig_name)
        self.close()

    def close(self):
        plt.close(self.fig)

    def state_dict(self):
        """Logged history, for a training checkpoint."""
        return {'num_steps': self.num_steps, 'plot_history': self.plot_history,
                'twentyfifth': self.twentyfifth, 'seventyfifth': self.seventyfifth}

    def load_state_dict(self, state):
        """Continue the history saved by :meth:`state_dict`."""
        self.num_steps = state['num_steps']
        self.plot_history = state['plot_history']
        self.twentyfifth = state['twentyfifth']
        self.seventyfifth = state['seventyfifth']


class Evaluator():
    """Evaluator that renders closed-loop planner rollouts as videos."""
    def __init__(self, model, test_dataset, batch_size, device, dataset_name):
        self.model = model
        self.test_dataset = test_dataset
        self.batch_size = batch_size
        self.device = device
        self.dataset_name = dataset_name

    # ------------------------------------------------------------------
    # Shared rollout loop used by both visualize_planner and render_video.
    # ------------------------------------------------------------------
    def _collect_planner_rollout(self, trainer, max_steps, closed_loop, env_reset_seed):
        """Step the env under the trainer's planner and return all the per-step
        buffers both visualizers need.

        Returns a dict with keys: ``true_frames``, ``recon_frames``,
        ``pred_sequences``, ``plan_obj_vals``, ``env_rew``, ``saved_state``,
        ``closed_loop_policy``.

        The ``hardware`` policy runs :meth:`_collect_hardware_rollout` instead
        (always closed loop).
        """
        if trainer.config.get('closed_loop', {}).get('policy') == 'hardware':
            return self._collect_hardware_rollout(trainer, max_steps)
        model = trainer.model
        device = trainer.device
        env = trainer.env
        past_len = model.past_length if hasattr(model, 'past_length') else 3
        pred_len = model.pred_length if hasattr(model, 'pred_length') else 3
        try:
            closed_loop_policy = trainer.config['closed_loop']['policy']
        except KeyError:
            print('No closed loop policy found in trainer config, defaulting to random')
            closed_loop_policy = 'random'

        saved_state = torch.zeros((max_steps, 13), device='cpu')
        if env_reset_seed is None:
            env_reset_seed = np.random.randint(0, 1e2)

        model.eval()
        # obs, _ = env.reset(seed=env_reset_seed)
        obs, info = env.reset()
        frame_buffer = []
        true_frames = []
        recon_frames = []
        pred_sequences = []
        plan_obj_vals = []
        cem_costs = []  # full [num_action_samples] cost vector per step, for the objective plot
        obj_terms = []  # mixed objectives: raw goal / exploration terms per step
        mixed = getattr(trainer, 'obj_fun', None) in getattr(trainer, 'MIXED_OBJECTIVES', {})
        env_rew = []

        # Comment out for hardware runs
        if closed_loop_policy in ['informative', 'maxdyn', 'pixel', 'goal']:
            mj_data = env.unwrapped.data
            robot_geom, obj_geom = get_mujoco_geom_keys_index(self.dataset_name)

        # Prime buffer with the first observation
        first_render_raw = env.render()
        for _ in range(past_len):
            frame_buffer.append(process_image(first_render_raw, self.dataset_name, downscale=True).permute(2, 0, 1))
        # CVAE condition per frame_buffer frame: the measured EE position (hardware obs)
        fields = cond_fields(trainer.config)
        # cond_buffer = [torch.as_tensor(np.asarray(obs)[fields], dtype=torch.float32)] * past_len if fields else None
        cond_buffer = [cond_state(fields, obs, info['finger'], info['finger_effort'])] * past_len if fields else None

        if closed_loop_policy in ['informative', 'maxdyn', 'pixel', 'goal']:
            trainer._init_cem_mu_sig()
            mu = trainer.init_control.clone()
            sigma = trainer.sigma.clone()

        for step_idx in tqdm(range(max_steps), desc="Visualizing Planner timesteps"):
            curr_render_raw = env.render()
            curr_img = process_image(curr_render_raw, self.dataset_name, downscale=False).permute(2, 0, 1)

            # Plan next action sequence
            if closed_loop_policy in ['informative', 'maxdyn', 'pixel', 'goal']:
                mu, costs, sigma = trainer._sample_cem(frame_buffer[-past_len:], mu=mu, sigma=sigma,
                                                       cond_buffer=cond_buffer[-past_len:] if fields else None)
                action_seq = mu.clone()
                mu[:-1] = mu[1:].clone()
                mu[-1] = trainer.init_control[0]
                sigma[:-1] = sigma[1:].clone()
                sigma[-1] = trainer.sigma_init
                plan_obj_vals.append(costs[0].clone().cpu().item())
                cem_costs.append(costs.detach().cpu())
                if mixed:
                    obj_terms.append({k: v.detach().cpu() for k, v in trainer.last_obj_terms.items()})
            else:
                act = [env.action_space.sample() for _ in range(pred_len)]
                action_seq = torch.from_numpy(np.array(act)).to(device)
                plan_obj_vals.append(0.0)
            env_act = action_seq.cpu().detach().numpy()[0]

            # Step env (possibly with meta_ts sub-steps for Meta-World)
            if closed_loop_policy in ['informative', 'maxdyn', 'pixel', 'goal']:
                for _ in range(trainer.meta_ts):
                    obs, rew, done, trunc, _ = env.step(env_act)
                    if trunc:
                        print("forced to reset", step_idx)
                        _, _ = env.reset(seed=env_reset_seed + step_idx + 1)
                contact = int(is_robot_contact_geometry(mj_data, robot_geom, obj_geom))
                saved_state[step_idx] = torch.as_tensor([*obs[0:7], rew, *env_act, contact], device='cpu')
                env_rew.append(rew)

            # Hardware step env
            if closed_loop_policy in ['hardware']:
                obs, rew, done, trunc, _ = env.step(env_act)
                if hasattr(env, 'control_freq'):
                    time.sleep(1.0 / env.control_freq)
                # time.sleep(1.0 / env.control_freq)
                env_rew.append(rew)

            next_render_raw = env.render()
            if fields:
                # Position where next_render_raw was taken; step(None) only reports
                # next_cond = torch.as_tensor(np.asarray(env.step(None)[0])[fields], dtype=torch.float32)
                o, _, _, _, info = env.step(None)   # position where next_render_raw was taken; only reports
                next_cond = cond_state(fields, o, info['finger'], info['finger_effort'])



            # Model rollout over the planned action sequence
            with torch.no_grad():
                window = torch.stack(frame_buffer[-past_len:], dim=0).unsqueeze(0).to(device)
                cond_window = torch.stack(cond_buffer[-past_len:], dim=0).unsqueeze(0).to(device) if fields else None
                c_t = cond_window[:, -1] if fields else None   # held over the imagined horizon
                _, _, zs = model.encode_posterior(window, cond=cond_window)
                h = torch.zeros(model.num_layers, 1, model.deterministic_size, device=device)
                z = zs[:, -1]
                if model.output_uncertainty:
                    x_recon, _ = model.decode(z, c_t)
                else:
                    x_recon = model.decode(z, c_t)
                x_recon_next = []
                for act in action_seq:
                    act_batch = act.view(1, -1).to(device)
                    h, z_prior, _, _ = model.rssm_step(h, z.unsqueeze(1), act_batch, c_t)
                    if model.output_uncertainty:
                        x_pred, _ = model.decode(z_prior, c_t)
                    else:
                        x_pred = model.decode(z_prior, c_t)
                    x_recon_next.append(x_pred.detach().cpu())

                    if trainer.past_length > 1:
                        window_frames = window[:, 1:]
                        window = torch.cat([window_frames, x_pred.unsqueeze(1).detach()], dim=1)
                    else:
                        window = x_pred.detach()
                    if fields:
                        cond_window = torch.cat([cond_window[:, 1:], c_t.unsqueeze(1)], dim=1)
                    _, _, zs = model.encode_posterior(window, cond=cond_window)
                    z = zs[:, -1]

            # Decide what to feed back into the model window
            if closed_loop:
                next_for_buffer = process_image(next_render_raw, self.dataset_name, downscale=True).permute(2, 0, 1)
            else:
                next_for_buffer = x_recon_next[-1].detach().cpu()
            frame_buffer.append(next_for_buffer)
            if fields:
                # An open-loop (imagined) frame has no measurement: it carries the held c_t
                cond_buffer.append(next_cond if closed_loop else c_t[0].cpu())

            true_frames.append(curr_img)
            recon_frames.append(x_recon.detach().cpu())
            pred_sequences.append(x_recon_next)

        return {
            'true_frames': true_frames,
            'recon_frames': recon_frames,
            'pred_sequences': pred_sequences,
            'plan_obj_vals': plan_obj_vals,
            'cem_costs': cem_costs,
            'obj_terms': obj_terms,
            'env_rew': env_rew,
            'saved_state': saved_state,
            'closed_loop_policy': closed_loop_policy,
            'pred_len': pred_len,
        }

    def _collect_hardware_rollout(self, trainer, max_steps):
        """Run the CEM planner on the robot, timed like the hardware trainer's
        ``collect_rollouts``, and return the same dict as ``_collect_planner_rollout``.

        Each step plans from the frames up to k-1, waits out ``control_period``,
        captures frame k and sends the plan's first action (the shifted ``mu[0]``,
        the action that follows frame k). The obs ``step`` returns is the EE
        position where frame k was taken: the CVAE condition of frame k. The
        video prediction then runs from the window ending at frame k over the
        actions that follow it (the sent one, then the rest of the plan), with
        that frame's position held as ``c_t``; it runs after the send, so it
        overlaps the action instead of delaying it.

        With ``trainer.eval_teleop`` the keyboard teleop drives instead (no CEM).
        Each frame k is scored by its posterior ``q_k`` (window ending at frame
        k): pixel ``KL(q_k || q_{k-1})`` and, with a goal, ``KL(q_k || goal)``,
        kept in ``obj_terms``. The prediction holds the latest teleop command
        (averaged over the period that just ended) over the horizon.

        ``saved_state`` rows: ``[EE x, y, z, commanded action..., best CEM cost]``
        (teleop: the applied command, and NaN for the cost).

        The Dreamer-style model runs :meth:`_collect_dreamer_hardware_rollout` instead.
        """
        if getattr(trainer.model, 'is_dreamer', False):
            return self._collect_dreamer_hardware_rollout(trainer, max_steps)
        model = trainer.model
        device = trainer.device
        env = trainer.env
        past_len = model.past_length
        pred_len = model.pred_length
        fields = cond_fields(trainer.config)

        def measured(o, info):
            # return torch.as_tensor(np.asarray(o)[fields], dtype=torch.float32)
            return cond_state(fields, o, info['finger'], info['finger_effort'])

        model.eval()
        obs, _ = env.reset()
        move_to_random_start(env, trainer.config.get('hardware'))   # hardware.start_z_range; no-op without it
        first_raw = env.render()
        if first_raw is None:
            raise RuntimeError('No image from the robot camera after reset')
        obs, _, _, _, info = env.step(None)   # reports only: the reset gives no finger reading
        # Prime the window (and its conditions) with the reset frame/position; with extra
        # cameras (vae.views) a frame also holds their frames from the same render
        first_frame = trainer._model_frame(first_raw, info)
        if first_frame is None:
            raise RuntimeError('No extra camera frame after reset (see hardware.extra_cameras)')
        frame_buffer = [first_frame] * past_len
        cond_buffer = [measured(obs, info)] * past_len if fields else None

        teleop = getattr(trainer, 'eval_teleop', False)
        A = trainer.action_dim
        trainer._init_cem_mu_sig()
        mu = trainer.init_control.clone()
        sigma = trainer.sigma.clone()
        trainer.reset_goal_sequence()
        # Goal collection (closed_loop.goal_select): target the sequence closest to the first frame
        trainer.select_rollout_goal(first_frame, obs, cond_buffer[-1] if fields else None)
        goal_idx = []   # goal targeted at each step (a goal sequence moves through several)

        saved_state = torch.zeros((max_steps, 3 + A + 1), device='cpu')
        true_frames, recon_frames, pred_sequences = [], [], []
        true_extra_frames = []   # extra cameras: model-size frames [3 * n_extra, h, w] (empty for one)
        plan_obj_vals, cem_costs, env_rew = [], [], []
        obj_terms = []  # mixed objectives: raw goal / exploration terms per step (teleop: measured KLs)
        goal_mu = []    # latent goal_reached_by: (|mu_goal - mu_k|, distance that counts as reached) per frame
        mixed = trainer.obj_fun in trainer.MIXED_OBJECTIVES
        last_send = None
        tick = None    # start of the current control period
        periods, cem_times = [], []

        def post(window, cond_window):
            """Posterior of the window's last frame as fp32 (mu, log_var), and the sampled zs."""
            mu_w, log_var_w, zs = model.encode_posterior(window, cond=cond_window)
            return (mu_w[:, -1].float(), log_var_w[:, -1].float()), zs

        if teleop:
            # Pixel reference for the first frame: the primed (reset) window
            with torch.no_grad():
                prev_q, _ = post(torch.stack(frame_buffer[-past_len:])[None].to(device),
                                 torch.stack(cond_buffer[-past_len:])[None].to(device) if fields else None)
            last_row = None   # the teleop command of frame k is known at frame k+1
            trainer._start_teleop('eval')

        try:
            for step_idx in tqdm(range(max_steps), desc="Hardware teleop eval" if teleop else "Hardware planner eval"):
                if not teleop:
                    # Plan from the frames up to k-1, as in training
                    tic = time.time()
                    mu, costs, sigma = trainer._select_information_action(
                        frame_buffer[-past_len:], mu=mu, sigma=sigma,
                        cond_buffer=cond_buffer[-past_len:] if fields else None)
                    cem_times.append(time.time() - tic)
                    act = mu[0].clone()
                    plan = mu.clone()   # the plan act came from, for the prediction video
                    # Shift the plan for the next step's warm start
                    mu[:-1] = mu[1:].clone()
                    mu[-1] = trainer.init_control[0]
                    sigma[:-1] = sigma[1:].clone()
                    sigma[-1] = trainer.sigma_init

                # Wait out the control period (start to start, so render/step time
                # doesn't add to it), then capture frame k right before its action starts
                if tick is not None:
                    time.sleep(max(0.0, tick + trainer.control_period - time.time()))
                tick = time.time()
                raw = env.render()
                if teleop:
                    # Command averaged over the period that just ended = frame k-1's action
                    act = torch.as_tensor(np.asarray(env.take_applied(), dtype=np.float32), device=device)
                    if last_row is not None:
                        saved_state[last_row, 3:3 + A] = act.cpu()
                if raw is None:
                    if teleop:
                        print(f"No image from the robot at step {step_idx}; skipping it")
                        last_row = None
                        continue
                    print(f"No image from the robot at step {step_idx}; stopping the arm and replanning")
                    env.step(np.zeros(A))
                    last_send = tick = None
                    continue
                obs, rew, _, _, info = env.step(None if teleop else act.cpu().numpy())   # teleop: just reads the state
                now = time.time()
                if last_send is not None:
                    periods.append(now - last_send)
                last_send = now

                # Frame k and the EE position where it was taken
                frame = trainer._model_frame(raw, info)
                if frame is None:
                    # Known only after the step: the action runs; the next step plans from the old window
                    print(f"No extra camera frame at step {step_idx}; skipping it")
                    if teleop:
                        last_row = None
                    continue
                frame_buffer.append(frame)
                if fields:
                    c_k = measured(obs, info)
                    if not (c_k != 0).any():
                        print(f"All-zero EE position at step {step_idx} (failed TF read?); conditioning on it anyway")
                    cond_buffer.append(c_k)
                # The goal this step planned toward (teleop: is scored against)
                goal_idx.append(getattr(trainer, 'goal_idx', 0))

                if teleop:
                    best = float('nan')
                    saved_state[step_idx] = torch.as_tensor([*np.asarray(obs)[:3], *[float('nan')] * A, best])
                    last_row = step_idx
                    action_seq = act.view(1, -1).repeat(pred_len, 1)   # hold the latest command
                else:
                    best = costs.max().item()   # CEM keeps the highest-cost samples as elites
                    plan_obj_vals.append(best)
                    cem_costs.append(costs.detach().cpu())
                    if mixed:
                        obj_terms.append({k: v.detach().cpu() for k, v in trainer.last_obj_terms.items()})
                    saved_state[step_idx] = torch.as_tensor(
                        [*np.asarray(obs)[:3], *act.cpu().numpy(), best], dtype=torch.float32)
                    action_seq = plan   # the sent action, then the rest of its plan
                env_rew.append(rew)

                # Model prediction from frame k over the actions that follow it
                with torch.no_grad():
                    window = torch.stack(frame_buffer[-past_len:], dim=0).unsqueeze(0).to(device)
                    cond_window = torch.stack(cond_buffer[-past_len:], dim=0).unsqueeze(0).to(device) if fields else None
                    c_t = cond_window[:, -1] if fields else None   # held over the imagined horizon
                    q, zs = post(window, cond_window)
                    if teleop:
                        terms = {}
                        if trainer.goal_image is not None:
                            terms['goal'] = trainer._kl_diag_gaussian(
                                *q, trainer.mu_goal.float(), trainer.log_var_goal.float()).cpu()
                        terms['pixel'] = trainer._kl_diag_gaussian(*q, *prev_q).cpu()
                        obj_terms.append(terms)
                        prev_q = q
                    h = torch.zeros(model.num_layers, 1, model.deterministic_size, device=device)
                    z = zs[:, -1]
                    x_recon = model.decode(z, c_t)
                    if model.output_uncertainty:
                        x_recon = x_recon[0]
                    x_recon_next = []
                    for a in action_seq:
                        h, z_prior, _, _ = model.rssm_step(h, z.unsqueeze(1), a.view(1, -1).to(device), c_t)
                        x_pred = model.decode(z_prior, c_t)
                        if model.output_uncertainty:
                            x_pred = x_pred[0]
                        x_recon_next.append(x_pred.detach().cpu())
                        if past_len > 1:
                            window = torch.cat([window[:, 1:], x_pred.unsqueeze(1).detach()], dim=1)
                        else:
                            window = x_pred.detach()
                        if fields:
                            cond_window = torch.cat([cond_window[:, 1:], c_t.unsqueeze(1)], dim=1)
                        _, _, zs = model.encode_posterior(window, cond=cond_window)
                        z = zs[:, -1]

                true_frames.append(process_image(raw, self.dataset_name, downscale=False).permute(2, 0, 1))
                if frame.shape[0] > 3:
                    true_extra_frames.append(frame[3:].cpu())
                recon_frames.append(x_recon.detach().cpu())
                pred_sequences.append(x_recon_next)
                goal_dist = self._goal_mu_distance(trainer, frame_buffer[-1], cond_buffer[-1] if fields else None)
                trainer._goal_progress(frame_buffer[-1], obs, cond_buffer[-1] if fields else None)   # did frame k reach its goal?
                if goal_dist is not None:
                    goal_mu.append((goal_dist, self._goal_reach_distance(trainer, goal_dist)))
        except KeyboardInterrupt:
            if not teleop:
                raise
            print(f"Teleop rollout stopped at step {len(true_frames)}; rendering what was recorded")
        finally:
            if teleop:
                if last_row is not None:
                    saved_state[last_row, 3:3 + A] = torch.as_tensor(np.asarray(env.take_applied(), dtype=np.float32))
                env.set_mode('policy')   # also stops the arm
            else:
                env.step(np.zeros(A))   # stop the arm

        if cem_times:
            print(f"CEM planning took {np.mean(cem_times):.3f}s per action on average")
        if periods:
            print(f"Average control frequency (eval): {1. / np.mean(periods):.3f} Hz "
                  f"(target {1. / trainer.control_period:.3f} Hz)")

        return {
            'true_frames': true_frames,
            'true_extra_frames': true_extra_frames,
            'recon_frames': recon_frames,
            'pred_sequences': pred_sequences,
            'plan_obj_vals': plan_obj_vals,
            'cem_costs': cem_costs,
            'obj_terms': obj_terms,
            'env_rew': env_rew,
            'saved_state': saved_state,
            'goal_idx': goal_idx,
            'goal_log': list(trainer.goal_log),
            'goal_events': list(getattr(trainer, 'goal_events', [])),   # (frame, goal index) per goal reached
            'goal_mu': goal_mu,
            'closed_loop_policy': 'teleop' if teleop else 'hardware',
            'teleop': teleop,
            'pred_len': pred_len,
        }

    # Frames shown per prediction in the eval videos (the window model shows pred_length = 4)
    DREAMER_VIDEO_PRED = 4

    def _collect_dreamer_hardware_rollout(self, trainer, max_steps):
        """:meth:`_collect_hardware_rollout` for the Dreamer-style model (``DreamerHardwareTrainer``), same timing and
        same returned dict, planning from the filtered state instead of a frame window.

        The model's state ``s_k`` is filtered frame by frame: ``obs_step(s_{k-1}, a_{k-1}, (frame k, robot state
        k))``, where ``a_{k-1}`` is the action sent at frame k-1 (zero after the reset), as in training. Step k plans
        before frame k is captured, from the state predicted after the action still running (the prior step
        ``img_step(s_{k-1}, a_{k-1})``), so the plan's first action is the one sent right after frame k; it is not
        delayed by the planning. The filter restarts (``observe_first``) after a frame the model can't use: no image,
        or a failed robot-state read.

        Video: the reconstruction of frame k is decoded from ``s_k`` (posterior mean), and the prediction imagines from
        ``s_k`` under the plan that was sent (its first action is the one sent at frame k). The goal plot is the goal-
        space distance of the CEM samples (lower is closer).
        """
        model, device, env = trainer.model, trainer.device, trainer.env
        A = trainer.action_dim
        model.eval()

        def reading(o, info):
            return trainer.robot_state(o, (info or {}).get('finger', np.nan), (info or {}).get('finger_effort', np.nan))

        obs, _ = env.reset()
        move_to_random_start(env, trainer.config.get('hardware'))   # hardware.start_z_range; no-op without it
        first_raw = env.render()
        if first_raw is None:
            raise RuntimeError('No image from the robot camera after reset')
        obs, _, _, _, info = env.step(None)   # reports only: the reset gives no finger reading
        first_frame = trainer._model_frame(first_raw, info)
        first_state = reading(obs, info)
        if first_state is None:
            raise RuntimeError(f'No robot-state reading after reset (EE {np.asarray(obs).tolist()}, '
                               f'finger {info.get("finger")}): the model needs fields {trainer.proprio_fields}')

        with torch.no_grad():
            h, z, _, _ = model.observe_first(first_frame[None].to(device), first_state[None].to(device), sample=False)
        in_flight = torch.zeros(1, A, device=device)   # action running since the last frame
        restart = False   # the next usable frame restarts the filter

        trainer._init_cem_mu_sig()
        mu, sigma = trainer.init_control.clone(), trainer.sigma.clone()
        trainer.reset_goal_sequence()
        trainer.select_rollout_goal(first_frame, obs, first_state)
        goal_idx = []
        # eval_objective action_replay: send the selected goal sequence's demo actions open-loop, one per control
        # period (the n_sent-th action sent), then stop; the model still filters the frames for the video
        replay = getattr(trainer, 'obj_fun', None) == 'action_replay'
        n_sent = 0
        if replay:
            n_demo = len(trainer.replay_actions())
            print(f"[replay] replaying {n_demo} actions of {trainer.goal_sequence_path.name}")

        saved_state = torch.zeros((max_steps, 3 + A + 1), device='cpu')
        true_frames, recon_frames, pred_sequences = [], [], []
        plan_obj_vals, cem_costs, env_rew, goal_mu = [], [], [], []
        last_send = tick = None
        periods, cem_times = [], []
        n_pred = min(self.DREAMER_VIDEO_PRED, trainer.plan_horizon)

        try:
            for step_idx in tqdm(range(max_steps), desc="Hardware planner eval (Dreamer)"):
                tic = time.time()
                with torch.no_grad():
                    # State the next action starts from: after the running action, before frame k is seen
                    h_p, _, z_p, _ = model.img_step(h, z, in_flight, sample=False)
                    if not replay:
                        mu, costs, sigma = trainer.plan(h_p, z_p, mu=mu, sigma=sigma)
                if replay:
                    plan = trainer.replay_plan(n_sent, max(n_pred, 1))
                    costs = torch.full((1,), float('nan'))
                    if n_sent == n_demo:
                        print(f"[replay] demo actions done at step {step_idx}; the arm stays still")
                else:
                    cem_times.append(time.time() - tic)
                    plan = mu.clone()
                    mu[:-1] = mu[1:].clone()
                    mu[-1] = trainer.init_control[0]
                    sigma[:-1] = sigma[1:].clone()
                    sigma[-1] = trainer.sigma_init
                act = plan[0].clone()

                if tick is not None:
                    time.sleep(max(0.0, tick + trainer.control_period - time.time()))
                tick = time.time()
                raw = env.render()
                if raw is None:
                    print(f"No image from the robot at step {step_idx}; stopping the arm, restarting the filter")
                    env.step(np.zeros(A))
                    last_send = tick = None
                    in_flight.zero_()
                    restart = True
                    continue
                obs, rew, _, _, info = env.step(act.cpu().numpy())
                n_sent += 1
                now = time.time()
                if last_send is not None:
                    periods.append(now - last_send)
                last_send = now

                frame = trainer._model_frame(raw, info)
                state = reading(obs, info)
                with torch.no_grad():
                    if state is None:
                        # Frame k can't be filtered: carry the state on the prior, restart at the next good frame
                        print(f"No robot-state reading at step {step_idx} (failed TF read?); skipping the frame")
                        h, z = h_p, z_p
                        in_flight = act[None].clone()
                        restart = True
                        continue
                    if restart:
                        h, z, _, _ = model.observe_first(frame[None].to(device), state[None].to(device), sample=False)
                        restart = False
                    else:
                        embed = model.encode(frame[None].to(device), state[None].to(device))
                        h, z, _, _ = model.obs_step(h, z, in_flight, embed, sample=False)
                    in_flight = act[None].clone()
                    # Video: reconstruction of frame k and the prediction under the plan sent at it
                    recon = model.decode(h, z)
                    hs, zs, _, _ = model.imagine(h, z, plan[None, :n_pred], sample=False)
                    preds = model.decode(hs[0], zs[0])
                goal_idx.append(getattr(trainer, 'goal_idx', 0))
                best = costs.max().item()
                plan_obj_vals.append(best)
                cem_costs.append(costs.detach().cpu())
                saved_state[step_idx] = torch.as_tensor([*np.asarray(obs)[:3], *act.cpu().numpy(), best],
                                                        dtype=torch.float32)
                env_rew.append(rew)
                true_frames.append(process_image(raw, self.dataset_name, downscale=False).permute(2, 0, 1))
                recon_frames.append(recon.cpu())
                pred_sequences.append([p[None].cpu() for p in preds])
                goal_dist = self._goal_mu_distance(trainer, frame, state)
                trainer._goal_progress(frame, obs, state)
                if goal_dist is not None:
                    goal_mu.append((goal_dist, self._goal_reach_distance(trainer, goal_dist)))
        finally:
            env.step(np.zeros(A))   # stop the arm

        if cem_times:
            print(f"CEM planning took {np.mean(cem_times):.3f}s per action on average "
                  f"(control period {trainer.control_period:.3f}s)")
        if periods:
            print(f"Average control frequency (eval): {1. / np.mean(periods):.3f} Hz "
                  f"(target {1. / trainer.control_period:.3f} Hz)")
        return {
            'true_frames': true_frames,
            'true_extra_frames': [],
            'recon_frames': recon_frames,
            'pred_sequences': pred_sequences,
            'plan_obj_vals': plan_obj_vals,
            'cem_costs': cem_costs,
            'obj_terms': [],
            'env_rew': env_rew,
            'saved_state': saved_state,
            'goal_idx': goal_idx,
            'goal_log': list(trainer.goal_log),
            'goal_events': list(getattr(trainer, 'goal_events', [])),
            'goal_mu': goal_mu,
            'closed_loop_policy': 'hardware',
            'teleop': False,
            'pred_len': n_pred,
        }

    @staticmethod
    def _latent_goal_threshold(trainer):
        """True when goals are reached by a latent-mean ratio (``goal_reached_by: mu_ratio | mu_progress | half_gap``)."""
        return (getattr(trainer, 'goal_image', None) is not None
                and getattr(trainer, 'goal_reached_by', None) in getattr(trainer, 'LATENT_RATIO_MODES', ()))

    def _goal_mu_distance(self, trainer, frame, cond):
        """``|mu_goal - mu_k|`` for frame ``frame`` ``[3 * n_views, h, w]`` (encoded as
        ``_goal_progress`` does), to the goal targeted at it; None unless the goal
        threshold is latent. Call before ``_goal_progress`` moves on to the next goal."""
        if not self._latent_goal_threshold(trainer):
            return None
        mu, _ = trainer._frame_posterior(frame, cond)
        return torch.linalg.norm(trainer.mu_goal.float() - mu).item()

    @staticmethod
    def _goal_reach_distance(trainer, dist):
        """The ``|mu_goal - mu_k|`` at which this frame would have counted as reaching
        its goal: ``threshold x`` the ratio's denominator (the starting distance for
        ``mu_progress``, the gap from the previous goal for ``half_gap``, the
        distance to the next goal for ``mu_ratio``), recovered
        from the metric ``_goal_progress`` just logged. NaN for a single goal."""
        thr = getattr(trainer, 'goal_reached_threshold', None)
        metric = trainer.goal_log[-1][1] if trainer.goal_log else float('nan')
        if thr is None or not np.isfinite(metric) or metric <= 0:
            return float('nan')
        return float(thr) * dist / metric

    @staticmethod
    def _goal_markers(ax, goal_events, n_goals):
        """Dotted vertical line (and goal label) at each frame where a goal was
        reached; returns ``[(frame, line, text)]`` so a live plot can reveal each
        one when the video reaches its frame."""
        markers = []
        for k, (step, g) in enumerate(goal_events):
            line = ax.axvline(step, color='seagreen', linestyle=':', linewidth=2,
                              label='goal reached' if k == 0 else None)
            last = g + 1 >= n_goals
            text = ax.text(step, 0.97, f"goal {g + 1} reached" if last else f"-> goal {g + 2}",
                           transform=ax.get_xaxis_transform(), ha='right', va='top', rotation=90,
                           fontsize=9, color='seagreen')
            markers.append((step, line, text))
        return markers

    def _setup_obj_plots(self, fig, spec, series, goal_events, n_goals):
        """One live objective plot per series in ``spec`` (a gridspec cell): median
        over the CEM samples, 25-75% band, and the goal-reached markers."""
        obj_plots = []
        obj_gs = spec.subgridspec(1, len(series), wspace=0.3)
        for k, (label, med, q25, q75, *rest) in enumerate(series):
            extra = rest[0] if rest else {}
            ref = extra.get('ref')
            obj_ax = fig.add_subplot(obj_gs[0, k])
            obj_ax.set_xlim(0, max(len(med) - 1, 1))
            lo, hi = float(np.nanmin(q25)), float(np.nanmax(q75))
            if ref is not None:
                lo, hi = float(np.nanmin([lo, np.nanmin(ref)])), float(np.nanmax([hi, np.nanmax(ref)]))
            pad = 0.05 * (hi - lo) if hi > lo else 1.0
            obj_ax.set_ylim(lo - pad, hi + pad)
            obj_ax.set_xlabel('Rollout step')
            obj_ax.set_ylabel(label)
            obj_ax.grid(True)
            obj_line, = obj_ax.plot([], [], color='darkorchid',
                                    label='measured' if extra.get('measured') else 'median over samples')
            obj_dot, = obj_ax.plot([], [], 'o', color='darkorchid')
            ref_line = None
            if ref is not None:
                ref_line, = obj_ax.plot([], [], color='seagreen', linestyle='--', drawstyle='steps-post',
                                        label=extra.get('ref_label'))
            markers = self._goal_markers(obj_ax, goal_events, n_goals)
            obj_ax.legend(loc='lower right', fontsize=8)   # before hiding: the legend copies the marker style
            for _, line, text in markers:
                line.set_visible(False)
                text.set_visible(False)
            # fill_between can't be updated in place; the band is redrawn each frame
            obj_plots.append({'ax': obj_ax, 'line': obj_line, 'dot': obj_dot, 'band': None,
                              'markers': markers, 'ref_line': ref_line, 'ref': ref,
                              'label': label, 'med': med, 'q25': q25, 'q75': q75})
        return obj_plots

    @staticmethod
    def _update_obj_plots(obj_plots, frame_idx):
        steps = np.arange(frame_idx + 1)
        for p in obj_plots:
            p['line'].set_data(steps, p['med'][:frame_idx + 1])
            p['dot'].set_data([frame_idx], [p['med'][frame_idx]])
            if p['band'] is not None:
                p['band'].remove()
            p['band'] = p['ax'].fill_between(steps, p['q25'][:frame_idx + 1], p['q75'][:frame_idx + 1],
                                             color='darkorchid', alpha=0.1)
            title = f"{p['label']}: {p['med'][frame_idx]:.2f}"
            if p['ref_line'] is not None:
                p['ref_line'].set_data(steps, p['ref'][:frame_idx + 1])
                if np.isfinite(p['ref'][frame_idx]):
                    title += f" (reached < {p['ref'][frame_idx]:.2f})"
            p['ax'].set_title(title)
            for step, line, text in p['markers']:
                line.set_visible(step <= frame_idx)
                text.set_visible(step <= frame_idx)

    def plot_planner_objective(self, series, run_path, epoch=None, prefix='planner_objective', title=None,
                               goal_events=(), n_goals=0):
        """Plot the per-step planner objective(s) over a single rollout.

        Mirrors the training-time median-objective plot (``Plotter`` 'obj'
        branch): median line + 25/75 quantile band across the CEM candidate
        axis, but with the x-axis being rollout steps instead of epochs.

        Args:
            series: ``(label, median, q25, q75)`` per objective, from
                :meth:`_objective_series`; one stacked subplot each.
            title: figure title (the eval objective).
            goal_events: ``(frame, goal index)`` per goal reached; a dotted line each.
            n_goals: length of the goal sequence (labels the last goal's line).
        """
        if not series:
            return
        fig, axs = plt.subplots(len(series), 1, figsize=(8, 4 * len(series)), squeeze=False)
        for ax, (label, med, q25, q75, *rest) in zip(axs[:, 0], series):
            extra = rest[0] if rest else {}
            steps = list(range(len(med)))
            if extra.get('measured'):
                ax.plot(steps, med, label='measured', color='darkorchid')
            else:
                ax.plot(steps, med, label='median over samples', color='darkorchid')
                ax.fill_between(steps, q25, q75, color='darkorchid', alpha=0.1, label='25-75% of samples')
            if extra.get('ref') is not None:
                ax.plot(steps, extra['ref'], color='seagreen', linestyle='--', drawstyle='steps-post',
                        label=extra.get('ref_label'))
            self._goal_markers(ax, goal_events, n_goals)
            ax.set_xlabel('Rollout step')
            ax.set_ylabel(label if extra.get('measured') else f'{label} (mean over horizon)')
            ax.set_title(f'{label} over rollout')
            ax.grid(True)
            ax.legend()
        if title:
            fig.suptitle(title, fontweight='bold')
        plt.tight_layout()

        fig_name = f'{prefix}_{epoch}.png' if epoch is not None else f'{prefix}.png'
        try:
            filepath = run_path / fig_name
            print(f'Saved planner objective plot to {filepath}')
            fig.savefig(filepath)
        except Exception as e:
            print(e)
            print('Exception occurred, saved planner objective plot to current directory')
            fig.savefig(fig_name)
        plt.close(fig)

    @staticmethod
    def _objective_stats(cem_costs, goal=False):
        """Median and 25/75 quantiles of the CEM costs per rollout step, as numpy
        arrays; negated for a goal policy so they read as goal KL."""
        data = torch.stack(cem_costs, dim=0).float()      # [steps, samples]
        if goal:
            data = -data
        med = torch.median(data, dim=1).values
        q25 = torch.quantile(data, 0.25, dim=1)
        q75 = torch.quantile(data, 0.75, dim=1)
        return med.cpu().numpy(), q25.cpu().numpy(), q75.cpu().numpy()

    GOAL_SERIES = ('Goal KL', 'Goal pixel MSE', 'Goal-space distance')
    GOAL_MU_LABEL = 'Goal μ distance'

    def _objective_series(self, trainer, data):
        """``(label, median, q25, q75[, extra])`` per objective plot for a rollout.

        A goal policy's cost is negated to read as goal KL (lower = closer to
        the goal). The goal + exploration splits rank by a standardized mix,
        which is ~0 at every step, so they plot their raw goal KL and
        exploration terms separately instead. Empty without a CEM planner.

        With a latent goal threshold (``goal_reached_by: mu_ratio |
        mu_progress | half_gap``) the goal plot shows what the threshold tests instead:
        the measured ``|mu_goal - mu_k|`` per frame, with ``extra`` =
        ``{'ref': ..., 'ref_label': ...}``, the distance that counts as reached.
        """
        series = self._base_objective_series(trainer, data)
        goal_mu = data.get('goal_mu')
        if not goal_mu:
            return series
        dist = np.array([d for d, _ in goal_mu], dtype=np.float64)
        reach = np.array([r for _, r in goal_mu], dtype=np.float64)
        thr = getattr(trainer, 'goal_reached_threshold', None)
        if trainer.goal_reached_by == 'mu_progress':
            ref_label = f'reached below {thr:g} × starting distance' if thr is not None else None
        elif trainer.goal_reached_by == 'half_gap':
            ref_label = f'reached below {thr:g} × gap from previous goal' if thr is not None else None
        else:
            ref_label = f'reached below {thr:g} × distance to next goal' if thr is not None else None
        extra = {'ref': reach, 'ref_label': ref_label, 'measured': True} if np.isfinite(reach).any() else {'measured': True}
        mu_series = (self.GOAL_MU_LABEL, dist, dist, dist, extra)
        out, replaced = [], False
        for s in series:
            if s[0] in self.GOAL_SERIES and not replaced:
                out.append(mu_series)
                replaced = True
            else:
                out.append(s)
        return out if replaced else [mu_series] + out

    def _base_objective_series(self, trainer, data):
        """The objective series before the latent goal-threshold swap (see :meth:`_objective_series`)."""
        obj_fun = getattr(trainer, 'obj_fun', None)
        if data.get('teleop'):
            # One measured value per frame, so median = band
            labels = {'goal': 'Goal KL', 'pixel': 'Pixel KL'}
            return [(labels[k], *self._objective_stats([t[k] for t in data['obj_terms']]))
                    for k in (data['obj_terms'][0] if data['obj_terms'] else [])]
        if data['obj_terms']:
            explore = trainer.MIXED_OBJECTIVES[obj_fun]
            return [('Goal KL', *self._objective_stats([t['goal'] for t in data['obj_terms']])),
                    (f'{explore.capitalize()} objective',
                     *self._objective_stats([t[explore] for t in data['obj_terms']]))]
        if not data['cem_costs']:
            return []
        goal = (obj_fun in ('goal', 'goal_mse')
                or (getattr(trainer, 'goal_image', None) is not None
                    and obj_fun not in getattr(trainer, 'MIXED_OBJECTIVES', {})))
        label = ('Goal pixel MSE' if obj_fun == 'goal_mse' else
                 'Goal-space distance' if getattr(trainer.model, 'is_dreamer', False) else 'Goal KL')
        return [(label if goal else 'Planner objective',
                 *self._objective_stats(data['cem_costs'], goal))]

    @staticmethod
    def _objective_title(trainer, data):
        """Title block naming the eval objective (and the mix for the goal + exploration splits)."""
        if data.get('teleop'):
            return "Teleop rollout: KL of each frame's posterior q_k (pixel: to q_k-1)"
        if not data['cem_costs']:
            return f"Eval policy: {data['closed_loop_policy']} (no planner objective)"
        obj_fun = getattr(trainer, 'obj_fun', None)
        if data['obj_terms']:
            w = float(trainer.goal_weight)
            explore = trainer.MIXED_OBJECTIVES[obj_fun]
            return f"Eval objective: {obj_fun} = {w:g}·z(−goal KL) + {1 - w:g}·z({explore})"
        return f"Eval objective: {obj_fun}"

    @staticmethod
    def _save_animation(ani, writer, run_path, vid_name):
        try:
            filepath = run_path / vid_name
            print(f'Saved planner visualization to {filepath}\n')
            ani.save(filepath, writer=writer)
        except Exception as e:
            print(e)
            print('Exception occurred, saved planner visualization to current directory')
            ani.save(vid_name, writer=writer)

    # ------------------------------------------------------------------
    # Training-time visualization: predicted vs. true image across horizon.
    # ------------------------------------------------------------------
    def visualize_planner(self, trainer, run_path, max_steps=25, closed_loop=True, env_reset_seed=None):
        """:meth:`_visualize_planner`, toward ``closed_loop.eval_goal_path`` with
        ``closed_loop.eval_objective`` when set (``trainer.eval_goals``)."""
        eval_goals = getattr(trainer, 'eval_goals', None)
        with eval_goals() if eval_goals is not None else nullcontext():
            return self._visualize_planner(trainer, run_path, max_steps, closed_loop, env_reset_seed)

    def _visualize_planner(self, trainer, run_path, max_steps=25, closed_loop=True, env_reset_seed=None):
        """Render a pred-vs-true panel video for the current planner rollout.

        Args:
            trainer: Trainer instance (must expose env, model, device, past_length, pred_length/config).
            run_path: Path to save the resulting video.
            max_steps: Number of environment steps to visualize.
            closed_loop: If True, feed ground-truth observations back into the
                model window. If False, feed the model's predicted next frame
                (open-loop rollout).

        Which videos (all from the one rollout) come from ``closed_loop.eval_videos``:
        a list of ``full`` (:meth:`_animate_full`), ``simple`` (:meth:`_animate_simple`:
        the camera video, true / predicted next frame and current goal, the live
        objective underneath) and ``simple_wrist`` (``simple`` with the extra
        camera next to each tile), or ``all`` for the three. Without it,
        ``closed_loop.simple`` / ``with_wrist`` pick one: ``full`` by default.
        """
        videos = self._eval_videos(trainer.config.get('closed_loop', {}))
        data = self._collect_planner_rollout(trainer, max_steps, closed_loop, env_reset_seed)
        if not data['true_frames']:
            print('No frames recorded; nothing to render')
            return data['saved_state']
        closed_loop_policy = data['closed_loop_policy']
        series = self._objective_series(trainer, data)
        title = self._objective_title(trainer, data)
        goal_events = data.get('goal_events') or []
        n_goals = len(getattr(trainer, 'goal_sequence', None) or [])

        for video in videos:
            vid_name = (('CL_' if closed_loop else 'vis_OL_') + closed_loop_policy
                        + ('' if video == 'full' else f'_{video}') + f'_{trainer.curr_epoch}.mp4')
            if video == 'full':
                self._animate_full(trainer, data, series, title, run_path, vid_name)
            else:
                self._animate_simple(trainer, data, series, title, run_path, vid_name,
                                     with_wrist=video == 'simple_wrist')

        # Graph the planner objective(s) over the rollout (median + 25/75 band)
        if data.get('teleop'):
            prefix = 'teleop_objective'
        else:
            prefix = ('goal_objective' if [s[0] for s in series] in (['Goal KL'], ['Goal-space distance'],
                                                                     [self.GOAL_MU_LABEL])
                      else 'planner_objective')
        self.plot_planner_objective(series, run_path, epoch=trainer.curr_epoch,
                                    prefix=prefix, title=title, goal_events=goal_events, n_goals=n_goals)
        if n_goals > 1 and data.get('goal_log'):
            # Goal sequence: which goal each frame targeted and its reached metric
            idx, metric = zip(*data['goal_log'])
            path = run_path / f'goal_progress_{trainer.curr_epoch}.pt'
            torch.save({'goal_idx': torch.tensor(idx), 'metric': torch.tensor(metric),
                        'reached_at': torch.tensor([s for s, _ in goal_events], dtype=torch.long),
                        'names': [g['name'] for g in trainer.goal_sequence],
                        'reached_by': trainer.goal_reached_by,
                        'threshold': trainer.goal_reached_threshold}, path)
            print(f"Saved goal progress to {path} (got as far as goal {max(idx) + 1} of {n_goals})")
        return data['saved_state']

    def _goal_at(self, trainer, data, frame_idx):
        """``(goal dict, label)`` of the goal frame ``frame_idx`` targeted."""
        goal_seq = getattr(trainer, 'goal_sequence', None) or []
        step_goal = data.get('goal_idx') or []
        i = step_goal[frame_idx] if frame_idx < len(step_goal) else None
        if i is None or not goal_seq:
            return ({'image': trainer.goal_image, 'ee_pos': getattr(trainer, 'goal_ee_pos', None)}, "Goal")
        return goal_seq[i], (f"Goal {i + 1}/{len(goal_seq)}" if len(goal_seq) > 1 else "Goal")

    EVAL_VIDEOS = ('full', 'simple', 'simple_wrist')

    @classmethod
    def _eval_videos(cls, closed_cfg):
        """The eval video layouts to render, from ``closed_loop.eval_videos``
        (a name, a list, or ``all``) or else ``simple`` / ``with_wrist``."""
        videos = closed_cfg.get('eval_videos')
        if videos is None:
            if not closed_cfg.get('simple', False):
                return ['full']
            return ['simple_wrist' if closed_cfg.get('with_wrist', False) else 'simple']
        if isinstance(videos, str):
            videos = list(cls.EVAL_VIDEOS) if videos == 'all' else [videos]
        unknown = [v for v in videos if v not in cls.EVAL_VIDEOS]
        if unknown or not videos:
            raise ValueError(f"closed_loop.eval_videos must list {' | '.join(cls.EVAL_VIDEOS)} "
                             f"(or be 'all'), got {videos}")
        return list(dict.fromkeys(videos))   # drop repeats, keep the order

    def _animate_simple(self, trainer, data, series, title, run_path, vid_name, with_wrist=False):
        """Compact eval video: the camera's full-res video in one big tile; to its
        right the true next frame, the model's predicted next frame and the
        current (sub)goal; the live objective plot(s) along the bottom.

        With ``with_wrist`` and extra cameras (``vae.views``, e.g. a wrist
        camera) each of these tiles gets that camera's view next to it (its
        frames at model size: the main camera is the only one recorded at full
        res).
        """
        true_frames = data['true_frames']
        true_extra = data.get('true_extra_frames') or []
        pred_sequences = data['pred_sequences']
        goal_image = getattr(trainer, 'goal_image', None)
        goal_events = data.get('goal_events') or []
        n_goals = len(getattr(trainer, 'goal_sequence', None) or [])
        n = len(true_frames)
        if with_wrist and not true_extra:
            print('Wrist video asked for, but the model has no extra camera (vae.views); showing the main camera only')
        n_extra = true_extra[0].shape[0] // 3 if with_wrist and true_extra else 0
        views = ['main', *config_views(trainer.config)[1:1 + n_extra]]
        V = len(views)

        def rgb(x, v=0):
            """View ``v``'s RGB (channels 3v..3v+2) of a [C, h, w] / [1, C, h, w] frame, as h x w x 3."""
            return x.squeeze(0)[3 * v:3 * v + 3].permute(1, 2, 0).detach().cpu().numpy()

        def true_at(i, v):
            """View ``v`` of the true frame ``i``: full res for the main camera, model size for the rest."""
            return rgb(true_frames[i]) if v == 0 else rgb(true_extra[i], v - 1)

        def suffix(v):
            return '' if V == 1 else f" ({views[v]})"

        # Columns: the big tiles (main, then each extra camera), then the small tiles per view
        width_ratios = [3] + [2] * (V - 1) + [1] * V
        fig = plt.figure(figsize=(3.25 * sum(width_ratios), 10 if series else 7.5), layout='constrained')
        gs = fig.add_gridspec(3 + (1 if series else 0), 2 * V, width_ratios=width_ratios,
                              height_ratios=[1, 1, 1] + ([1.4] if series else []))
        fig.suptitle(title, fontsize=13, fontweight='bold')

        big_axs = [fig.add_subplot(gs[0:3, v]) for v in range(V)]
        side = [[fig.add_subplot(gs[r, V + v]) for v in range(V)] for r in range(3)]   # side[row][view]
        for a in (*big_axs, *[a for row in side for a in row]):
            a.axis('off')
        big_ims = [a.imshow(true_at(0, v)) for v, a in enumerate(big_axs)]
        true_next_ims = [side[0][v].imshow(true_at(min(1, n - 1), v)) for v in range(V)]
        pred_next_ims = [side[1][v].imshow(rgb(pred_sequences[0][0], v)) for v in range(V)]
        for v in range(V):
            side[0][v].set_title("True next (t+1)" + suffix(v))
            side[1][v].set_title("Predicted next (t+1)" + suffix(v))
        goal_ims = []
        if goal_image is not None:
            goal_ims = [side[2][v].imshow(rgb(goal_image, v)) for v in range(V)]
        else:
            side[2][0].text(0.5, 0.5, 'no goal', ha='center', va='center', transform=side[2][0].transAxes)
            side[2][0].set_title("Goal")

        obj_plots = self._setup_obj_plots(fig, gs[3, :], series, goal_events, n_goals) if series else []

        def update(frame_idx):
            for v in range(V):
                big_axs[v].set_title(("Camera" if V == 1 else f"Camera ({views[v]})") + f", t={frame_idx}",
                                     fontsize=13)
                big_ims[v].set_data(true_at(frame_idx, v))
                if frame_idx + 1 < n:
                    true_next_ims[v].set_data(true_at(frame_idx + 1, v))
                else:
                    true_next_ims[v].set_data(true_at(frame_idx, v) * 0)   # past the end of the rollout
                pred_next_ims[v].set_data(rgb(pred_sequences[frame_idx][0], v))
            if goal_ims:
                goal, label = self._goal_at(trainer, data, frame_idx)
                for v, im in enumerate(goal_ims):
                    im.set_data(rgb(goal['image'], v))
                    side[2][v].set_title(label + suffix(v))
            self._update_obj_plots(obj_plots, frame_idx)

        ani = FuncAnimation(fig, update, frames=n, interval=5.)
        self._save_animation(ani, FFMpegWriter(fps=20), run_path, vid_name)
        plt.close(fig)

    def _animate_full(self, trainer, data, series, title, run_path, vid_name):
        """Full eval video: decoder output / encoder input over the prediction
        horizon per camera, the goal, and the live objective plot(s)."""
        true_frames = data['true_frames']
        recon_frames = data['recon_frames']
        pred_sequences = data['pred_sequences']
        pred_len = data['pred_len']
        goal_events = data.get('goal_events') or []
        n_goals = len(getattr(trainer, 'goal_sequence', None) or [])

        # Two image rows (decoder output / encoder input) per camera view, plus a
        # bottom row with the goal (image + EE pose) and one live plot per objective
        cols = pred_len + 1
        show_obj = len(series) > 0
        goal_image = getattr(trainer, 'goal_image', None)
        bottom = show_obj or goal_image is not None
        # Extra cameras (vae.views): their true frames, [3 * n_extra, h, w] per step
        true_extra = data.get('true_extra_frames') or []
        n_extra = true_extra[0].shape[0] // 3 if true_extra else 0
        extra_names = config_views(trainer.config)[1:1 + n_extra]
        img_rows = 2 * (1 + n_extra)
        fig = plt.figure(figsize=(3 * cols, 4.25 * img_rows + (3.0 if bottom else 0.0)))
        gs = fig.add_gridspec(img_rows + (1 if bottom else 0), cols,
                              height_ratios=[1] * img_rows + ([0.8] if bottom else []))
        ax = np.array([[fig.add_subplot(gs[r, c]) for c in range(cols)] for r in range(img_rows)])
        for j in range(cols):
            for r in range(img_rows):
                ax[r, j].set_title(f"t={j}")
        fig.suptitle(title, fontsize=14, fontweight='bold')

        blank = np.zeros_like(true_frames[0].permute(1, 2, 0))
        blank_extra = np.zeros_like(true_extra[0][:3].permute(1, 2, 0)) if n_extra else None
        ims = []
        for j in range(cols):
            ims.append(ax[0, j].imshow(blank))
            ims.append(ax[1, j].imshow(blank))
        # extra_ims[k][j]: (decoder output, encoder input) of extra view k at column j
        extra_ims = [[(ax[2 + 2 * k, j].imshow(blank_extra), ax[3 + 2 * k, j].imshow(blank_extra))
                      for j in range(cols)] for k in range(n_extra)]
        for a in ax.flatten():
            a.axis('off')
        row_labels = ["Decoder output", "Encoder input"]
        if n_extra:
            row_labels = [f"{label} ({view})" for view in ['main', *extra_names] for label in row_labels]
        for r, label in enumerate(row_labels):
            ax[r, 0].text(-0.1, 0.5, label, transform=ax[r, 0].transAxes, rotation=90,
                          ha='center', va='center', fontsize=13, fontweight='bold')

        # Goal reference in the bottom-left corner, its EE pose underneath.
        # A goal sequence shows the goal each step was planning toward.
        goal_extra_ims = []   # the goal's extra-camera images, next to its main image
        if goal_image is not None:
            goal_ax = fig.add_subplot(gs[img_rows, 0])
            goal_ax.axis('off')
            goal_im = goal_ax.imshow(blank)
            goal_pose = goal_ax.text(0.5, -0.04, '', transform=goal_ax.transAxes,
                                     ha='center', va='top', fontsize=11)
            goal_pose.set_in_layout(False)   # it would shrink every tile to make room
            for k, view in enumerate(extra_names):
                a = fig.add_subplot(gs[img_rows, 1 + k])
                a.axis('off')
                a.set_title(f"Goal ({view})")
                goal_extra_ims.append(a.imshow(blank_extra))

        def show_goal(frame_idx):
            goal, label = self._goal_at(trainer, data, frame_idx)
            goal_im.set_data(goal['image'][:3].permute(1, 2, 0).detach().cpu().numpy())
            for k, im in enumerate(goal_extra_ims):
                im.set_data(goal['image'][3 + 3 * k:6 + 3 * k].permute(1, 2, 0).detach().cpu().numpy())
            goal_ax.set_title(label)
            ee = goal['ee_pos']
            goal_pose.set_text('EE pose unknown' if ee is None
                               else f"EE x {ee[0]:.3f}, y {ee[1]:.3f}, z {ee[2]:.3f} m")

        if goal_image is not None:
            show_goal(0)

        # One live plot per objective: median over the CEM samples with their 25-75% band
        obj_plots = []
        if show_obj:
            obj_spec = gs[img_rows, 1 + len(goal_extra_ims) if goal_image is not None else 0:]
            obj_plots = self._setup_obj_plots(fig, obj_spec, series, goal_events, n_goals)
        plt.tight_layout()

        def update(frame_idx):
            true_curr = true_frames[frame_idx].squeeze(0)
            recon = recon_frames[frame_idx].squeeze(0)

            for j in range(cols):
                for r in range(img_rows):
                    ax[r, j].set_title(f"t={frame_idx + j}")
            ims[0].set_data(recon[:3].permute(1, 2, 0).detach().cpu().numpy())
            ims[1].set_data(true_curr[:3].permute(1, 2, 0).detach().cpu().numpy())
            if goal_image is not None:
                show_goal(frame_idx)

            for j in range(1, cols):
                pred_frame = pred_sequences[frame_idx][j-1].squeeze(0)
                ims[2 * j].set_data(pred_frame[:3].permute(1, 2, 0).detach().cpu().numpy())
                # Future ground truth (full-res, pre-encoder); blank past the end of the rollout
                if frame_idx + j < len(true_frames):
                    true_frame = true_frames[frame_idx + j].squeeze(0)
                    ims[2 * j + 1].set_data(true_frame[:3].permute(1, 2, 0).detach().cpu().numpy())
                else:
                    ims[2 * j + 1].set_data(blank)

            # Extra cameras: channels 3 + 3k of the decoder output; their frames as the model saw them
            for k in range(n_extra):
                out, true = slice(3 + 3 * k, 6 + 3 * k), slice(3 * k, 3 * k + 3)
                extra_ims[k][0][0].set_data(recon[out].permute(1, 2, 0).detach().cpu().numpy())
                extra_ims[k][0][1].set_data(true_extra[frame_idx][true].permute(1, 2, 0).numpy())
                for j in range(1, cols):
                    pred_frame = pred_sequences[frame_idx][j-1].squeeze(0)
                    extra_ims[k][j][0].set_data(pred_frame[out].permute(1, 2, 0).detach().cpu().numpy())
                    if frame_idx + j < len(true_extra):
                        extra_ims[k][j][1].set_data(true_extra[frame_idx + j][true].permute(1, 2, 0).numpy())
                    else:
                        extra_ims[k][j][1].set_data(blank_extra)

            self._update_obj_plots(obj_plots, frame_idx)

        ani = FuncAnimation(fig, update, frames=len(true_frames), interval=5.)
        self._save_animation(ani, FFMpegWriter(fps=20), run_path, vid_name)
        plt.close(fig)

    # ------------------------------------------------------------------
    # Final paper-quality single-panel video of the true rollout only.
    # ------------------------------------------------------------------
    def render_video(self, trainer, run_path, max_steps=25, closed_loop=True, env_reset_seed=None):
        """Single-panel video of the ground-truth rollout (no prediction tiles)."""
        trainer.env.unwrapped.max_path_length = 5000
        data = self._collect_planner_rollout(trainer, max_steps, closed_loop, env_reset_seed)
        true_frames = data['true_frames']
        env_rew = data['env_rew']

        fig, ax = plt.subplots(1, 1, figsize=(4, 4))
        ims = [ax.imshow(np.zeros_like(true_frames[0].permute(1, 2, 0)))]
        ax.axis('off')

        def update(frame_idx):
            true_curr = true_frames[frame_idx].squeeze(0)
            ax.set_title(f"t={frame_idx}; {env_rew[frame_idx]:.2f}")
            ims[0].set_data(true_curr[:3].permute(1, 2, 0).detach().cpu().numpy())

        ani = FuncAnimation(fig, update, frames=len(true_frames), interval=5.)
        writer = FFMpegWriter(fps=20)
        vid_name = f'{trainer.env_name}_{env_reset_seed}.mp4'
        self._save_animation(ani, writer, run_path, vid_name)
        plt.close(fig)
        return data['saved_state']
