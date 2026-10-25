"""
Training diagnostics for data4wm: live loss plotting and closed-loop planner
visualization/video rendering.

Authors: Jared Berry, Ayush Gaggar
"""
import time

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
from src.utils import cond_fields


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
        obs, _ = env.reset()
        frame_buffer = []
        true_frames = []
        recon_frames = []
        pred_sequences = []
        plan_obj_vals = []
        cem_costs = []  # full [num_action_samples] cost vector per step, for the objective plot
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
        cond_buffer = [torch.as_tensor(np.asarray(obs)[fields], dtype=torch.float32)] * past_len if fields else None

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
                plan_obj_vals.append(costs[0].clone().cpu().item())
                cem_costs.append(costs.detach().cpu())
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
                next_cond = torch.as_tensor(np.asarray(env.step(None)[0])[fields], dtype=torch.float32)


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

        ``saved_state`` rows: ``[EE x, y, z, commanded action..., best CEM cost]``.
        """
        model = trainer.model
        device = trainer.device
        env = trainer.env
        past_len = model.past_length
        pred_len = model.pred_length
        fields = cond_fields(trainer.config)

        def measured(o):
            return torch.as_tensor(np.asarray(o)[fields], dtype=torch.float32)

        model.eval()
        obs, _ = env.reset()
        first_raw = env.render()
        if first_raw is None:
            raise RuntimeError('No image from the robot camera after reset')
        # Prime the window (and its conditions) with the reset frame/position
        frame_buffer = [process_image(first_raw, self.dataset_name, downscale=True).permute(2, 0, 1)] * past_len
        cond_buffer = [measured(obs)] * past_len if fields else None

        trainer._init_cem_mu_sig()
        mu = trainer.init_control.clone()
        sigma = trainer.sigma.clone()

        saved_state = torch.zeros((max_steps, 3 + trainer.action_dim + 1), device='cpu')
        true_frames, recon_frames, pred_sequences = [], [], []
        plan_obj_vals, cem_costs, env_rew = [], [], []
        last_send = None
        tick = None    # start of the current control period
        periods, cem_times = [], []

        try:
            for step_idx in tqdm(range(max_steps), desc="Hardware planner eval"):
                # Plan from the frames up to k-1, as in training
                tic = time.time()
                mu, costs, sigma = trainer._select_information_action(
                    frame_buffer[-past_len:], mu=mu, sigma=sigma,
                    cond_buffer=cond_buffer[-past_len:] if fields else None)
                cem_times.append(time.time() - tic)
                act = mu[0].clone()

                # Wait out the control period (start to start, so render/step time
                # doesn't add to it), then capture frame k right before its action starts
                if tick is not None:
                    time.sleep(max(0.0, tick + trainer.control_period - time.time()))
                tick = time.time()
                raw = env.render()
                if raw is None:
                    print(f"No image from the robot at step {step_idx}; stopping the arm and replanning")
                    env.step(np.zeros(trainer.action_dim))
                    last_send = tick = None
                    continue
                obs, rew, _, _, _ = env.step(act.cpu().numpy())
                now = time.time()
                if last_send is not None:
                    periods.append(now - last_send)
                last_send = now

                # Frame k and the EE position where it was taken
                frame_buffer.append(process_image(raw, self.dataset_name, downscale=True).permute(2, 0, 1))
                if fields:
                    c_k = measured(obs)
                    if not (c_k != 0).any():
                        print(f"All-zero EE position at step {step_idx} (failed TF read?); conditioning on it anyway")
                    cond_buffer.append(c_k)

                best = costs.max().item()   # CEM keeps the highest-cost samples as elites
                plan_obj_vals.append(best)
                cem_costs.append(costs.detach().cpu())
                env_rew.append(rew)
                saved_state[step_idx] = torch.as_tensor(
                    [*np.asarray(obs)[:3], *act.cpu().numpy(), best], dtype=torch.float32)

                # Model prediction from frame k over the actions that follow it
                action_seq = mu[:-1]   # the sent action, then the rest of the shifted plan
                with torch.no_grad():
                    window = torch.stack(frame_buffer[-past_len:], dim=0).unsqueeze(0).to(device)
                    cond_window = torch.stack(cond_buffer[-past_len:], dim=0).unsqueeze(0).to(device) if fields else None
                    c_t = cond_window[:, -1] if fields else None   # held over the imagined horizon
                    _, _, zs = model.encode_posterior(window, cond=cond_window)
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
                recon_frames.append(x_recon.detach().cpu())
                pred_sequences.append(x_recon_next)
        finally:
            env.step(np.zeros(trainer.action_dim))   # stop the arm

        if cem_times:
            print(f"CEM planning took {np.mean(cem_times):.3f}s per action on average")
        if periods:
            print(f"Average control frequency (eval): {1. / np.mean(periods):.3f} Hz "
                  f"(target {1. / trainer.control_period:.3f} Hz)")

        return {
            'true_frames': true_frames,
            'recon_frames': recon_frames,
            'pred_sequences': pred_sequences,
            'plan_obj_vals': plan_obj_vals,
            'cem_costs': cem_costs,
            'env_rew': env_rew,
            'saved_state': saved_state,
            'closed_loop_policy': 'hardware',
            'pred_len': pred_len,
        }

    def plot_planner_objective(self, cem_costs, run_path, epoch=None, goal=False):
        """Plot the per-step planner objective over a single rollout.

        Mirrors the training-time median-objective plot (``Plotter`` 'obj'
        branch): median line + 25/75 quantile band across the CEM candidate
        axis, but with the x-axis being rollout steps instead of epochs.

        Args:
            cem_costs: list of ``[num_action_samples]`` cost tensors, one per step.
            goal: if True, negate the cost (goal CEM cost is ``-info``) so the
                curve reads as goal KL where lower = closer to the goal.
        """
        if not cem_costs:
            return
        med, q25, q75 = self._objective_stats(cem_costs, goal)
        steps = list(range(len(med)))

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(steps, med, label='median objective', color='darkorchid')
        ax.fill_between(steps, q25, q75, color='darkorchid', alpha=0.1)
        ax.set_xlabel('Rollout step')
        ax.set_ylabel('Goal KL (mean over horizon)' if goal else 'Planner objective')
        ax.set_title('Goal-matching objective over rollout' if goal else 'Planner objective over rollout')
        ax.grid(True)
        ax.legend()
        plt.tight_layout()

        prefix = 'goal_objective' if goal else 'planner_objective'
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
        """Render a pred-vs-true panel video for the current planner rollout.

        Args:
            trainer: Trainer instance (must expose env, model, device, past_length, pred_length/config).
            run_path: Path to save the resulting video.
            max_steps: Number of environment steps to visualize.
            closed_loop: If True, feed ground-truth observations back into the
                model window. If False, feed the model's predicted next frame
                (open-loop rollout).
        """
        data = self._collect_planner_rollout(trainer, max_steps, closed_loop, env_reset_seed)
        true_frames = data['true_frames']
        recon_frames = data['recon_frames']
        pred_sequences = data['pred_sequences']
        plan_obj_vals = data['plan_obj_vals']
        env_rew = data['env_rew']
        pred_len = data['pred_len']
        closed_loop_policy = data['closed_loop_policy']

        cem_costs = data['cem_costs']

        # Objective is negated to read as goal KL when running a goal policy. The
        # goal + exploration splits score a standardized mix instead, plotted as is.
        obj_fun = getattr(trainer, 'obj_fun', None)
        goal_active = (obj_fun == 'goal'
                       or (getattr(trainer, 'goal_image', None) is not None
                           and obj_fun not in getattr(trainer, 'MIXED_OBJECTIVES', {})))

        # Two image rows (pred / true), plus a live objective row when the planner is CEM
        cols = pred_len + 1
        show_obj = len(cem_costs) > 0
        fig = plt.figure(figsize=(3 * cols, 11 if show_obj else 8))
        gs = fig.add_gridspec(3 if show_obj else 2, cols,
                              height_ratios=[1, 1, 0.8] if show_obj else [1, 1])
        ax = np.array([[fig.add_subplot(gs[r, c]) for c in range(cols)] for r in range(2)])
        ax[0, 0].set_title(f"Pred t=0; {plan_obj_vals[0]:.2f}")
        ax[1, 0].set_title(f"True t=0; {env_rew[0]:.2f}")
        for j in range(1, cols):
            ax[0, j].set_title(f"Pred t={j}")
            ax[1, j].set_title(f"True t={j}")

        blank = np.zeros_like(true_frames[0].permute(1, 2, 0))
        ims = []
        for j in range(cols):
            ims.append(ax[0, j].imshow(blank))
            ims.append(ax[1, j].imshow(blank))
        for a in ax.flatten():
            a.axis('off')

        # When running a goal policy, sub out the last ground-truth tile (True t=pred_len)
        # for the (vertically flipped) goal image as a static reference.
        goal_image = getattr(trainer, 'goal_image', None)
        goal_col = pred_len if goal_image is not None else None
        if goal_col is not None:
            goal_disp = goal_image[:3].permute(1, 2, 0).detach().cpu().numpy()
            ax[1, goal_col].set_title("Goal")
            ims[2 * goal_col + 1].set_data(goal_disp)

        if show_obj:
            med, q25, q75 = self._objective_stats(cem_costs, goal_active)
            obj_ax = fig.add_subplot(gs[2, :])
            obj_ax.set_xlim(0, max(len(med) - 1, 1))
            lo, hi = float(q25.min()), float(q75.max())
            pad = 0.05 * (hi - lo) if hi > lo else 1.0
            obj_ax.set_ylim(lo - pad, hi + pad)
            obj_ax.set_xlabel('Rollout step')
            obj_ax.set_ylabel('Goal KL' if goal_active else 'Planner objective')
            obj_ax.grid(True)
            obj_line, = obj_ax.plot([], [], color='darkorchid', label='median objective')
            obj_dot, = obj_ax.plot([], [], 'o', color='darkorchid')
            obj_ax.legend(loc='upper right')
            obj_band = [None]   # fill_between can't be updated in place; redrawn each frame
        plt.tight_layout()

        def update(frame_idx):
            true_curr = true_frames[frame_idx].squeeze(0)
            recon = recon_frames[frame_idx].squeeze(0)

            ax[0, 0].set_title(f"Pred t=0; {plan_obj_vals[frame_idx]:.2f}")
            ax[1, 0].set_title(f"True t=0; {env_rew[frame_idx]:.2f}")
            ims[0].set_data(recon[:3].permute(1, 2, 0).detach().cpu().numpy())
            ims[1].set_data(true_curr[:3].permute(1, 2, 0).detach().cpu().numpy())

            for j in range(1, cols):
                pred_frame = pred_sequences[frame_idx][j-1].squeeze(0)
                ims[2 * j].set_data(pred_frame.permute(1, 2, 0).detach().cpu().numpy())
                if j == goal_col:
                    continue  # static goal reference; leave the tile untouched
                # Future ground truth (full-res, pre-encoder); blank past the end of the rollout
                if frame_idx + j < len(true_frames):
                    true_frame = true_frames[frame_idx + j].squeeze(0)
                    ims[2 * j + 1].set_data(true_frame[:3].permute(1, 2, 0).detach().cpu().numpy())
                else:
                    ims[2 * j + 1].set_data(blank)

            if show_obj:
                steps = np.arange(frame_idx + 1)
                obj_line.set_data(steps, med[:frame_idx + 1])
                obj_dot.set_data([frame_idx], [med[frame_idx]])
                if obj_band[0] is not None:
                    obj_band[0].remove()
                obj_band[0] = obj_ax.fill_between(steps, q25[:frame_idx + 1], q75[:frame_idx + 1],
                                                  color='darkorchid', alpha=0.1)
                obj_ax.set_title(f"{'Goal KL' if goal_active else 'Objective'}: {med[frame_idx]:.2f}")

        ani = FuncAnimation(fig, update, frames=len(true_frames), interval=5.)
        writer = FFMpegWriter(fps=20)
        vid_name = ('CL_' if closed_loop else 'vis_OL_') + closed_loop_policy + f'_{trainer.curr_epoch}.mp4'
        self._save_animation(ani, writer, run_path, vid_name)
        plt.close(fig)

        # Graph the planner objective over the rollout (median + 25/75 band)
        self.plot_planner_objective(cem_costs, run_path,
                                    epoch=trainer.curr_epoch, goal=goal_active)
        return data['saved_state']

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
