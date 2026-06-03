"""
Generate a goal image (and optionally a goal video) for a Meta-World env by
rolling out the corresponding scripted expert policy until the env's
``info['success']`` flag flips, then saving the rendered frame.

The env is built identically to ``ClosedLoopInformativeTrainer.__init__`` —
same gym wrapper, same ``max_episode_steps``, same ``camera_name`` — so the
saved PNG is in the same visual distribution as the frames the planner will
render at training time. The single biggest silent-bug risk for Phase 2a
goal-reaching is using a frame that came from a different camera; running
this script guarantees you don't.

Usage
-----
    python -m src.data_gen.make_goal_image --env door --camera corner3 \
        --out goals/door_open.png

    # dump a subsampled sequence of the door opening + a labeled contact sheet
    # so you can eyeball them and pick which frame to use as the goal:
    python -m src.data_gen.make_goal_image --env door --camera gripperPOV \
        --frames-dir goals/door_seq --frames-stride 5

    # also capture the full successful trajectory as a video for Phase 2b
    python -m src.data_gen.make_goal_image --env door --camera corner3 \
        --out goals/door_open.png --save-video goals/door_open.mp4

The short ``--env`` names match the keys of ``name_to_env`` in
``src/data_gen/gen_fetch.py``.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import gymnasium as gym
import imageio.v3 as iio
import metaworld.policies
import numpy as np

# Match trainer.py's renderer setup before any mujoco import.
os.environ.setdefault('MUJOCO_GL', 'egl')

from src.data_gen.gen_fetch import name_to_env, meta_world_envs


PROJECT_ROOT = Path(__file__).parent.parent.parent


def policy_class_for(env_id: str):
    """Map ``door-open-v3`` -> ``SawyerDoorOpenV3Policy`` by camelcasing the
    hyphenated short name. Raises if the env has no scripted expert.
    """
    short = env_id.replace('-v3', '')
    camel = ''.join(s.capitalize() for s in short.split('-'))
    cls_name = f'Sawyer{camel}V3Policy'
    cls = getattr(metaworld.policies, cls_name, None)
    if cls is None:
        raise ValueError(
            f"No scripted policy '{cls_name}' for env '{env_id}'. "
            f"This env may not ship an expert; capture a goal frame manually instead."
        )
    return cls


def rollout_to_success(env, policy, max_steps: int = 500):
    """Step the env with ``policy`` until ``info['success'] == 1`` or we run
    out of steps. Returns (frames, success_step) where ``frames`` includes
    the initial reset frame plus one per step (so ``len(frames) ==
    success_step + 1``).
    """
    obs, _ = env.reset()
    frames = [env.render()]
    success_step = None
    for t in range(max_steps):
        action = policy.get_action(obs)
        action = np.clip(action, env.action_space.low, env.action_space.high)
        obs, _, terminated, truncated, info = env.step(action.astype(np.float32))
        frames.append(env.render())
        if info.get('success', 0.0) >= 1.0:
            success_step = t + 1  # +1 because frame 0 is the reset, frames[1] is after step 0
            break
        if terminated or truncated:
            break
    return frames, success_step


def save_frame_sequence(frames, frames_dir, stride, success_step):
    """Dump a subsampled sequence of the trajectory as individual PNGs plus a
    labeled contact sheet, so the user can browse the door opening and pick the
    step they want to use as the goal.

    Every ``stride``-th frame is saved as ``frame_<step>.png`` (step indices the
    same ones printed on the contact sheet), and the success frame is always
    included. Then a single ``contact_sheet.png`` tiles them with step labels.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    frames_dir = Path(frames_dir)
    if not frames_dir.is_absolute():
        frames_dir = PROJECT_ROOT / frames_dir
    frames_dir.mkdir(parents=True, exist_ok=True)

    idxs = list(range(0, len(frames), max(1, stride)))
    if success_step is not None and success_step not in idxs:
        idxs.append(success_step)
    idxs = sorted(set(idxs))

    for i in idxs:
        iio.imwrite(str(frames_dir / f'frame_{i}.png'), frames[i])

    # Contact sheet: up to 5 per row, each titled with its step index.
    n = len(idxs)
    cols = min(5, n)
    rows = (n + cols - 1) // cols
    fig, ax = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
    for k, i in enumerate(idxs):
        a = ax[k // cols][k % cols]
        a.imshow(frames[i])
        tag = f'step {i}' + ('  (success)' if i == success_step else '')
        a.set_title(tag, fontsize=9)
        a.axis('off')
    for k in range(n, rows * cols):  # blank any unused cells
        ax[k // cols][k % cols].axis('off')
    fig.tight_layout()
    sheet = frames_dir / 'contact_sheet.png'
    fig.savefig(str(sheet), dpi=110)
    plt.close(fig)
    print(f"[make-goal] wrote {n} frames + {sheet.name} to {frames_dir}")
    print(f"[make-goal] pick one and point goal_image_path at "
          f"{frames_dir}/frame_<step>.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--env', required=True, choices=sorted(meta_world_envs),
                   help='Short env name (key of name_to_env in gen_fetch.py).')
    p.add_argument('--camera', default='corner3', choices=['corner3', 'gripperPOV'],
                   help="Match the dataset: 'isom' datasets use corner3, "
                        "'gripper' datasets use gripperPOV.")
    p.add_argument('--out', default=None,
                   help='Output PNG path for the success frame (relative to project '
                        'root if not absolute). Optional if --frames-dir is given.')
    p.add_argument('--frames-dir', default=None,
                   help='Dump a subsampled sequence of the trajectory here (individual '
                        'PNGs + a labeled contact_sheet.png) so you can pick a goal frame.')
    p.add_argument('--frames-stride', type=int, default=5,
                   help='Save every Nth frame into --frames-dir (default 5).')
    p.add_argument('--save-video', default=None,
                   help='Optional: also save full success trajectory as .mp4 (for Phase 2b).')
    p.add_argument('--max-steps', type=int, default=500)
    p.add_argument('--seed', type=int, default=0,
                   help='Env seed (changes object positions; same seed gives reproducible goal frame).')
    args = p.parse_args()
    if args.out is None and args.frames_dir is None:
        p.error('pass at least one of --out (single goal frame) or --frames-dir (sequence to pick from).')

    env_id = name_to_env[args.env]
    print(f"[make-goal] env={args.env} -> {env_id} | camera={args.camera}")
    env = gym.make(
        'Meta-World/MT1', max_episode_steps=5000,
        env_name=env_id, render_mode='rgb_array',
        camera_name=args.camera, seed=args.seed,
    )

    PolicyCls = policy_class_for(env_id)
    policy = PolicyCls()
    print(f"[make-goal] expert: {PolicyCls.__name__}")

    frames, success_step = rollout_to_success(env, policy, max_steps=args.max_steps)
    if success_step is None:
        print(f"[make-goal] WARNING: expert did not reach success in {args.max_steps} steps. "
              f"Saving the final frame anyway; consider increasing --max-steps or changing --seed.")
        goal_frame = frames[-1]
    else:
        print(f"[make-goal] success at step {success_step}; saving that frame.")
        goal_frame = frames[success_step]

    if args.out:
        out = Path(args.out)
        if not out.is_absolute():
            out = PROJECT_ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(str(out), goal_frame)
        print(f"[make-goal] wrote {out}  ({goal_frame.shape[1]}x{goal_frame.shape[0]} RGB)")

    if args.frames_dir:
        save_frame_sequence(frames, args.frames_dir, args.frames_stride, success_step)

    if args.save_video:
        vout = Path(args.save_video)
        if not vout.is_absolute():
            vout = PROJECT_ROOT / vout
        vout.parent.mkdir(parents=True, exist_ok=True)
        # Trim to the success step (inclusive) so Phase 2b's milestone pointer
        # sees only frames leading up to and including the success state.
        clip = frames[: (success_step + 1) if success_step is not None else len(frames)]
        iio.imwrite(str(vout), np.stack(clip, axis=0), fps=30)
        print(f"[make-goal] wrote {vout}  ({len(clip)} frames @ 30 fps)")

    env.close()


if __name__ == '__main__':
    main()
