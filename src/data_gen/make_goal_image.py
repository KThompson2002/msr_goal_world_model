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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--env', required=True, choices=sorted(meta_world_envs),
                   help='Short env name (key of name_to_env in gen_fetch.py).')
    p.add_argument('--camera', default='corner3', choices=['corner3', 'gripperPOV'],
                   help="Match the dataset: 'isom' datasets use corner3, "
                        "'gripper' datasets use gripperPOV.")
    p.add_argument('--out', required=True, help='Output PNG path (relative to project root if not absolute).')
    p.add_argument('--save-video', default=None,
                   help='Optional: also save full success trajectory as .mp4 (for Phase 2b).')
    p.add_argument('--max-steps', type=int, default=500)
    p.add_argument('--seed', type=int, default=0,
                   help='Env seed (changes object positions; same seed gives reproducible goal frame).')
    args = p.parse_args()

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

    out = Path(args.out)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(str(out), goal_frame)
    print(f"[make-goal] wrote {out}  ({goal_frame.shape[1]}x{goal_frame.shape[0]} RGB)")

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
