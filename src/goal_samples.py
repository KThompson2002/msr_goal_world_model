"""
Look at the goal's posterior: encode a goal (``src/make_goal.py``) with a
trained run's model, draw z from ``q(z | goal) = N(mu_goal, var_goal)`` and
decode the draws. Saves ``<run>/goal_samples_<goal>.png``.

    python -m src.goal_samples --run runs/hardware/hardware_cvae_4 --goal hold_cup_goal
    python -m src.goal_samples --run runs/hardware/hardware_cvae_4 --goal cup_task --scales 0 1 3

Rows: the goal, its decoded mean and the error; ``--n`` decoded samples per
``--scales`` value (z = mu + scale * std * eps; 1 is the posterior itself);
for a conditional model, the decoded mean with the condition swept over the
workspace (z fixed). Side panels: per-pixel std over the samples, and each
latent dim's KL to N(0, 1) and std, sorted.

``mu_goal``/``log_var_goal`` are exactly what the planner's ``_encode_goal``
computes: the encoder + posterior head on the goal frame, with the goal's own
measured EE position as the condition.

Author: Kyle Thompson
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.main import _build_model
<<<<<<< Updated upstream
from src.multiview_dataset import config_views, stack_views, view_data_cfgs
=======
>>>>>>> Stashed changes
from src.preprocess import data_cfg_with_defaults, output_hw, preprocess
from src.utils import cond_fields, cond_state

PROJECT_ROOT = Path(__file__).parent.parent
GOAL_PATH = PROJECT_ROOT / 'data' / 'goals'


def goal_files(goal):
    """``--goal`` -> the .npz files it names: a path, ``data/goals/<name>.npz``, or a goal sequence directory."""
    path = Path(goal)
    path = path if path.is_absolute() else PROJECT_ROOT / path
    if not path.exists():
        named = GOAL_PATH / goal
        path = named if named.is_dir() else named.with_name(f'{named.name}.npz')
    if not path.exists():
        raise FileNotFoundError(f'goal not found: {path}')
    files = [path] if path.is_file() else sorted(path.glob('*.npz'))
    if not files:
        raise FileNotFoundError(f'no .npz goals in {path}')
    return files


def load_model(run, weights, device):
    """The run's model in eval mode, its config and data config."""
    with open(run / 'config.yaml') as f:
        cfg = yaml.unsafe_load(f)   # run configs hold Paths
    data_cfg = data_cfg_with_defaults(cfg.get('data'))
    h, w = output_hw(data_cfg)
<<<<<<< Updated upstream
    # main.py sets these from the dataset; the saved config doesn't have them (3 channels per camera view)
    n_views = len(config_views(cfg))
    cfg['vae']['in_image_shape'] = [3 * n_views * cfg['trans']['past_length'], h, w]
    cfg['vae']['out_image_shape'] = (3 * n_views, h, w)
=======
    # main.py sets these from the dataset; the saved config doesn't have them
    cfg['vae']['in_image_shape'] = [3 * cfg['trans']['past_length'], h, w]
    cfg['vae']['out_image_shape'] = (3, h, w)
>>>>>>> Stashed changes
    model = _build_model(cfg, device).to(device)
    state = torch.load(run / weights, map_location=device, weights_only=False)
    model.load_state_dict(state['model'] if weights == 'checkpoint.pt' else state)
    model.eval()   # the decoder has BatchNorm: a batch of samples must not normalize itself
    return model, cfg, data_cfg


def decode(model, z, c):
    """Images ``[n, 3, h, w]`` for latents ``z`` ``[n, Z]``; raw condition ``c`` ``[1 or n, cond]`` or None."""
    out = model.decode(z, None if c is None else c.expand(len(z), -1))
    return out[0] if isinstance(out, tuple) else out   # uncertainty decoder returns (image, log_var)


def sweep_conditions(cfg, k, device):
    """
    ``k x k`` conditions over the workspace (``vae.cond_low/high``), row-major
    with the second field decreasing down the rows (z up) and the first
    increasing along them; None without bounds or for a non-2D condition.
    """
    low, high = cfg['vae'].get('cond_low'), cfg['vae'].get('cond_high')
<<<<<<< Updated upstream
    if low is None or high is None or len(low) != 2:
=======
    if low is None or high is None or len(low) != 2 or len(cond_fields(cfg)) != 2:
>>>>>>> Stashed changes
        return None
    a = torch.linspace(low[0], high[0], k)
    b = torch.linspace(high[1], low[1], k)
    return torch.tensor([[a[j], b[r]] for r in range(k) for j in range(k)], device=device)


<<<<<<< Updated upstream
def side_by_side(img):
    """``[3 * n_views, h, w]`` -> ``[3, h, n_views * w]``: the camera views next to each other."""
    return torch.cat(img.split(3, dim=0), dim=-1)


def show(ax, img, title=None):
    ax.imshow(side_by_side(img).permute(1, 2, 0).clamp(0, 1).cpu().numpy())   # RGB, as in the eval video
=======
def show(ax, img, title=None):
    ax.imshow(img.permute(1, 2, 0).clamp(0, 1).cpu().numpy())   # RGB, as in the eval video
>>>>>>> Stashed changes
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=7)

<<<<<<< Updated upstream
=======
def shift_traversal(model, mu, c, mean_img, delta):
    """
    Decode ``mu`` with each latent dim shifted by ``+delta`` and ``-delta``, one dim at a time.
    Returns ``plus``, ``minus`` ``[Z, 3, h, w]`` and each dim's pixel effect ``[Z]`` (mean of
    the two |shifted - decode(mu)| values).
    """
    step = torch.eye(mu.shape[-1], device=mu.device) * delta                    # row i: delta on dim i
    plus, minus = decode(model, mu + step, c), decode(model, mu - step, c)     # mu [1, Z] broadcasts to [Z, Z]
    effect = 0.5 * ((plus - mean_img).abs().mean((1, 2, 3)) + (minus - mean_img).abs().mean((1, 2, 3)))
    return plus, minus, effect

def shifted_samples(model, mu, std, c, delta, n):
    """``n`` decoded samples from ``N(mu + delta, std²)``: every dim of ``mu`` shifted by ``delta``."""
    eps = torch.randn(n, mu.shape[-1], device=mu.device)
    return decode(model, mu + delta + std * eps, c)

def latent_table(ax, mu, var, dims, marked, title=None):
    """Monospace ``dim / mu / var`` listing of ``dims``; ``*`` marks the dims shown in the shift rows."""
    lines = [f"{'d':>2} {'mu':>7} {'var':>8}"]
    lines += [f"{d:>2} {mu[d]:+7.3f} {var[d]:8.1e}{'*' if d in marked else ' '}" for d in dims]
    ax.text(0, 1, '\n'.join(lines), family='monospace', fontsize=5.5, va='top', ha='left',
            transform=ax.transAxes)
    ax.axis('off')
    if title:
        ax.set_title(title, fontsize=7, loc='left')


>>>>>>> Stashed changes

@torch.no_grad()
def plot_goal(model, cfg, data_cfg, goal_file, args, out):
    device = next(model.parameters()).device
<<<<<<< Updated upstream
    extra_cfgs = view_data_cfgs(cfg)   # extra cameras of a multi-camera model; empty for one
    with np.load(goal_file) as g:
        raw, ee_pos = g['image'], g['ee_pos'].astype(np.float32)
        finger = float(g['finger']) if 'finger' in g.files else np.nan
        missing =[v for v in extra_cfgs if f'image_{v}' not in g.files]
        if missing:
            raise ValueError(f'goal {goal_file.name} has no {missing} image, but the model uses those '
                             f'cameras (vae.views); re-make it with src/make_goal.py')
        extras = {v: g[f'image_{v}'] for v in extra_cfgs}
    x = stack_views(preprocess(raw, data_cfg), extras, extra_cfgs)[None, None].to(device)   # [1, 1, 3V, h, w]
    # As the trainer's _set_goal: fields of [x, y, z, finger] (cond_fields may include the finger)
=======
    with np.load(goal_file) as g:
        raw, ee_pos = g['image'], g['ee_pos'].astype(np.float32)
        finger = float(g['finger']) if 'finger' in g.files else None
    x = preprocess(raw, data_cfg)[None, None].to(device)                         # [1, 1, 3, h, w]
    # c = torch.as_tensor(ee_pos[cond_fields(cfg)], device=device)[None] if model.cond_size else None
>>>>>>> Stashed changes
    c = cond_state(cond_fields(cfg), ee_pos, finger).to(device)[None] if model.cond_size else None

    mu, log_var, _ = model.encode_posterior(x, cond=None if c is None else c[:, None])
    mu, log_var = mu[:, -1], log_var[:, -1]                                     # [1, Z], as _encode_goal
<<<<<<< Updated upstream
    std = torch.exp(0.5 * log_var).clamp(1e-5, 1e5)                            # as reparameterize
    mean_img = decode(model, mu, c)[0]
    rows = {s: decode(model, mu + s * std * torch.randn(args.n, mu.shape[-1], device=device), c)
            for s in args.scales}
=======
    std = torch.exp(0.5 * log_var).clamp(1e-5, 1e5)   
    var = torch.exp(log_var)[0]                         # as reparameterize
    mean_img = decode(model, mu, c)[0]
    rows = {s: decode(model, mu + s * std * torch.randn(args.n, mu.shape[-1], device=device), c)
            for s in args.scales}
    # plus, minus, effect = shift_traversal(model, mu, c, mean_img, args.shift)
    shift_imgs = {sign: shifted_samples(model, mu, std, c, sign * args.shift, args.n)
                    for sign in (+1, -1)}
>>>>>>> Stashed changes
    sweep = sweep_conditions(cfg, args.sweep, device) if c is not None and args.sweep > 1 else None
    if c is not None and args.sweep > 1 and sweep is None:
        print('No condition sweep: the run config has no 2D vae.cond_low/cond_high')

    sweep_rows = args.sweep if sweep is not None else 0
<<<<<<< Updated upstream
    n_rows = 1 + len(rows) + sweep_rows
=======
    shift_row = 1 + len(rows)
    # n_rows = 1 + len(rows) + sweep_rows
    n_rows = shift_row + 2 + sweep_rows
>>>>>>> Stashed changes
    cols = max(args.n, 3, sweep_rows)
    fig = plt.figure(figsize=(1.2 * cols + 5.0, 1.35 * n_rows + 0.8))
    gs = fig.add_gridspec(n_rows, cols + 3, width_ratios=[1] * cols + [0.2, 1.8, 1.8])

    show(fig.add_subplot(gs[0, 0]), x[0, 0], f'goal\nEE y {ee_pos[1]:.3f}, z {ee_pos[2]:.3f} m')
    show(fig.add_subplot(gs[0, 1]), mean_img, 'decoded mean')
<<<<<<< Updated upstream
    err = side_by_side((mean_img - x[0, 0]).abs()).mean(0)
=======
    err = (mean_img - x[0, 0]).abs().mean(0)
>>>>>>> Stashed changes
    ax = fig.add_subplot(gs[0, 2])
    ax.imshow(err.cpu().numpy(), cmap='magma', vmin=0, vmax=0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f'|goal - mean| ({err.mean():.3f})', fontsize=7)

    for r, (s, imgs) in enumerate(rows.items(), start=1):
        for j, img in enumerate(imgs):
            show(fig.add_subplot(gs[r, j]), img, f'scale {s:g}' if j == 0 else None)

<<<<<<< Updated upstream
=======
    # if sweep is not None:
    #     # z fixed at the mean, condition varied: does the decoder draw the arm from c?
    #     imgs = decode(model, mu.expand(len(sweep), -1), sweep)
    #     for i, (img, cc) in enumerate(zip(imgs, sweep)):
    #         r, j = divmod(i, args.sweep)
    #         show(fig.add_subplot(gs[1 + len(rows) + r, j]), img, f'c ({cc[0]:.2f}, {cc[1]:.2f})')

    # NEW: one dim shifted at a time, the dims the decoder responds to most; same dim per column
    # shown = torch.argsort(effect, descending=True)[:cols].tolist()
    for r, (sign, imgs) in enumerate(shift_imgs.items(), start=shift_row):
        for j, img in enumerate(imgs):
            delta = (img - mean_img).abs().mean()                          # vs the unshifted decode(mu)
            head = f'mu {"+" if sign > 0 else "-"}{args.shift:g} (all dims)\n' if j == 0 else ''
            show(fig.add_subplot(gs[r, j]), img, f'{head}Δ{delta:.3f}')

>>>>>>> Stashed changes
    if sweep is not None:
        # z fixed at the mean, condition varied: does the decoder draw the arm from c?
        imgs = decode(model, mu.expand(len(sweep), -1), sweep)
        for i, (img, cc) in enumerate(zip(imgs, sweep)):
            r, j = divmod(i, args.sweep)
<<<<<<< Updated upstream
            show(fig.add_subplot(gs[1 + len(rows) + r, j]), img, f'c ({cc[0]:.2f}, {cc[1]:.2f})')
=======
            show(fig.add_subplot(gs[shift_row + 2 + r, j]), img,                 # NEW: start below the shift rows
                f'c ({cc[0]:.2f}, {cc[1]:.2f})')

>>>>>>> Stashed changes

    # Side panels: where the samples differ, and which latent dims carry anything
    side = slice(1, max(2, min(1 + len(rows), n_rows)))
    ref = rows[1.0] if 1.0 in rows else next(iter(rows.values()))
    ax = fig.add_subplot(gs[side, cols + 1])
<<<<<<< Updated upstream
    im = ax.imshow(side_by_side(ref.std(0)).mean(0).cpu().numpy(), cmap='viridis')
=======
    im = ax.imshow(ref.std(0).mean(0).cpu().numpy(), cmap='viridis')
>>>>>>> Stashed changes
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f'pixel std over samples\n(scale {1.0 if 1.0 in rows else next(iter(rows)):g})', fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046)

    kl = (0.5 * (std ** 2 + mu ** 2 - 1) - torch.log(std))[0]                  # per dim, vs N(0, 1)
<<<<<<< Updated upstream
    order = torch.argsort(kl, descending=True)
    ax = fig.add_subplot(gs[side, cols + 2])
    ax.bar(range(len(kl)), kl[order].clamp_min(1e-6).cpu().numpy(), color='tab:blue', label='KL to N(0,1)')
    ax.plot(range(len(kl)), std[0, order].cpu().numpy(), 'k.', ms=3, label='std')
    ax.set_yscale('log')
    ax.set_xlabel('latent dim (sorted by KL)', fontsize=7)
    ax.set_title(f'total KL {kl.sum():.2f} nats; {int((kl > 0.1).sum())}/{len(kl)} dims > 0.1', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6)
=======
    # order = torch.argsort(kl, descending=True)
    # ax = fig.add_subplot(gs[side, cols + 2])
    # ax.bar(range(len(kl)), kl[order].clamp_min(1e-6).cpu().numpy(), color='tab:blue', label='KL to N(0,1)')
    # ax.plot(range(len(kl)), std[0, order].cpu().numpy(), 'k.', ms=3, label='std')
    # ax.set_yscale('log')
    # ax.set_xlabel('latent dim (sorted by KL)', fontsize=7)
    # ax.set_title(f'total KL {kl.sum():.2f} nats; {int((kl > 0.1).sum())}/{len(kl)} dims > 0.1', fontsize=7)
    # ax.tick_params(labelsize=6)
    # ax.legend(fontsize=6)

    mu_np, var_np = mu[0].cpu().numpy(), var.cpu().numpy()
    half = (len(var_np) + 1) // 2
    for k, dims in enumerate((range(half), range(half, len(var_np)))):
        latent_table(fig.add_subplot(gs[shift_row:n_rows, cols + 1 + k]), mu_np, var_np, dims,set(),
                    title='q(z | goal): mu, var = exp(log_var)' if k == 0 else None)
>>>>>>> Stashed changes

    fig.suptitle(f'{goal_file.stem}: samples from q(z | goal)', fontsize=10)
    fig.savefig(out, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out} (total KL to prior {kl.sum():.3f} nats, '
<<<<<<< Updated upstream
=======
        f'{int((kl > 0.1).sum())}/{len(kl)} dims > 0.1, mean std {std.mean():.3f})')
    print(f'  var = exp(log_var): mean {var.mean():.2e}, min {var.min():.2e}, max {var.max():.2e}')
    # print(f'  shift ±{args.shift:g}, strongest dims: '
    #     + ', '.join(f'd{d} Δ{effect[d]:.3f}' for d in shown))
    for sign, imgs in shift_imgs.items():
        d = (imgs - mean_img).abs().mean((1, 2, 3))
        print(f'  mu {"+" if sign > 0 else "-"}{args.shift:g} (all dims): Δ mean {d.mean():.4f}, '
            f'spread across samples {d.std():.4f}')


    # fig.suptitle(f'{goal_file.stem}: samples from q(z | goal)', fontsize=10)
    fig.savefig(out, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out} (total KL to prior {kl.sum():.3f} nats, '
>>>>>>> Stashed changes
          f'{int((kl > 0.1).sum())}/{len(kl)} dims > 0.1, mean std {std.mean():.3f})')


def main():
    parser = argparse.ArgumentParser(description="Sample and decode a goal's posterior")
    parser.add_argument('--run', required=True, help='Run directory (config.yaml + model.pt).')
    parser.add_argument('--goal', required=True,
                        help='Goal name under data/goals/, a .npz, or a goal sequence directory.')
    parser.add_argument('--weights', default='model.pt', choices=('model.pt', 'checkpoint.pt'))
    parser.add_argument('--n', type=int, default=8, help='Samples per scale.')
    parser.add_argument('--scales', type=float, nargs='+', default=[1.0, 3.0],
                        help='std multipliers; 1 = the posterior itself, 0 = the mean.')
    parser.add_argument('--sweep', type=int, default=4,
                        help='Condition grid side for a conditional model (0: off).')
    parser.add_argument('--seed', type=int, default=0)
<<<<<<< Updated upstream
=======
    parser.add_argument('--shift', type=float, default=0.2, help='Mean shift per latent dim for the two traversal rows (absolute units).')
>>>>>>> Stashed changes
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    run = Path(args.run)
    run = run if run.is_absolute() else PROJECT_ROOT / run
    model, cfg, data_cfg = load_model(run, args.weights, device)
    for goal_file in goal_files(args.goal):
        name = goal_file.stem if goal_file.parent == GOAL_PATH else f'{goal_file.parent.name}_{goal_file.stem}'
        plot_goal(model, cfg, data_cfg, goal_file, args, run / f'goal_samples_{name}.png')


if __name__ == '__main__':
    main()
