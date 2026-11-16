"""
Multi-camera episode-library windows for :class:`MultiViewRSSME2C` (``vae.views``).

Config::

    vae:
      views: [main, wrist]   # 'main' = the library's images; others = its images_<name>
                             # (cameras recorded via hardware.extra_cameras)
      cond_per_head: False   # also append the condition to each decoder view head
      view_latent_sizes: [256, 128]   # optional encoder embedding per view, summing to
                                      # enc_latent_size (default: an even split)
    data:
      view_crop:             # optional per extra view [y0, y1, x0, x1] in that camera's native
        wrist: null          # pixels; data.crop applies to the main camera only (null in
                             # closed-loop configs: the control loop sees uncropped frames)
    train:
      warm_start_path: runs/hardware/hardware_cvae_4   # optional: start from a single-camera run
                                                       # (see src.model.multiview.warm_start)

Training runs offline (``closed_loop.policy: hardware_offline``, with or
without ``replay_log``) or on the robot (``hardware``, the extra views in
``hardware.extra_cameras``). Goals for a multi-camera model need each extra
view's image (``src/make_goal.py`` saves every camera the env has).

Items are :class:`SequenceDataset`'s, with each frame the views' RGB images
stacked along the channel axis in ``vae.views`` order, ``(T, 3 * n_views, h, w)``.
Every view is resized to ``data.image_size`` with ``data.interpolation``.
Windows with an extra-view frame that did not arrive (``valid_<name>`` False)
anywhere in their past + pred span are dropped.

Author: Kyle Thompson
"""
import numpy as np
import torch

from src.dataset import SequenceDataset, library_path
from src.episode_store import EPISODE_DIR, EpisodeLibrary
from src.preprocess import data_cfg_with_defaults, output_hw, preprocess, preprocess_np


def config_views(config):
    """Camera views of the model (``vae.views``); ``['main']`` (single camera) by default."""
    return [str(v) for v in (config.get('vae') or {}).get('views', ['main'])]


def view_data_cfgs(config):
    """``{extra view: preprocessing config}``: the ``data:`` block with that view's ``data.view_crop``
    (empty for a single camera)."""
    data_cfg = data_cfg_with_defaults(config.get('data'))
    view_crop = (config.get('data') or {}).get('view_crop') or {}
    return {v: {**data_cfg, 'crop': view_crop.get(v)} for v in config_views(config)[1:]}


def stack_views(main, extras, cfgs):
    """
    Model frame ``[3 * n_views, h, w]`` float from the main frame (already a
    ``[3, h, w]`` tensor) and the extra views' raw RGB uint8 frames
    ``{view: (H, W, 3)}``, each preprocessed with its ``cfgs[view]``.
    """
    return torch.cat([main] + [preprocess(extras[v], cfg) for v, cfg in cfgs.items()], dim=0)


def check_views(config):
    """Validate ``vae.views`` and the settings that go with it (see the module doc)."""
    views = config_views(config)
    vae = config.get('vae') or {}
    if len(views) == 1 and views != ['main']:
        raise ValueError(f"vae.views with one camera must be [main], got {views}")
    if len(views) < 2:
        for key in ('view_latent_sizes', 'cond_per_head'):
            if vae.get(key):
                print(f"[multiview] WARNING: vae.{key} is only used with extra cameras in vae.views")
        if (config.get('train') or {}).get('warm_start_path'):
            raise ValueError('train.warm_start_path adds cameras to a single-camera run; it needs '
                             'extra cameras in vae.views (continue a run with train.load_path)')
        return
    if views[0] != 'main' or len(set(views)) != len(views):
        raise ValueError(f"vae.views must start with 'main' and not repeat a view, got {views}")
    closed = config.get('closed_loop') or {}
    policy = closed.get('policy')
    if 'data' not in config or policy not in ('hardware', 'hardware_offline'):
        raise ValueError("vae.views with extra cameras needs a data: block (episode libraries with "
                         "those cameras) and closed_loop.policy hardware | hardware_offline, "
                         f"got {policy!r}")
    hw_cfg = config.get('hardware') or {}
    if policy == 'hardware':
        missing = [v for v in views[1:] if v not in (hw_cfg.get('extra_cameras') or {})]
        if missing:
            raise ValueError(f"vae.views {missing} must be cameras in hardware.extra_cameras "
                             f"(name: ROS topic) for the robot to capture them")
    view_crop = (config['data'].get('view_crop') or {})
    unknown = set(view_crop) - set(views[1:])
    if unknown:
        raise ValueError(f'data.view_crop names {sorted(unknown)}, which are not extra vae.views '
                         f'{views[1:]} (data.crop is the main camera\'s)')
    if closed.get('closed_loop', False) and hw_cfg and any(c is not None for c in view_crop.values()):
        # As data.crop: the control loop sees uncropped render() frames of every camera
        raise ValueError('data.view_crop must be null with a closed-loop config: the control loop '
                         'sees uncropped frames until it uses src.preprocess')
    sizes = vae.get('view_latent_sizes')
    if sizes is not None:
        if len(sizes) != len(views) or any(int(n) <= 0 for n in sizes):
            raise ValueError(f'vae.view_latent_sizes needs one positive size per view {views}, got {sizes}')
        if sum(sizes) != vae['enc_latent_size']:
            raise ValueError(f'vae.enc_latent_size must be the sum of vae.view_latent_sizes '
                             f'({sum(sizes)}), got {vae["enc_latent_size"]}')
    if config['loss'].get('image_loss', 'nll') != 'mse':
        print("[multiview] WARNING: loss.image_loss is not 'mse'; the per-view log variance is "
              "used by the nll loss but has not been tested with multiple views")


class MultiViewSequenceDataset(SequenceDataset):
    """:class:`SequenceDataset` with the extra views' frames stacked onto each frame's channels."""

    def __init__(self, config):
        self.views = tuple(config_views(config))
        self.extra_views = self.views[1:]
        self.view_cfgs = view_data_cfgs(config)   # extra view -> preprocessing (its own crop)
        self.view_valid = []   # per kept episode: (T',) bool, every extra view's frame arrived
        super().__init__(config)   # loads episodes through _load_library below

        span = self.past_length + self.pred_length
        n = len(self.index)
        self.index = [(e, s) for e, s in self.index if self.view_valid[e][s:s + span].all()]
        if len(self.index) < n:
            print(f'[MultiViewSequenceDataset] dropped {n - len(self.index)} windows with a missing '
                  f'{"/".join(self.extra_views)} frame')
        if not self.index:
            raise ValueError('No windows left after dropping those with missing extra-view frames')

        h, w = output_hw(self.data_cfg)
        self.in_img_shape = [3 * len(self.views) * self.past_length, h, w]
        self.test_episodes = self._pick_test_episodes(config)   # over the remaining windows
        print(f'[MultiViewSequenceDataset] views {list(self.views)}: {len(self.index)} windows '
              f'({len(self.test_episodes)} test episodes), frames {3 * len(self.views)}x{h}x{w}')

    def _load_library(self, lib_cfg):
        first = len(self.episodes)
        super()._load_library(lib_cfg)
        lib = EpisodeLibrary(library_path(lib_cfg['name']))
        k = self.frame_skip
        for e in range(first, len(self.episodes)):
            # Only the extra views' arrays are read (npz members load lazily)
            with np.load(lib.path / EPISODE_DIR / self.episodes[e]['file']) as data:
                missing = [v for v in self.extra_views
                           if f'images_{v}' not in data.files or f'valid_{v}' not in data.files]
                if missing:
                    raise ValueError(
                        f"Library {lib_cfg['name']} episode {self.episodes[e]['position']} has no "
                        f"{missing} frames; record it with hardware.extra_cameras including them, "
                        f"or leave those views out of vae.views")
                frames = [self.frames[e]]
                valid = np.ones(len(self.frames[e]), dtype=bool)
                for v in self.extra_views:
                    cfg = self.view_cfgs[v]
                    frames.append(torch.from_numpy(np.stack(
                        [preprocess_np(f, cfg) for f in data[f'images_{v}'][::k]])))
                    valid &= data[f'valid_{v}'][::k].astype(bool)
            self.frames[e] = torch.cat(frames, dim=-1)   # (T', h, w, 3 * n_views) uint8
            self.view_valid.append(torch.from_numpy(valid))
