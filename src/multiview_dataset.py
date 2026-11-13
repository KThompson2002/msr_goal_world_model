"""
Multi-camera episode-library windows for :class:`MultiViewRSSME2C` (``vae.views``).

Config::

    vae:
      views: [main, wrist]   # 'main' = the library's images; others = its images_<name>
                             # (cameras recorded via hardware.extra_cameras)
      cond_per_head: False   # also append the condition to each decoder view head
    data:
      view_crop:             # optional per extra view [y0, y1, x0, x1] in that camera's native
        wrist: null          # pixels; data.crop applies to the main camera only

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
from src.preprocess import output_hw, preprocess_np


def config_views(config):
    """Camera views of the model (``vae.views``); ``['main']`` (single camera) by default."""
    return [str(v) for v in (config.get('vae') or {}).get('views', ['main'])]


def check_views(config):
    """Validate ``vae.views``; multi-camera training is offline on episode libraries for now."""
    views = config_views(config)
    if len(views) == 1 and views != ['main']:
        raise ValueError(f"vae.views with one camera must be [main], got {views}")
    if len(views) < 2:
        return
    if views[0] != 'main' or len(set(views)) != len(views):
        raise ValueError(f"vae.views must start with 'main' and not repeat a view, got {views}")
    closed = config.get('closed_loop') or {}
    if 'data' not in config or closed.get('policy') != 'hardware_offline' or closed.get('replay_log'):
        raise ValueError("vae.views with extra cameras is only supported for offline training on "
                         "episode libraries so far: a data: block, closed_loop.policy "
                         "hardware_offline, and no closed_loop.replay_log")
    if config['loss'].get('image_loss', 'nll') != 'mse':
        print("[multiview] WARNING: loss.image_loss is not 'mse'; the per-view log variance is "
              "used by the nll loss but has not been tested with multiple views")


class MultiViewSequenceDataset(SequenceDataset):
    """:class:`SequenceDataset` with the extra views' frames stacked onto each frame's channels."""

    def __init__(self, config):
        self.views = tuple(config_views(config))
        self.extra_views = self.views[1:]
        view_crop = config['data'].get('view_crop') or {}
        unknown = set(view_crop) - set(self.extra_views)
        if unknown:
            raise ValueError(f'data.view_crop names {sorted(unknown)}, which are not extra vae.views '
                             f'{list(self.extra_views)} (data.crop is the main camera\'s)')
        self._view_crop = view_crop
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

    def _view_cfg(self, view):
        """Preprocessing for an extra view: ``data:`` with that view's own crop."""
        return {**self.data_cfg, 'crop': self._view_crop.get(view)}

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
                    cfg = self._view_cfg(v)
                    frames.append(torch.from_numpy(np.stack(
                        [preprocess_np(f, cfg) for f in data[f'images_{v}'][::k]])))
                    valid &= data[f'valid_{v}'][::k].astype(bool)
            self.frames[e] = torch.cat(frames, dim=-1)   # (T', h, w, 3 * n_views) uint8
            self.view_valid.append(torch.from_numpy(valid))
