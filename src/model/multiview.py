"""
Multi-camera variant of :class:`RSSME2C` (``vae.views``, e.g. ``[main, wrist]``).

A frame is the views' RGB images stacked along the channel axis in
``vae.views`` order (view i is channels ``[3i, 3i+3)``), so a window is
``[B, T, 3 * n_views, H, W]`` and everything outside the encoder and decoder
(GRU, prior/posterior, replay buffer, losses, CEM) handles it unchanged.

- :class:`MultiViewConvEncoder` -- per view, a CNN and an MLP that takes the
  flattened CNN features with the condition appended; the per-view embeddings
  are concatenated into the ``enc_latent_size`` input of ``post``.
- :class:`MultiViewConvDecoder` -- a shared FC trunk on ``[z ‖ c]``, then per
  view an FC head and a deconv stack; outputs are concatenated in view order.
  ``cond_per_head`` also appends ``c`` to each head's input (off by default).
- :class:`MultiViewScalarUncertaintyDecoder` -- adds one log variance per view.
- :class:`MultiViewRSSME2C` -- :class:`RSSME2C` with these encoder/decoder.

The single-camera classes are untouched; with one view use :class:`RSSME2C`.
The layer stacks below are the same as ``ConvEncoder.encoder_cnn`` and
``ConvDecoder.decoder_cnn``, so a single-camera checkpoint's CNNs fit a view.

Author: Kyle Thompson
"""
import torch
from torch import nn

from src.model.rssm import RSSME2C


def conv_trunk(in_channels, conv_params):
    """The 4-layer CNN of :class:`ConvEncoder` (same layers, same indices)."""
    k, s, p = conv_params['enc_kernel_size'], conv_params['stride'], conv_params['pad']
    return nn.Sequential(
        nn.Conv2d(in_channels, 32, kernel_size=k+2, stride=s-1, padding=p+1),
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=k, stride=s, padding=p),
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=k, stride=s, padding=p),
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=k, stride=s, padding=p),
        nn.ReLU(),
    )


def deconv_stack(out_channels, conv_params):
    """The deconv stack of :class:`ConvDecoder` (same layers, same indices)."""
    k, s, p = conv_params['dec_kernel_size'], conv_params['stride'], conv_params['pad']
    return nn.Sequential(
        nn.ConvTranspose2d(32, 64, kernel_size=k, stride=s, padding=p),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.ConvTranspose2d(64, 64, kernel_size=k, stride=s, padding=p),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.ConvTranspose2d(64, 32, kernel_size=k, stride=s, padding=p),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.Conv2d(32, out_channels, kernel_size=conv_params['enc_kernel_size'], stride=s-1, padding=p),
        nn.Sigmoid(),
    )


class MultiViewConvEncoder(nn.Module):
    """q(z | x_1..x_V, c): a CNN + MLP per view, each MLP seeing the condition.

    Args:
        latent_size: Output dimension (``enc_latent_size``), the sum of the
            per-view embedding sizes.
        views: View names in channel order.
        conv_params: As for :class:`ConvEncoder`; ``in_image_shape[1:]`` is
            each view's ``(H, W)``.
        cond_size: CVAE condition dimension (0 for an unconditional encoder).
        view_latent_sizes: Embedding size per view, in view order (``vae.view_latent_sizes``);
            None splits ``latent_size`` evenly.
    """
    def __init__(self, latent_size, views, conv_params, cond_size=0, view_latent_sizes=None):
        super().__init__()
        self.views = tuple(views)
        self.latent_size = latent_size
        self.cond_size = cond_size
        if view_latent_sizes is None:
            if latent_size % len(self.views):
                raise ValueError(f'vae.enc_latent_size {latent_size} must split evenly over '
                                 f'{len(self.views)} views (or set vae.view_latent_sizes)')
            view_latent_sizes = [latent_size // len(self.views)] * len(self.views)
        if len(view_latent_sizes) != len(self.views) or sum(view_latent_sizes) != latent_size:
            raise ValueError(f'vae.view_latent_sizes {list(view_latent_sizes)} must give one size per view '
                             f'{list(self.views)} and sum to vae.enc_latent_size {latent_size}')
        self.view_latent_sizes = dict(zip(self.views, (int(n) for n in view_latent_sizes)))

        self.cnns = nn.ModuleDict({v: conv_trunk(3, conv_params) for v in self.views})
        # Dry forward pass per view: flat dim and shape of its pre-FC feature map
        # (the decoder reshapes into the same shape)
        h, w = conv_params['in_image_shape'][1:]
        self.out_dim_flat, self.out_shape = {}, {}
        with torch.no_grad():
            for v in self.views:
                out = self.cnns[v](torch.zeros(1, 3, h, w))
                self.out_dim_flat[v], self.out_shape[v] = out[0].numel(), out.shape

        self.mlps = nn.ModuleDict({
            v: nn.Sequential(
                nn.Linear(self.out_dim_flat[v] + cond_size, 512),
                nn.ReLU(),
                nn.Linear(512, self.view_latent_sizes[v]),
            ) for v in self.views
        })

    def forward(self, x, c=None):
        """``x``: ``[B, 3 * n_views, H, W]``; ``c``: ``[B, cond_size]``, required iff ``cond_size > 0``."""
        embeddings = []
        for v, xv in zip(self.views, x.split(3, dim=1)):
            features = self.cnns[v](xv).flatten(1)
            if self.cond_size:
                features = torch.cat([features, c], dim=-1)
            embeddings.append(self.mlps[v](features))
        return torch.cat(embeddings, dim=-1)


class MultiViewConvDecoder(nn.Module):
    """p(x_1..x_V | z, c): shared FC trunk on ``[z ‖ c]``, then a head and deconv stack per view.

    With one view and ``cond_per_head`` off this is :class:`ConvDecoder`
    (``fc_trunk`` + ``fc_heads[v]`` have the layers of ``fc_decode``).

    Args:
        latent_size: Dimension of ``z``.
        views: View names in channel order (as in the encoder).
        conv_params: As for :class:`ConvDecoder`; ``out_image_shape[1:]`` is
            each view's ``(H, W)``.
        enc_out_dims, enc_out_shapes: ``{view: flat dim}`` / ``{view: [1, C, h, w]}``
            of the encoder CNNs (:class:`MultiViewConvEncoder` ``out_dim_flat`` / ``out_shape``).
        cond_size: CVAE condition dimension (0 for an unconditional decoder).
        cond_per_head: Also append ``c`` to each view head's input.
    """
    def __init__(self, latent_size, views, conv_params, enc_out_dims, enc_out_shapes,
                 cond_size=0, cond_per_head=False):
        super().__init__()
        self.views = tuple(views)
        self.latent_size = latent_size
        self.cond_size = cond_size
        self.cond_per_head = bool(cond_size and cond_per_head)
        self.enc_out_shapes = dict(enc_out_shapes)
        h, w = conv_params['out_image_shape'][1:]
        self.out_image_shape = (3 * len(self.views), h, w)

        self.fc_trunk = nn.Sequential(
            nn.Linear(latent_size + cond_size, 512),
            nn.ReLU(),
        )
        head_in = 512 + (cond_size if self.cond_per_head else 0)
        self.fc_heads = nn.ModuleDict({
            v: nn.Sequential(nn.Linear(head_in, enc_out_dims[v]), nn.ReLU()) for v in self.views
        })
        self.deconvs = nn.ModuleDict({v: deconv_stack(3, conv_params) for v in self.views})

    def decode_images(self, z, c=None):
        """``[B, 3 * n_views, H, W]`` in [0, 1] for ``z`` ``[B, latent_size]``, ``c`` ``[B, cond_size]``."""
        trunk = self.fc_trunk(torch.cat([z, c], dim=-1) if self.cond_size else z)
        head_in = torch.cat([trunk, c], dim=-1) if self.cond_per_head else trunk
        images = []
        for v in self.views:
            features = self.fc_heads[v](head_in).view(z.shape[0], *self.enc_out_shapes[v][1:])
            images.append(self.deconvs[v](features))
        return torch.cat(images, dim=1)

    def forward(self, z, c=None):
        return self.decode_images(z, c)


class MultiViewScalarUncertaintyDecoder(MultiViewConvDecoder):
    """:class:`MultiViewConvDecoder` plus a scalar log variance per view, from ``z`` alone
    (as :class:`ScalarUncertaintyConvDecoder`).

    The log variance is returned expanded to the image, ``[B, 3 * n_views, H, W]``
    with view i's value on its 3 channels, so :class:`RSSMLoss` uses it as is
    (it only broadcasts a single value or a full per-channel map correctly).
    """
    def __init__(self, latent_size, views, conv_params, enc_out_dims, enc_out_shapes,
                 cond_size=0, cond_per_head=False):
        super().__init__(latent_size, views, conv_params, enc_out_dims, enc_out_shapes,
                         cond_size, cond_per_head)
        self.uncertainty_head = nn.Sequential(
            nn.Linear(latent_size, 64),
            nn.ReLU(),
            nn.Linear(64, len(self.views)),   # one log variance per view
        )

    def forward(self, z, c=None):
        images = self.decode_images(z, c)
        log_var = torch.clamp(self.uncertainty_head(z), min=-10.0, max=10.0)   # [B, n_views]
        log_var = log_var.repeat_interleave(3, dim=1)[:, :, None, None].expand_as(images)
        return images, log_var


class MultiViewRSSME2C(RSSME2C):
    """:class:`RSSME2C` on multi-camera frames (see the module doc).

    Takes :class:`RSSME2C`'s arguments plus:

    Args:
        views: View names in channel order, at least two (``vae.views``).
        cond_per_head: Also append the condition to each decoder view head.
        view_latent_sizes: Encoder embedding size per view (``vae.view_latent_sizes``),
            summing to ``enc_latent_size``; None splits it evenly.

    ``conv_params['in_image_shape']`` / ``['out_image_shape']`` count all
    views' channels (``[3 * n_views * past_length, H, W]`` / ``(3 * n_views, H, W)``).
    Only the encoder and decoder differ; every method is inherited.
    """
    def __init__(self, *args, views, cond_per_head=False, view_latent_sizes=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.views = tuple(views)
        if len(self.views) < 2:
            raise ValueError('MultiViewRSSME2C needs at least two views; use RSSME2C for one camera')
        self.cond_per_head = bool(cond_per_head)
        conv_params = args[6] if len(args) > 6 else kwargs['conv_params']

        # Replace the single-camera encoder/decoder built by RSSME2C.__init__
        self.encoder = MultiViewConvEncoder(self.enc_latent_size, self.views, conv_params, self.cond_size,
                                            view_latent_sizes)
        decoder_cls = MultiViewScalarUncertaintyDecoder if self.output_uncertainty else MultiViewConvDecoder
        self.decoder = decoder_cls(self.stochastic_size, self.views, conv_params,
                                   self.encoder.out_dim_flat, self.encoder.out_shape,
                                   self.cond_size, self.cond_per_head)
        self.out_image_shape = self.decoder.out_image_shape


# ----- Warm start from a single-camera run -----

# Settings whose meaning a tensor shape can't show; they must match the source run
_WARM_START_SAME = (('vae', 'conditional', False), ('vae', 'cond_fields', None),
                    ('vae', 'cond_normalize', False), ('vae', 'enc_kernel_size', None), ('vae', 'dec_kernel_size', None),
                    ('vae', 'stride', None), ('vae', 'pad', None), ('vae', 'var_floor', 'none'),
                    ('trans', 'stochastic_size', None), ('trans', 'deterministic_size', None),
                    ('data', 'image_size', 64))


def _single_to_multi_key(key, main):
    """Name in :class:`MultiViewRSSME2C` of a single-camera :class:`RSSME2C` tensor."""
    for old, new in (('encoder.encoder_cnn.', f'encoder.cnns.{main}.'),
                     ('encoder.fc_encode.', f'encoder.mlps.{main}.'),
                     ('decoder.fc_decode.0.', 'decoder.fc_trunk.0.'),
                     ('decoder.fc_decode.2.', f'decoder.fc_heads.{main}.0.'),
                     ('decoder.decoder_cnn.', f'decoder.deconvs.{main}.')):
        if key.startswith(old):
            return new + key[len(old):]
    return key   # rnn, prior, post, uncertainty_head, cond_low/high: same names


def warm_start(model, run_path, config):
    """
    Initialize a :class:`MultiViewRSSME2C` from a trained single-camera run
    (``train.warm_start_path``: its ``config.yaml`` + ``model.pt``), so that at
    the first step it computes exactly what that run did.

    The run's encoder/decoder become the main view's; the GRU, prior and
    posterior are copied. Tensors that grew for the extra views keep the old
    weights in the main view's slots and zeros in the new ones: the posterior's
    first layer reads ``[e_main ‖ e_extra]``, so its extra-view columns start
    at zero and the extra cameras have no effect until training moves them
    (with ``cond_per_head`` the heads' condition columns likewise). The
    uncertainty head's single output is copied to every view. The extra
    views' CNNs, MLPs, heads and deconv stacks keep their random init.

    Needs the main view's embedding size (``vae.view_latent_sizes[0]``) to be
    the run's ``enc_latent_size``, and the settings in ``_WARM_START_SAME`` to match.
    """
    import yaml
    from pathlib import Path
    run = Path(run_path)
    if not run.is_absolute():
        run = Path(__file__).resolve().parents[2] / run
    if not (run / 'config.yaml').exists() or not (run / 'model.pt').exists():
        raise FileNotFoundError(f'train.warm_start_path: {run} needs config.yaml and model.pt '
                                f'(a finished single-camera run)')
    with open(run / 'config.yaml') as f:
        src_cfg = yaml.unsafe_load(f)   # run configs hold Paths
    if len((src_cfg.get('vae') or {}).get('views', ['main'])) != 1:
        raise ValueError(f'train.warm_start_path: {run} is a multi-camera run; warm starts come from '
                         f'single-camera runs (continue a multi-camera run with train.load_path)')
    diffs = [f'{block}.{key}: run {src!r}, config {dst!r}'
             for block, key, default in _WARM_START_SAME
             for src, dst in [((src_cfg.get(block) or {}).get(key, default),
                               (config.get(block) or {}).get(key, default))]
             if src != dst]
    if (config.get('vae') or {}).get('cond_normalize', False):
        # Only read when normalizing (the bounds are also in the checkpoint's buffers)
        diffs += [f'vae.{key}: run {src_cfg["vae"].get(key)!r}, config {config["vae"].get(key)!r}'
                  for key in ('cond_low', 'cond_high') if src_cfg['vae'].get(key) != config['vae'].get(key)]
    main = model.views[0]
    src_latent = src_cfg['vae']['enc_latent_size']
    if model.encoder.view_latent_sizes[main] != src_latent:
        diffs.append(f"main view embedding: run enc_latent_size {src_latent}, config view_latent_sizes "
                     f"gives {model.encoder.view_latent_sizes[main]} (set vae.view_latent_sizes: "
                     f"[{src_latent}, ...] and enc_latent_size to their sum)")
    if diffs:
        raise ValueError(f'train.warm_start_path: {run} does not match this config:\n  ' + '\n  '.join(diffs))

    src_state = torch.load(run / 'model.pt', map_location='cpu')
    dst_state = model.state_dict()
    copied, padded, repeated = [], [], []
    for key, src in src_state.items():
        new = _single_to_multi_key(key, main)
        if new not in dst_state:
            raise ValueError(f'train.warm_start_path: no place for {key} ({tuple(src.shape)}) in the '
                             f'multi-camera model')
        dst = dst_state[new]
        if src.shape == dst.shape:
            dst.copy_(src)
            copied.append(new)
        elif src.dim() == 2 and src.shape[0] == dst.shape[0] and src.shape[1] < dst.shape[1]:
            # More inputs (extra-view embeddings, or the condition at a head): old ones first, new at 0
            dst.zero_()
            dst[:, :src.shape[1]].copy_(src)
            padded.append(new)
        elif key.startswith('decoder.uncertainty_head.2.') and src.shape[0] == 1:
            dst.copy_(src.expand_as(dst))   # one log variance -> each view's
            repeated.append(new)
        else:
            raise ValueError(f'train.warm_start_path: {key} is {tuple(src.shape)} in the run but '
                             f'{new} is {tuple(dst.shape)} here')
    model.load_state_dict(dst_state)
    fresh = sorted({k.split('.')[2] for k in dst_state
                    if k.startswith(('encoder.cnns.', 'encoder.mlps.', 'decoder.fc_heads.', 'decoder.deconvs.'))
                    and k.split('.')[2] != main})
    print(f'[warm start] from {run}: {len(copied)} tensors copied, {len(padded)} padded with zero '
          f'columns for the new inputs ({", ".join(padded)}), {len(repeated)} repeated per view; '
          f'{"/".join(fresh)} encoder and decoder start from scratch')
