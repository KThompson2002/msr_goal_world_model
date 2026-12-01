"""
RSSM world model used by data4wm.

Architecture (see ``.cursor/prompts/network_architecture.png`` and Eq. (1) in
the paper):

- ``encoder`` -- CNN that maps each frame to a flat embedding.
- ``rnn``     -- GRU that carries the deterministic belief ``h_t``.
- ``prior``   -- dynamics head p(z_t | h_t); produces (mu, log_var).
- ``post``    -- representation head q(z_t | encoder(o_t)); produces (mu, log_var).
- ``decoder`` -- CNN that maps z_t back to pixel space, optionally with per-pixel uncertainty.

With ``cond_size > 0`` the model is a conditional VAE on the measured
end-effector position: each observed frame's position is concatenated into the
encoder, and the last observed one is held over the imagined horizon as an
extra GRU input (next to the action) and decoder input.

Authors: Jared Berry, Ayush Gaggar
"""
import torch
from torch import nn

from src.model.encoder import ConvEncoder
from src.model.decoder import ConvDecoder, ScalarUncertaintyConvDecoder


class RSSME2C(nn.Module):
    """
    RSSM-style E2C model with a convolutional encoder/decoder.

    Args:
        enc_latent_size: Latent dimension of encoder.
        stochastic_size: Stochastic state latent dimension (``z_t``).
        deterministic_size: Deterministic state latent dimension (``h_t``).
        control_size: Dimension of control vector.
        past_length: Length of training observation history fed into the encoder.
        pred_length: Prediction horizon length rolled out in ``forward``.
        conv_params: Dict of CNN params for encoder/decoder (see ``vae`` section
            of the yaml configs).
        device: Torch device object.
        output_uncertainty: If True, use the scalar-uncertainty decoder head.
        cond_size: CVAE condition dimension (measured EE position fields);
            0 for the unconditional model. The condition of each observed frame
            goes into the encoder; the last observed one, ``c_t``, is held for
            every imagined step (GRU input, decoder, re-encoding).
        cond_normalize: If True, map the condition from ``[cond_low, cond_high]``
            to [-1, 1] before use; otherwise use the raw coordinates (m).
        cond_low, cond_high: Per-field bounds for ``cond_normalize``.

    Every method taking a condition expects raw coordinates; normalization
    (if any) happens in :meth:`_cond`.
    """
    def __init__(self, enc_latent_size, stochastic_size, deterministic_size,
                 control_size, past_length, pred_length, conv_params, device, output_uncertainty=False,
                 cond_size=0, cond_normalize=False, cond_low=None, cond_high=None):
        super().__init__()
        self.device = device
        self.output_uncertainty = output_uncertainty
        self.cond_size = cond_size
        self.cond_normalize = bool(cond_size and cond_normalize)
        if self.cond_normalize:
            if cond_low is None or cond_high is None:
                raise ValueError('cond_normalize needs cond_low and cond_high')
            # Buffers so the checkpoint carries the normalization
            self.register_buffer('cond_low', torch.tensor(cond_low, dtype=torch.float32))
            self.register_buffer('cond_high', torch.tensor(cond_high, dtype=torch.float32))

        self.enc_latent_size = enc_latent_size
        self.stochastic_size = stochastic_size
        self.deterministic_size = deterministic_size
        self.control_size = control_size
        self.past_length = past_length
        self.pred_length = pred_length

        # How the posterior/prior variance heads are bounded (``_bound_log_var``):
        #   'none'     -- raw head output (original behaviour; only ``reparameterize`` clamps std).
        #   'clamp'    -- hard clamp to [log_var_min, log_var_max]. Zero gradient outside the
        #                 range, so a variance that falls below the floor stays there.
        #   'softplus' -- PlaNet/Dreamer-style soft floor: std = softplus(raw) + min_std.
        self.var_floor = conv_params.get('var_floor', 'none')
        if self.var_floor not in ('none', 'clamp', 'softplus'):
            raise ValueError(f"vae.var_floor must be none | clamp | softplus, got {self.var_floor!r}")
        self.min_std = conv_params.get('min_std', 0.1)
        self.log_var_min = conv_params.get('log_var_min', -6.0)
        self.log_var_max = conv_params.get('log_var_max', 2.0)

        self.dummy_u = torch.zeros((1, self.control_size)).to(self.device)

        # Encoder / decoder. ``in_image_shape[0]`` stacks ``past_length`` RGB
        # frames along the channel axis; divide out the factor of 3 here.
        in_channels = conv_params['in_image_shape'][0] // 3
        self.encoder = ConvEncoder(enc_latent_size, in_channels, conv_params, cond_size)
        if self.output_uncertainty:
            self.decoder = ScalarUncertaintyConvDecoder(
                stochastic_size, conv_params, self.encoder.out_dim_flat, self.encoder.out_shape, cond_size
            )
        else:
            self.decoder = ConvDecoder(
                stochastic_size, conv_params, self.encoder.out_dim_flat, self.encoder.out_shape, cond_size
            )
        self.out_image_shape = self.decoder.out_image_shape

        # Dreamer-style RSSM dynamics; the condition rides along with the action
        self.num_layers = 2
        self.rnn = nn.GRU(
            self.stochastic_size + self.control_size + self.cond_size,
            self.deterministic_size,
            num_layers=self.num_layers,
            batch_first=True,
        )
        self.prior = nn.Sequential(                     # Transition model p(z_t | h_t)
            nn.Linear(self.deterministic_size, 200),
            nn.ReLU(),
            nn.Linear(200, 2 * self.stochastic_size),
        )
        self.post = nn.Sequential(                      # Representation model q(z_t | enc)
            nn.Linear(self.enc_latent_size, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 2 * self.stochastic_size),
        )

    def _bound_log_var(self, log_var):
        """Map a variance head's raw output to the log-variance used everywhere (``var_floor``)."""
        if self.var_floor == 'softplus':
            return 2.0 * torch.log(nn.functional.softplus(log_var) + self.min_std)
        if self.var_floor == 'clamp':
            return torch.clamp(log_var, min=self.log_var_min, max=self.log_var_max)
        return log_var

    def reparameterize(self, mu, log_var):
        """Standard VAE reparameterization trick with std clamped for stability."""
        std = torch.exp(0.5 * log_var)
        std = torch.clamp(std, min=1e-5, max=1e5)
        eps = torch.randn_like(std)
        return mu + eps * std

    def _cond(self, c):
        """Model-space condition: None when unconditional, else ``c`` (raw
        coordinates) normalized to [-1, 1] if ``cond_normalize``."""
        if not self.cond_size:
            return None
        if c is None:
            raise ValueError('Conditional model needs the condition (measured EE position)')
        if self.cond_normalize:
            return 2.0 * (c - self.cond_low) / (self.cond_high - self.cond_low) - 1.0
        return c

    def decode(self, z, c=None):
        """``self.decoder(z)`` conditioned on raw ``c`` ``[B, cond_size]``; same return as the decoder."""
        return self.decoder(z, self._cond(c))

    def rssm_step(self, h, z, u, c=None):
        """
        Single RSSM step.

        Args:
            h: Deterministic state ``[num_layers, B, deterministic_size]``.
            z: Stochastic latent ``[B, T, stochastic_size]`` (T is typically 1).
            u: Control input ``[B, control_size]``.
            c: Held condition ``c_t`` ``[B, cond_size]`` (conditional model only).

        Returns:
            Tuple ``(h_next, z_next, mu, log_var)``.
        """
        u = u.unsqueeze(1).repeat(1, z.size(1), 1)
        rnn_input = [z, u]
        if self.cond_size:
            rnn_input.append(self._cond(c).unsqueeze(1).repeat(1, z.size(1), 1))
        _, h_next = self.rnn(torch.cat(rnn_input, dim=-1), h)

        stats = self.prior(h_next[-1])
        mu, log_var = stats.chunk(2, dim=-1)
        log_var = self._bound_log_var(log_var)
        z_next = self.reparameterize(mu, log_var)
        return h_next, z_next, mu, log_var

    def encode_posterior(self, obs, actions=None, cond=None):
        """Encode a sequence of observations ``[B, T, C, H, W]`` into the
        posterior ``q(z_t | o_{1:t})`` at each time step.

        ``cond`` ``[B, T, cond_size]`` is each frame's condition (conditional
        model only). Returns stacked ``(mus, log_vars, zs)`` each of shape
        ``[B, T, ...]``. ``actions`` is currently unused -- kept for future
        extensions where the posterior may condition on past actions.
        """
        T = obs.shape[1]
        mus, log_vars, zs = [], [], []
        cond = self._cond(cond)

        for t in range(T):
            x = obs[:, t]
            enc = self.encoder(x, None if cond is None else cond[:, t])
            stats = self.post(enc)
            mu, log_var = stats.chunk(2, dim=-1)
            log_var = self._bound_log_var(log_var)
            z = self.reparameterize(mu, log_var)
            mus.append(mu)
            log_vars.append(log_var)
            zs.append(z)
        return (
            torch.stack(mus, dim=1),
            torch.stack(log_vars, dim=1),
            torch.stack(zs, dim=1),
        )

    def forward(self, x, x_next, u, c=None):
        """Roll out posterior + prior over ``pred_length`` steps.

        Args:
            x: Past-context frames ``[B, past_length, C, H, W]``.
            x_next: Future frames ``[B, pred_length, C, H, W]`` (only shape[1]
                is used; RSSM is trained on its own imagined rollouts).
            u: Full action sequence ``[B, past_length + pred_length, A]``.
            c: Measured condition of the past-context frames
                ``[B, past_length, cond_size]`` (conditional model only). The
                last one is held for every imagined step.

        Returns dict with reconstruction, open-loop predictions, and the
        prior/posterior means and log-vars used by :class:`RSSMLoss`.
        """
        mus, log_vars, zs = self.encode_posterior(x, u[:, :x.size(1)], cond=c)
        h = torch.zeros(self.num_layers, x.size(0), self.deterministic_size, device=self.device)
        z = zs[:, -1]
        c_t = c[:, -1] if self.cond_size else None
        cond_window = c

        if self.output_uncertainty:
            x_recon, x_recon_uncertainty = self.decode(zs[:, -1], c_t)
        else:
            x_recon = self.decode(zs[:, -1], c_t)

        mu_priors, log_var_priors = [], []
        mu_posts, log_var_posts = [], []
        x_preds = []
        if self.output_uncertainty:
            x_pred_uncerts = []

        window = x
        for t in range(x_next.size(1)):
            h, z_prior, mu_p, log_var_p = self.rssm_step(h, z.unsqueeze(1), u[:, t], c_t)
            mu_priors.append(mu_p)
            log_var_priors.append(log_var_p)

            if self.output_uncertainty:
                x_pred, x_pred_uncert = self.decode(z_prior, c_t)
                x_pred_uncerts.append(x_pred_uncert)
            else:
                x_pred = self.decode(z_prior, c_t)
            x_preds.append(x_pred)

            if self.past_length > 1:
                window_frames = window[:, 1:]
                window = torch.cat([window_frames, x_pred.unsqueeze(1).detach()], dim=1)
            else:
                window = x_pred.detach()
            if self.cond_size:
                # Imagined frames have no measurement: they carry the held c_t
                cond_window = torch.cat([cond_window[:, 1:], c_t.unsqueeze(1)], dim=1)
            mu_q, log_var_q, zs = self.encode_posterior(window, cond=cond_window)

            mu_posts.append(mu_q[:, -1])
            log_var_posts.append(log_var_q[:, -1])
            z = zs[:, -1] # sometimes you get better results by commenting this out

        outputs = {
            "x_recon": x_recon,
            "x_pred": torch.stack(x_preds, dim=1),
            "mu_posts": torch.stack(mu_posts, dim=1),
            "log_var_posts": torch.stack(log_var_posts, dim=1),
            "mu_priors": torch.stack(mu_priors, dim=1),
            "log_var_priors": torch.stack(log_var_priors, dim=1),
        }

        if self.output_uncertainty:
            outputs["x_recon_uncertainty"] = x_recon_uncertainty
            outputs["x_pred_uncertainty"] = torch.stack(x_pred_uncerts, dim=1)

        return outputs

    def sample_traj(self, x0, u_seq, c0=None):
        """Open-loop rollout starting from a single initial observation.

        Args:
            x0: Initial image ``[C, H, W]`` or ``[B, C, H, W]``.
            u_seq: Action sequence ``[T, A]``.
            c0: Measured condition of ``x0``, ``[cond_size]`` or
                ``[B, cond_size]`` (conditional model only); held for the
                whole rollout.

        Returns:
            Decoded frames ``[T+1, H, W, C]`` (starting with the decoded
            reconstruction of ``x0``).
        """
        self.eval()
        with torch.no_grad():
            if x0.dim() == 3:
                x0 = x0.unsqueeze(0)

            batch_size = x0.size(0)
            seq_len = u_seq.size(0)
            if c0 is not None:
                c0 = c0.to(self.device).reshape(-1, self.cond_size).expand(batch_size, -1)

            h = torch.zeros(self.num_layers, batch_size, self.deterministic_size, device=self.device)
            enc = self.encoder(x0.to(self.device), self._cond(c0))
            stats = self.post(enc)
            mu, log_var = stats.chunk(2, dim=-1)
            log_var = self._bound_log_var(log_var)
            z = self.reparameterize(mu, log_var)

            frames = []
            if self.output_uncertainty:
                x_dec, _ = self.decode(z, c0)
            else:
                x_dec = self.decode(z, c0)
            frames.append(x_dec)

            for t in range(seq_len):
                u_t = u_seq[t].unsqueeze(0).to(self.device)
                h, z, _, _ = self.rssm_step(h, z.unsqueeze(1), u_t, c0)
                if self.output_uncertainty:
                    x_dec, _ = self.decode(z, c0)
                else:
                    x_dec = self.decode(z, c0)
                frames.append(x_dec)

            frames = torch.cat(frames, dim=0)
            frames = frames.permute(0, 2, 3, 1).cpu()
            return frames

    def sample(self, x, u, c=None):
        """Single-step prediction.

        Encodes the current window ``x``, steps the prior once with ``u``,
        and decodes both the reconstruction of the current frame and the
        predicted next frame. ``c`` ``[B, T, cond_size]`` is the window's
        measured condition (conditional model only).
        """
        self.eval()
        with torch.no_grad():
            sample_return = {}

            mu, log_var, z = self.encode_posterior(x, cond=c)
            h = torch.zeros(self.num_layers, mu.shape[0], self.deterministic_size, device=self.device)
            c_t = c[:, -1] if self.cond_size else None

            h_next, z_pred, mu_pred, log_var_pred = self.rssm_step(h, z, u, c_t)

            if self.output_uncertainty:
                x_recon, x_recon_uncertainty = self.decode(z, c_t)
                x_pred, x_pred_recon_uncertainty = self.decode(z_pred, c_t)
                sample_return['x_recon_uncertainty'] = x_recon_uncertainty
                sample_return['x_pred_recon_uncertainty'] = x_pred_recon_uncertainty
            else:
                x_recon = self.decode(z, c_t)
                x_pred = self.decode(z_pred, c_t)

            sample_return['x_recon'] = x_recon
            sample_return['x_pred'] = x_pred
            sample_return['mu'] = mu
            sample_return['log_var'] = log_var
            sample_return['h_next'] = h_next
            sample_return['mu_pred'] = mu_pred
            sample_return['log_var_pred'] = log_var_pred
            sample_return['z_pred'] = z_pred

            return x_recon.squeeze(0), x_pred.squeeze(0)
