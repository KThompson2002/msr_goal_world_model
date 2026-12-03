"""
Dreamer-style filtering RSSM for the hardware pipeline (ported from branch ``claude-dreamer``, 2026-11-30/12-01).

Selected with ``trans.model: dreamer`` and ``loss.loss_type: dreamer``; :class:`src.model.rssm.RSSME2C` stays the
default, so older configs and checkpoints behave as before. DreamerV1/V2 (Hafner et al. 2020, 2021), Gaussian latents:

- encoder      e_t = Enc(o_t)                                    (ConvEncoder, one RGB frame)
- recurrence   h_t = GRUCell(h_{t-1}, ELU(W [z_{t-1}, a_{t-1}]))  (``img_in`` + ``cell``)
- prior        p(z_t | h_t)                                      (``img_out``)
- posterior    q(z_t | h_t, e_t)                                 (``obs_out``): the posterior sees the history h_t
- decoder      p(o_t | h_t, z_t)                                 (ConvDecoder on the feature [h_t, z_t])
- std          softplus(raw) + min_std; log-variances are returned so the KL helpers apply unchanged.

Differences from RSSME2C: training filters whole real sequences (h carried, reset at episode starts) instead of
3 + 4-frame windows; the posterior and decoder see h; DreamerV2 loss (unit-variance image log-likelihood summed over
pixels, KL balancing with ``kl_balance_mix`` on the prior side, per-step free nats, constant beta).

Robot state as an observation (``trans.proprio_obs_fields``, e.g. [1, 2] = EE y, z; fields of
:func:`src.utils.cond_state`): it is embedded by an MLP and concatenated to the image embedding, so the posterior is
q(z_t | h_t, e_img, e_s), and an MLP head reconstructs it from [h_t, z_t] (``decode_proprio``). The image decoder does
*not* see it. That is the point: the CVAE condition let the decoder draw the arm from the measured position, and the
latent collapsed (posterior std ~1, decoding with shuffled z unchanged). Here the robot state has to pass through
(h, z). It is normalised to [-1, 1] with ``trans.proprio_low`` / ``proprio_high`` (raw units, one per field).

History-free goal embedding (goals, reached tests, goal selection): ``goal_embed(o, s)`` is the posterior mean of the
frame at the initial state h_0 (one recurrence step from zeros with a zero action), i.e. what the model infers from
that frame alone. Every training sequence starts there, so the posterior is trained at h_0, and since h_0 is the same
for every frame the decoder can only tell frames apart through z. ``goal_head(h, z)`` reads a model state out into
that space; it is trained against ``goal_embed`` of the real frame from the posterior draw and from the one-step prior
mean, with detached inputs and target, so it does not shape the world model. The planner compares imagined steps with
goals through it.

Window-model entry points (``encode_posterior``, ``rssm_step``, ``sample_traj``) raise: callers written for RSSME2C
must be ported (src/dreamer_trainer.py).

Authors: Jared Berry, Ayush Gaggar (Dreamer port: Kyle Thompson)
"""
import torch
from torch import nn
from torch.nn import functional as F

from src.model.decoder import ConvDecoder
from src.model.encoder import ConvEncoder


def kl_diag_gaussian(mu_q, log_var_q, mu_p, log_var_p):
    """Analytic KL(q || p) of diagonal Gaussians, summed over the last dim."""
    return 0.5 * (log_var_p - log_var_q + (torch.exp(log_var_q) + (mu_q - mu_p) ** 2) / torch.exp(log_var_p)
                  - 1).sum(dim=-1)


class DreamerRSSM(nn.Module):
    """See the module docstring. A state is the pair ``(h [B, D], z [B, S])``."""
    is_dreamer = True
    # Attributes the window-model code reads; this model has no windows, no CVAE condition, no decoder uncertainty
    cond_size = 0
    proprio_size = 0
    output_uncertainty = False
    past_length = 1
    pred_length = 1

    def __init__(self, enc_latent_size, stochastic_size, deterministic_size, hidden_size, control_size, conv_params,
                 device, min_std=0.1, proprio_fields=None, proprio_low=None, proprio_high=None):
        super().__init__()
        self.proprio_fields = [int(i) for i in (proprio_fields or [])]
        self.proprio_obs = len(self.proprio_fields)
        self.device = device
        self.enc_latent_size = enc_latent_size
        self.stochastic_size = stochastic_size
        self.deterministic_size = deterministic_size
        self.hidden_size = hidden_size
        self.control_size = control_size
        self.min_std = min_std
        if conv_params['out_image_shape'][0] != 3:
            raise ValueError('the Dreamer model is single-camera RGB only (no vae.views)')
        self.encoder = ConvEncoder(enc_latent_size, 3, conv_params)
        feat = deterministic_size + stochastic_size
        self.decoder = ConvDecoder(feat, conv_params, self.encoder.out_dim_flat, self.encoder.out_shape)
        self.out_image_shape = self.decoder.out_image_shape
        self.img_in = nn.Sequential(nn.Linear(stochastic_size + control_size, hidden_size), nn.ELU())
        self.cell = nn.GRUCell(hidden_size, deterministic_size)
        self.img_out = nn.Sequential(nn.Linear(deterministic_size, hidden_size), nn.ELU(),
                                     nn.Linear(hidden_size, 2 * stochastic_size))
        self.embed_size = enc_latent_size + (hidden_size if self.proprio_obs else 0)
        if self.proprio_obs:
            if proprio_low is None or proprio_high is None:
                raise ValueError('trans.proprio_obs_fields needs trans.proprio_low and proprio_high')
            low = torch.as_tensor(proprio_low, dtype=torch.float32)
            high = torch.as_tensor(proprio_high, dtype=torch.float32)
            if low.shape != (self.proprio_obs,) or high.shape != (self.proprio_obs,) or not (high > low).all():
                raise ValueError(f'trans.proprio_low / proprio_high need {self.proprio_obs} values each '
                                 f'(one per proprio_obs_fields) with high > low')
            self.proprio_enc = nn.Sequential(nn.Linear(self.proprio_obs, hidden_size), nn.ELU(),
                                             nn.Linear(hidden_size, hidden_size), nn.ELU())
            self.proprio_dec = nn.Sequential(nn.Linear(feat, hidden_size), nn.ELU(),
                                             nn.Linear(hidden_size, hidden_size), nn.ELU(),
                                             nn.Linear(hidden_size, self.proprio_obs))
            self.register_buffer('proprio_low', low, persistent=False)
            self.register_buffer('proprio_high', high, persistent=False)
        self.obs_out = nn.Sequential(nn.Linear(deterministic_size + self.embed_size, hidden_size), nn.ELU(),
                                     nn.Linear(hidden_size, 2 * stochastic_size))
        self.goal_head = nn.Sequential(nn.Linear(feat, hidden_size), nn.ELU(),
                                       nn.Linear(hidden_size, hidden_size), nn.ELU(),
                                       nn.Linear(hidden_size, stochastic_size))

    # ---- distributions ------------------------------------------------------------------------------------------
    def _stats(self, raw):
        """Head output -> (mean, log-variance), std = softplus + min_std (DreamerV1)."""
        mu, s = raw.chunk(2, dim=-1)
        return mu, 2.0 * torch.log(F.softplus(s) + self.min_std)

    @staticmethod
    def _draw(mu, log_var, sample):
        return mu + torch.exp(0.5 * log_var) * torch.randn_like(mu) if sample else mu

    # ---- robot state --------------------------------------------------------------------------------------------
    def normalize_proprio(self, s):
        return 2.0 * (s - self.proprio_low) / (self.proprio_high - self.proprio_low) - 1.0

    def denormalize_proprio(self, s):
        return (s + 1.0) / 2.0 * (self.proprio_high - self.proprio_low) + self.proprio_low

    def decode_proprio(self, h, z, normalized=False):
        """Robot state reconstructed from the feature ``[h, z]``: raw units (or the normalised head output)."""
        s = self.proprio_dec(torch.cat([h, z], dim=-1))
        return s if normalized else self.denormalize_proprio(s)

    # ---- single steps -------------------------------------------------------------------------------------------
    def initial(self, batch_size):
        """Zero state before the first observation of an episode."""
        h = torch.zeros(batch_size, self.deterministic_size, device=self.device)
        z = torch.zeros(batch_size, self.stochastic_size, device=self.device)
        return h, z

    def encode(self, frames, proprio=None):
        """Embeddings of frames ``[..., 3, H, W]`` -> ``[..., embed_size]``. With robot state, ``proprio [..., P]``
        (raw units, the ``proprio_obs_fields`` of each frame) is embedded and concatenated; required then."""
        lead = frames.shape[:-3]
        e = self.encoder(frames.reshape(-1, *frames.shape[-3:]).to(self.device)).reshape(*lead, -1)
        if not self.proprio_obs:
            return e
        if proprio is None:
            raise ValueError('this Dreamer model takes the robot state as an observation (trans.proprio_obs_fields): '
                             'pass proprio with every frame it encodes')
        s = torch.as_tensor(proprio, dtype=torch.float32, device=e.device).reshape(*lead, self.proprio_obs)
        return torch.cat([e, self.proprio_enc(self.normalize_proprio(s))], dim=-1)

    def img_step(self, h, z, a, sample=True):
        """Prior step: ``h' = GRU(h, [z, a])``, ``p(z' | h')``. Returns ``(h', z', mu_p, log_var_p)``."""
        h = self.cell(self.img_in(torch.cat([z, a], dim=-1)), h)
        mu, log_var = self._stats(self.img_out(h))
        return h, self._draw(mu, log_var, sample), mu, log_var

    def posterior(self, h, embed):
        """``q(z | h, e)`` -> (mu, log_var)."""
        return self._stats(self.obs_out(torch.cat([h, embed], dim=-1)))

    def obs_step(self, h, z, a, embed, sample=True):
        """Filtering step: prior step to h', then the posterior at h' given the frame's embedding.
        Returns ``(h', z', (mu_q, log_var_q), (mu_p, log_var_p))``, z' drawn from (or the mean of) the posterior."""
        h, _, mu_p, lv_p = self.img_step(h, z, a, sample=False)
        mu_q, lv_q = self.posterior(h, embed)
        return h, self._draw(mu_q, lv_q, sample), (mu_q, lv_q), (mu_p, lv_p)

    def observe_first(self, frame, proprio=None, sample=False):
        """Filtered state after the first frame ``[B, 3, H, W]`` of an episode (zero state, zero action)."""
        B = frame.shape[0]
        h, z = self.initial(B)
        a = torch.zeros(B, self.control_size, device=self.device)
        return self.obs_step(h, z, a, self.encode(frame, proprio), sample=sample)

    def initial_h(self, batch_size):
        """h at the first step of an episode: one recurrence step from the zero state with a zero action."""
        h, z = self.initial(batch_size)
        a = torch.zeros(batch_size, self.control_size, device=self.device)
        return self.cell(self.img_in(torch.cat([z, a], dim=-1)), h)

    def decode(self, h, z):
        """Frame from the feature ``[h, z]``."""
        return self.decoder(torch.cat([h, z], dim=-1))

    # ---- history-free goal space --------------------------------------------------------------------------------
    def goal_embed_from_embed(self, embed):
        """Posterior mean at the initial state for encoder embeddings ``[N, E]`` (module docstring)."""
        mu, _ = self.posterior(self.initial_h(embed.shape[0]), embed)
        return mu

    def goal_embed(self, frames, proprio=None):
        """History-free embedding of frames ``[N, 3, H, W]`` (or one ``[3, H, W]``) -> ``[N, S]`` (or ``[S]``), with
        each frame's raw robot state ``proprio`` (``[N, P]`` or ``[P]``) for a model that takes it."""
        single = frames.dim() == 3
        frames = frames[None] if single else frames
        if proprio is not None and single:
            proprio = torch.as_tensor(proprio)[None]
        mu = self.goal_embed_from_embed(self.encode(frames, proprio))
        return mu[0] if single else mu

    def goal_embed_stats(self, frames, proprio=None):
        """(mean, log-variance) ``[N, S]`` of the initial-state posterior of frames ``[N, 3, H, W]``."""
        e = self.encode(frames, proprio)
        return self.posterior(self.initial_h(e.shape[0]), e)

    def goal_pred(self, h, z):
        """Readout of the goal embedding from a model state (trained against ``goal_embed`` of the real frame)."""
        return self.goal_head(torch.cat([h, z], dim=-1))

    # ---- sequences ----------------------------------------------------------------------------------------------
    def observe(self, frames, actions, is_first, proprio=None, sample=True):
        """Filter a batch of sequences.

        Args:
            frames: ``[B, T, 3, H, W]`` real frames in [0, 1].
            actions: ``[B, T, A]``; ``actions[:, t]`` led to ``frames[:, t]`` (zero at episode starts).
            is_first: ``[B, T]`` bool; True where an episode starts (state, latent and action reset to zero).
            proprio: ``[B, T, P]`` raw robot state of each frame (models with robot state only).
        Returns a dict of ``[B, T, ...]`` tensors: h, z (posterior draws), post_mu, post_log_var, prior_mu,
        prior_log_var, embed.
        """
        B, T = frames.shape[:2]
        embed = self.encode(frames, proprio)
        h, z = self.initial(B)
        out = {k: [] for k in ('h', 'z', 'post_mu', 'post_log_var', 'prior_mu', 'prior_log_var')}
        for t in range(T):
            keep = (~is_first[:, t]).float()[:, None]
            h, z, a = h * keep, z * keep, actions[:, t] * keep
            h, z, (mu_q, lv_q), (mu_p, lv_p) = self.obs_step(h, z, a, embed[:, t], sample=sample)
            for k, v in zip(out, (h, z, mu_q, lv_q, mu_p, lv_p)):
                out[k].append(v)
        out = {k: torch.stack(v, dim=1) for k, v in out.items()}
        out['embed'] = embed
        return out

    def imagine(self, h, z, actions, sample=True):
        """Roll the prior forward under ``actions [B, H, A]`` from state (h, z). Returns per-step ``[B, H, ...]``
        h, z, prior mean and log-variance."""
        hs, zs, mus, lvs = [], [], [], []
        for k in range(actions.shape[1]):
            h, z, mu, lv = self.img_step(h, z, actions[:, k], sample=sample)
            hs.append(h); zs.append(z); mus.append(mu); lvs.append(lv)
        return torch.stack(hs, 1), torch.stack(zs, 1), torch.stack(mus, 1), torch.stack(lvs, 1)

    def forward(self, frames, actions, is_first, proprio=None):
        """Training pass over sequences (``observe`` arguments). Adds the reconstruction (decoded from the posterior
        draw, as in Dreamer), the robot-state reconstruction and the goal-head prediction / target."""
        out = self.observe(frames, actions, is_first, proprio=proprio, sample=True)
        B, T = frames.shape[:2]
        flat = lambda x: x.reshape(B * T, *x.shape[2:])
        out['recon'] = self.decode(flat(out['h']), flat(out['z'])).reshape(B, T, *self.out_image_shape)
        if self.proprio_obs:   # normalised units on both sides
            out['proprio_recon'] = self.decode_proprio(out['h'], out['z'], normalized=True)
            out['proprio_obs'] = self.normalize_proprio(
                torch.as_tensor(proprio, dtype=torch.float32, device=out['h'].device))
        with torch.no_grad():
            out['goal_target'] = self.goal_embed_from_embed(flat(out['embed'])).reshape(B, T, -1)
        # Trained on both inputs it is used with: the filtered posterior draw, and the one-step prior mean
        out['goal_pred'] = self.goal_pred(out['h'].detach(), out['z'].detach())
        out['goal_pred_prior'] = self.goal_pred(out['h'].detach(), out['prior_mu'].detach())
        out['obs'] = frames.to(out['h'].device)
        return out

    # ---- window-model API: fail loudly --------------------------------------------------------------------------
    def _legacy(self, name):
        raise NotImplementedError(f'DreamerRSSM has no {name}(): this caller was written for the window model '
                                  f'(src/model/rssm.py); use observe / obs_step / img_step / goal_embed instead.')

    def encode_posterior(self, *a, **k):
        self._legacy('encode_posterior')

    def rssm_step(self, *a, **k):
        self._legacy('rssm_step')

    def sample_traj(self, *a, **k):
        self._legacy('sample_traj')


class DreamerLoss(nn.Module):
    """DreamerV2-style world-model loss over sequences (mean over batch and time):

        recon_scale * 0.5 * sum_pixels (o - o_hat)^2          (Gaussian, unit variance)
      + beta * [ mix * max(KL(sg(q) || p), free) + (1 - mix) * max(KL(q || sg(p)), free) ]
      + goal_scale * 0.5 * (||goal_pred(h, z_post) - sg(g(o))||^2 + ||goal_pred(h, mu_prior) - sg(g(o))||^2)
      + proprio_scale * 0.5 * sum_dims (s_norm - s_hat_norm)^2   (models with robot state)

    ``mix`` (``kl_balance_mix``, default 0.8) weights the term whose gradient trains the prior, as in DreamerV2.
    Free nats per step (DreamerV3's free bits); constant ``beta``.
    Config ``loss``: {loss_type: dreamer, beta: 1.0, free_nats: 1.0, kl_balance_mix: 0.8, recon_scale: 1.0,
    goal_scale: 1.0, proprio_scale: 1.0}.
    """
    def __init__(self, num_epochs, loss_params):
        super().__init__()
        self.beta = float(loss_params.get('beta', 1.0))
        self.free_nats = float(loss_params.get('free_nats', 1.0))
        self.mix = float(loss_params.get('kl_balance_mix', 0.8))
        self.recon_scale = float(loss_params.get('recon_scale', 1.0))
        self.goal_scale = float(loss_params.get('goal_scale', 1.0))
        self.proprio_scale = float(loss_params.get('proprio_scale', 1.0))
        if loss_params.get('kld_anneal_mode', 'const') != 'const':
            raise ValueError('loss_type dreamer uses a constant KL scale (kld_anneal_mode: const)')

    def forward(self, out, epoch=None):
        recon = 0.5 * ((out['recon'] - out['obs']) ** 2).sum(dim=(-3, -2, -1)).mean()
        q = (out['post_mu'], out['post_log_var'])
        p = (out['prior_mu'], out['prior_log_var'])
        sg = lambda d: (d[0].detach(), d[1].detach())
        kl_prior_side = kl_diag_gaussian(*sg(q), *p)       # trains the prior
        kl_post_side = kl_diag_gaussian(*q, *sg(p))        # trains the posterior
        kl = (self.mix * torch.clamp(kl_prior_side, min=self.free_nats).mean()
              + (1 - self.mix) * torch.clamp(kl_post_side, min=self.free_nats).mean())
        goal = 0.5 * (((out['goal_pred'] - out['goal_target']) ** 2).sum(-1).mean()
                      + ((out['goal_pred_prior'] - out['goal_target']) ** 2).sum(-1).mean())
        loss = self.recon_scale * recon + self.beta * kl + self.goal_scale * goal
        terms = {r"$x$ Reconstruction Loss": (self.recon_scale * recon).item(), "KLD": (self.beta * kl).item(),
                 "KL nats": kl_prior_side.mean().item(), "Goal head loss": (self.goal_scale * goal).item()}
        if 'proprio_recon' in out:
            prop = 0.5 * ((out['proprio_recon'] - out['proprio_obs']) ** 2).sum(-1).mean()
            loss = loss + self.proprio_scale * prop
            terms['Proprio loss'] = (self.proprio_scale * prop).item()
        return loss, terms
