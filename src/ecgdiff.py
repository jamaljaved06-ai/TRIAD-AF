"""Conditional denoising diffusion for twelve-lead electrocardiograms.

Written for the study "Automated detection of cardiovascular disease using electrocardiogram
signals: a six-label formulation of PTB-XL with atrial fibrillation as an explicit target"
(Ahmed Jamal, MS Artificial Intelligence, Bahria University, Islamabad).

The model generates a twelve-lead, ten-second recording sampled at 100 Hz, conditioned on the
six-label diagnostic vector [NORM, MI, STTC, CD, HYP, AFIB], so that atrial fibrillation can be
requested together with its co-occurring findings rather than in isolation.

Published components this implementation builds on, all of which are cited in the thesis:

* the denoising diffusion probabilistic model formulation
  Ho, Jain and Abbeel, "Denoising Diffusion Probabilistic Models", NeurIPS 2020
* the cosine variance schedule
  Nichol and Dhariwal, "Improved Denoising Diffusion Probabilistic Models", ICML 2021
* classifier-free guidance
  Ho and Salimans, "Classifier-Free Diffusion Guidance", NeurIPS 2021 workshop / arXiv 2207.12598
* deterministic accelerated sampling
  Song, Meng and Ermon, "Denoising Diffusion Implicit Models", ICLR 2021
* the residual U-Net backbone with group normalisation and self-attention
  Ronneberger et al. 2015; Wu and He 2018; Vaswani et al. 2017

What is specific to this work: the adaptation to twelve correlated leads of a ten-second
recording, the receptive field and attention placement chosen for that geometry, conditioning on
the full six-label vector, and the deliberate sizing of the network for a single mid-range GPU so
that training cost can be measured and reported rather than assumed away.

No claim is made to a novel diffusion algorithm or a novel architecture.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LEAD_NAMES = ['I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']


# --------------------------------------------------------------------------- building blocks

def timestep_embedding(t, dim, max_period=10000):
    """Sinusoidal embedding of a diffusion timestep, as in Vaswani et al. and Ho et al."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32) / half)
    freqs = freqs.to(t.device)
    args = t.float()[:, None] * freqs[None]
    out = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        out = torch.cat([out, torch.zeros_like(out[:, :1])], dim=-1)
    return out


class ResBlock1d(nn.Module):
    """Residual block with the conditioning vector injected as a per-channel scale and shift.

    Scale-and-shift conditioning (FiLM) is used rather than a plain additive bias because it lets
    the label vector modulate the gain of each feature map, which matters here: the difference
    between sinus rhythm and atrial fibrillation is largely a change in the relative prominence of
    the P wave and in beat timing, not a constant offset.
    """

    def __init__(self, c_in, c_out, emb_dim, dropout=0.0, groups=8):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, c_in), c_in)
        self.conv1 = nn.Conv1d(c_in, c_out, 5, padding=2)
        self.emb = nn.Linear(emb_dim, c_out * 2)
        self.norm2 = nn.GroupNorm(min(groups, c_out), c_out)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(c_out, c_out, 5, padding=2)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(F.silu(emb))[:, :, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(self.drop(F.silu(h)))
        return h + self.skip(x)


class Attention1d(nn.Module):
    """Multi-head self-attention along the time axis.

    Placed only at the coarse resolutions. Atrial fibrillation is defined by the relationship
    between beats spread across the whole ten seconds, which a stack of local convolutions
    propagates only slowly; attention gives the network a direct path between distant beats.
    """

    def __init__(self, channels, heads=4, groups=8):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(min(groups, channels), channels)
        self.qkv = nn.Conv1d(channels, channels * 3, 1)
        self.out = nn.Conv1d(channels, channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        b, c, l = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, l).unbind(1)
        q, k, v = (t.permute(0, 1, 3, 2) for t in (q, k, v))          # b, heads, l, dim
        h = F.scaled_dot_product_attention(q, k, v)
        h = h.permute(0, 1, 3, 2).reshape(b, c, l)
        return x + self.out(h)


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.op = nn.Conv1d(channels, channels, 4, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode='nearest'))


# --------------------------------------------------------------------------------- the network

class ECGUNet(nn.Module):
    """Conditional U-Net that predicts the noise added to a twelve-lead recording.

    Input and output are (batch, 12, 1000). With four levels the time axis is reduced
    1000 -> 500 -> 250 -> 125, so the coarsest feature map still holds about eight samples per
    cardiac cycle at a typical heart rate, which is enough to represent beat timing.
    """

    def __init__(self, n_leads=12, n_labels=6, base=64, mults=(1, 2, 4, 8),
                 blocks_per_level=2, attn_levels=(2, 3), heads=4, dropout=0.0, groups=8):
        super().__init__()
        emb_dim = base * 4
        self.emb_dim = emb_dim
        self.n_labels = n_labels

        self.time_mlp = nn.Sequential(nn.Linear(base, emb_dim), nn.SiLU(),
                                      nn.Linear(emb_dim, emb_dim))
        self.base = base
        # the all-zero label vector is used as the unconditional token; it never occurs in the
        # data, because every retained recording carries at least one of the six labels
        self.label_mlp = nn.Sequential(nn.Linear(n_labels, emb_dim), nn.SiLU(),
                                       nn.Linear(emb_dim, emb_dim))

        self.stem = nn.Conv1d(n_leads, base, 7, padding=3)

        self.down, self.down_attn, self.downsamplers = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        chans = [base]
        c = base
        for level, mult in enumerate(mults):
            c_out = base * mult
            for _ in range(blocks_per_level):
                self.down.append(ResBlock1d(c, c_out, emb_dim, dropout, groups))
                self.down_attn.append(Attention1d(c_out, heads, groups)
                                      if level in attn_levels else nn.Identity())
                c = c_out
                chans.append(c)
            if level < len(mults) - 1:
                self.downsamplers.append(Downsample(c))
                chans.append(c)
            else:
                self.downsamplers.append(nn.Identity())

        self.mid1 = ResBlock1d(c, c, emb_dim, dropout, groups)
        self.mid_attn = Attention1d(c, heads, groups)
        self.mid2 = ResBlock1d(c, c, emb_dim, dropout, groups)

        self.up, self.up_attn, self.upsamplers = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for level, mult in reversed(list(enumerate(mults))):
            c_out = base * mult
            for _ in range(blocks_per_level + 1):
                self.up.append(ResBlock1d(c + chans.pop(), c_out, emb_dim, dropout, groups))
                self.up_attn.append(Attention1d(c_out, heads, groups)
                                    if level in attn_levels else nn.Identity())
                c = c_out
            self.upsamplers.append(Upsample(c) if level > 0 else nn.Identity())

        self.out_norm = nn.GroupNorm(min(groups, c), c)
        self.out_conv = nn.Conv1d(c, n_leads, 7, padding=3)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

        self.blocks_per_level = blocks_per_level
        self.n_levels = len(mults)

    def forward(self, x, t, y):
        emb = self.time_mlp(timestep_embedding(t, self.base)) + self.label_mlp(y)

        h = self.stem(x)
        skips = [h]
        i = 0
        for level in range(self.n_levels):
            for _ in range(self.blocks_per_level):
                h = self.down_attn[i](self.down[i](h, emb))
                skips.append(h)
                i += 1
            if level < self.n_levels - 1:
                h = self.downsamplers[level](h)
                skips.append(h)

        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)

        j = 0
        for level in range(self.n_levels):
            for _ in range(self.blocks_per_level + 1):
                h = torch.cat([h, skips.pop()], dim=1)
                h = self.up_attn[j](self.up[j](h, emb))
                j += 1
            h = self.upsamplers[level](h)

        return self.out_conv(F.silu(self.out_norm(h)))


# ------------------------------------------------------------------------------ the diffusion

def cosine_betas(timesteps, s=0.008):
    """Cosine schedule of Nichol and Dhariwal, ICML 2021, equation 17."""
    steps = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
    alphas_bar = torch.cos((steps + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_bar = alphas_bar / alphas_bar[0]
    betas = 1 - alphas_bar[1:] / alphas_bar[:-1]
    return betas.clamp(1e-8, 0.999).float()


class Diffusion:
    """Forward noising process and deterministic DDIM reverse process."""

    def __init__(self, timesteps=1000, device='cpu'):
        self.T = timesteps
        betas = cosine_betas(timesteps).to(device)
        self.betas = betas
        self.alphas_bar = torch.cumprod(1.0 - betas, dim=0)
        self.sqrt_ab = self.alphas_bar.sqrt()
        self.sqrt_1mab = (1.0 - self.alphas_bar).sqrt()
        self.device = device

    def q_sample(self, x0, t, noise):
        return self.sqrt_ab[t][:, None, None] * x0 + self.sqrt_1mab[t][:, None, None] * noise

    def loss(self, model, x0, y, label_dropout=0.1):
        b = x0.shape[0]
        t = torch.randint(0, self.T, (b,), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        if label_dropout > 0:
            keep = (torch.rand(b, 1, device=x0.device) >= label_dropout).float()
            y = y * keep                       # dropped rows become the all-zero null token
        return F.mse_loss(model(xt, t, y), noise)

    @torch.no_grad()
    def ddim_sample(self, model, y, steps=200, guidance=1.0, shape=(12, 1000),
                    clip_val=4.0, progress=None):
        """Deterministic sampling with classifier-free guidance.

        guidance = 1.0 is the plain conditional model. Values above 1 trade diversity for
        stronger adherence to the requested label vector.
        """
        b = y.shape[0]
        x = torch.randn(b, *shape, device=y.device)
        ts = torch.linspace(self.T - 1, 0, steps).long().to(y.device)
        null = torch.zeros_like(y)

        for i, t in enumerate(ts):
            tb = t.repeat(b)
            if guidance == 1.0:
                eps = model(x, tb, y)
            else:
                eps_c = model(x, tb, y)
                eps_u = model(x, tb, null)
                eps = eps_u + guidance * (eps_c - eps_u)

            ab_t = self.alphas_bar[t]
            x0 = (x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()
            x0 = x0.clamp(-clip_val, clip_val)   # bound taken from the scaled training data
            if i < len(ts) - 1:
                ab_prev = self.alphas_bar[ts[i + 1]]
                x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
            else:
                x = x0
            if progress is not None:
                progress(i + 1, len(ts))
        return x


# ------------------------------------------------------------------------------------ helpers

class EMA:
    """Exponential moving average of the weights.

    Diffusion samples are drawn from the averaged weights, not the live ones. Without this the
    generated signals are visibly noisier; it is standard practice and not optional.
    """

    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(), alpha=1 - self.decay)
            else:
                self.shadow[k] = v.detach().clone()

    def copy_to(self, model):
        target = model.state_dict()
        missing = set(target) ^ set(self.shadow)
        assert not missing, f'averaged weights do not match the model: {sorted(missing)[:5]}'
        model.load_state_dict({k: self.shadow[k].to(dtype=target[k].dtype) for k in target})


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def count_flops(model, shape=(1, 12, 1000), n_labels=6, device='cpu'):
    """Multiply-accumulate count for one forward pass, counted as two operations each.

    Implemented by hooks over the layer types that dominate this network rather than by an
    external package, so that the number reported in the thesis is one we can account for.
    """
    total = [0]
    handles = []

    def conv_hook(m, inp, out):
        total[0] += 2 * m.in_channels * m.out_channels * m.kernel_size[0] * out.shape[-1] // m.groups

    def linear_hook(m, inp, out):
        total[0] += 2 * m.in_features * m.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv1d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(*shape, device=device),
              torch.zeros(shape[0], dtype=torch.long, device=device),
              torch.zeros(shape[0], n_labels, device=device))
    for h in handles:
        h.remove()
    if was_training:
        model.train()
    return total[0]
