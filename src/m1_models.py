"""Model definitions for step 1 of the locked plan: L5G-Net, BLF-Net and the benchmark-width xresnet1d101.

Everything the source papers specify is implemented as specified. Everything they leave unspecified is a
named constant in ASSUMED below, so that the thesis can list our assumptions exactly.

Sources
  L5G-Net  Yang T. et al., Electronics 14(16):3211, 2025. Table 2 (baseline layers), Table 3 (groups),
           Section 3.5 (1x1 intra-group convolution at the input, concatenation after a block),
           Table 7 (best fusion point: after block 2), Section 4.1 (recipe).
  BLF-Net  Jing J. et al., J. Healthc. Eng. 2023:1755121. Section 3 (segmentation, beat CNN, BiGRU,
           beat attention), Section 4.4 and 4.5 (recipe and tensor shapes), Table 6 (569,373 parameters).
  xresnet1d101 (benchmark width)  Strodthoff N. et al., IEEE JBHI 25(5):1519-1528, 2021, code
           helme/ecg_ptbxl_benchmarking, models/xresnet1d.py: block_szs = [64, 64, 64, 64], expansion 4.
"""

import torch
import torch.nn as nn

LEADS = ['I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

ASSUMED = {
    # L5G-Net: per-branch widths are not published. For their three-branch model the authors scaled
    # each branch to (baseline width / number of branches); the same rule is used here, rounded up.
    'l5g_branch_widths': (8, 16),
    'l5g_fusion_after_block': 2,
    # BLF-Net: back-calculated from the reported 569,373 parameters (fit within 0.02 per cent, not unique)
    'blf_gru_hidden': 32,
    'blf_attention_dim': 128,
    'blf_head_hidden': 64,
    'blf_dropout': 0.2,               # "dropout follows every two convolution layers"; rate not given
    'blf_max_beats': 20,              # from the published tensor shape (256, 20, 12, 80)
    'blf_before_r': 25, 'blf_after_r': 55,
}

L5G_GROUPS = [['V1', 'V2'], ['V3', 'V4'], ['V5', 'V6', 'I', 'AVL'], ['II', 'III', 'AVF'], ['AVR']]
L5G_WIDTHS = (36, 72, 144, 216, 288)


def cbr(c_in, c_out, k):
    return nn.Sequential(nn.Conv1d(c_in, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out), nn.ReLU(inplace=True))


def l5g_block(c_in, c_out, first_kernel=3):
    return nn.Sequential(cbr(c_in, c_out, first_kernel), cbr(c_out, c_out, 3), nn.MaxPool1d(2))


class L5GNet(nn.Module):
    """Five lead-group branches up to the fusion block, then the published baseline trunk and head."""

    def __init__(self, n_classes, branch_widths=None, fuse_after=None):
        super().__init__()
        branch_widths = branch_widths or ASSUMED['l5g_branch_widths']
        fuse_after = fuse_after or ASSUMED['l5g_fusion_after_block']
        assert len(branch_widths) == fuse_after
        self.groups = [[LEADS.index(l) for l in g] for g in L5G_GROUPS]
        branches = []
        for g in self.groups:
            layers = [cbr(len(g), branch_widths[0], 1)]                  # intra-group 1x1 fusion
            c = branch_widths[0]
            for b, w in enumerate(branch_widths):
                layers.append(l5g_block(c, w, first_kernel=5 if b == 0 else 3))
                c = w
            branches.append(nn.Sequential(*layers))
        self.branches = nn.ModuleList(branches)
        c = branch_widths[-1] * len(self.groups)
        trunk = []
        for w in L5G_WIDTHS[fuse_after:]:
            trunk.append(l5g_block(c, w)); c = w
        trunk += [cbr(c, c, 3), cbr(c, c, 3)]                             # two fusion layers (Table 2)
        self.trunk = nn.Sequential(*trunk)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1),
                                  nn.Conv1d(c, 72, 1), nn.BatchNorm1d(72), nn.ReLU(inplace=True),
                                  nn.Conv1d(72, n_classes, 1), nn.BatchNorm1d(n_classes))  # BN before sigmoid, as published

    def forward(self, x):                                                # x: (batch, 12, 1000)
        feats = [br(x[:, g, :]) for br, g in zip(self.branches, self.groups)]
        return self.head(self.trunk(torch.cat(feats, dim=1))).flatten(1)


class L5GBaseline(nn.Module):
    """The published 12-lead baseline of Table 2, used only to verify the layer table is implemented right."""

    def __init__(self, n_classes, n_leads=12):
        super().__init__()
        layers, c = [], n_leads
        for b, w in enumerate(L5G_WIDTHS):
            layers.append(l5g_block(c, w, first_kernel=5 if b == 0 else 3)); c = w
        layers += [cbr(c, c, 3), cbr(c, c, 3)]
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Conv1d(c, 72, 1), nn.BatchNorm1d(72),
                                  nn.ReLU(inplace=True), nn.Conv1d(72, n_classes, 1), nn.BatchNorm1d(n_classes))

    def forward(self, x):
        return self.head(self.body(x)).flatten(1)


class BLFNet(nn.Module):
    """Beat CNN, BiGRU and Linear per beat, hierarchical attention over beats with masking, two-layer head."""

    def __init__(self, n_classes, n_leads=12):
        super().__init__()
        p = ASSUMED['blf_dropout']

        def conv(ci, co, s):
            return [nn.Conv1d(ci, co, 3, stride=s, padding=1), nn.BatchNorm1d(co), nn.ReLU(inplace=True)]
        self.cnn = nn.Sequential(*conv(n_leads, 64, 1), *conv(64, 64, 2), nn.Dropout(p),
                                 *conv(64, 128, 1), *conv(128, 128, 2), nn.Dropout(p),
                                 *conv(128, 256, 1), *conv(256, 256, 2), nn.Dropout(p))
        h = ASSUMED['blf_gru_hidden']
        self.gru = nn.GRU(256, h, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(2 * h, 64)
        self.steps = (ASSUMED['blf_before_r'] + ASSUMED['blf_after_r'] + 7) // 8      # 80 -> 10
        feat = 64 * self.steps
        d = ASSUMED['blf_attention_dim']
        self.att_w = nn.Linear(feat, d)
        self.att_u = nn.Parameter(torch.empty(d))
        self.head = nn.Sequential(nn.Linear(feat, ASSUMED['blf_head_hidden']), nn.ReLU(inplace=True),
                                  nn.Linear(ASSUMED['blf_head_hidden'], n_classes))
        for m in self.cnn:
            if isinstance(m, nn.Conv1d):
                nn.init.xavier_uniform_(m.weight)
        for name, w in self.gru.named_parameters():
            if 'weight' in name:
                nn.init.orthogonal_(w)
        nn.init.normal_(self.att_u, 0, 0.05)

    def forward(self, beats, mask):                  # beats (B, S, 12, L); mask (B, S) bool, True = real beat
        B, S, C, L = beats.shape
        f = self.cnn(beats.reshape(B * S, C, L))                                  # (B*S, 256, 10)
        f, _ = self.gru(f.transpose(1, 2))                                        # (B*S, 10, 2h)
        f = self.proj(f).reshape(B, S, -1)                                        # (B, S, 640)
        u = torch.tanh(self.att_w(f))
        score = (u @ self.att_u.to(u.dtype)).float().masked_fill(~mask, float('-inf'))
        alpha = torch.softmax(score, dim=1).to(f.dtype)
        fused = (alpha.unsqueeze(-1) * f).sum(1)
        self.last_alpha = alpha.detach()
        return self.head(fused)


# ------------------------------------------------------------------ xresnet1d101, width configurable
def conv_block(c_in, c_out, kernel_size=3, stride=1, zero_bn=False, act=True):
    layers = [nn.Conv1d(c_in, c_out, kernel_size, stride=stride, padding=kernel_size // 2, bias=False),
              nn.BatchNorm1d(c_out)]
    nn.init.constant_(layers[1].weight, 0.0 if zero_bn else 1.0)
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, c_in, c_mid, stride=1, kernel_size=5):
        super().__init__()
        c_out = c_mid * self.expansion
        self.convs = nn.Sequential(conv_block(c_in, c_mid, 1),
                                   conv_block(c_mid, c_mid, kernel_size, stride=stride),
                                   conv_block(c_mid, c_out, 1, zero_bn=True, act=False))
        if c_in == c_out and stride == 1:
            self.shortcut = nn.Identity()
        else:
            pool = nn.AvgPool1d(2, ceil_mode=True) if stride != 1 else nn.Identity()
            self.shortcut = nn.Sequential(pool, conv_block(c_in, c_out, 1, act=False))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.convs(x) + self.shortcut(x))


class ConcatPool(nn.Module):
    def forward(self, x):
        return torch.cat([nn.functional.adaptive_avg_pool1d(x, 1),
                          nn.functional.adaptive_max_pool1d(x, 1)], dim=1).flatten(1)


class XResNet1d(nn.Module):
    """Identical to the project's xresnet1d.py except that the stage widths are a parameter."""

    def __init__(self, layers, n_classes, widths=(64, 128, 256, 512), n_leads=12, kernel_size=5, dropout=0.5):
        super().__init__()
        s = [n_leads, 32, 32, 64]
        self.stem = nn.Sequential(*[conv_block(s[i], s[i + 1], kernel_size, stride=2 if i == 0 else 1)
                                    for i in range(3)], nn.MaxPool1d(3, stride=2, padding=1))
        blocks, c_in = [], 64
        for stage, (w, n) in enumerate(zip(widths, layers)):
            for b in range(n):
                blocks.append(Bottleneck(c_in, w, stride=2 if (b == 0 and stage > 0) else 1, kernel_size=kernel_size))
                c_in = w * Bottleneck.expansion
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(ConcatPool(), nn.BatchNorm1d(2 * c_in), nn.Dropout(dropout),
                                  nn.Linear(2 * c_in, n_classes))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


def xresnet1d101_bench(n_classes):
    return XResNet1d([3, 4, 23, 3], n_classes, widths=(64, 64, 64, 64))


def xresnet1d101_wide(n_classes):
    return XResNet1d([3, 4, 23, 3], n_classes, widths=(64, 128, 256, 512))


def count_parameters(m):
    return int(sum(p.numel() for p in m.parameters()))
