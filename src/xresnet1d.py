"""AJ-ResNet: the xresnet1d101 used as the multi-label classifier of TRIAD-AF.

With stage widths 64-128-256-512 and a six-label output (five PTB-XL superclasses and AFIB),
this is the classifier called AJ-ResNet in the paper.

One-dimensional adaptation of the XResNet ("bag of tricks") variant of ResNet, following the
architecture used as the reference model in the PTB-XL benchmark of Strodthoff et al.,
IEEE JBHI 25(5):1519-1528, 2021. Deviations from the original 2D XResNet are limited to the
dimensionality of the convolutions and the kernel width, which is set to 5 samples as is
conventional for ECG at 100 Hz.

Architectural features retained from XResNet (He et al., "Bag of Tricks", CVPR 2019):
  - three-convolution stem in place of a single wide convolution
  - average pooling before the projection convolution on the downsample path (ResNet-D)
  - zero initialisation of the final batch-norm scale in each residual block
  - concatenated average and maximum pooling at the head
"""

import torch
import torch.nn as nn


def conv_block(c_in, c_out, kernel_size=3, stride=1, zero_bn=False, act=True):
    layers = [nn.Conv1d(c_in, c_out, kernel_size, stride=stride,
                        padding=kernel_size // 2, bias=False),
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
        self.convs = nn.Sequential(
            conv_block(c_in, c_mid, 1),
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


class AdaptiveConcatPool1d(nn.Module):
    """Concatenates adaptive average and maximum pooling, as in the fastai head."""

    def forward(self, x):
        return torch.cat([nn.functional.adaptive_avg_pool1d(x, 1),
                          nn.functional.adaptive_max_pool1d(x, 1)], dim=1).flatten(1)


class XResNet1d(nn.Module):
    def __init__(self, layers, n_classes, n_leads=12, kernel_size=5, dropout=0.5):
        super().__init__()
        stem_widths = [n_leads, 32, 32, 64]
        self.stem = nn.Sequential(
            *[conv_block(stem_widths[i], stem_widths[i + 1], kernel_size,
                         stride=2 if i == 0 else 1) for i in range(3)],
            nn.MaxPool1d(3, stride=2, padding=1))

        widths = [64, 128, 256, 512]
        blocks, c_in = [], 64
        for stage, (width, n_blocks) in enumerate(zip(widths, layers)):
            for b in range(n_blocks):
                blocks.append(Bottleneck(c_in, width,
                                         stride=2 if (b == 0 and stage > 0) else 1,
                                         kernel_size=kernel_size))
                c_in = width * Bottleneck.expansion
        self.blocks = nn.Sequential(*blocks)

        self.head = nn.Sequential(
            AdaptiveConcatPool1d(),
            nn.BatchNorm1d(2 * c_in),
            nn.Dropout(dropout),
            nn.Linear(2 * c_in, n_classes))

    def forward(self, x):            # x: (batch, leads, samples)
        return self.head(self.blocks(self.stem(x)))


def xresnet1d101(n_classes, n_leads=12, **kw):
    return XResNet1d([3, 4, 23, 3], n_classes, n_leads, **kw)


def xresnet1d50(n_classes, n_leads=12, **kw):
    return XResNet1d([3, 4, 6, 3], n_classes, n_leads, **kw)
