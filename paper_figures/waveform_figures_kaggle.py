# Figures 3 and 7 of the paper: real and generated twelve-lead signals, with Integrated Gradients
# relevance over leads II and V1 in Figure 7. Every example is chosen by a fixed rule stated below.
# Run on Kaggle as one code cell (CPU is enough) with three inputs: the preprocessed PTB-XL
# six-label data (notebook 01), the outputs of notebook 11 and the outputs of notebook 15a.
# Output in /kaggle/working/waves/: Figure_3 and Figure_7 (PNG and PDF) and waves_selection.json.
import os, sys, glob, json, subprocess
from pathlib import Path
import numpy as np, pandas as pd
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'captum'], check=False)
import torch, torch.nn as nn
from scipy.signal import butter, sosfiltfilt, find_peaks
from captum.attr import IntegratedGradients
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

IN = Path(os.environ.get('AFIB6_IN', '/kaggle/input'))
OUT = Path(os.environ.get('AFIB6_WORK', '/kaggle/working')) / 'waves'; OUT.mkdir(parents=True, exist_ok=True)
def find(p): return sorted(glob.glob(str(IN / '**' / p), recursive=True))
CLASSES = ['NORM', 'MI', 'STTC', 'CD', 'HYP', 'AFIB']; AF = 5
LEADS = ['I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
FS, II, V1 = 100, 1, 6
NAVY, TERRA, SLATE, MIST, STEEL = '#0B1F3A', '#C66B3D', '#5B6B73', '#E8EDF1', '#8CA0B3'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8})

# ---------------------------------------------------------------- data
sig = find('signals_filtered.npy'); lab = find('labels_final.csv'); nrm = find('normalisation_statistics.csv')
assert sig and lab and nrm, 'STOP: attach the stage dataset'
signals = np.load(sig[0], mmap_mode='r')                       # (N, 1000, 12), mV, filtered
labels = pd.read_csv(lab[0], index_col='ecg_id')
ns = pd.read_csv(nrm[0])
assert [str(x).upper() for x in ns['lead']] == LEADS, 'STOP: lead order'
MEAN, STD = ns['mean_mV'].to_numpy(np.float32), ns['std_mV'].to_numpy(np.float32)
keep = labels[CLASSES].sum(axis=1).gt(0).to_numpy()
idx = {s: np.where(keep & labels['split'].eq(s).to_numpy())[0] for s in ('train', 'val', 'test')}
DRY = bool(os.environ.get('TRIAD_DRY'))                         # optional quick test on a small subset
assert DRY or (len(idx['train']), len(idx['val']), len(idx['test'])) == (17113, 2146, 2164), 'STOP: split sizes'
Y = {s: labels.iloc[ix][CLASSES].to_numpy(np.float32) for s, ix in idx.items()}

_sos = butter(2, [5.0, 15.0], btype='bandpass', fs=FS, output='sos')
def r_peaks(x):                       # the detector of the attribution analysis
    e = sosfiltfilt(_sos, np.asarray(x, np.float64)) ** 2
    w = max(1, int(round(0.12 * FS))); e = np.convolve(e, np.ones(w) / w, mode='same')
    pk, _ = find_peaks(e, height=np.percentile(e, 98) * 0.30, distance=int(round(0.24 * FS)))
    return pk
def rr_cv(x):
    pk = r_peaks(x); rr = np.diff(pk)
    return (rr.std() / rr.mean()) if len(rr) >= 4 else np.nan, pk

# ---------------------------------------------------------------- classifier (exact copy, notebook 26)
def conv_block(c_in, c_out, k=3, stride=1, zero_bn=False, act=True):
    L = [nn.Conv1d(c_in, c_out, k, stride=stride, padding=k // 2, bias=False), nn.BatchNorm1d(c_out)]
    nn.init.constant_(L[1].weight, 0.0 if zero_bn else 1.0)
    if act: L.append(nn.ReLU(inplace=False))          # NOT inplace: LRP needs the graph intact
    return nn.Sequential(*L)

class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, c_in, c_mid, stride=1, k=5):
        super().__init__(); c_out = c_mid * 4
        self.convs = nn.Sequential(conv_block(c_in, c_mid, 1),
                                   conv_block(c_mid, c_mid, k, stride=stride),
                                   conv_block(c_mid, c_out, 1, zero_bn=True, act=False))
        if c_in == c_out and stride == 1: self.shortcut = nn.Identity()
        else:
            pool = nn.AvgPool1d(2, ceil_mode=True) if stride != 1 else nn.Identity()
            self.shortcut = nn.Sequential(pool, conv_block(c_in, c_out, 1, act=False))
        self.act = nn.ReLU(inplace=False)
    def forward(self, x): return self.act(self.convs(x) + self.shortcut(x))

class ConcatPool(nn.Module):
    def forward(self, x):
        return torch.cat([nn.functional.adaptive_avg_pool1d(x, 1),
                          nn.functional.adaptive_max_pool1d(x, 1)], dim=1).flatten(1)

class XResNet1d(nn.Module):
    def __init__(self, layers, n_classes, widths=(64, 128, 256, 512), n_leads=12, k=5, dropout=0.5):
        super().__init__(); s = [n_leads, 32, 32, 64]
        self.stem = nn.Sequential(*[conv_block(s[i], s[i + 1], k, stride=2 if i == 0 else 1)
                                    for i in range(3)], nn.MaxPool1d(3, stride=2, padding=1))
        blocks, c_in = [], 64
        for st, (w, n) in enumerate(zip(widths, layers)):
            for b in range(n):
                blocks.append(Bottleneck(c_in, w, stride=2 if (b == 0 and st > 0) else 1, k=k))
                c_in = w * 4
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(ConcatPool(), nn.BatchNorm1d(2 * c_in), nn.Dropout(dropout),
                                  nn.Linear(2 * c_in, n_classes))
    def forward(self, x): return self.head(self.blocks(self.stem(x)))


def build(): return XResNet1d([3, 4, 23, 3], len(CLASSES), widths=(64, 128, 256, 512))
ck = [p for p in find('seed1337.pt') if 'S6_none' in p]
assert ck, 'STOP: attach the C1 (S6_none) checkpoints'
model = build(); model.load_state_dict(torch.load(ck[0], map_location='cpu', weights_only=True), strict=True)
model.eval(); [p.requires_grad_(False) for p in model.parameters()]
assert sum(p.numel() for p in model.parameters()) == 33054598, 'STOP: parameter count'
def std(rows): return ((np.asarray(signals[rows], np.float32) - MEAN) / STD)
@torch.no_grad()
def prob_af(rows):
    x = torch.from_numpy(std(rows).transpose(0, 2, 1).copy())
    return torch.sigmoid(model(x))[:, AF].numpy()

# ---------------------------------------------------------------- fixed selection rules
te, Yte = idx['test'], Y['test']
norm_only = te[(Yte[:, 0] == 1) & (Yte[:, 1:].sum(1) == 0)]
cv_n = np.array([rr_cv(signals[r][:, II])[0] for r in norm_only])
sinus_row = norm_only[np.nanargmin(cv_n)]                     # rule A: most regular NORM-only test record
af_only = te[(Yte[:, AF] == 1) & (Yte[:, :AF].sum(1) == 0)]
def median_pick(rows, cvs):                                    # median RR irregularity, NaN last
    ok = ~np.isnan(cvs); order = np.argsort(np.where(ok, cvs, np.inf))
    return rows[order[max(int(ok.sum()) - 1, 0) // 2]]
p = prob_af(af_only); hit = af_only[p > 0.524]                # rule B: AF-only test records detected by C1
n_detected = int(len(hit))
if len(hit) == 0: hit = af_only                               # reported in waves_selection.json
cv_a = np.array([rr_cv(signals[r][:, II])[0] for r in hit])
af_row = median_pick(hit, cv_a)
tr, Ytr = idx['train'], Y['train']
syn = find('synthetic_corpus_train.npy'); synl = find('synthetic_corpus_train_labels.csv')
assert syn and synl, 'STOP: attach the synthetic corpus'
SYN = np.load(syn[0], mmap_mode='r')
assert len(SYN) == len(tr) and np.array_equal(pd.read_csv(synl[0])[CLASSES].to_numpy(np.float32), Ytr)
af_only_tr = np.where((Ytr[:, AF] == 1) & (Ytr[:, :AF].sum(1) == 0))[0]
cv_t = np.array([rr_cv(signals[tr[i]][:, II])[0] for i in af_only_tr])
pick = median_pick(af_only_tr, cv_t)                           # rule C: median irregularity
s_x = np.asarray(SYN[pick], np.float32)
if s_x.shape == (12, 1000): s_x = s_x.T
syn_mv = s_x * STD + MEAN                                       # corpus is in standardized units
real_tr_mv = np.asarray(signals[tr[pick]], np.float32)

af_id = int(labels.index[af_row])

# Integrated Gradients, C1 seed 1337, AF logit, zero baseline, 128 steps
x = torch.from_numpy(std([af_row]).transpose(0, 2, 1).copy())
ig = IntegratedGradients(lambda z: model(z)[:, AF])
attr, delta = ig.attribute(x, baselines=torch.zeros_like(x), n_steps=128, return_convergence_delta=True)
attr = attr[0].numpy()                                          # (12, 1000)

# ---------------------------------------------------------------- drawing helpers
t = np.arange(1000) / FS
def strip(ax, y, c=NAVY, lw=0.8, rr=True, pwin=False):
    ax.plot(t, y, color=c, lw=lw, zorder=3)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.set_xlim(0, 10); ax.set_ylabel('mV', color=SLATE)
    ax.tick_params(colors=SLATE, labelsize=7)
    pk = r_peaks(y)
    if pwin:
        for q in pk:
            a, b = q - 20, q - 8
            if a >= 0: ax.axvspan(a / FS, b / FS, color=TERRA, alpha=0.18, lw=0, zorder=1)
    if rr:
        top = np.max(y) * 1.12
        for a, b in zip(pk[:-1], pk[1:]):
            ax.text((a + b) / 2 / FS, top, f'{int(round((b - a) * 1000 / FS))}', fontsize=5.8,
                    color=SLATE, ha='center', va='bottom')
        ax.set_ylim(np.min(y) * 1.1, top * 1.18)
    return pk
def tag(ax, s, title):
    ax.text(-0.055, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight='bold', color=TERRA, va='bottom')
    ax.text(0.0, 1.02, title, transform=ax.transAxes, fontsize=8.2, fontweight='bold', color=NAVY, va='bottom')

# ---------------------------------------------------------------- figure: development signals
fig, axs = plt.subplots(2, 1, figsize=(13, 3.4), sharex=True)
fig.subplots_adjust(hspace=0.55, left=0.06, right=0.99, top=0.93, bottom=0.12)
strip(axs[0], np.asarray(signals[sinus_row][:, II]), pwin=True)
tag(axs[0], 'a', f'Sinus rhythm (ecg_id {int(labels.index[sinus_row])}): shaded, the P/PR window '
    '(-200 to -80 ms before each R peak); numbers, RR intervals in ms')
strip(axs[1], np.asarray(signals[af_row][:, II]), pwin=True)
tag(axs[1], 'b', f'Atrial fibrillation (ecg_id {af_id}): no distinct P waves, irregular RR intervals')
axs[1].set_xlabel('time (s)', color=SLATE)
for e in ('pdf', 'png'): fig.savefig(OUT / f'Figure_3.{e}', dpi=300, bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------- figure: results signals
fig, axs = plt.subplots(4, 1, figsize=(13, 5.2), sharex=True)
fig.subplots_adjust(hspace=0.6, left=0.06, right=0.99, top=0.95, bottom=0.07)
strip(axs[0], real_tr_mv[:, II])
tag(axs[0], 'a', f'Real AF, training record (ecg_id {int(labels.index[tr[pick]])}), lead II')
strip(axs[1], syn_mv[:, II], c=TERRA)
tag(axs[1], 'b', 'AtriaDiff, generated for the same label vector (50 DDIM steps, guidance 1.5), lead II')
for k, (ax, ld) in enumerate(zip(axs[2:], (II, V1))):
    y = np.asarray(signals[af_row][:, ld]); r = np.abs(attr[ld])
    r = np.convolve(r, np.ones(5) / 5, mode='same'); r = r / r.max()
    ax.imshow(r[None, :], aspect='auto', cmap='Oranges', extent=(0, 10, y.min() * 1.1, y.max() * 1.15),
              alpha=0.85, zorder=1, vmin=0, vmax=1)
    strip(ax, y, rr=False)
    tag(ax, 'cd'[k], f'Integrated Gradients for the AF output, C1, seed 1337, record {af_id}, '
        f'lead {LEADS[ld]}: darker, larger |relevance|')
axs[3].set_xlabel('time (s)', color=SLATE)
for e in ('pdf', 'png'): fig.savefig(OUT / f'Figure_7.{e}', dpi=300, bbox_inches='tight')
plt.close(fig)

sel = {'sinus_ecg_id': int(labels.index[sinus_row]), 'sinus_rr_cv': float(np.nanmin(cv_n)),
       'af_test_ecg_id': af_id, 'af_test_prob_c1_seed1337': float(prob_af([af_row])[0]),
       'af_only_test_records': int(len(af_only)), 'af_only_test_detected': n_detected,
       'af_train_ecg_id': int(labels.index[tr[pick]]), 'af_only_train_records': int(len(af_only_tr)),
       'ig_completeness_delta': float(delta.abs().item()),
       'ig_logit_minus_baseline': float((model(x)[0, AF] - model(torch.zeros_like(x))[0, AF]).item()),
       'lead_share_V1_this_record': float(np.abs(attr[V1]).sum() / np.abs(attr).sum()),
       'synthetic_amplitude_ratio_leadII': float(np.ptp(syn_mv[:, II]) / np.ptp(real_tr_mv[:, II]))}
json.dump(sel, open(OUT / 'waves_selection.json', 'w'), indent=2)
print(json.dumps(sel, indent=2)); print('done ->', OUT)
