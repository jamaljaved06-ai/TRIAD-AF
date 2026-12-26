# Exports the saved arrays behind Figures 13 and 15: relevance by lead and across the beat
# (arms C1 and C3, Integrated Gradients and two LRP rules) and the RR irregularity of verified
# atrial flutter in Chapman-Shaoxing. Nothing is recomputed; saved files are summarised only.
# Run on Kaggle as one code cell (CPU) with the outputs of notebooks 26 and 27 attached as inputs.
# Output: /kaggle/working/fig_data_export.zip, unpacked as the input of
# make_attribution_flutter_figures.py.
import os, glob, json, shutil
from pathlib import Path
import numpy as np, pandas as pd

IN = Path('/kaggle/input')
OUT = Path('/kaggle/working/fig_data_export'); OUT.mkdir(parents=True, exist_ok=True)
LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
rng = np.random.default_rng(0)
def find(pattern): return sorted(glob.glob(str(IN / '**' / pattern), recursive=True))

def boot_ci(a, n=2000):
    """Mean over records and a 95% bootstrap interval, records resampled with replacement."""
    a = np.asarray(a, np.float64)
    m = a.mean(0)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    bs = np.stack([a[i].mean(0) for i in idx])
    return m, np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)

def tag(path):          # 'lead_scores_C1_none_IG.npy' -> 'C1_none_IG'
    stem = Path(path).stem
    for pre in ('lead_scores_', 'beat_profiles_'):
        if stem.startswith(pre): return stem[len(pre):]
    return stem

# ---------------------------------------------------------------- 1. lead scores
ls_files = find('lead_scores_*.npy')
assert ls_files, 'STOP: attach the output of afib6-S6-objective3 (Version 2)'
rows = []
print('LEAD SCORES')
for f in ls_files:
    a = np.load(f)
    assert a.ndim == 2 and a.shape[1] == 12, f'unexpected shape {a.shape} in {f}'
    m, lo, hi = boot_ci(a)
    for k, ld in enumerate(LEADS):
        rows.append({'run': tag(f), 'lead': ld, 'mean': m[k], 'ci_low': lo[k], 'ci_high': hi[k], 'n_records': len(a)})
    print(f'  {tag(f):<32} records {len(a):>4}   V1 share {m[6]:.4f}   sum {m.sum():.4f}')
pd.DataFrame(rows).to_csv(OUT / 'lead_scores_summary.csv', index=False)

# ---------------------------------------------------------------- 2. beat profiles
bp_files = find('beat_profiles_*.npy')
assert bp_files, 'STOP: beat_profiles_*.npy not found'
rows = []
print('\nBEAT PROFILES')
for f in bp_files:
    a = np.load(f)
    assert a.ndim == 2, f'unexpected shape {a.shape} in {f}'
    n_s = a.shape[1]
    offs = np.linspace(-300, 300, n_s)                      # 61 samples at 100 Hz -> 10 ms steps
    m, lo, hi = boot_ci(a)
    for k in range(n_s):
        rows.append({'run': tag(f), 'offset_ms': offs[k], 'mean': m[k], 'ci_low': lo[k], 'ci_high': hi[k], 'n_records': len(a)})
    print(f'  {tag(f):<32} records {len(a):>4}   samples {n_s}   peak at {offs[int(np.argmax(m))]:+.0f} ms')
pd.DataFrame(rows).to_csv(OUT / 'beat_profiles_summary.csv', index=False)

# ---------------------------------------------------------------- 3. small files copied as they are
wanted = ['region_enrichment.csv', 'c1_vs_c3.csv', 'manifest.json', 'records.csv',
          'v3_chapman_per_record.csv', 'v4_amplitude_normalised.csv', 'v4_signal_only_enrichment.csv',
          'amplitude_profiles_abs.npy']
print('\nCOPIED FILES')
for w in wanted:
    hits = find(w)
    if not hits:
        print(f'  missing: {w}'); continue
    for i, h in enumerate(hits):
        dst = OUT / (w if i == 0 else f'{Path(w).stem}_{i}{Path(w).suffix}')
        shutil.copy(h, dst)
        print(f'  {w:<34} <- {h}')
        if w.endswith('.csv'):
            d = pd.read_csv(h)
            print(f'      {len(d)} rows, columns: {list(d.columns)}')

# ---------------------------------------------------------------- 4. flutter summary, printed for checking
v3 = find('v3_chapman_per_record.csv')
if v3:
    d = pd.read_csv(v3[0])
    print('\nFLUTTER FILE, first rows:')
    print(d.head(8).to_string())

shutil.make_archive('/kaggle/working/fig_data_export', 'zip', OUT)
print('\nDONE -> /kaggle/working/fig_data_export.zip')
