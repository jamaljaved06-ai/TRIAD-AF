"""Quality assessment for synthetic twelve-lead electrocardiograms.

Everything here is deliberately implemented from primitives rather than pulled from a package, so
that every number reported in the thesis can be accounted for line by line and so that the
notebook has no dependency that might be absent from a given environment.

Contents:

* R-peak detection, following the stages of Pan and Tompkins, IEEE TBME 32(3):230-236, 1985
* RR-interval features: mean interval, heart rate, SDNN and RMSSD
* Frechet distance between two sets of feature vectors, the construction used by the Frechet
  Inception Distance of Heusel et al., NeurIPS 2017, applied here to the penultimate features of
  the study's own trained classifier rather than to an image network
* maximum mean discrepancy with a radial basis function kernel, Gretton et al., JMLR 13:723-773,
  2012, with the median heuristic for the bandwidth
* a nearest-neighbour memorisation audit of a generated set against its full training set,
  accelerated by a seeded random projection (Johnson and Lindenstrauss, 1984)
"""

import numpy as np
from scipy import linalg, signal


# ------------------------------------------------------------------------------ beat detection

def detect_rpeaks(x, fs=100):
    """Return R-peak sample indices for one single-lead recording.

    Stages follow Pan and Tompkins: band-pass, differentiate, square, integrate over a moving
    window, then threshold with a refractory period. The band-pass stage is narrower than the
    0.5 to 40 Hz applied during preprocessing because the aim here is to isolate the QRS complex
    rather than to preserve the waveform.
    """
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all() or np.allclose(x, x[0]):
        return np.array([], dtype=int)

    sos = signal.butter(2, [5.0, 15.0], btype='bandpass', fs=fs, output='sos')
    filtered = signal.sosfiltfilt(sos, x)
    derivative = np.diff(filtered, prepend=filtered[0])
    squared = derivative ** 2
    window = max(1, int(round(0.15 * fs)))
    integrated = np.convolve(squared, np.ones(window) / window, mode='same')

    if integrated.max() <= 0:
        return np.array([], dtype=int)
    threshold = 0.35 * np.percentile(integrated, 99)
    peaks, _ = signal.find_peaks(integrated, height=threshold,
                                 distance=max(1, int(round(0.25 * fs))))

    # refine each detection to the largest absolute deflection in the original signal nearby
    refined = []
    half = max(1, int(round(0.05 * fs)))
    for p in peaks:
        lo, hi = max(0, p - half), min(len(x), p + half + 1)
        refined.append(lo + int(np.argmax(np.abs(x[lo:hi]))))
    return np.unique(refined).astype(int)


def rr_features(x, fs=100):
    """Beat-timing summary for one recording, from the lead supplied.

    Returns a dictionary. SDNN and RMSSD are the two standard measures of beat-to-beat variability
    and are the quantitative expression of the RR irregularity that defines atrial fibrillation.
    """
    peaks = detect_rpeaks(x, fs)
    out = {'n_beats': int(len(peaks)), 'rr_mean_ms': np.nan, 'heart_rate_bpm': np.nan,
           'sdnn_ms': np.nan, 'rmssd_ms': np.nan, 'rr_cv': np.nan}
    if len(peaks) < 3:
        return out
    rr = np.diff(peaks) / fs * 1000.0
    rr = rr[(rr > 250) & (rr < 2500)]                 # physiologically plausible interval range
    if len(rr) < 2:
        return out
    out['rr_mean_ms'] = float(rr.mean())
    out['heart_rate_bpm'] = float(60000.0 / rr.mean())
    out['sdnn_ms'] = float(rr.std(ddof=1))
    out['rmssd_ms'] = float(np.sqrt(np.mean(np.diff(rr) ** 2)))
    out['rr_cv'] = float(rr.std(ddof=1) / rr.mean())
    return out


# -------------------------------------------------------------------- distribution comparisons

def frechet_distance(f_real, f_fake, eps=1e-6):
    """Frechet distance between two sets of feature vectors.

    This is the quantity reported as FID in the image literature. Applied here to features from
    the study's own six-label classifier, so it measures distance in a space known to be
    discriminative for these diagnoses rather than in a space built for natural images.
    """
    f_real = np.asarray(f_real, dtype=np.float64)
    f_fake = np.asarray(f_fake, dtype=np.float64)
    mu1, mu2 = f_real.mean(axis=0), f_fake.mean(axis=0)
    s1 = np.cov(f_real, rowvar=False)
    s2 = np.cov(f_fake, rowvar=False)

    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(s1.dot(s2), disp=False)
    if not np.isfinite(covmean).all():                # numerical fallback of Heusel et al.
        offset = np.eye(s1.shape[0]) * eps
        covmean = linalg.sqrtm((s1 + offset).dot(s2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def _sq_distances(a, b):
    """Pairwise squared Euclidean distances, computed by matrix product.

    The obvious broadcast formulation allocates a tensor of size n by m by d, which at the sizes
    used here would run to tens of gigabytes. This form allocates n by m.
    """
    a2 = (a ** 2).sum(1)[:, None]
    b2 = (b ** 2).sum(1)[None, :]
    d2 = a2 + b2 - 2.0 * a.dot(b.T)
    return np.maximum(d2, 0.0)


def reduce_features(reference, others, n_components=64, seed=0):
    """Project feature vectors onto the leading principal components of the reference set.

    The classifier's penultimate layer is 4,096-dimensional. With a few thousand recordings the
    sample covariance in that space is rank deficient, which makes a Frechet distance numerically
    meaningless and a kernel comparison dominated by noise directions. Projecting onto the leading
    components of the real distribution, fitted on the real set alone and then applied unchanged to
    every other set, removes that problem without letting the generated data influence the
    projection.
    """
    reference = np.asarray(reference, dtype=np.float64)
    mu = reference.mean(axis=0, keepdims=True)
    centred = reference - mu
    k = int(min(n_components, centred.shape[0] - 1, centred.shape[1]))
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    basis = vt[:k]
    out = [(reference - mu).dot(basis.T)]
    for o in others:
        out.append((np.asarray(o, dtype=np.float64) - mu).dot(basis.T))
    return out


def mmd_rbf(f_real, f_fake, n_max=1000, seed=0):
    """Unbiased maximum mean discrepancy with a radial basis function kernel.

    The bandwidth is set by the median heuristic on the pooled sample, which removes the need to
    choose a free parameter and makes the value reproducible.
    """
    rng = np.random.default_rng(seed)
    a = np.asarray(f_real, dtype=np.float64)
    b = np.asarray(f_fake, dtype=np.float64)
    if len(a) > n_max:
        a = a[rng.choice(len(a), n_max, replace=False)]
    if len(b) > n_max:
        b = b[rng.choice(len(b), n_max, replace=False)]

    pooled = np.vstack([a, b])
    d2 = _sq_distances(pooled, pooled)
    off = d2[~np.eye(len(d2), dtype=bool)]
    median = np.median(off[off > 0]) if (off > 0).any() else 1.0
    gamma = 1.0 / max(median, 1e-12)

    m, n = len(a), len(b)
    kaa = np.exp(-gamma * _sq_distances(a, a))
    kbb = np.exp(-gamma * _sq_distances(b, b))
    kab = np.exp(-gamma * _sq_distances(a, b))
    np.fill_diagonal(kaa, 0.0)
    np.fill_diagonal(kbb, 0.0)
    return float(kaa.sum() / (m * (m - 1)) + kbb.sum() / (n * (n - 1)) - 2 * kab.mean())


# ------------------------------------------------------------------------- memorisation audit

def nearest_neighbour_audit(synthetic, real_train, real_holdout, n_probe=500,
                            projection_dim=512, seed=0):
    """Check whether the generator is reproducing its training recordings.

    For a sample of synthetic recordings, find the distance to the closest real TRAINING recording,
    searching the whole training set rather than a subsample. Compare that distribution against the
    distance from held-out real recordings to their own closest training recording. If the
    generator were copying, synthetic distances would sit far below the real-to-real baseline.

    Distances are computed on per-recording standardised, flattened signals, so the comparison is
    of relative morphology rather than absolute amplitude. The 12,000-dimensional vectors are then
    projected onto a fixed random Gaussian basis before the search. By the Johnson-Lindenstrauss
    lemma this preserves pairwise distances to within a few per cent at this dimension, it reduces
    the reference matrix from roughly eight hundred megabytes to thirty, and it leaves exact copies
    at a distance of zero because the projection is linear. The projection is seeded, so the audit
    is reproducible.

    Returns a dictionary of summary statistics and the two distance arrays.
    """
    rng = np.random.default_rng(seed)

    def prepare(a):
        f = a.reshape(len(a), -1).astype(np.float32)
        f = (f - f.mean(1, keepdims=True)) / (f.std(1, keepdims=True) + 1e-6)
        return f / np.sqrt(f.shape[1])

    dim = int(np.prod(real_train.shape[1:]))
    k = int(min(projection_dim, dim))
    basis = rng.standard_normal((dim, k)).astype(np.float32) / np.sqrt(k)

    def project(a, block=512):
        out = np.empty((len(a), k), dtype=np.float32)
        for s in range(0, len(a), block):
            e = min(s + block, len(a))
            out[s:e] = prepare(a[s:e]).dot(basis)
        return out

    train = project(real_train)
    syn = project(synthetic[rng.choice(len(synthetic), min(n_probe, len(synthetic)),
                                       replace=False)])
    hold = project(real_holdout[rng.choice(len(real_holdout), min(n_probe, len(real_holdout)),
                                           replace=False)])

    def min_distances(query, reference, block=128):
        out = np.empty(len(query), dtype=np.float64)
        for s in range(0, len(query), block):
            e = min(s + block, len(query))
            out[s:e] = np.sqrt(_sq_distances(query[s:e], reference).min(axis=1))
        return out

    d_syn = min_distances(syn, train)
    d_real = min_distances(hold, train)

    return {
        'synthetic_to_train_mean': float(d_syn.mean()),
        'synthetic_to_train_p05': float(np.percentile(d_syn, 5)),
        'synthetic_to_train_min': float(d_syn.min()),
        'holdout_to_train_mean': float(d_real.mean()),
        'holdout_to_train_p05': float(np.percentile(d_real, 5)),
        'holdout_to_train_min': float(d_real.min()),
        'ratio_of_means': float(d_syn.mean() / max(d_real.mean(), 1e-12)),
        'fraction_closer_than_real_p05': float((d_syn < np.percentile(d_real, 5)).mean()),
        'n_reference_recordings': int(len(train)),
        'projection_dim': int(k),
        'distances_synthetic': d_syn,
        'distances_holdout': d_real,
    }


# ----------------------------------------------------------------------------- WFDB-style export

def write_wfdb(path_stem, signal_mv, fs=100, lead_names=None, adc_gain=1000.0, comments=()):
    """Write one recording as a WFDB format-16 record, a .dat file and a .hea header.

    Written directly rather than through a library so that the exported records can be opened in
    standard electrocardiogram software without this notebook depending on anything unusual.
    signal_mv is (samples, leads) in millivolts.
    """
    import os

    lead_names = list(lead_names or ['I', 'II', 'III', 'AVR', 'AVL', 'AVF',
                                     'V1', 'V2', 'V3', 'V4', 'V5', 'V6'])
    sig = np.asarray(signal_mv, dtype=np.float64)
    n_samples, n_leads = sig.shape
    assert n_leads == len(lead_names)

    quantised = np.clip(np.round(sig * adc_gain), -32768, 32767).astype('<i2')
    name = os.path.basename(path_stem)
    with open(path_stem + '.dat', 'wb') as f:
        f.write(quantised.tobytes(order='C'))

    lines = [f'{name} {n_leads} {fs} {n_samples}']
    for i, lead in enumerate(lead_names):
        baseline = 0
        first = int(quantised[0, i])
        checksum = int(np.sum(quantised[:, i], dtype=np.int64) % 65536)
        if checksum > 32767:
            checksum -= 65536
        lines.append(f'{name}.dat 16 {adc_gain:g}/mV 16 {baseline} {first} {checksum} 0 {lead}')
    for c in comments:
        lines.append(f'# {c}')
    with open(path_stem + '.hea', 'w') as f:
        f.write('\n'.join(lines) + '\n')
