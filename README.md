# TRIAD-AF

Code for the paper **"TRIAD-AF: multi-label atrial fibrillation detection on PTB-XL beyond the internal test set"** by Ahmed Jamal and Syed Muhammad Usman, Department of Computer Science, Bahria University, Islamabad, Pakistan.

TRIAD-AF has three parts:

1. a **multi-label classifier** (wide xresnet1d101) that scores atrial fibrillation (AF) as a sixth label beside the five diagnostic superclasses of PTB-XL;
2. **AtriaDiff**, a conditional diffusion model that generates twelve-lead ECGs from a six-label vector and is used to add synthetic AF to the training set;
3. an **attribution analysis** with Integrated Gradients and Layer-wise Relevance Propagation, read against the signal's own amplitude.

The frozen classifiers are tested without retuning on 55,408 recordings from Chapman-Shaoxing, Ningbo and Georgia.

## Repository layout

```
notebooks/        the analysis, one notebook per experiment, in the order they were run
src/              the model and helper modules (each notebook also writes its own copy)
  xresnet1d.py      wide xresnet1d101 classifier (stage widths 64-128-256-512)
  ecgdiff.py        AtriaDiff: 1-D U-Net, FiLM conditioning, cosine schedule, DDIM sampler
  ecgqc.py          beat detection, distribution distances, memorization audit
  m1_models.py      L5G-Net, BLF-Net and benchmark-width xresnet1d101 (architecture comparison)
  delong.py         fast DeLong test for correlated ROC curves
paper_figures/    scripts that draw Figures 1 to 7 of the paper
requirements.txt  Python packages
```

## Data

No data are included. All datasets are public and must be downloaded from PhysioNet under their own licenses (CC BY 4.0):

- PTB-XL, version 1.0.3: https://physionet.org/content/ptb-xl/1.0.3/
- Chapman-Shaoxing, Ningbo and Georgia, from the PhysioNet/Computing in Cardiology Challenge 2021: https://physionet.org/content/challenge-2021/

The notebooks were run on Kaggle (one or two NVIDIA T4 GPUs) and read data from `/kaggle/input/...`. To run elsewhere, change the input paths at the top of each notebook.

## Notebooks and the results they produce

| Notebook | What it does | Paper section |
|---|---|---|
| 01 | builds the six-label dataset from PTB-XL, exclusions, splits | 3.2 |
| 02 | classifier and the five-superclass reproduction check | 3.4, S1 |
| 03 | augmentation ablation, builds the MLSMOTE arm (C2) | 3.6 |
| 05 | trains AtriaDiff and samples from it | 3.5 |
| 08 | generator diagnostic and sampler correction | 3.5, S3 |
| 09 | regenerates the arm C3 augmentation set (200 steps) | 3.5, 3.6 |
| 10 | number of sampling steps | 3.5, S3 |
| 11 | arms C1 to C3, five seeds | 4.1, 4.3 |
| 12 | post-hoc label audit | S2 |
| 13 | architecture comparison (six models, five seeds) | S1 |
| 14 | class weighting (arm C5) and measured cost | 3.6, 4.1, S1 |
| 15a | synthetic corpus, one recording per real record (50 steps) | 3.5, S3 |
| 15b | transfer: TSTR, TRTS, TSTS, TRTR | 4.2 |
| 18 | low-data regime, baseline | 4.3 |
| 20 | low-data regime, augmented arms | 4.3 |
| 21 | record-level memorization audit | 4.2 |
| 23 | downloads and preprocesses the external cohorts | 3.10 |
| 24 | Ningbo label audit | 3.10, S2 |
| 25 | external validation of the frozen models | 4.4 |
| 26 | Integrated Gradients and LRP | 4.5 |
| 27 | amplitude control and flutter rhythm analysis | 4.5, 4.6 |
| 28 | heart rate, true-positive restriction, divisor floor | 4.6, S4 |
| 29 | confusion matrices and figures | 4.1, 4.4 |

Notebooks that need results from an earlier notebook say so in their first cell. References in the notebook text to numbered documents point to the authors' internal lab notes, which are not part of this repository.

## Reproducibility

- Seeds: 1337, 7, 2024, 11 and 42 for every classifier.
- Thresholds: F1-optimal per label and seed on PTB-XL fold 9, grid of 91 values from 0.05 to 0.95, transported unchanged to fold 10 and to the external cohorts.
- Package versions that matter are pinned in `requirements.txt` (`zennit==1.0.0`, `wfdb==4.1.3`).

## Trained models

The trained classifier and generator weights, the synthetic recordings and the per-record predictions are available from the corresponding author on reasonable request (h.ahmedjamal93@gmail.com).

## Citation

If you use this code, please cite the paper (reference to be added on publication).

## License

Code: MIT License (see `LICENSE`). The datasets keep their own licenses.
