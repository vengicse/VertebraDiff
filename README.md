# VertebraDiff

**An Anatomy-Preserving, Bias-Aware Conditional Diffusion Framework for Synthetic CT Augmentation and Rare Vertebral Fracture Detection**

This repository contains the complete code, the patient-level fold assignment and the per-vertebra predictions behind the VertebraDiff manuscript. Every number in the paper can be recomputed from `results_bundle/` without re-training, and the full study can be re-run with one command.

## What VertebraDiff does

1. **Anatomy-conditioned diffusion.** The generator is a denoising diffusion model conditioned on the target and neighbouring vertebra masks and on an ordinal Genant-grade embedding. It is trained with an endplate-weighted loss and a morphology-consistency loss (Eqs. 1–5).
2. **Morphometric counterfactuals.** A training-free Genant deformation operator turns healthy donor vertebrae into wedge, biconcave or crush fractures of a prescribed height loss (Eqs. 6–7).
3. **Bias-aware synthesis and anatomy-aware filtering.** Synthetic fractures are allocated per (grade, sex, vendor) cell. Each sample is then checked for fidelity, ordinal consistency, novelty and anatomy Dice (Eqs. 8–11).
4. **Downstream classifier.** A ResNet-18 Genant classifier is trained with a cell-balanced sampler (Eq. 12). It is compared with 9 existing methods and 6 ablations.

## Main results (VerSe'19, 1,460 graded vertebrae, patient-level 5-fold CV, 2 seeds)

| | VertebraDiff | Best existing method |
|---|---|---|
| Synthetic-fracture FID ↓ (fold 0) | **123.3** | 164.5 (cDDPM) |
| Synthetic-fracture KID ×10³ ↓ | **26.6** | 125.1 (cDDPM) |
| Grade agreement of synthetic fractures ↑ | **0.695** | 0.046 (cDDPM) |
| Severe-fracture ROC AUC (seed ensemble) | **0.951** | 0.948 (cGAN-Aug) |
| Macro-AUROC | 0.849 | **0.860** (cGAN-Aug) |
| Macro-F1 | 0.505 | **0.547** (LDAM-DRW) |

VertebraDiff generates clearly better synthetic fractures than the existing generators. It does **not** outperform the strongest existing methods on overall Genant classification. See the paper for the full analysis.

## Repository layout

```
src/                 all code (one file per stage; equations are referenced in the docstrings)
  download_data.py   VerSe'19/'20 download + annotation tables
  preprocess.py      2.5D vertebra-centred patches and two-channel anatomy masks
  morph.py           Genant height-loss index and morphometric deformation operator (Eqs. 6-7)
  diffusion.py       anatomy-conditioned diffusion model, losses, guided DDIM sampling (Eqs. 1-5, 8)
  cgan.py            conditional-GAN baseline
  synth.py           bias-aware budget and anatomy-aware acceptance filter (Eqs. 9-11)
  classifier.py      ResNet-18 classifier, imbalance baselines, cell-balanced sampler (Eq. 12)
  metrics.py         discrimination, rare-grade, fairness metrics; paired patient-level bootstrap
  quality.py         FID/KID, grade agreement, anatomy Dice, guidance sweep
  run_experiments.py orchestrates all stages
  export_bundle.py   writes results_bundle.tar.gz
  make_figures.py    regenerates every figure from the bundle
  make_tables.py     regenerates every table from the bundle
scripts/prefetch.sh  optional parallel download of the VerSe zips
run_all.sh           full study (resumable)
smoke_test.sh        minutes-long code-path test on procedural toy data
results_bundle/      measured outputs of the paper's run (see below)
```

## Reproducing the paper

**Figures and tables from the released results** (CPU only, about a minute):

```bash
pip install -r requirements.txt
python src/make_figures.py results_bundle figures
python src/make_tables.py  results_bundle tables.md
```

**Full study** on one GPU with at least 16 GB of memory (the paper used an NVIDIA RTX A4000; about 13 h end to end):

```bash
bash scripts/prefetch.sh   # optional, faster download
bash run_all.sh            # download -> preprocess -> 20 diffusion models -> GAN -> synthesis -> 32 classifier runs -> evaluation
```

Environment variables: `DIFF_STEPS` (default 5000), `EPOCHS` (30), `SEEDS` (2) and `PREP_WORKERS` (3; whole-body VerSe'20 scans need about 10 GB of RAM per worker).

**Code-path test** without real data: `bash smoke_test.sh`. Results under `_smoke/` come from procedural toy data and are not research results.

## Data

All data are public. CT volumes and segmentations come from the VerSe'19 and VerSe'20 challenges (<https://github.com/anjany/verse>), Genant grades from Appendix E1 of Löffler et al., *Radiology: AI* 2020 (doi:10.1148/ryai.2020190138), and age and sex from the public VerSe metadata. `src/download_data.py` fetches everything. No imaging data are stored in this repository, apart from the small derived example patches in `results_bundle/`.

`results_bundle/` contains:
- the patient-level folds (`outputs/folds.json`)
- out-of-fold class probabilities for every method and seed (`outputs/preds_lite/`)
- summary and per-seed metrics, and bootstrap tests (`outputs/results/`)
- synthetic-set manifests and filter statistics (`outputs/synthetic/`)
- generator training logs and the run logs

## Licence

The code is released under the MIT Licence (see `LICENSE`). `results_bundle/` is derived from the VerSe data and is distributed under the same CC BY-SA 4.0 licence as VerSe.

## Citation

If you use this code, please cite the VertebraDiff article (citation to be added on publication) and the VerSe dataset papers (Löffler et al. 2020; Sekuboyina et al. 2021; Liebl et al. 2021).
