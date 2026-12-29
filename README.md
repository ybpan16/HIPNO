## HIPNO: Symmetry-Aware Physics-Informed Neural Operators for Noninvasive Hemodynamic Inference

*Yunbei Pan\*, Jiahang Sha\*, Simon A. Lee, Maxime Cannesson, Wei Wang, Jeffrey N. Chiang*

*UCLA*


[![KDD 2027](https://img.shields.io/badge/KDD%202027-Accepted-0066CC)](https://doi.org/10.1145/3862868.3871656) [![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/pytorch-2.0+-red.svg)](https://pytorch.org/) [![arXiv Full Paper](https://img.shields.io/badge/arXiv-Full%20Paper-B31B1B)](https://arxiv.org/abs/2608.10011)


### Overview

From noninvasive ECG and PPG signals, HIPNO recovers arterial pressure together with the vascular mechanics that generate it. Structural non-identifiability impedes the recovery of these mechanics, because distinct physiological states can produce indistinguishable pressure observations. HIPNO eliminates this indeterminacy through a symmetry-aware formulation with identifiable coordinates for vascular tone and cardiac flow drive, which allows the two to be perturbed independently. The paper presents the full construction.

## Repository Structure

```text
HIPNO/
├── configs/                 Training and ablation configurations
├── data/                    Patient partitions and derived labels
├── logs/                    Reference training log
├── results/
│   ├── tables/              Aggregate results and method definitions
│   └── seed_evaluation/     Additional seeds and ablation evaluations
├── runs/                    Pretrained model checkpoints
├── scripts/
│   ├── ablations/           Ablation experiments
│   ├── baselines/           Baseline experiments
│   ├── evaluation/          Evaluation and calibration workflows
│   └── training/            Training scripts
├── src/hipno/               Model and analysis implementations
├── tests/                   Evaluation and cohort tests
└── requirements.txt         Python dependencies
```


## Data Availability

The study uses [VitalDB](https://vitaldb.net/), a public
intraoperative physiological database.

Raw physiological recordings must be obtained directly from
VitalDB under its applicable access terms.

This repository provides the patient partitions and derived
time-constant labels used in the study.


| File | Description |
|---|---|
| [Patient partitions](data/patient_partitions.csv) | Patient-level training, validation, and test assignments |
| [Training labels](data/tau_wave_training.csv) | Training-window labels, validity indicators, and weights |
| [Evaluation labels](data/tau_wave_eval.csv) | Waveform-derived time constants for eligible evaluation windows |

### Patient Partitions

| Split | Patients | Windows |
|---|---:|---:|
| Training | 1,535 | 616,385 |
| Validation | 512 | 163,978 |
| Test | 515 | 165,136 |
| **Total** | **2,562** | **945,499** |

All windows from a given patient belong to the same partition.

The evaluation cohorts depend on the availability of the
reference measurements required for each task.

| Test cohort | Patients | Windows |
|---|---:|---:|
| Full test partition | 515 | 165,136 |
| Arterial pressure reconstruction | 498 | 59,239 |
| Time-constant evaluation | 475 | 34,869 |
| Cardiac output calibration | 120 | 15,509 |

## Pretrained Checkpoints

The primary HIPNO model was trained using seed 42.
Six additional training runs assess sensitivity to random
initialization. Three seed-42 ablations examine the contributions
of individual training objectives.

| Model | Seed | Checkpoints |
|---|---|---|
| HIPNO, primary model | 42 | [Download](runs/full_seed_42/) |
| HIPNO, additional runs | 0–5 | [Download](runs/full_seeds_05/) |
| Without direct time-constant supervision | 42 | [Download](runs/no_direct_tau_loss_seed/) |
| Without distillation loss | 42 | [Download](runs/no_distillation_loss_seed/) |
| Without NIBP loss | 42 | [Download](runs/no_nibp_loss_seed/) |

The primary checkpoint is

```text
runs/full_seed_42/run_seed_42_v9_A_nibp_fold_00_rerun_seed0_best.pt
```

The reference training configuration and training log are
available in [configs](configs/training/v9_tauA_seed42_fold000.sh)
and [logs](logs/train/).


### Citation

```bibtex
@inproceedings{pan2027hipno,
  title     = {{HIPNO}: Symmetry-Aware Physics-Informed
               Neural Operators for Noninvasive
               Hemodynamic Inference},
  author    = {Pan, Yunbei and Sha, Jiahang Hank and
               Lee, Simon A. and Cannesson, Maxime and
               Wang, Wei and Chiang, Jeffrey N},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference
               on Knowledge Discovery and Data Mining V.1},
  series    = {KDD 2027},
  year      = {2027},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3862868.3871656},
  url       = {https://doi.org/10.1145/3862868.3871656}
}
```

### License and intended use

A software license for this repository is pending institutional review and will be added before public release. VitalDB is distributed under CC-BY-4.0 by its independent source.

**Research use only.** HIPNO is not a medical device and must not be used to guide clinical decisions.
