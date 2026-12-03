# Benchmarking ML Models on the First Public mmWave-Radar Emotion Dataset

## Group Info

- Aayush Shrestha
  - Email: shresta@email.sc.edu

## Project Summary/Abstract

We reproduce the SVM baseline reported with the public mmWave emotion dataset and compare it with five classifiers across seven sensor combinations. The dataset contains radar, photoplethysmography (PPG), and galvanic skin response (GSR) features from 15 participants. Full sensor fusion reaches about 74% balanced accuracy for arousal and dominance in the within-clip evaluation, while radar-only results are lower. Teacher-guided radar training and radar-only ensembles do not improve consistently, and reproduced SVM performance is near chance when clips or participants are held out.

## Problem Description

Given a five-second feature window, the task is to classify a participant’s self-reported valence, arousal, or dominance as low or high. Ratings 1–4 are labeled low, ratings 6–9 high, and midpoint ratings of 5 are excluded.

### Motivation

- Radar offers a contactless signal for studying emotion-related physiological responses.
- The public dataset provides radar and wearable signals from the same recordings, allowing a controlled sensor comparison.
- Testing on held-out clips and participants shows whether results extend beyond familiar recordings.

### Challenges

- The dataset has 15 participants, and windows from the same clip share one self-report.
- Emotion labels are imbalanced, and some participant-level cases have few training examples.
- Within-clip, unseen-clip, and unseen-participant evaluations measure different kinds of generalization.

## Contribution

### [`Replication of existing work`], [`Extension of existing work`]

We use the dataset and SVM baseline from Cai et al. (2026). Our project:

- Reproduces the SVM baseline and compares five matched classifiers across seven sensor combinations.
- Evaluates the SVM on within-clip, unseen-clip, and leave-one-subject-out splits.
- Tests teacher-guided sample weighting and radar-only ensemble methods against their corresponding controls.

## Report and presentations

`report.pdf` contains the full project report, including the detailed methods, results, limitations, and complete formatted references. These are the presentattion slides:

- `ml_systems_proposal.pptx`
- `ml_systems_progress.pptx`
- `mls_final_presentation.pptx`

## References

```bibtex
@article{cai2026,
  author  = {Cai, Jialong and Zhang, Xinyan and Pan, Yang and Zhou, Hui},
  title   = {An Emotion Recognition Dataset Using Millimeter Wave Radar and Physiological Reference Signals},
  journal = {Scientific Data},
  volume  = {13},
  pages   = {820},
  year    = {2026},
  doi     = {10.1038/s41597-026-07159-6}
}

@misc{caicode,
  author = {{CJ20Project}},
  title  = {{mmWaveEmoRecDataset}: Signal Processing and Feature Extraction Source Code},
  year   = {2026},
  url    = {https://github.com/CJ20Project/mmWaveEmoRecDataset}
}
```

---

# Final Project Submission

## Dependencies

- Python 3.11
- `uv`; exact package versions are recorded in `pyproject.toml` and `uv.lock`.

## Directory Structure

```text
.
├── README.md
├── report.pdf
├── authors_robustness/run.py
├── data_loader.py
├── distillation_models.py
├── evaluate.py
├── feature_ensemble.py
├── models.py
├── pyproject.toml
├── requirements.txt
├── rf_probability_gate.py
├── scripts/
│   ├── build_figure_data.py
│   └── plot_all_figures.py
├── svm_sensor_combinations.py
├── train.py
├── train_distillation.py
├── train_feature_ensemble.py
├── train_rf_probability_gate.py
└── uv.lock
```

The dataset and generated result files are not included. Store downloaded data and generated outputs under `data/`.

## How to Run

### Run all reported experiments

The root-level `run_reported_experiments.sh` script runs the classifier comparison, reproduced SVM evaluations, teacher-guided radar training, radar ensembles, and figure generation in sequence. Set `DATA_ROOT` to the downloaded dataset repository and provide a new output directory:

```bash
export DATA_ROOT="/path/to/mmWaveEmoRecDataset"
N_JOBS=4 ./run_reported_experiments.sh data/results/reproduction
```

The script stops if the dataset path is invalid or the output directory already exists. The individual commands below are provided for running stages separately.

### 1. Download the dataset

Download the dataset from the [authors’ GitHub repository](https://github.com/CJ20Project/mmWaveEmoRecDataset) and follow its README to extract the data. The project needs the SAM ratings, radar, PPG, and GSR feature matrices, and the authors’ `src/python/classification.py` file.

### 2. Install dependencies

From the repository root:

```bash
uv sync --locked --python 3.11
source .venv/bin/activate
```

### 3. Set data and output paths

Run commands from the repository root. Use a new output folder for each reproduction run.

```bash
export DATA_ROOT="/path/to/mmWaveEmoRecDataset"
RUN_ROOT="data/results/reproduction"
```

### 4. Matched classifier and sensor comparison

```bash
python train.py --data "$DATA_ROOT" --out "$RUN_ROOT/classifiers" \
  --protocol within \
  --inputs radar ppg gsr radar_ppg radar_gsr ppg_gsr all \
  --models DecisionTree RandomForest ExtraTrees XGBoost MLP \
  --targets Valence Arousal Dominance --seed 0 --tune-score accuracy --n-jobs 4
```

### 5. Reproduced SVM across sensor combinations

```bash
python svm_sensor_combinations.py --data "$DATA_ROOT" \
  --out "$RUN_ROOT/svm_sensors" --n-jobs 4
```

### 6. SVM generalization tests

This runs the reproduced SVM on within-clip, unseen-clip, and leave-one-subject-out splits.

```bash
python authors_robustness/run.py --data "$DATA_ROOT" \
  --authors-script "$DATA_ROOT/src/python/classification.py" \
  --protocols within loso unseen \
  --scales Valence Arousal Dominance \
  --out "$RUN_ROOT/svm_generalization" --n-jobs 4
```

### 7. Teacher-guided radar sample weighting

This runs radar-error and fusion-guided weighting with an ExtraTrees student for seeds 0–4. PPG and GSR are used by the teacher during training; the student uses radar at inference.

```bash
for SEED in 0 1 2 3 4; do
  python train_distillation.py --data "$DATA_ROOT" \
    --mode error_weighting --stage all --protocol within \
    --targets Valence Arousal Dominance --students ExtraTrees \
    --seed "$SEED" --error-strength 1.0 \
    --cache "$RUN_ROOT/cache/teacher" \
    --out "$RUN_ROOT/teacher/seed_$SEED" --n-jobs 4
done
```

### 8. Radar ensemble experiments

First generate the experts and grouped out-of-fold predictions. Then run the RF probability gate, reusing those caches. Repeat both commands for seeds 0–4.

```bash
for SEED in 0 1 2 3 4; do
  python train_feature_ensemble.py --data "$DATA_ROOT" \
    --protocol within --targets Valence Arousal Dominance \
    --models ExtraTrees RandomForest XGBoost --gate logistic \
    --seed "$SEED" --tune-score accuracy \
    --cache "$RUN_ROOT/cache/ensembles" \
    --out "$RUN_ROOT/ensemble_base/seed_$SEED" --n-jobs 4

  python train_rf_probability_gate.py --data "$DATA_ROOT" \
    --protocol within --targets Valence Arousal Dominance --seed "$SEED" \
    --tune-score accuracy --cache "$RUN_ROOT/cache/ensembles" \
    --out "$RUN_ROOT/ensemble_rf_gate/seed_$SEED" --n-jobs 4
done
```

