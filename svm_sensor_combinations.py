from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


MODALITIES = ("mmwave", "ppg", "gsr")
TARGETS = ("Valence", "Arousal", "Dominance")
INPUTS = {
    "radar": ("mmwave",),
    "ppg": ("ppg",),
    "gsr": ("gsr",),
    "radar_ppg": ("mmwave", "ppg"),
    "radar_gsr": ("mmwave", "gsr"),
    "ppg_gsr": ("ppg", "gsr"),
    "all": MODALITIES,
}
FEATURE_RE = re.compile(r"(?:mmwave|ppg|gsr)Fea_P(\d+)_(\d+)\.mat$", re.I)
SAM_RE = re.compile(r"SAM_P(\d+)\.csv$", re.I)
EXPECTED_RADAR = {
    "Valence": (61.98, 61.92),
    "Arousal": (69.30, 63.90),
    "Dominance": (67.23, 62.15),
}


def resolve_data_root(path: Path) -> Path:
    candidates = (path, path / "data", path /
                  "mmWaveEmoRecDataset-main" / "data")
    for root in candidates:
        if (root / "03_features" / "mmwave").is_dir() and (
            root / "01_raw_data" / "self_assessment" / "SAM"
        ).is_dir():
            return root
    raise FileNotFoundError(
        f"Could not find 03_features/mmwave and 01_raw_data/self_assessment/SAM under {path}"
    )


def load_modality(root: Path, modality: str) -> dict[tuple[int, int], np.ndarray]:
    folder = root / "03_features" / modality
    matrices: dict[tuple[int, int], np.ndarray] = {}
    for path in sorted(folder.glob(f"{modality}Fea_P*_*.mat")):
        match = FEATURE_RE.search(path.name)
        if not match:
            raise ValueError(f"Unexpected feature filename: {path.name}")
        key = tuple(map(int, match.groups()))
        if key in matrices:
            raise ValueError(
                f"Duplicate {modality} matrix for P{key[0]:02d}, clip {key[1]:02d}")
        values = loadmat(path).get("featureMatrix")
        if values is None or np.asarray(values).ndim != 2:
            raise ValueError(f"Missing 2-D featureMatrix in {path}")
        values = np.asarray(values, dtype=np.float32)
        if values.shape[0] != 12:
            raise ValueError(
                f"Expected 12 windows in {path}, found shape {values.shape}")
        # Preserve the dataset author's input cleaning from classification.py.
        values = np.nan_to_num(
            values,
            nan=0.0,
            posinf=np.finfo(np.float32).max,
            neginf=np.finfo(np.float32).min,
        )
        values = np.clip(values, np.finfo(np.float32).min,
                         np.finfo(np.float32).max)
        matrices[key] = values
    if not matrices:
        raise FileNotFoundError(f"No feature matrices found in {folder}")
    return matrices


def load_ratings(
    root: Path,
) -> tuple[dict[tuple[int, int], dict[str, int]], dict[int, list[tuple[int, int]]]]:
    folder = root / "01_raw_data" / "self_assessment" / "SAM"
    ratings: dict[tuple[int, int], dict[str, int]] = {}
    sam_order: dict[int, list[tuple[int, int]]] = {}
    for path in sorted(folder.glob("SAM_P*.csv")):
        match = SAM_RE.search(path.name)
        if not match:
            raise ValueError(f"Unexpected SAM filename: {path.name}")
        participant = int(match.group(1))
        table = pd.read_csv(path)
        if table.shape[1] < 4:
            raise ValueError(f"Expected clip id and three ratings in {path}")
        for _, row in table.iterrows():
            clip = int(row.iloc[0])
            key = (participant, clip)
            if key in ratings:
                raise ValueError(
                    f"Duplicate SAM rating for P{participant:02d}, clip {clip:02d}")
            values = {target: int(row.iloc[i + 1])
                      for i, target in enumerate(TARGETS)}
            if any(value < 1 or value > 9 for value in values.values()):
                raise ValueError(f"Invalid SAM rating in {path}, clip {clip}")
            ratings[key] = values
            sam_order.setdefault(participant, []).append(key)
    if not ratings:
        raise FileNotFoundError(f"No SAM_P*.csv files found in {folder}")
    return ratings, sam_order


def build_case(
    features: dict[str, dict[tuple[int, int], np.ndarray]],
    ratings: dict[tuple[int, int], dict[str, int]],
    common_keys: set[tuple[int, int]],
    sam_order: dict[int, list[tuple[int, int]]],
    participant: int,
    target: str,
    modalities: tuple[str, ...],
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]], list[tuple[int, int]]]:
    radar_keys = [key for key in sam_order[participant] if key in common_keys]
    keys = [
        key
        for key in radar_keys
        if key in ratings
        and ratings[key][target] != 5
    ]
    if not keys:
        raise ValueError(
            f"No eligible recordings for P{participant:02d}, {target}, {modalities}")

    train_x, train_y, test_x, test_y, test_ids = [], [], [], [], []
    for key in keys:
        y = int(ratings[key][target] > 5)
        joined = np.concatenate([features[modality][key]
                                for modality in modalities], axis=1)
        # The provided baseline uses the first 75% of each 12-window clip for
        # training and the remaining 25% for testing.
        train_x.append(joined[:9])
        train_y.extend([y] * 9)
        test_x.append(joined[9:])
        test_y.extend([y] * 3)
        test_ids.extend([(key[1], window) for window in range(9, 12)])
    return (
        np.vstack(train_x), np.asarray(train_y, dtype=int),
        np.vstack(test_x), np.asarray(test_y, dtype=int), keys,
    ), test_ids


def fit_and_score(x_train, y_train, x_test, y_test, n_jobs: int):
    # The baseline imputes the outer training matrix before stratified CV,
    # then scales inside the SVM pipeline.
    imputer = SimpleImputer(strategy="mean")
    x_train = imputer.fit_transform(x_train)
    x_test = imputer.transform(x_test)
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", random_state=42,
         class_weight="balanced", probability=True)),
    ])
    param_grid = {
        "svc__C": np.logspace(-5, 5, 11),
        "svc__gamma": np.logspace(-4, 1, 6),
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        n_jobs=n_jobs,
        scoring="f1_macro",
        refit=True,
        error_score="raise",
    )
    search.fit(x_train, y_train)
    y_pred = search.best_estimator_.predict(x_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
    }
    return metrics, y_pred, search.best_params_


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="Dataset root, MLS root, or its parent")
    parser.add_argument("--out", type=Path, required=True,
                        help="New output directory")
    parser.add_argument("--participants", type=int, nargs="*",
                        help="Optional participant ids, e.g. 1 2")
    parser.add_argument("--targets", nargs="+",
                        choices=TARGETS, default=list(TARGETS))
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()

    root = resolve_data_root(args.data.resolve())
    args.out.mkdir(parents=True, exist_ok=False)
    features = {modality: load_modality(root, modality)
                for modality in MODALITIES}
    ratings, sam_order = load_ratings(root)
    common_keys = set.intersection(
        *(set(features[modality]) for modality in MODALITIES))
    common_keys.intersection_update(ratings)
    participants = sorted({key[0]
                          for key in common_keys if key[0] in sam_order})
    if not common_keys:
        raise ValueError(
            "No participant/clip keys are shared by radar, PPG, and GSR")
    print(
        f"Matched participant/clip recordings across all three sensors: {len(common_keys)}")
    if args.participants:
        participants = [
            participant for participant in participants if participant in args.participants]

    score_rows, prediction_rows = [], []
    skips = []
    for target in args.targets:
        for participant in participants:
            for name, modalities in INPUTS.items():
                try:
                    (x_train, y_train, x_test, y_test, clips), test_ids = build_case(
                        features, ratings, common_keys, sam_order, participant, target, modalities
                    )
                    if np.unique(y_train).size < 2:
                        raise ValueError(
                            "Outer training split lacks one of the two classes")
                    metrics, y_pred, best_params = fit_and_score(
                        x_train, y_train, x_test, y_test, args.n_jobs
                    )
                    score_rows.append({
                        "participant": participant,
                        "target": target,
                        "inputs": name,
                        "modalities": "+".join(modalities),
                        "clips": len(clips),
                        "train_windows": len(y_train),
                        "test_windows": len(y_test),
                        **metrics,
                        "best_params": json.dumps(best_params, sort_keys=True),
                    })
                    for (clip, window), truth, pred in zip(test_ids, y_test, y_pred):
                        prediction_rows.append({
                            "participant": participant,
                            "target": target,
                            "inputs": name,
                            "clip": clip,
                            "window": window,
                            "y_true": int(truth),
                            "y_pred": int(pred),
                        })
                    print(
                        f"{target} P{participant:02d} {name}: "
                        f"accuracy={100*metrics['accuracy']:.2f}%, "
                        f"BA={100*metrics['balanced_accuracy']:.2f}%"
                    )
                except Exception as error:
                    skips.append({
                        "participant": participant,
                        "target": target,
                        "inputs": name,
                        "reason": str(error),
                    })
                    print(f"SKIP {target} P{participant:02d} {name}: {error}")

    per_participant = pd.DataFrame(score_rows)
    predictions = pd.DataFrame(prediction_rows)
    skipped = pd.DataFrame(skips)
    per_participant.to_csv(args.out / "per_participant.csv", index=False)
    predictions.to_csv(args.out / "predictions.csv", index=False)
    skipped.to_csv(args.out / "skipped_cases.csv", index=False)
    summary = (
        per_participant.groupby(["target", "inputs"], as_index=False)
        [["accuracy", "balanced_accuracy", "macro_f1"]]
        .mean()
    )
    counts = per_participant.groupby(
        ["target", "inputs"]).size().rename("participants").reset_index()
    summary = summary.merge(counts, on=["target", "inputs"], how="left")
    for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
        summary[metric] *= 100.0
    summary.to_csv(args.out / "summary_percent.csv", index=False)

    radar = summary[summary["inputs"].eq("radar")].set_index("target")
    print("\nRadar-only baseline check (reported reproduction shown after =>):")
    for target in args.targets:
        if target in radar.index:
            actual = float(radar.loc[target, "accuracy"])
            actual_ba = float(radar.loc[target, "balanced_accuracy"])
            expected, expected_ba = EXPECTED_RADAR[target]
            print(
                f"{target}: raw {actual:.2f}% => {expected:.2f}% "
                f"({actual-expected:+.2f} pp); BA {actual_ba:.2f}% => {expected_ba:.2f}% "
                f"({actual_ba-expected_ba:+.2f} pp)"
            )

    config = {
        "data_root": str(root),
        "targets": args.targets,
        "participants": participants,
        "inputs": {name: list(modalities) for name, modalities in INPUTS.items()},
        "outer_split": "first 9 of 12 windows per clip train; last 3 test",
        "imputation": "mean fitted on outer training matrix before CV (matches supplied baseline)",
        "cv": "StratifiedKFold(3, shuffle=True, random_state=42)",
        "selection_score": "macro F1",
        "svc": "RBF SVC(class_weight='balanced', probability=True, random_state=42)",
        "C": "numpy.logspace(-5, 5, 11)",
        "gamma": "numpy.logspace(-4, 1, 6)",
        "warning": "Use fusion results only if radar-only scores reproduce the prior baseline closely.",
    }
    (args.out / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"\nCOMPLETE: {args.out.resolve()}/summary_percent.csv")


if __name__ == "__main__":
    main()
