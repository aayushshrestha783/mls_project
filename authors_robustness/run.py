"""Authors SVM reference plus explicitly adapted grouped robustness evaluations."""

import argparse
import ast
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SCALES = ["Valence", "Arousal", "Dominance"]
GRID = {
    "svc__C": np.logspace(-5, 5, 11),
    "svc__gamma": np.logspace(-4, 1, 6),
}


def estimator():
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svc",
                SVC(
                    kernel="rbf",
                    random_state=42,
                    class_weight="balanced",
                    probability=True,
                ),
            ),
        ]
    )


def metrics(y, p):
    return {
        "accuracy": accuracy_score(y, p),
        "balanced_accuracy": balanced_accuracy_score(y, p),
        "macro_f1": f1_score(y, p, average="macro", zero_division=0),
    }


def grouped(y, g):
    # Same 3-fold shuffled seed-42 starting design; keep only fully valid folds.
    for n_splits in (3, 2):
        folds = list(
            StratifiedGroupKFold(
                n_splits=n_splits, shuffle=True, random_state=42
            ).split(np.zeros(len(y)), y, g)
        )
        if all(
            len(np.unique(y[tr])) == 2 and len(np.unique(y[va])) == 2
            for tr, va in folds
        ):
            return folds
    raise ValueError("No complete two-class grouped inner CV; case skipped")


def tune(x, y, cv, jobs):
    imp = SimpleImputer(strategy="mean")
    x = imp.fit_transform(x)
    search = GridSearchCV(
        estimator(),
        GRID,
        scoring="f1_macro",
        cv=cv,
        n_jobs=jobs,
        error_score="raise",
    )
    search.fit(x, y)
    return imp, search


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=".")
    parser.add_argument(
        "--authors-script",
        default="mmWaveEmoRecDataset-main/src/python/classification.py",
    )
    parser.add_argument(
        "--protocols",
        nargs="+",
        choices=["within", "loso", "unseen", "noise"],
        default=["within", "loso", "unseen", "noise"],
    )
    parser.add_argument("--participants", type=int,
                        nargs="+", default=list(range(1, 16)))
    parser.add_argument("--scales", nargs="+", choices=SCALES, default=SCALES)
    parser.add_argument("--noise-seeds", type=int,
                        nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=False)

    source = Path(args.authors_script)
    text = source.read_text()
    tree = ast.parse(text)

    # Execute only unchanged imports/functions, avoiding authors' global mkdir/main.
    module = ast.Module(
        body=[
            node
            for node in tree.body
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))
        ],
        type_ignores=[],
    )
    ns = {}
    exec(compile(module, str(source), "exec"), ns)
    real_grid = ns["GridSearchCV"]
    ns["GridSearchCV"] = lambda *g_args, **g_kw: real_grid(
        *g_args, **{**g_kw, "n_jobs": args.n_jobs}
    )

    root = Path(args.data)
    roots = [root, root / "data", root / "mmWaveEmoRecDataset-main/data"]
    root = next(
        (
            r
            for r in roots
            if (r / "03_features/mmwave").is_dir()
            and (r / "01_raw_data/self_assessment/SAM").is_dir()
        ),
        None,
    )
    if root is None:
        raise FileNotFoundError(
            "Original released features and SAM folder required")

    (args.out / "authors_source.py").write_text(text)

    inputs = list((root / "03_features/mmwave").glob("*.mat")) + list(
        (root / "01_raw_data/self_assessment/SAM").glob("SAM_P*.csv")
    )
    input_hashes = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(inputs)
    }
    (args.out / "input_hashes.json").write_text(json.dumps(input_hashes, indent=2))

    config = vars(args).copy()
    config["out"] = str(args.out)
    config.update(
        status="running",
        authors_sha256=hashlib.sha256(text.encode()).hexdigest(),
        versions={
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
        },
        adaptations=(
            "LOSO/unseen grouped inner CV; authors outer-train mean imputer retained "
            "after float32 nan_to_num; noise clean-tuned frozen hyperparameters, "
            "independent window flips"
        ),
    )

    def save_configuration():
        (args.out / "configuration.json").write_text(json.dumps(config, indent=2))

    save_configuration()

    rows = []
    predictions = []
    skipped = []
    fold_records = []

    def save():
        pd.DataFrame(rows).to_csv(args.out / "per_run.csv", index=False)
        pd.DataFrame(predictions).to_csv(
            args.out / "predictions.csv", index=False)
        pd.DataFrame(
            skipped, columns=["protocol", "scale", "participant", "reason"]
        ).to_csv(args.out / "skipped_cases.csv", index=False)
        (args.out / "folds.json").write_text(json.dumps(fold_records, indent=2))

    def record(protocol, scale, pid, y, p, params, clips, windows, **extra):
        rows.append(
            {
                "protocol": protocol,
                "scale": scale,
                "participant": pid,
                "model": "AuthorsSVM",
                **extra,
                **metrics(y, p),
                "best_params": json.dumps(params),
            }
        )
        for yy, pp, c, w in zip(y, p, clips, windows):
            predictions.append(
                {
                    "protocol": protocol,
                    "scale": scale,
                    "participant": pid,
                    "clip": int(c),
                    "window": int(w),
                    "y_true": int(yy),
                    "prediction": int(pp),
                    **extra,
                }
            )
        save()

    for scale in args.scales:
        cache = {}
        for pid in range(1, 16):
            mats, labs = ns["load_data_for_task"](
                f"P{pid:02d}",
                scale.lower(),
                "mmwave",
                str(root / "03_features"),
                str(root / "01_raw_data/self_assessment/SAM"),
            )
            sam = pd.read_csv(
                root / f"01_raw_data/self_assessment/SAM/SAM_P{pid:02d}.csv")
            clips = [
                int(r.iloc[0])
                for _, r in sam.iterrows()
                if float(r.iloc[SCALES.index(scale) + 1]) != 5
                and list((root / "03_features/mmwave").glob(f"mmwaveFea_P{pid:02d}_{int(r.iloc[0]):02d}*.mat"))
            ]
            if len(clips) != len(mats) or any(m.shape != (12, 32) for m in mats):
                raise ValueError(
                    f"{scale}/P{pid}: unexpected loading; require released 12x32 matrices"
                )
            if len(labs) != 12 * len(mats):
                raise ValueError("Unexpected authors window labels")
            clip_labs = np.asarray(labs).reshape(-1, 12)
            if not np.all(clip_labs == clip_labs[:, :1]):
                raise ValueError("Within-clip label inconsistency")
            cache[pid] = (mats, clip_labs[:, 0].tolist(), clips)

        for protocol in args.protocols:
            for pid in args.participants:
                print(f"START {protocol} {scale} P{pid:02d}", flush=True)
                start = time.time()
                mats, labs, clips = cache[pid]

                try:
                    if protocol in ["within", "noise"]:
                        xtr = np.vstack([m[:9] for m in mats])
                        ytr = np.repeat(labs, 9)
                        xte = np.vstack([m[9:] for m in mats])
                        yte = np.repeat(labs, 3)
                        ct = np.repeat(clips, 3)
                        wt = np.tile([9, 10, 11], len(clips))
                        cv = list(
                            StratifiedKFold(3, shuffle=True,
                                            random_state=42).split(xtr, ytr)
                        )
                        imp, search = tune(xtr, ytr, cv, args.n_jobs)
                        fold_records.append(
                            {
                                "protocol": protocol,
                                "scale": scale,
                                "participant": pid,
                                "folds": [
                                    {"train": t.tolist(), "validation": v.tolist()}
                                    for t, v in cv
                                ],
                            }
                        )
                        if protocol == "within":
                            dest = args.out / "unchanged_authors" / \
                                scale / f"P{pid:02d}"
                            dest.mkdir(parents=True)
                            reference = ns["train_and_evaluate_model_intra_video_split"](
                                mats,
                                np.repeat(labs, 12).tolist(),
                                f"P{pid:02d}",
                                scale.lower(),
                                "svm",
                                "mmwave",
                                str(dest),
                                train_split_ratio=0.75,
                                k_folds_cv_grid_search=3,
                            )
                            pred = search.predict(imp.transform(xte))
                            m = metrics(yte, pred)
                            if (
                                reference is None
                                or not np.isclose(m["accuracy"], reference["accuracy"])
                                or not np.isclose(m["macro_f1"], reference["f1_score"])
                                or not np.isclose(
                                    m["balanced_accuracy"], reference["balanced_accuracy"]
                                )
                            ):
                                raise RuntimeError(
                                    "Wrapper does not match unchanged authors reference"
                                )
                            record(
                                protocol,
                                scale,
                                pid,
                                yte,
                                pred,
                                search.best_params_,
                                ct,
                                wt,
                            )
                        else:
                            for seed in args.noise_seeds:
                                permutation = np.random.default_rng(
                                    np.random.SeedSequence(
                                        [seed, pid, SCALES.index(scale)]
                                    )
                                ).permutation(len(ytr))
                                for level in [0, 0.1, 0.2, 0.3, 0.4, 0.5]:
                                    y = ytr.copy()
                                    ix = permutation[: round(level * len(y))]
                                    y[ix] = 1 - y[ix]
                                    if len(np.unique(y)) < 2:
                                        raise ValueError(
                                            "Corruption leaves one training class"
                                        )
                                    fit = clone(search.best_estimator_).fit(
                                        imp.transform(xtr), y
                                    )
                                    record(
                                        protocol,
                                        scale,
                                        pid,
                                        yte,
                                        fit.predict(imp.transform(xte)),
                                        search.best_params_,
                                        ct,
                                        wt,
                                        seed=seed,
                                        noise=level,
                                    )
                    elif protocol == "loso":
                        parts = [(q, cache[q]) for q in cache if q != pid]
                        xtr = np.vstack(
                            [m for _, (ms, _, _) in parts for m in ms])
                        ytr = np.concatenate(
                            [np.repeat(ls, 12) for _, (_, ls, _) in parts]
                        )
                        groups = np.concatenate(
                            [np.full(12 * len(ms), q)
                             for q, (ms, _, _) in parts]
                        )
                        xte = np.vstack(mats)
                        yte = np.repeat(labs, 12)
                        cv = grouped(ytr, groups)
                        fold_records.append(
                            {
                                "protocol": protocol,
                                "scale": scale,
                                "participant": pid,
                                "folds": [
                                    {
                                        "train_groups": np.unique(groups[t]).tolist(),
                                        "validation_groups": np.unique(groups[v]).tolist(),
                                    }
                                    for t, v in cv
                                ],
                            }
                        )
                        imp, search = tune(xtr, ytr, cv, args.n_jobs)
                        record(
                            protocol,
                            scale,
                            pid,
                            yte,
                            search.predict(imp.transform(xte)),
                            search.best_params_,
                            np.repeat(clips, 12),
                            np.tile(np.arange(12), len(clips)),
                        )
                    else:
                        labs_arr = np.array(labs)
                        clips_arr = np.array(clips)
                        if np.bincount(labs_arr, minlength=2).min() < 3:
                            raise ValueError(
                                "Nested unseen clips requires >=3 clips per class"
                            )
                        outer = list(
                            StratifiedKFold(3, shuffle=True, random_state=42).split(
                                np.zeros(len(labs_arr)), labs_arr
                            )
                        )
                        for fold, (tr, te) in enumerate(outer):
                            xtr = np.vstack([mats[i] for i in tr])
                            ytr = np.repeat(labs_arr[tr], 12)
                            groups = np.repeat(clips_arr[tr], 12)
                            xte = np.vstack([mats[i] for i in te])
                            yte = np.repeat(labs_arr[te], 12)
                            cv = grouped(ytr, groups)
                            fold_records.append(
                                {
                                    "protocol": protocol,
                                    "scale": scale,
                                    "participant": pid,
                                    "fold": fold,
                                    "train_clips": clips_arr[tr].tolist(),
                                    "test_clips": clips_arr[te].tolist(),
                                    "inner": [
                                        {
                                            "train_clips": np.unique(groups[t]).tolist(),
                                            "validation_clips": np.unique(
                                                groups[v]
                                            ).tolist(),
                                        }
                                        for t, v in cv
                                    ],
                                }
                            )
                            imp, search = tune(xtr, ytr, cv, args.n_jobs)
                            record(
                                protocol,
                                scale,
                                pid,
                                yte,
                                search.predict(imp.transform(xte)),
                                search.best_params_,
                                np.repeat(clips_arr[te], 12),
                                np.tile(np.arange(12), len(te)),
                                fold=fold,
                            )
                except ValueError as exc:
                    skipped.append(
                        {
                            "protocol": protocol,
                            "scale": scale,
                            "participant": pid,
                            "reason": str(exc),
                        }
                    )
                    save()
                    print("SKIP", exc, flush=True)

                print(
                    f"DONE {protocol} {scale} P{pid:02d}: {time.time() - start:.1f}s",
                    flush=True,
                )

    config["status"] = "complete"
    save_configuration()
    save()
    print("COMPLETE", args.out, flush=True)


if __name__ == "__main__":
    main()
