"""Train the matched classifier and sensor benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

import data_loader as data
import models
from evaluate import summarize_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--protocol", choices=["within", "loso", "unseen"], default="within")
    parser.add_argument("--inputs", nargs="+",
                        choices=data.SENSORS, default=["radar", "all"])
    parser.add_argument("--models", nargs="+",
                        choices=models.MODEL_NAMES, default=["ExtraTrees"])
    parser.add_argument("--targets", nargs="+",
                        choices=data.SCALES, default=data.SCALES)
    parser.add_argument("--participants", nargs="+", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument(
        "--tune-score",
        choices=["accuracy", "balanced_accuracy"],
        default="accuracy",
    )
    args = parser.parse_args()

    if args.seed < 0 or args.n_jobs < 1:
        parser.error("Use nonnegative seed and positive jobs")
    for options in (args.inputs, args.models, args.targets, args.participants or []):
        if len(options) != len(set(options)):
            parser.error("Options cannot contain duplicates")
    if args.out.exists():
        parser.error("Use a fresh --out directory")

    sensors = set().union(*(data.SENSORS[i] for i in args.inputs))
    keys, labels, blocks = data.load_dataset(args.data, sensors)
    available = sorted({k[0] for k in keys})
    participants = args.participants or available
    if not set(participants) <= set(available):
        parser.error("Unknown participant")

    views = {
        name: {k: np.hstack([blocks[s][k]
                            for s in data.SENSORS[name]]) for k in keys}
        for name in args.inputs
    }

    args.out.mkdir(parents=True)
    config = vars(args) | {
        "protocol_version": "modular_v1",
        "outer_seed": args.seed,
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "scipy": scipy.__version__,
            "xgboost": getattr(models.xgboost, "__version__", None),
        },
    }
    (args.out / "config.json").write_text(json.dumps(config, default=str, indent=2) + "\n")

    predictions = []
    fits = []
    skips = []

    for target in args.targets:
        scale_idx = data.SCALES.index(target)
        for pid in participants:
            identity = {
                "protocol": args.protocol,
                "target": target,
                "participant": pid,
                "seed": args.seed,
            }
            print(f"{args.protocol}: {target} P{pid:02d}", flush=True)

            try:
                splits = {
                    name: (
                        list(data.unseen_folds(view, keys,
                             labels, scale_idx, pid, args.seed))
                        if args.protocol == "unseen"
                        else [data.build_arrays(view, keys, labels, scale_idx, pid, args.protocol)]
                    )
                    for name, view in views.items()
                }
            except ValueError as exc:
                skips.append(identity | {"reason": str(exc)})
                continue

            for fold, (_, y, g, _, yt, tk) in enumerate(splits[args.inputs[0]]):
                case = identity | {"outer_fold": fold}
                if len(np.unique(y)) < 2 or len(np.unique(yt)) < 2:
                    skips.append(
                        case | {"reason": "outer split lacks both classes"})
                    continue
                try:
                    cv = data.fold_indices(y, g, args.seed)[0]
                except ValueError as exc:
                    skips.append(case | {"reason": str(exc)})
                    continue

                clips, width = data.training_clips(
                    keys, labels, scale_idx, pid, args.protocol, tk
                )
                clean = np.repeat([int(labels[k][scale_idx] > 5)
                                  for k in clips], width)
                if not np.array_equal(clean, y):
                    raise ValueError(
                        "Training clip labels do not match split row order")

                for name in args.inputs:
                    x, y2, g2, tx, yt2, tk2 = splits[name][fold]
                    if not (
                        tk2 == tk
                        and np.array_equal(y2, y)
                        and np.array_equal(g2, g)
                        and np.array_equal(yt2, yt)
                    ):
                        raise ValueError("Sensor splits differ")

                    for model_name, est, score, params in models.fit_models(
                        x, y, cv, args.models, args.seed, args.n_jobs, args.tune_score
                    ):
                        trial = case | {
                            "corruption_rate": 0.0,
                            "inputs": name,
                            "model": model_name,
                        }
                        fits.append(
                            trial
                            | {
                                "cv_score": score,
                                "train_clips": len(clips),
                                "params": json.dumps(params, default=str),
                            }
                        )
                        predictions.extend(
                            trial
                            | {
                                "clip": k[1],
                                "window": k[2],
                                "truth": int(t),
                                "pred": int(p),
                            }
                            for k, t, p in zip(tk, yt, est.predict(tx))
                        )

    pd.DataFrame(skips).to_csv(args.out / "skips.csv", index=False)
    if not predictions:
        raise SystemExit("No completed fits; see skips.csv")

    pd.DataFrame(fits).to_csv(args.out / "fits.csv", index=False)
    frame = pd.DataFrame(predictions)
    frame.to_csv(args.out / "predictions.csv", index=False)
    summarize_predictions(frame, args.out)


if __name__ == "__main__":
    main()
