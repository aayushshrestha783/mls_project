"""Run only the radar RF probability gate, reusing feature-ensemble caches."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

import data_loader as data
import distillation_models as kd
import models
from evaluate import summarize_predictions
from feature_ensemble import CompetenceGate
from rf_probability_gate import RandomForestProbabilityGate, normalized_weights
import train_feature_ensemble as base


EXPERTS = ["ExtraTrees", "RandomForest", "XGBoost"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--protocol", choices=["within", "loso"], default="within")
    parser.add_argument("--targets", nargs="+",
                        choices=data.SCALES, default=data.SCALES)
    parser.add_argument("--participants", type=int, nargs="+")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument(
        "--tune-score",
        choices=["accuracy", "balanced_accuracy"],
        default="accuracy",
    )
    args = parser.parse_args(argv)

    if args.out.exists() or args.seed < 0 or args.n_jobs < 1:
        parser.error(
            "Use a fresh output path, nonnegative seed, and positive job count")
    if "XGBoost" in EXPERTS and models.xgboost is None:
        parser.error("XGBoost is required to match the existing expert set")

    # Cache provenance must match the cache built in step 5 with this same source tree.
    source_names = [
        "data_loader.py",
        "models.py",
        "distillation_models.py",
        "feature_ensemble.py",
        "train_feature_ensemble.py",
    ]
    sources = {
        name: hashlib.sha256((base.HERE / name).read_bytes()).hexdigest()
        for name in source_names
    }
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "joblib": joblib.__version__,
        "xgboost": getattr(models.xgboost, "__version__", None),
    }

    keys, labels, blocks = data.load_dataset(args.data, {"radar"})
    participants = args.participants or sorted({key[0] for key in keys})
    if not set(participants) <= {key[0] for key in keys}:
        parser.error("A requested participant is absent from the data")

    args.out.mkdir(parents=True)
    config = {
        "experiment": "radar_rf_probability_gate_v1",
        "protocol": args.protocol,
        "targets": args.targets,
        "participants": participants,
        "seed": args.seed,
        "experts": EXPERTS,
        "gate_inputs": "32 radar features + 3 expert OOF high-class probabilities",
        "gate_settings": {
            "n_estimators": 200,
            "max_depth": 4,
            "min_samples_leaf": 8,
            "max_features": "sqrt",
        },
        "tune_score": args.tune_score,
        "cache": args.cache,
        "versions": versions,
        "source_hashes": sources,
        "cache_reuse_note": (
            "Expert and OOF caches are built by train_feature_ensemble.py "
            "from this same source tree"
        ),
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")

    predictions = []
    oof_rows = []
    test_rows = []
    fold_rows = []
    fit_rows = []
    skips = []

    for target in args.targets:
        scale_idx = data.SCALES.index(target)
        for pid in participants:
            ident = {
                "protocol": args.protocol,
                "target": target,
                "seed": args.seed,
                "participant": pid,
            }
            x, y, groups, tx, truth, testkeys = data.build_arrays(
                blocks["radar"], keys, labels, scale_idx, pid, args.protocol
            )
            if len(np.unique(y)) != 2 or len(np.unique(truth)) != 2:
                skips.append(
                    ident | {"reason": "outer split lacks both classes"})
                continue
            try:
                folds = data.fold_indices(y, groups, args.seed)[0]
            except ValueError as exc:
                skips.append(ident | {"reason": str(exc)})
                continue

            clips, width = data.training_clips(
                keys, labels, scale_idx, pid, args.protocol, testkeys
            )
            train_keys = [(p, clip, win)
                          for p, clip in clips for win in range(width)]
            cache_provenance = ident | {
                "sources": sources,
                "versions": versions,
                "tune_score": args.tune_score,
                "train_keys_sha256": hashlib.sha256(
                    json.dumps(train_keys).encode()
                ).hexdigest(),
            }
            case_cache = (
                args.cache / args.protocol /
                f"seed_{args.seed}" / target / f"P{pid:02d}"
            )

            expert_models = []
            oof_pred = []
            oof_prob = []
            print(
                f"{target} P{pid:02d}: loading or fitting cached experts", flush=True)

            for name in EXPERTS:
                expert_cache = case_cache / f"{name}.joblib"
                oof_cache = case_cache / f"{name}_oof.joblib"
                required_cache_files = [
                    expert_cache,
                    expert_cache.with_suffix(".json"),
                    oof_cache,
                    oof_cache.with_suffix(".json"),
                ]
                missing = [str(path)
                           for path in required_cache_files if not path.is_file()]
                if missing:
                    raise FileNotFoundError(
                        "RF gate mode requires the existing expert/OOF cache; it will not "
                        f"refit the base models. Missing: {missing}"
                    )

                signature = cache_provenance | {
                    "family": name,
                    "train_signature": kd.digest_arrays(x, y, groups),
                    "folds": [
                        {"train": tr.tolist(), "validation": va.tolist()}
                        for tr, va in folds
                    ],
                }
                (est, cv_score, params), reused = base.cached_expert(
                    expert_cache,
                    signature,
                    lambda: kd.tune_classifier(
                        x, y, folds, name, args.seed, args.n_jobs, args.tune_score
                    ),
                )
                cross, oof_reused = kd.cross_fitted_predictions(
                    x,
                    y,
                    groups,
                    folds,
                    name,
                    args.seed,
                    args.n_jobs,
                    args.tune_score,
                    oof_cache,
                    cache_provenance,
                )
                if cross["score_kind"] != "probability_high":
                    raise ValueError(
                        f"{name} did not return high-class probabilities")

                expert_models.append(est)
                oof_pred.append(cross["pred"])
                oof_prob.append(cross["score"])
                fit_rows.append(
                    ident
                    | {
                        "expert": name,
                        "cv_score": cv_score,
                        "params": json.dumps(params, default=str),
                        "full_fit_cache_reused": reused,
                        "oof_cache_reused": oof_reused,
                    }
                )
                fold_rows.extend(
                    ident | {"expert": name} | row for row in cross["folds"])

            oof_pred = np.column_stack(oof_pred)
            oof_prob = np.column_stack(oof_prob)

            log_gate = CompetenceGate(
                c=0.1, seed=args.seed).fit(x, y, oof_pred)
            rf_gate = RandomForestProbabilityGate(seed=args.seed).fit(
                x, y, oof_pred, oof_prob
            )

            test_prob = np.column_stack(
                [
                    est.predict_proba(tx)[:, list(est.classes_).index(1)]
                    for est in expert_models
                ]
            )
            test_pred = np.column_stack(
                [est.predict(tx).astype(int) for est in expert_models]
            )

            log_scores = log_gate.predict_competence(tx)
            rf_scores = rf_gate.predict_competence(tx, test_prob)
            log_weights = normalized_weights(log_scores)
            rf_weights = normalized_weights(rf_scores)
            global_weights = normalized_weights(
                rf_gate.global_competence_[None, :])[0]

            best_idx = int(
                np.argmax(
                    [
                        models.balanced_accuracy_score(y, oof_pred[:, j])
                        for j in range(len(EXPERTS))
                    ]
                )
            )
            row_ix = np.arange(len(tx))

            score_methods = {
                "fixed_majority_vote": test_pred.mean(axis=1),
                "fixed_soft_vote": test_prob.mean(axis=1),
                "global_weighted_vote": test_prob @ global_weights,
                "logistic_feature_weighted_vote": (test_prob * log_weights).sum(axis=1),
                "rf_probability_gate_weighted_vote": (test_prob * rf_weights).sum(axis=1),
            }

            preds = {name: test_pred[:, j] for j, name in enumerate(EXPERTS)}
            preds["selected_single_model"] = test_pred[:, best_idx]
            preds["logistic_feature_selection"] = test_pred[row_ix,
                                                            log_scores.argmax(axis=1)]
            preds["rf_probability_gate_selection"] = test_pred[row_ix,
                                                               rf_scores.argmax(axis=1)]
            for name, score in score_methods.items():
                preds[name] = np.where(
                    score == 0.5, test_pred[:, 0], (score > 0.5).astype(int)
                )

            for j, (train_pid, clip, win) in enumerate(train_keys):
                oof_rows.append(
                    ident
                    | {
                        "train_participant": train_pid,
                        "clip": clip,
                        "window": win,
                        "truth": int(y[j]),
                        **{
                            f"{n}_prediction": int(oof_pred[j, k])
                            for k, n in enumerate(EXPERTS)
                        },
                        **{
                            f"{n}_probability_high": float(oof_prob[j, k])
                            for k, n in enumerate(EXPERTS)
                        },
                    }
                )

            for j, (_, clip, win) in enumerate(testkeys):
                test_rows.append(
                    ident
                    | {
                        "clip": clip,
                        "window": win,
                        "selected_single_model": EXPERTS[best_idx],
                        **{
                            f"{n}_competence": float(rf_scores[j, k])
                            for k, n in enumerate(EXPERTS)
                        },
                        **{
                            f"{n}_weight": float(rf_weights[j, k])
                            for k, n in enumerate(EXPERTS)
                        },
                        **{
                            f"{n}_probability_high": float(test_prob[j, k])
                            for k, n in enumerate(EXPERTS)
                        },
                    }
                )

            for method, pred in preds.items():
                predictions.extend(
                    ident
                    | {
                        "corruption_rate": 0.0,
                        "inputs": "radar",
                        "model": method,
                        "outer_fold": 0,
                        "clip": clip,
                        "window": win,
                        "truth": int(ytrue),
                        "pred": int(p),
                    }
                    for (_, clip, win), ytrue, p in zip(testkeys, truth, pred)
                )
                ba = models.balanced_accuracy_score(truth, pred)
                print(
                    f"  {method}: accuracy={100 * np.mean(pred == truth):.2f}%, "
                    f"BA={100 * ba:.2f}%",
                    flush=True,
                )

    if not predictions:
        raise SystemExit("No eligible cases completed")

    outputs = [
        ("predictions", predictions),
        ("training_oof_audit", oof_rows),
        ("test_gate_audit", test_rows),
        ("oof_fold_audit", fold_rows),
        ("fits", fit_rows),
        ("skips", skips),
    ]
    for name, rows in outputs:
        pd.DataFrame(rows).to_csv(args.out / f"{name}.csv", index=False)

    summarize_predictions(pd.DataFrame(predictions), args.out)

    per = pd.read_csv(args.out / "per_participant.csv")
    metrics = ["accuracy", "balanced_accuracy",
               "macro_f1", "recall_low", "recall_high"]
    keycols = ["protocol", "target", "seed", "participant"]
    refs = [
        "selected_single_model",
        "logistic_feature_selection",
        "logistic_feature_weighted_vote",
        "fixed_majority_vote",
        "fixed_soft_vote",
        "global_weighted_vote",
    ]
    methods = ["rf_probability_gate_selection",
               "rf_probability_gate_weighted_vote"]

    pairs = []
    for method in methods:
        for ref in refs:
            left = per[per.model == method]
            right = per[per.model == ref]
            merged = left.merge(
                right, on=keycols, suffixes=("", "_ref"), validate="one_to_one"
            )
            for metric in metrics:
                merged[f"{metric}_pp"] = 100 * \
                    (merged[metric] - merged[f"{metric}_ref"])
            pairs.append(
                merged[keycols + [f"{m}_pp" for m in metrics]].assign(
                    method=method, reference=ref
                )
            )

    paired = pd.concat(pairs, ignore_index=True)
    paired.to_csv(args.out / "paired_per_participant.csv", index=False)
    paired.groupby(["target", "method", "reference"])[
        [f"{m}_pp" for m in metrics]
    ].mean().to_csv(args.out / "paired_summary.csv")

    print(f"\nCOMPLETE: {args.out}")


if __name__ == "__main__":
    main()
