"""Fusion-guided radar error weighting, optional soft distillation, and sensor control.

Add beside data_loader.py, models.py and evaluate.py. Historical files stay unchanged.
"""

import argparse
import hashlib
import json
import platform
import shutil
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

FAMILIES = ["SVM", "RandomForest", "XGBoost", "ExtraTrees"]
HERE = Path(__file__).resolve().parent


def paired_results(per):
    """Paired participant deltas against both relevant labels-only controls."""
    rows = []
    metrics = ["accuracy", "balanced_accuracy",
               "macro_f1", "recall_low", "recall_high"]

    for (protocol, target, seed, pid), group in per.groupby(
        ["protocol", "target", "seed", "participant"]
    ):
        scores = group.set_index("model")
        for label in scores.index:
            family = label.split("__")[0]
            if "__distilled_" in label:
                baselines = ["labels_only", "soft_control_alpha0"]
            elif label.endswith("__fusion_guided"):
                baselines = ["labels_only", "radar_error_weighted"]
            elif label.endswith("__radar_error_weighted"):
                baselines = ["labels_only"]
            else:
                continue

            for baseline in baselines:
                ref = f"{family}__{baseline}"
                if ref not in scores.index:
                    continue
                rows.append(
                    {
                        "protocol": protocol,
                        "target": target,
                        "seed": seed,
                        "participant": pid,
                        "model": label,
                        "reference": ref,
                        **{
                            f"{m}_pp": 100 * (scores.loc[label, m] - scores.loc[ref, m])
                            for m in metrics
                        },
                    }
                )

        # Same fitted hyperparameters and preprocessing recipe, different sensor views.
        a, b = "ExtraTrees__fusion_teacher", "ExtraTrees__radar_same_config"
        rows.append(
            {
                "protocol": protocol,
                "target": target,
                "seed": seed,
                "participant": pid,
                "model": a,
                "reference": b,
                **{
                    f"{m}_pp": 100 * (scores.loc[a, m] - scores.loc[b, m])
                    for m in metrics
                },
            }
        )

    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--stage", choices=["teachers", "students", "all"], default="all"
    )
    parser.add_argument(
        "--mode",
        choices=["error_weighting", "soft"],
        default="error_weighting",
        help="Default: weight OOF radar errors. soft preserves the previous experiment.",
    )
    parser.add_argument(
        "--error-strength",
        type=float,
        default=1.0,
        help="Fixed priority increment: 1 gives selected examples twice the relative weight",
    )
    parser.add_argument(
        "--protocol", choices=["within", "loso"], default="within")
    parser.add_argument("--participants", nargs="+", type=int)
    parser.add_argument("--targets", nargs="+",
                        choices=data.SCALES, default=data.SCALES)
    parser.add_argument("--students", nargs="+",
                        choices=FAMILIES, default=FAMILIES)
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=[0.5],
        help="Fixed positive teacher weights; not test-selected",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument(
        "--tune-score",
        choices=["accuracy", "balanced_accuracy"],
        default="accuracy",
    )
    parser.add_argument(
        "--reference-results",
        type=Path,
        help="Optional original matched output directory for teacher parity",
    )
    args = parser.parse_args(argv)

    if args.out.exists() or args.seed < 0 or args.n_jobs < 1:
        parser.error(
            "Use a fresh output directory, nonnegative seed and positive jobs")
    if not np.isfinite(args.error_strength) or args.error_strength < 0:
        parser.error("Error strength must be finite and nonnegative")
    for options in (args.targets, args.students, args.weights, args.participants or []):
        if len(options) != len(set(options)):
            parser.error("Duplicate options are not allowed")
    if any(not 0 < w <= 1 for w in args.weights):
        parser.error(
            "Teacher weights must be in (0,1]; alpha=0 control is always included"
        )
    if len({f"{w:g}" for w in args.weights}) != len(args.weights):
        parser.error(
            "Teacher weights must have distinct output names at six-digit precision"
        )
    if (
        args.stage != "teachers"
        and "XGBoost" in args.students
        and models.xgboost is None
    ):
        parser.error("Install the pinned XGBoost version for XGBoost students")

    keys, labels, blocks = data.load_dataset(
        args.data, {"radar", "ppg", "gsr"})
    people = args.participants or sorted({p for p, _ in keys})
    if not set(people) <= {p for p, _ in keys}:
        parser.error("Requested participant absent")

    fusion = {
        k: np.hstack([blocks[s][k] for s in ("radar", "ppg", "gsr")]) for k in keys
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
    source_names = [
        "data_loader.py",
        "models.py",
        "distillation_models.py",
        "train_distillation.py",
    ]
    source_hashes = {
        n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in source_names
    }

    reference = None
    if args.reference_results:
        reference = pd.read_csv(args.reference_results / "per_participant.csv")

    args.out.mkdir(parents=True)
    config = vars(args) | {
        "experiment": (
            "fusion_error_weighting_v2"
            if args.mode == "error_weighting"
            else "frozen_full_fusion_teacher_v1"
        ),
        "versions": versions,
        "source_hashes": source_hashes,
        "student_training": (
            "original_labels_with_error_weights"
            if args.mode == "error_weighting"
            else "class_weighted_soft_examples"
        ),
        "guidance": (
            "nested_grouped_oof_training_only"
            if args.mode == "error_weighting"
            else "in_sample_training_probabilities"
        ),
        "selection": "strength_and_alpha_fixed_before_test",
    }
    (args.out / "config.json").write_text(
        json.dumps(config, default=str, indent=2) + "\n"
    )

    for name in ("distillation_models.py", "train_distillation.py"):
        shutil.copyfile(HERE / name, args.out / name)

    predictions = []
    fits = []
    targets = []
    skipped = []
    checks = []
    weight_audits = []
    weight_stats = []
    fold_audits = []
    changes = []

    for target in args.targets:
        for pid in people:
            print(f"{target} P{pid:02d}: {args.stage}", flush=True)
            si = data.SCALES.index(target)
            rx, y, groups, rtest, truth, test_keys = data.build_arrays(
                blocks["radar"], keys, labels, si, pid, args.protocol
            )
            fx, yy, gg, ftest, tt, kk = data.build_arrays(
                fusion, keys, labels, si, pid, args.protocol
            )
            for a, b in ((y, yy), (groups, gg), (truth, tt)):
                np.testing.assert_array_equal(a, b)
            if test_keys != kk:
                raise ValueError("Sensor test identities differ")

            identity = {
                "protocol": args.protocol,
                "target": target,
                "participant": pid,
                "seed": args.seed,
            }
            if len(np.unique(y)) != 2 or len(np.unique(truth)) != 2:
                skipped.append(
                    identity | {"reason": "outer split lacks both classes"})
                continue
            try:
                folds = data.fold_indices(y, groups, args.seed)[0]
            except ValueError as exc:
                skipped.append(identity | {"reason": str(exc)})
                continue
            for tr, va in folds:
                if set(groups[tr]) & set(groups[va]):
                    raise ValueError("Training CV group leakage")

            training_clips, width = data.training_clips(
                keys, labels, si, pid, args.protocol, test_keys
            )
            expected_y = np.repeat(
                [int(labels[k][si] > 5) for k in training_clips], width
            )
            np.testing.assert_array_equal(y, expected_y)

            train_keys = [(p, c, w)
                          for p, c in training_clips for w in range(width)]
            if set(train_keys) & set(test_keys):
                raise ValueError("Outer training/test window overlap")

            metadata = identity | {
                "tune_score": args.tune_score,
                "versions": versions,
                "source_hashes": source_hashes,
                "train_signature": kd.digest_arrays(fx, rx, y, groups),
                "train_keys_sha256": hashlib.sha256(
                    json.dumps(train_keys).encode()
                ).hexdigest(),
            }
            cache = args.cache / args.protocol / \
                f"seed_{args.seed}" / target / f"P{pid:02d}"
            bundle, reused = kd.load_or_fit_teacher(
                cache,
                metadata,
                fx,
                rx,
                y,
                folds,
                args.seed,
                args.n_jobs,
                args.tune_score,
                require_cache=args.stage == "students",
            )
            print(
                f"  Teacher cache: {'reused' if reused else 'trained and saved'}",
                flush=True,
            )

            teacher = bundle["teacher"]
            p = kd.teacher_probability(teacher, fx)
            np.testing.assert_array_equal(p, bundle["train_probability"])

            def record(
                fitted,
                view,
                family,
                condition,
                alpha=None,
                cv_score=None,
                **training_info,
            ):
                xx = ftest if view == "all" else rtest
                pred, values, kind = kd.predict_with_score(fitted, xx)
                name = f"{family}__{condition}"
                context = identity | {
                    "corruption_rate": 0.0,
                    "inputs": view,
                    "model": name,
                    "family": family,
                    "condition": condition,
                    "teacher_weight": alpha,
                    "outer_fold": 0,
                    **training_info,
                }
                predictions.extend(
                    context
                    | {
                        "clip": c,
                        "window": w,
                        "truth": int(t),
                        "pred": int(pr),
                        "score": float(v),
                        "score_kind": kind,
                    }
                    for (_, c, w), t, pr, v in zip(test_keys, truth, pred, values)
                )
                fits.append(
                    context
                    | {
                        "train_cv_score": cv_score,
                        "teacher_cache_reused": reused,
                    }
                )
                print(
                    f"  {name}: accuracy={100 * np.mean(pred == truth):.2f}%, "
                    f"BA={100 * models.balanced_accuracy_score(truth, pred):.2f}%",
                    flush=True,
                )
                return pred

            teacher_pred = record(
                teacher,
                "all",
                "ExtraTrees",
                "fusion_teacher",
                cv_score=bundle["cv_score"],
            )
            record(
                bundle["radar_same_config"],
                "radar",
                "ExtraTrees",
                "radar_same_config",
            )

            if reference is not None:
                ref = reference[
                    (reference.protocol == args.protocol)
                    & (reference.scale == target)
                    & (reference.participant == pid)
                    & (reference.seed == args.seed)
                    & (reference.experiment == "fusion_all")
                    & (reference.model == "ExtraTrees")
                ]
                if len(ref) != 1:
                    raise ValueError(
                        "Expected one archived fusion teacher score row")
                vals = (
                    models.accuracy_score(truth, teacher_pred),
                    models.balanced_accuracy_score(truth, teacher_pred),
                )
                matched = all(
                    np.isclose(a, float(ref.iloc[0][k]), rtol=0, atol=1e-12)
                    for a, k in zip(vals, ("accuracy", "balanced_accuracy"))
                )
                checks.append(identity | {"metric_match": matched})
                if not matched:
                    pd.DataFrame(checks).to_csv(
                        args.out / "teacher_reference_check.csv", index=False
                    )
                    raise ValueError(
                        "Fusion teacher metric mismatch with archive; "
                        "inspect environment/data"
                    )

            frame = pd.DataFrame(
                train_keys, columns=["train_participant", "clip", "window"]
            )
            frame = frame.assign(**identity, truth=y, teacher_probability=p)
            if args.mode == "soft":
                for weight in args.weights:
                    frame[f"target_alpha_{weight:g}"] = (
                        1 - weight) * y + weight * p
            targets.append(frame)

            info = {
                "teacher_train_accuracy": float(np.mean(teacher.predict(fx) == y)),
                "teacher_mean_abs_error_to_label": float(np.mean(abs(p - y))),
                "teacher_exact_label_fraction": float(
                    np.mean(np.isclose(p, y, rtol=0, atol=1e-12))
                ),
            }
            (cache / "training_diagnostics.json").write_text(json.dumps(info, indent=2))
            print(
                f"  Teacher training probabilities: "
                f"mean |p-y|={info['teacher_mean_abs_error_to_label']:.4f}; "
                f"exact-label fraction={info['teacher_exact_label_fraction']:.3f}",
                flush=True,
            )

            if args.stage != "teachers":
                fusion_oof = None
                if args.mode == "error_weighting":
                    fusion_oof, reused_oof = kd.cross_fitted_predictions(
                        fx,
                        y,
                        groups,
                        folds,
                        "ExtraTrees",
                        args.seed,
                        args.n_jobs,
                        args.tune_score,
                        cache / "error_weighting_v1/fusion_teacher.joblib",
                        metadata,
                    )
                    teacher_oof_ba = models.balanced_accuracy_score(
                        y, fusion_oof["pred"]
                    )
                    print(
                        f"  Fusion teacher grouped OOF BA={100 * teacher_oof_ba:.2f}% "
                        f"({'cached' if reused_oof else 'computed'}); "
                        "error masks use these OOF predictions.",
                        flush=True,
                    )
                    fold_audits.extend(
                        identity | {"role": "fusion_teacher",
                                    "family": "ExtraTrees", **r}
                        for r in fusion_oof["folds"]
                    )

                for family in args.students:
                    original, cv_score, params = kd.tune_classifier(
                        rx, y, folds, family, args.seed, args.n_jobs, args.tune_score
                    )
                    original_pred = record(
                        original, "radar", family, "labels_only", cv_score=cv_score
                    )
                    model_dir = args.out / "student_models" / \
                        target / f"P{pid:02d}"
                    model_dir.mkdir(parents=True, exist_ok=True)
                    joblib.dump(original, model_dir /
                                f"{family}_labels_only.joblib")
                    (model_dir / f"{family}_params.json").write_text(
                        json.dumps(
                            {k: v for k, v in params.items() if k != "clf"},
                            default=str,
                            indent=2,
                        )
                    )

                    if args.mode == "soft":
                        for weight in [0.0, *args.weights]:
                            fitted = kd.fit_soft_classifier(
                                original, rx, y, p, weight
                            )
                            condition = (
                                "soft_control_alpha0"
                                if weight == 0
                                else f"distilled_alpha{weight:g}"
                            )
                            record(
                                fitted,
                                "radar",
                                family,
                                condition,
                                alpha=weight,
                                cv_score=cv_score,
                            )
                            joblib.dump(
                                fitted, model_dir /
                                f"{family}_{condition}.joblib"
                            )
                    else:
                        radar_oof, reused_oof = kd.cross_fitted_predictions(
                            rx,
                            y,
                            groups,
                            folds,
                            family,
                            args.seed,
                            args.n_jobs,
                            args.tune_score,
                            cache / "error_weighting_v1" /
                            f"radar_{family}.joblib",
                            metadata,
                        )
                        weights, wrong, guided = kd.error_weights(
                            y,
                            radar_oof["pred"],
                            fusion_oof["pred"],
                            args.error_strength,
                        )

                        audit = pd.DataFrame(
                            train_keys,
                            columns=["train_participant", "clip", "window"],
                        )
                        audit = audit.assign(
                            **identity,
                            family=family,
                            truth=y,
                            radar_oof_prediction=radar_oof["pred"],
                            fusion_oof_prediction=fusion_oof["pred"],
                            radar_wrong=wrong,
                            fusion_correct=fusion_oof["pred"] == y,
                            guided=guided,
                            weight_all_errors=weights["radar_error_weighted"],
                            weight_fusion_guided=weights["fusion_guided"],
                        )
                        weight_audits.append(audit)
                        weight_stats.append(
                            identity
                            | {
                                "family": family,
                                "training_rows": len(y),
                                "radar_errors": int(wrong.sum()),
                                "guided_errors": int(guided.sum()),
                                "error_strength": args.error_strength,
                                "teacher_oof_ba": teacher_oof_ba,
                                "radar_oof_ba": models.balanced_accuracy_score(
                                    y, radar_oof["pred"]
                                ),
                                "teacher_fallback_folds": sum(
                                    r["fallback"] for r in fusion_oof["folds"]
                                ),
                                "radar_fallback_folds": sum(
                                    r["fallback"] for r in radar_oof["folds"]
                                ),
                            }
                        )
                        fold_audits.extend(
                            identity | {"role": "radar", "family": family, **r}
                            for r in radar_oof["folds"]
                        )
                        print(
                            f"  {family} OOF radar mistakes={wrong.sum()}/{len(y)}, "
                            f"fusion-correct mistakes={guided.sum()}",
                            flush=True,
                        )

                        for condition, sample_weights in weights.items():
                            selected = (
                                wrong if condition == "radar_error_weighted" else guided
                            )
                            fitted = kd.fit_weighted_classifier(
                                original, rx, y, sample_weights
                            )
                            pred = record(
                                fitted,
                                "radar",
                                family,
                                condition,
                                cv_score=cv_score,
                                error_strength=args.error_strength,
                                priority_training_rows=int(selected.sum()),
                            )
                            joblib.dump(
                                fitted, model_dir /
                                f"{family}_{condition}.joblib"
                            )

                            corrected = (original_pred != truth) & (
                                pred == truth)
                            introduced = (original_pred == truth) & (
                                pred != truth)
                            changes.append(
                                identity
                                | {
                                    "family": family,
                                    "model": f"{family}__{condition}",
                                    "reference": f"{family}__labels_only",
                                    "test_windows": len(truth),
                                    "corrected": int(corrected.sum()),
                                    "new_errors": int(introduced.sum()),
                                    "still_correct": int(
                                        ((original_pred == truth)
                                         & (pred == truth)).sum()
                                    ),
                                    "still_wrong": int(
                                        ((original_pred != truth)
                                         & (pred != truth)).sum()
                                    ),
                                    "accuracy_change_pp": 100
                                    * (corrected.sum() - introduced.sum())
                                    / len(truth),
                                }
                            )

            # Checkpoint after each participant-target case.
            pd.DataFrame(predictions).to_csv(
                args.out / "predictions.csv", index=False)
            pd.DataFrame(fits).to_csv(args.out / "fits.csv", index=False)
            pd.concat(targets, ignore_index=True).to_csv(
                args.out / "teacher_training_targets.csv", index=False
            )
            if checks:
                pd.DataFrame(checks).to_csv(
                    args.out / "teacher_reference_check.csv", index=False
                )
            if weight_audits:
                pd.concat(weight_audits, ignore_index=True).to_csv(
                    args.out / "training_weight_audit.csv", index=False
                )
                pd.DataFrame(weight_stats).to_csv(
                    args.out / "weight_summary.csv", index=False
                )
                pd.DataFrame(fold_audits).to_csv(
                    args.out / "oof_fold_audit.csv", index=False
                )
                pd.DataFrame(changes).to_csv(
                    args.out / "test_prediction_changes.csv", index=False
                )

    pd.DataFrame(skipped, columns=[*identity.keys(), "reason"]).to_csv(
        args.out / "skips.csv", index=False
    )
    if not predictions:
        raise SystemExit("No completed cases; inspect skips.csv")

    summarize_predictions(pd.DataFrame(predictions), args.out)
    per = pd.read_csv(args.out / "per_participant.csv")
    paired = paired_results(per)
    paired.to_csv(args.out / "paired_per_participant.csv", index=False)

    deltas = [c for c in paired.columns if c.endswith("_pp")]
    summary = paired.groupby(["target", "model", "reference"])[deltas].mean()
    summary["participants"] = paired.groupby(
        ["target", "model", "reference"]).size()
    summary.to_csv(args.out / "paired_summary.csv")

    print("\nPaired changes (percentage points):\n" +
          summary.round(3).to_string())
    if changes:
        cols = [
            "target",
            "participant",
            "model",
            "corrected",
            "new_errors",
            "accuracy_change_pp",
        ]
        print(
            "\nCorrections versus new errors on the untouched test windows:\n"
            + pd.DataFrame(changes)[cols].round(3).to_string(index=False)
        )


if __name__ == "__main__":
    main()
