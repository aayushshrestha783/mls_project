"""Radar-only feature-dependent ensemble; reuses grouped tuning and evaluator."""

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
from feature_ensemble import CompetenceGate, FeatureEnsemble, RandomForestCompetenceGate

HERE = Path(__file__).resolve().parent
ALLOWED = ["ExtraTrees", "RandomForest", "XGBoost", "DecisionTree"]


def cached_expert(path, signature, fit):
    manifest = path.with_suffix(".json")
    canonical = json.loads(json.dumps(signature, sort_keys=True, default=str))
    if path.exists() or manifest.exists():
        if not path.is_file() or not manifest.is_file():
            raise ValueError(f"Incomplete expert cache: {path}")
        old = json.loads(manifest.read_text())
        if (
            old["signature"] != canonical
            or old["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
        ):
            raise ValueError(
                f"Expert cache mismatch: {path}; use a fresh cache")
        return joblib.load(path), True

    result = fit()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    joblib.dump(result, tmp)
    tmp.replace(path)
    manifest.write_text(
        json.dumps(
            {
                "signature": canonical,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )
    return result, False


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
    parser.add_argument("--models", nargs="+",
                        choices=ALLOWED, default=ALLOWED[:3])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--gate-c", type=float, default=0.1)
    parser.add_argument(
        "--gate", choices=["logistic", "random_forest"], default="logistic"
    )
    parser.add_argument(
        "--tune-score",
        choices=["accuracy", "balanced_accuracy"],
        default="accuracy",
    )
    args = parser.parse_args(argv)

    if (
        args.out.exists()
        or args.seed < 0
        or args.n_jobs < 1
        or not np.isfinite(args.gate_c)
        or args.gate_c <= 0
    ):
        parser.error(
            "Use fresh output, nonnegative seed, positive jobs and gate C")
    for values in (args.models, args.targets, args.participants or []):
        if len(values) != len(set(values)):
            parser.error("Duplicate options")
    if "ExtraTrees" not in args.models or len(args.models) < 2:
        parser.error("Include ExtraTrees and at least one other model")
    if "XGBoost" in args.models and models.xgboost is None:
        parser.error("Install pinned XGBoost")

    names = ["ExtraTrees"] + [n for n in args.models if n != "ExtraTrees"]
    source_names = [
        "data_loader.py",
        "models.py",
        "distillation_models.py",
        "feature_ensemble.py",
        "train_feature_ensemble.py",
    ]
    sources = {
        n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in source_names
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
    available = sorted({k[0] for k in keys})
    people = args.participants or available
    if not set(people) <= set(available):
        parser.error("Participant absent")

    args.out.mkdir(parents=True)
    gate_inputs = (
        "32 raw radar features"
        if args.gate == "logistic"
        else "32 radar features plus each expert high-class OOF probability"
    )
    gate_settings = (
        {"C": args.gate_c, "penalty": "L2", "max_iter": 2000}
        if args.gate == "logistic"
        else {
            "n_estimators": 200,
            "max_depth": 4,
            "min_samples_leaf": 8,
            "max_features": "sqrt",
        }
    )
    config = vars(args) | {
        "experiment": f"radar_feature_ensemble_{args.gate}_gate_v1",
        "expert_order": names,
        "versions": versions,
        "source_hashes": sources,
        "gate_inputs": gate_inputs,
        "gate_settings": gate_settings,
        "gate_target": "OOF expert correctness, weighted equally by emotion class",
    }
    (args.out / "config.json").write_text(
        json.dumps(config, default=str, indent=2) + "\n"
    )

    for filename in ("feature_ensemble.py", "train_feature_ensemble.py"):
        shutil.copyfile(HERE / filename, args.out / filename)

    records = []
    audits = []
    fold_audits = []
    skips = []
    fit_rows = []
    selection_rows = []

    for target in args.targets:
        scale_idx = data.SCALES.index(target)
        for pid in people:
            identity = {
                "protocol": args.protocol,
                "target": target,
                "participant": pid,
                "seed": args.seed,
            }
            x, y, g, tx, truth, tk = data.build_arrays(
                blocks["radar"], keys, labels, scale_idx, pid, args.protocol
            )
            if len(np.unique(y)) != 2 or len(np.unique(truth)) != 2:
                skips.append(
                    identity | {"reason": "outer split lacks both classes"})
                continue
            try:
                folds = data.fold_indices(y, g, args.seed)[0]
            except ValueError as exc:
                skips.append(identity | {"reason": str(exc)})
                continue

            clips, width = data.training_clips(
                keys, labels, scale_idx, pid, args.protocol, tk
            )
            train_keys = [(p, c, w) for p, c in clips for w in range(width)]
            np.testing.assert_array_equal(
                y, np.repeat([int(labels[k][scale_idx] > 5)
                             for k in clips], width)
            )
            if set(train_keys) & set(tk):
                raise ValueError("Outer train/test overlap")

            provenance = identity | {
                "sources": sources,
                "versions": versions,
                "tune_score": args.tune_score,
                "train_keys_sha256": hashlib.sha256(
                    json.dumps(train_keys).encode()
                ).hexdigest(),
            }
            cache = args.cache / args.protocol / \
                f"seed_{args.seed}" / target / f"P{pid:02d}"

            experts = []
            oof = []
            oof_probabilities = []
            print(f"{target} P{pid:02d}: radar feature ensemble", flush=True)

            for name in names:
                signature = provenance | {
                    "family": name,
                    "train_signature": kd.digest_arrays(x, y, g),
                    "folds": [
                        {"train": tr.tolist(), "validation": va.tolist()}
                        for tr, va in folds
                    ],
                }
                (est, score, params), reused = cached_expert(
                    cache / f"{name}.joblib",
                    signature,
                    lambda: kd.tune_classifier(
                        x, y, folds, name, args.seed, args.n_jobs, args.tune_score
                    ),
                )
                cross, oo_reused = kd.cross_fitted_predictions(
                    x,
                    y,
                    g,
                    folds,
                    name,
                    args.seed,
                    args.n_jobs,
                    args.tune_score,
                    cache / f"{name}_oof.joblib",
                    provenance,
                )
                if cross["score_kind"] != "probability_high":
                    raise ValueError("Probability classifier required")

                experts.append(est)
                oof.append(cross["pred"])
                oof_probabilities.append(cross["score"])
                fit_rows.append(
                    identity
                    | {
                        "family": name,
                        "cv_score": score,
                        "params": json.dumps(params, default=str),
                    }
                )
                fold_audits.extend(
                    identity | {"family": name} | row for row in cross["folds"]
                )
                print(
                    f"  {name}: full fit {'cached' if reused else 'computed'}, "
                    f"OOF {'cached' if oo_reused else 'computed'}",
                    flush=True,
                )

            oof = np.column_stack(oof)
            oof_probabilities = np.column_stack(oof_probabilities)

            if args.gate == "random_forest":
                gate = RandomForestCompetenceGate(seed=args.seed).fit(
                    x, y, oof, oof_probabilities
                )
            else:
                gate = CompetenceGate(args.gate_c, args.seed).fit(x, y, oof)

            ensemble = FeatureEnsemble(names, experts, gate)
            result = ensemble.predict_details(tx)
            if args.gate == "random_forest":
                result["predictions"]["rf_gate_selection"] = result["predictions"].pop(
                    "feature_selection"
                )
                result["predictions"]["rf_gate_weighted_vote"] = result["predictions"].pop(
                    "feature_weighted_vote"
                )

            # Save all objects required for inference, including each preprocessing pipeline.
            modeldir = args.out / "ensemble_models" / target
            modeldir.mkdir(parents=True, exist_ok=True)
            joblib.dump(ensemble, modeldir / f"P{pid:02d}.joblib")

            for j, (train_pid, clip, win) in enumerate(train_keys):
                audits.append(
                    identity
                    | {
                        "train_participant": train_pid,
                        "clip": clip,
                        "window": win,
                        "truth": int(y[j]),
                        **{
                            f"{name}_oof_prediction": int(oof[j, k])
                            for k, name in enumerate(names)
                        },
                        **{
                            f"{name}_oof_probability_high": float(oof_probabilities[j, k])
                            for k, name in enumerate(names)
                        },
                        **{
                            f"{name}_correct": bool(oof[j, k] == y[j])
                            for k, name in enumerate(names)
                        },
                    }
                )

            for j, (_, clip, win) in enumerate(tk):
                selection_rows.append(
                    identity
                    | {
                        "clip": clip,
                        "window": win,
                        "selected_expert": names[result["choice"][j]],
                        **{
                            f"{name}_competence": float(result["competence"][j, k])
                            for k, name in enumerate(names)
                        },
                        **{
                            f"{name}_weight": float(result["weights"][j, k])
                            for k, name in enumerate(names)
                        },
                        **{
                            f"{name}_probability_high": float(result["probabilities"][j, k])
                            for k, name in enumerate(names)
                        },
                    }
                )

            for method, pred in result["predictions"].items():
                records.extend(
                    identity
                    | {
                        "corruption_rate": 0.0,
                        "inputs": "radar",
                        "model": method,
                        "outer_fold": 0,
                        "clip": c,
                        "window": w,
                        "truth": int(t),
                        "pred": int(pr),
                    }
                    for (_, c, w), t, pr in zip(tk, truth, pred)
                )
                print(
                    f"  {method}: accuracy={100 * np.mean(pred == truth):.2f}%, "
                    f"BA={100 * models.balanced_accuracy_score(truth, pred):.2f}%",
                    flush=True,
                )

            outputs = [
                ("predictions", records),
                ("training_oof_audit", audits),
                ("oof_fold_audit", fold_audits),
                ("fits", fit_rows),
                ("test_gate_audit", selection_rows),
            ]
            for filename, rows in outputs:
                pd.DataFrame(rows).to_csv(
                    args.out / f"{filename}.csv", index=False)

    pd.DataFrame(skips).to_csv(args.out / "skips.csv", index=False)
    if not records:
        raise SystemExit("No completed cases")

    summarize_predictions(pd.DataFrame(records), args.out)
    per = pd.read_csv(args.out / "per_participant.csv")
    metrics = ["accuracy", "balanced_accuracy",
               "macro_f1", "recall_low", "recall_high"]
    cols = ["protocol", "target", "seed", "participant", "model"]
    pairs = []
    adaptive_models = (
        ["rf_gate_selection", "rf_gate_weighted_vote"]
        if args.gate == "random_forest"
        else ["feature_selection", "feature_weighted_vote"]
    )

    for reference in [
        "ExtraTrees",
        "fixed_majority_vote",
        "fixed_soft_vote",
        "global_weighted_vote",
    ]:
        left = (
            per[per.model != "ExtraTrees"]
            if reference == "ExtraTrees"
            else per[per.model.isin(adaptive_models)]
        )
        changes = left.merge(
            per[per.model == reference],
            on=["protocol", "target", "seed", "participant"],
            suffixes=("", "_base"),
            validate="many_to_one",
        )
        for m in metrics:
            changes[f"{m}_pp"] = 100 * (changes[m] - changes[f"{m}_base"])
        changes = changes[cols + [f"{m}_pp" for m in metrics]]
        changes["reference"] = reference
        pairs.append(changes)

    paired = pd.concat(pairs, ignore_index=True)
    paired.to_csv(args.out / "paired_per_participant.csv", index=False)

    summary = paired.groupby(["target", "model", "reference"])[
        [f"{m}_pp" for m in metrics]
    ].mean()
    summary["participants"] = paired.groupby(
        ["target", "model", "reference"]).size()
    summary.to_csv(args.out / "paired_summary.csv")

    outcomes = paired.groupby(["target", "model", "reference"]).balanced_accuracy_pp.agg(
        improved=lambda v: int((v > 1e-9).sum()),
        worsened=lambda v: int((v < -1e-9).sum()),
        tied=lambda v: int((abs(v) <= 1e-9).sum()),
    )
    outcomes.to_csv(args.out / "participant_outcomes.csv")
    print("\nPaired changes (percentage points):\n" +
          summary.round(3).to_string())


if __name__ == "__main__":
    main()
