"""Frozen teachers, soft-label training, and fusion-guided error weighting.

Reuses models.py. No regression surrogate and no outer-test-based selection.
"""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.pipeline import Pipeline

import data_loader as data
import models


def compatible_teacher_signature(old, new):
    """Reuse cached teachers only when their complete signatures match."""
    return old == new


def digest_arrays(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        a = np.asarray(array, dtype="<f8").copy(order="C")
        a[np.isnan(a)] = np.nan
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def tune_classifier(x, y, folds, name, seed, jobs, score):
    """Use the existing 48-candidate search unchanged."""
    _, fitted, cv_score, params = next(
        models.fit_models(x, y, folds, [name], seed, jobs, score)
    )
    return fitted, cv_score, params


def teacher_probability(teacher, x):
    classes = list(teacher.classes_)
    if set(classes) != {0, 1}:
        raise ValueError(f"Teacher classes must be 0/1, found {classes}")
    p = teacher.predict_proba(x)[:, classes.index(1)]
    if p.shape != (len(x),) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid teacher probabilities")
    return p


def load_or_fit_teacher(
    cache,
    metadata,
    fusion_x,
    radar_x,
    y,
    folds,
    seed,
    jobs,
    score,
    require_cache=False,
):
    """Cache training-only teacher and identical-configuration radar baseline."""
    cache = Path(cache)
    manifest = cache / "manifest.json"
    artifact = cache / "models.joblib"
    signature = json.loads(json.dumps(metadata, sort_keys=True, default=str))

    if cache.exists():
        if not manifest.is_file() or not artifact.is_file():
            raise ValueError(
                f"Incomplete teacher cache: {cache}. Use a new cache path."
            )
        old = json.loads(manifest.read_text())
        if not compatible_teacher_signature(old["signature"], signature):
            raise ValueError(
                f"Teacher cache does not match training data/settings: {cache}"
            )
        if hashlib.sha256(artifact.read_bytes()).hexdigest() != old["artifact_sha256"]:
            raise ValueError(f"Teacher cache checksum differs: {cache}")
        # Only load caches created by this project in a trusted working directory.
        return joblib.load(artifact), True

    if require_cache:
        raise FileNotFoundError(
            f"Train teachers first; missing cache: {cache}")

    teacher, cv_score, params = tune_classifier(
        fusion_x, y, folds, "ExtraTrees", seed, jobs, score
    )
    radar = clone(teacher).fit(radar_x, y)
    bundle = {
        "teacher": teacher,
        "radar_same_config": radar,
        "cv_score": cv_score,
        "teacher_params": {k: v for k, v in params.items() if k != "clf"},
        "train_probability": teacher_probability(teacher, fusion_x),
    }

    cache.mkdir(parents=True)
    temp = cache / "models.tmp.joblib"
    joblib.dump(bundle, temp)
    temp.replace(artifact)

    record = {
        "signature": signature,
        "cv_score": cv_score,
        "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "teacher_params": bundle["teacher_params"],
    }
    manifest.write_text(json.dumps(record, default=str, indent=2) + "\n")
    return bundle, False


def soft_examples(x, y, probabilities, alpha):
    y = np.asarray(y)
    p = np.asarray(probabilities, dtype=float)
    if y.shape != (len(x),) or p.shape != y.shape or set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected aligned rows and two-class binary labels")
    if not 0 <= alpha <= 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Teacher probabilities and alpha must be in [0,1]")

    target = (1 - alpha) * y + alpha * p
    costs = len(y) / (2 * np.bincount(y.astype(int), minlength=2))
    expanded_x = np.concatenate([x, x])
    expanded_y = np.repeat([0, 1], len(y))
    weights = np.r_[(1 - target) * costs[0], target * costs[1]]
    weights *= len(y) / weights.sum()
    return expanded_x, expanded_y, weights


def fit_soft_classifier(template, x, y, probabilities, alpha):
    """Keep preprocessing on original rows; expand only classifier training."""
    prepared = clone(template)
    preprocess = prepared[:-1]
    z = preprocess.fit_transform(x, y)
    classifier = prepared.named_steps["clf"]
    if "class_weight" in classifier.get_params():
        classifier.set_params(class_weight=None)
    if "scale_pos_weight" in classifier.get_params():
        classifier.set_params(scale_pos_weight=1.0)
    xx, yy, weights = soft_examples(z, y, probabilities, alpha)

    classifier.fit(xx, yy, sample_weight=weights)
    return Pipeline([*preprocess.steps, ("clf", classifier)])


def predict_with_score(fitted, x):
    pred = fitted.predict(x).astype(int)
    if hasattr(fitted, "predict_proba"):
        values = fitted.predict_proba(x)[:, list(fitted.classes_).index(1)]
        return pred, values, "probability_high"
    return pred, fitted.decision_function(x), "svm_decision_score"


def validate_grouped_folds(y, groups, folds):
    """Require full validation coverage, disjoint rows/groups and two train classes."""
    visits = np.zeros(len(y), dtype=int)
    for tr, va in folds:
        if len(tr) == 0 or len(va) == 0:
            raise ValueError("Empty OOF fold")
        if len(np.unique(tr)) != len(tr) or len(np.unique(va)) != len(va):
            raise ValueError("Duplicate OOF row index")
        if not np.array_equal(np.sort(np.r_[tr, va]), np.arange(len(y))):
            raise ValueError("OOF fold must partition all input rows")
        if set(groups[tr]) & set(groups[va]):
            raise ValueError("OOF training/validation groups overlap")
        if len(np.unique(y[tr])) != 2:
            raise ValueError("OOF training fold lacks both classes")
        visits[va] += 1
    if not np.all(visits == 1):
        raise ValueError("Each training row needs exactly one OOF prediction")


def cross_fitted_predictions(
    x,
    y,
    groups,
    folds,
    name,
    seed,
    jobs,
    score,
    cache_file,
    provenance,
):
    validate_grouped_folds(y, groups, folds)
    path = Path(cache_file)
    manifest = path.with_suffix(".json")
    signature = json.loads(
        json.dumps(
            {
                "provenance": provenance,
                "family": name,
                "training_signature": digest_arrays(x, y, groups),
                "seed": seed,
                "score": score,
                "folds": [
                    {"train": tr.tolist(), "validation": va.tolist()}
                    for tr, va in folds
                ],
            },
            sort_keys=True,
            default=str,
        )
    )

    if path.exists() or manifest.exists():
        if not path.is_file() or not manifest.is_file():
            raise ValueError(f"Incomplete OOF cache: {path}")
        old = json.loads(manifest.read_text())
        if (
            old["signature"] != signature
            or old["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
        ):
            raise ValueError(
                f"OOF cache does not match data/code/settings: {path}")
        return joblib.load(path), True

    pred = np.full(len(y), -1, dtype=int)
    values = np.full(len(y), np.nan)
    rows = []

    for fold, (tr, va) in enumerate(folds):
        try:
            inner = data.fold_indices(y[tr], groups[tr], seed)[0]
        except ValueError:
            inner = None

        if inner is None:
            # This fixed candidate never uses labels from the held-out OOF side.
            block = models.candidate_blocks(name, seed, models.TREES)[0][0]
            params = {k: v[0] for k, v in block.items()}
            fitted = models.pipeline().set_params(**params).fit(x[tr], y[tr])
        else:
            validate_grouped_folds(y[tr], groups[tr], inner)
            fitted, _, params = tune_classifier(
                x[tr], y[tr], inner, name, seed, jobs, score
            )

        pr, sc, kind = predict_with_score(fitted, x[va])
        pred[va] = pr
        values[va] = sc
        rows.append(
            {
                "fold": fold,
                "fallback": inner is None,
                "train_groups": json.dumps(sorted(map(int, np.unique(groups[tr])))),
                "validation_groups": json.dumps(
                    sorted(map(int, np.unique(groups[va])))
                ),
                "validation_rows": len(va),
                "validation_ba": float(models.balanced_accuracy_score(y[va], pr)),
                "params": json.dumps(
                    {k: v for k, v in params.items() if k != "clf"}, default=str
                ),
            }
        )

    if not set(pred) <= {0, 1} or not np.isfinite(values).all():
        raise ValueError("Incomplete or invalid OOF predictions")

    result = {"pred": pred, "score": values, "score_kind": kind, "folds": rows}
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    joblib.dump(result, temp)
    temp.replace(path)
    manifest.write_text(
        json.dumps(
            {
                "signature": signature,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )
    return result, False


def error_weights(y, radar_pred, fusion_pred, strength):
    """Masks use OOF training predictions, never final test errors."""
    y, radar_pred, fusion_pred = map(np.asarray, (y, radar_pred, fusion_pred))
    if y.ndim != 1 or radar_pred.shape != y.shape or fusion_pred.shape != y.shape:
        raise ValueError("Error-weight inputs must be aligned vectors")
    if any(not set(v) <= {0, 1} for v in (y, radar_pred, fusion_pred)):
        raise ValueError("Expected binary labels and OOF predictions")
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("Error strength must be finite and nonnegative")

    wrong = radar_pred != y
    guided = wrong & (fusion_pred == y)
    weights = {}
    for name, mask in (("radar_error_weighted", wrong), ("fusion_guided", guided)):
        w = 1.0 + strength * mask
        weights[name] = w / w.mean()
    return weights, wrong, guided


def fit_weighted_classifier(template, x, y, weights):
    """Original rows/labels/model settings; change classifier loss weights only."""
    weights = np.asarray(weights, dtype=float)
    if (
        weights.shape != (len(y),)
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
    ):
        raise ValueError(
            "Expected one finite positive weight per training row")

    fitted = clone(template)
    if np.all(weights == weights[0]):
        # Preserve exact ordinary fitting when no examples get extra priority.
        return fitted.fit(x, y)
    return fitted.fit(x, y, clf__sample_weight=weights)
