"""Feature-conditioned competence gates for radar-only classifier ensembles."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class CompetenceGate:
    def __init__(self, c=0.1, seed=0):
        self.c = c
        self.seed = seed
        self.uses_probabilities = False

    def fit(self, x, y, oof_predictions):
        x = np.asarray(x)
        y = np.asarray(y)
        pred = np.asarray(oof_predictions)
        if (
            x.ndim != 2
            or x.shape[1] != 32
            or y.shape != (len(x),)
            or pred.ndim != 2
            or pred.shape[0] != len(y)
            or pred.shape[1] < 2
            or set(np.unique(y)) != {0, 1}
            or not set(np.unique(pred)) <= {0, 1}
            or not np.isfinite(self.c)
            or self.c <= 0
        ):
            raise ValueError(
                "Expected 32 radar columns, binary labels/OOF predictions, positive C"
            )

        self.n_experts_ = pred.shape[1]
        self.estimators_ = []
        counts = np.bincount(y.astype(int), minlength=2)
        weights = len(y) / (2 * counts[y.astype(int)])
        correct = pred == y[:, None]
        self.global_competence_ = np.average(correct, axis=0, weights=weights)

        for j in range(self.n_experts_):
            target = correct[:, j].astype(int)
            if len(np.unique(target)) == 1:
                self.estimators_.append(float(target[0]))
            else:
                est = make_pipeline(
                    SimpleImputer(strategy="median", keep_empty_features=True),
                    StandardScaler(),
                    LogisticRegression(
                        C=self.c,
                        max_iter=2000,
                        solver="lbfgs",
                        random_state=self.seed,
                    ),
                )
                est.fit(x, target, logisticregression__sample_weight=weights)
                self.estimators_.append(est)
        return self

    def predict_competence(self, x, probabilities=None):
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != 32:
            raise ValueError(
                "Inference requires exactly 32 radar feature columns")

        scores = np.column_stack(
            [
                np.full(len(x), est)
                if isinstance(est, float)
                else est.predict_proba(x)[:, list(est.classes_).index(1)]
                for est in self.estimators_
            ]
        )
        if not np.isfinite(scores).all():
            raise ValueError("Invalid competence estimates")
        return scores


class RandomForestCompetenceGate:
    def __init__(
        self,
        seed=0,
        n_estimators=200,
        max_depth=4,
        min_samples_leaf=8,
        max_features="sqrt",
    ):
        self.uses_probabilities = True
        self.seed = int(seed)
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features

    @staticmethod
    def _validate(x, y, oof_predictions, oof_probabilities):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=int)
        pred = np.asarray(oof_predictions)
        prob = np.asarray(oof_probabilities, dtype=float)
        if (
            x.ndim != 2
            or x.shape[1] != 32
            or y.shape != (len(x),)
            or pred.ndim != 2
            or pred.shape[0] != len(y)
            or pred.shape[1] < 2
            or prob.shape != pred.shape
            or set(np.unique(y)) != {0, 1}
            or not set(np.unique(pred)) <= {0, 1}
            or np.isinf(x).any()
            or not np.isfinite(prob).all()
            or np.any((prob < 0) | (prob > 1))
        ):
            raise ValueError(
                "Expected aligned radar, binary OOF labels, and expert probabilities"
            )
        return x, y, pred.astype(int), prob

    def fit(self, x, y, oof_predictions, oof_probabilities):
        x, y, pred, prob = self._validate(
            x, y, oof_predictions, oof_probabilities)
        self.n_experts_ = pred.shape[1]
        self.n_radar_features_ = x.shape[1]
        # Use class-balanced emotion weights, matching the existing gate.
        counts = np.bincount(y, minlength=2)
        sample_weight = len(y) / (2 * counts[y])
        self.global_competence_ = np.average(
            pred == y[:, None], axis=0, weights=sample_weight
        )
        gate_x = np.column_stack([x, prob])
        self.estimators_ = []
        correct = (pred == y[:, None]).astype(int)

        for j in range(self.n_experts_):
            target = correct[:, j]
            if np.unique(target).size == 1:
                self.estimators_.append(float(target[0]))
                continue
            gate = make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                RandomForestClassifier(
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    min_samples_leaf=self.min_samples_leaf,
                    max_features=self.max_features,
                    class_weight=None,
                    random_state=self.seed + j,
                    n_jobs=1,
                ),
            )
            gate.fit(gate_x, target,
                     randomforestclassifier__sample_weight=sample_weight)
            self.estimators_.append(gate)
        return self

    def predict_competence(self, x, probabilities=None):
        x = np.asarray(x, dtype=float)
        prob = (
            np.asarray(probabilities, dtype=float)
            if probabilities is not None
            else None
        )
        if (
            x.ndim != 2
            or x.shape[1] != self.n_radar_features_
            or prob is None
            or prob.shape != (len(x), self.n_experts_)
            or np.isinf(x).any()
            or not np.isfinite(prob).all()
            or np.any((prob < 0) | (prob > 1))
        ):
            raise ValueError(
                "Gate inference requires radar features and every expert probability"
            )

        gate_x = np.column_stack([x, prob])
        scores = np.column_stack(
            [
                np.full(len(x), est)
                if isinstance(est, float)
                else est.predict_proba(gate_x)[:, list(est.classes_).index(1)]
                for est in self.estimators_
            ]
        )
        if not np.isfinite(scores).all():
            raise ValueError("Invalid competence estimates")
        return scores


def normalized_weights(scores):
    scores = np.asarray(scores, dtype=float)
    if (
        scores.ndim != 2
        or scores.shape[1] < 2
        or not np.isfinite(scores).all()
        or np.any(scores < 0)
    ):
        raise ValueError("Expected nonnegative finite competence matrix")
    total = scores.sum(axis=1, keepdims=True)
    return np.divide(
        scores,
        total,
        out=np.full_like(scores, 1 / scores.shape[1]),
        where=total > 0,
    )


class FeatureEnsemble:
    def __init__(self, names, experts, gate):
        self.names = list(names)
        self.experts = list(experts)
        self.gate = gate
        if self.names[0] != "ExtraTrees" or len(self.names) != len(self.experts):
            raise ValueError(
                "ExtraTrees must be first for deterministic tie breaks"
            )

    def predict_details(self, x):
        probabilities = np.column_stack(
            [e.predict_proba(x)[:, list(e.classes_).index(1)]
             for e in self.experts]
        )
        if getattr(self.gate, "uses_probabilities", False):
            competence = self.gate.predict_competence(x, probabilities)
        else:
            competence = self.gate.predict_competence(x)

        predictions = np.column_stack(
            [e.predict(x).astype(int) for e in self.experts]
        )
        weights = normalized_weights(competence)
        global_weights = normalized_weights(
            self.gate.global_competence_[None, :])[0]
        choice = competence.argmax(axis=1)  # ties follow fixed expert order
        row = np.arange(len(x))

        scores = {
            "fixed_majority_vote": predictions.mean(axis=1),
            "fixed_soft_vote": probabilities.mean(axis=1),
            "global_weighted_vote": probabilities @ global_weights,
            "feature_selection": probabilities[row, choice],
            "feature_weighted_vote": (probabilities * weights).sum(axis=1),
        }
        output = {name: predictions[:, j] for j, name in enumerate(self.names)}
        for method, score in scores.items():
            output[method] = np.where(
                score == 0.5, predictions[:, 0], (score > 0.5).astype(int)
            )
        output["feature_selection"] = predictions[row, choice]

        return {
            "predictions": output,
            "scores": scores,
            "probabilities": probabilities,
            "competence": competence,
            "weights": weights,
            "choice": choice,
            "global_weights": global_weights,
        }
