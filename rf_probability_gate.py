"""Random-forest competence gate using radar features and expert probabilities."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline


def normalized_weights(scores):
    scores = np.asarray(scores, dtype=float)
    if (
        scores.ndim != 2
        or scores.shape[1] < 2
        or not np.isfinite(scores).all()
        or np.any(scores < 0)
    ):
        raise ValueError("Expected a finite nonnegative competence matrix")
    total = scores.sum(axis=1, keepdims=True)
    return np.divide(
        scores,
        total,
        out=np.full_like(scores, 1 / scores.shape[1]),
        where=total > 0,
    )


class RandomForestProbabilityGate:

    def __init__(
        self,
        seed=0,
        n_estimators=200,
        max_depth=4,
        min_samples_leaf=8,
        max_features="sqrt",
    ):
        self.seed = int(seed)
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features

    @staticmethod
    def _validate(x, y, predictions, probabilities):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=int)
        predictions = np.asarray(predictions)
        probabilities = np.asarray(probabilities, dtype=float)
        if (
            x.ndim != 2
            or x.shape[1] != 32
            or y.shape != (len(x),)
            or predictions.ndim != 2
            or predictions.shape[0] != len(y)
            or predictions.shape[1] < 2
            or probabilities.shape != predictions.shape
            or set(np.unique(y)) != {0, 1}
            or not set(np.unique(predictions)) <= {0, 1}
            or np.isinf(x).any()
            or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))
        ):
            raise ValueError(
                "Expected aligned radar features, binary labels/predictions, and probabilities"
            )
        return x, y, predictions.astype(int), probabilities

    def fit(self, x, y, oof_predictions, oof_probabilities):
        x, y, pred, prob = self._validate(
            x, y, oof_predictions, oof_probabilities)
        self.n_experts_ = pred.shape[1]
        counts = np.bincount(y, minlength=2)
        emotion_weights = len(y) / (2 * counts[y])
        correct = pred == y[:, None]
        self.global_competence_ = np.average(
            correct, axis=0, weights=emotion_weights
        )
        gate_x = np.column_stack([x, prob])
        self.estimators_ = []
        for j in range(self.n_experts_):
            target = correct[:, j].astype(int)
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
                    random_state=self.seed + j,
                    n_jobs=1,
                ),
            )
            gate.fit(
                gate_x,
                target,
                randomforestclassifier__sample_weight=emotion_weights,
            )
            self.estimators_.append(gate)
        return self

    def predict_competence(self, x, probabilities):
        x = np.asarray(x, dtype=float)
        probabilities = np.asarray(probabilities, dtype=float)
        if (
            x.ndim != 2
            or x.shape[1] != 32
            or probabilities.shape != (len(x), self.n_experts_)
            or np.isinf(x).any()
            or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))
        ):
            raise ValueError(
                "Inference needs radar features and one probability per expert"
            )
        gate_x = np.column_stack([x, probabilities])
        scores = np.column_stack(
            [
                np.full(len(x), est)
                if isinstance(est, float)
                else est.predict_proba(gate_x)[:, list(est.classes_).index(1)]
                for est in self.estimators_
            ]
        )
        if not np.isfinite(scores).all():
            raise ValueError("Invalid gate estimates")
        return scores
