"""
Machine Learning Models for Candidate-Job Suitability Prediction.
Includes:
1. Baseline: Heuristic TF-IDF Cosine Similarity
2. Model 1: Regularized Linear Model (Logistic Regression + Ridge)
3. Model 2: Non-linear Tree Ensemble (HistGradientBoosting / Random Forest)
4. Model 3: Deep Neural Network (Multi-Layer Perceptron with Regularization)
"""

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


class BaselineHeuristicModel(BaseEstimator, ClassifierMixin):
    """
    Baseline model representing naive industrial keyword/TF-IDF matching.
    Uses pure cosine similarity between documents without structured requirements or penalties.
    """
    def __init__(self, high_thresh: float = 70.0, partial_thresh: float = 45.0):
        self.high_thresh = high_thresh
        self.partial_thresh = partial_thresh
        self.classes_ = np.array(["Partially Suitable", "Suitable", "Unsuitable"])

    def fit(self, X: np.ndarray, y: np.ndarray = None):
        return self

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        # Feature 0 is tfidf_word_sim in unscaled feature space, or if scaled, first feature
        # Map raw cosine similarity [0.0, 1.0] to [0.0, 100.0]
        # In scaled space, use sigmoid to get pseudo-score
        raw_sim = 1.0 / (1.0 + np.exp(-X[:, 0]))
        return np.clip(raw_sim * 100.0, 0.0, 100.0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.predict_score(X)
        preds = []
        for s in scores:
            if s >= self.high_thresh:
                preds.append("Suitable")
            elif s >= self.partial_thresh:
                preds.append("Partially Suitable")
            else:
                preds.append("Unsuitable")
        return np.array(preds)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.predict_score(X)
        probs = []
        for s in scores:
            p_s = max(0.01, min(0.98, s / 100.0))
            p_u = max(0.01, min(0.98, (100.0 - s) / 100.0))
            p_p = max(0.01, 1.0 - (p_s + p_u) / 2.0)
            total = p_s + p_u + p_p
            probs.append([p_p / total, p_s / total, p_u / total])
        return np.array(probs)


class LinearSuitabilityModel:
    """Model 1: L2-Regularized Logistic Regression + Ridge Regressor."""
    def __init__(self, C: float = 1.0, alpha: float = 1.0):
        self.clf = LogisticRegression(C=C, max_iter=1000, random_state=42, class_weight="balanced")
        self.reg = Ridge(alpha=alpha, random_state=42)
        self.classes_ = None

    def fit(self, X: np.ndarray, y_class: np.ndarray, y_score: np.ndarray):
        self.clf.fit(X, y_class)
        self.reg.fit(X, y_score)
        self.classes_ = self.clf.classes_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        return np.clip(self.reg.predict(X), 0.0, 100.0)


class EnsembleTreeSuitabilityModel:
    """Model 2: HistGradientBoosting Ensemble (Classifier + Regressor)."""
    def __init__(self, max_iter: int = 150, learning_rate: float = 0.08, max_depth: int = 5):
        self.clf = HistGradientBoostingClassifier(
            max_iter=max_iter, learning_rate=learning_rate, max_depth=max_depth,
            random_state=42, class_weight="balanced"
        )
        self.reg = HistGradientBoostingRegressor(
            max_iter=max_iter, learning_rate=learning_rate, max_depth=max_depth,
            random_state=42
        )
        self.classes_ = None

    def fit(self, X: np.ndarray, y_class: np.ndarray, y_score: np.ndarray):
        self.clf.fit(X, y_class)
        self.reg.fit(X, y_score)
        self.classes_ = self.clf.classes_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        return np.clip(self.reg.predict(X), 0.0, 100.0)


class NeuralNetworkSuitabilityModel:
    """Model 3: Deep Multi-Layer Perceptron with Dropout & L2 Regularization."""
    def __init__(self, hidden_layer_sizes: tuple = (64, 32), alpha: float = 0.01):
        self.clf = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            alpha=alpha,
            activation="relu",
            solver="adam",
            max_iter=500,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=42
        )
        self.reg = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            alpha=alpha,
            activation="relu",
            solver="adam",
            max_iter=500,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=42
        )
        self.classes_ = None

    def fit(self, X: np.ndarray, y_class: np.ndarray, y_score: np.ndarray):
        self.clf.fit(X, y_class)
        self.reg.fit(X, y_score)
        self.classes_ = self.clf.classes_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        return np.clip(self.reg.predict(X), 0.0, 100.0)
