"""Model A (TF-IDF + Logistic Regression) and Model B (TF-IDF + Linear SVM)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

from src.config import DEFECT_CATEGORIES, RANDOM_SEED
from src.preprocessing.text_cleaner import normalize_for_traditional_ml


class TfidfBaselineModel:
    """Wrapper for TF-IDF + One-vs-Rest Logistic Regression or Calibrated Linear SVM."""

    def __init__(
        self,
        model_type: str = "logistic_regression",
        max_features: int = 12000,
        ngram_range: Tuple[int, int] = (1, 2),
        c_value: float = 2.0,
        seed: int = RANDOM_SEED,
    ) -> None:
        if model_type not in {"logistic_regression", "linear_svm"}:
            raise ValueError(f"Unsupported baseline model_type: {model_type}")
        self.model_type = model_type
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.c_value = c_value
        self.seed = seed

        self.vectorizer = TfidfVectorizer(
            preprocessor=normalize_for_traditional_ml,
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
            min_df=2,
        )

        if model_type == "logistic_regression":
            base_clf = LogisticRegression(
                C=c_value,
                max_iter=1000,
                class_weight="balanced",
                random_state=seed,
            )
        else:
            # LinearSVC wrapped in CalibratedClassifierCV for calibrated probability outputs
            svm_base = LinearSVC(
                C=c_value,
                class_weight="balanced",
                random_state=seed,
                max_iter=3000,
            )
            base_clf = CalibratedClassifierCV(estimator=svm_base, cv=3, method="sigmoid")

        self.classifier = OneVsRestClassifier(base_clf, n_jobs=1)
        self.thresholds: List[float] = [0.5] * len(DEFECT_CATEGORIES)

    def fit(self, texts: Sequence[str], y: np.ndarray) -> float:
        """Fit TF-IDF vectorizer and multi-label classifier, returning training duration in seconds."""
        start = time.perf_counter()
        X = self.vectorizer.fit_transform(list(texts))
        self.classifier.fit(X, y)
        return float(time.perf_counter() - start)

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Return class probability matrix of shape (N, num_categories)."""
        X = self.vectorizer.transform(list(texts))
        probs = self.classifier.predict_proba(X)
        return np.asarray(probs, dtype=np.float32)

    def save(self, output_dir: Path, metadata: Optional[Dict[str, object]] = None) -> Path:
        """Persist vectorizer, classifier, thresholds, and metadata."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        artifact_path = out / f"{self.model_type}.joblib"
        joblib.dump(
            {
                "model_type": self.model_type,
                "vectorizer": self.vectorizer,
                "classifier": self.classifier,
                "thresholds": self.thresholds,
                "categories": DEFECT_CATEGORIES,
            },
            artifact_path,
        )
        if metadata is not None:
            with open(out / f"{self.model_type}_metadata.json", "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)
        return artifact_path

    @classmethod
    def load(cls, artifact_path: Path) -> "TfidfBaselineModel":
        """Load saved baseline artifact from disk."""
        payload = joblib.load(artifact_path)
        inst = cls(model_type=payload["model_type"])
        inst.vectorizer = payload["vectorizer"]
        inst.classifier = payload["classifier"]
        inst.thresholds = list(payload.get("thresholds", [0.5] * len(DEFECT_CATEGORIES)))
        return inst
