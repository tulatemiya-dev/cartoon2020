from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from .dataset import feature_columns


@dataclass
class MetaAgentModel:
    model: Any
    features: list[str]
    classes: list[str]
    probability_threshold: float
    min_expected_r: float

    def predict_decision(self, row: pd.Series) -> tuple[str, float, dict[str, float], str]:
        x = pd.DataFrame([{feature: row.get(feature, 0.0) for feature in self.features}])
        probabilities = self.model.predict_proba(x)[0]
        proba_by_class = {label: float(probabilities[i]) for i, label in enumerate(self.model.classes_)}
        buy_p = proba_by_class.get("buy", 0.0)
        sell_p = proba_by_class.get("sell", 0.0)
        skip_p = proba_by_class.get("skip", 0.0)
        side = "buy" if buy_p >= sell_p else "sell"
        confidence = max(buy_p, sell_p)
        expected_r = confidence * 1.5 - (1.0 - confidence)
        if skip_p >= confidence or confidence < self.probability_threshold or expected_r < self.min_expected_r:
            return "skip", confidence, proba_by_class, f"ML skipped: confidence={confidence:.3f}, skip={skip_p:.3f}, expected_r={expected_r:.3f}."
        return side, confidence, proba_by_class, f"ML selected {side}: confidence={confidence:.3f}, skip={skip_p:.3f}, expected_r={expected_r:.3f}."


def train_meta_agent(dataset: pd.DataFrame, config_ml: dict[str, Any]) -> tuple[MetaAgentModel, str]:
    dataset = dataset.dropna().copy()
    features = feature_columns(dataset)
    x = dataset[features]
    y = dataset["label"]
    random_state = int(config_ml.get("random_state", 42))
    model_type = config_ml.get("model_type", "hist_gradient_boosting")
    if model_type == "random_forest":
        model = RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=20,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )
    else:
        model = HistGradientBoostingClassifier(
            max_iter=int(config_ml.get("max_iter", 120)),
            learning_rate=0.06,
            l2_regularization=0.05,
            random_state=random_state,
        )

    if config_ml.get("_suppress_report"):
        model.fit(x, y)
        report = "Report suppressed for walk-forward fold."
    elif len(dataset) >= 5000:
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, shuffle=False)
        model.fit(x_train, y_train)
        report = classification_report(y_test, model.predict(x_test), zero_division=0)
    else:
        model.fit(x, y)
        report = "Dataset too small for holdout report; trained on all rows."

    wrapped = MetaAgentModel(
        model=model,
        features=features,
        classes=list(model.classes_),
        probability_threshold=float(config_ml.get("probability_threshold", 0.58)),
        min_expected_r=float(config_ml.get("min_expected_r", 0.10)),
    )
    return wrapped, report


def save_model(model: MetaAgentModel, path: str | Path) -> Path:
    output = Path(path)
    if not output.is_absolute():
        output = Path.cwd() / output
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)
    return output


def load_model(path: str | Path) -> MetaAgentModel:
    model_path = Path(path)
    if not model_path.is_absolute():
        model_path = Path.cwd() / model_path
    return joblib.load(model_path)

