"""Offline-trained ML models and live inference for the Streamlit app."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import (FEATURE_COLUMNS, NUMERIC_FEATURES, synthetic_risk_contributions,
                   synthetic_risk_score, training_data, validate_features)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT / "models" / "ocean_ai_bundle.joblib"
ACTIONS = ["Monitor", "Public_Alert", "Deploy_Cleanup", "Biodiversity_Inspection", "Restrict_Activity"]
STATES = ["Low", "Medium", "High"]
REWARDS = np.array([[3, -1, -3, 1, -4], [1, 3, 2, 3, -1], [-3, 4, 5, 3, 4]], dtype=float)


def _to_dense(value: Any) -> np.ndarray:
    return value.toarray() if hasattr(value, "toarray") else np.asarray(value)


def _latent(network: MLPRegressor, processed: np.ndarray) -> np.ndarray:
    """Read the 3-unit bottleneck of a 5-hidden-layer MLP autoencoder."""
    activations = np.asarray(processed)
    for weights, intercept in zip(network.coefs_[:3], network.intercepts_[:3]):
        activations = np.maximum(0, activations @ weights + intercept)
    return activations.astype(np.float32)


def train_q_policy(seed: int = 42) -> np.ndarray:
    """Same three-state/five-action reward structure as the supplied notebook."""
    rng = np.random.default_rng(seed)
    q = np.zeros((3, len(ACTIONS)))
    alpha, gamma, epsilon = .12, .90, .20
    for _ in range(3000):
        state = int(rng.integers(3))
        for _ in range(8):
            action = int(rng.integers(len(ACTIONS))) if rng.random() < epsilon else int(np.argmax(q[state]))
            action_name = ACTIONS[action]
            if state == 2 and action_name in {"Deploy_Cleanup", "Restrict_Activity"}:
                next_state = int(rng.choice([1, 2], p=[.65, .35]))
            elif state == 1 and action_name in {"Public_Alert", "Biodiversity_Inspection", "Deploy_Cleanup"}:
                next_state = int(rng.choice([0, 1, 2], p=[.30, .55, .15]))
            elif state == 0 and action_name == "Monitor":
                next_state = int(rng.choice([0, 1], p=[.90, .10]))
            else:
                next_state = int(rng.choice([0, 1, 2], p=[.30, .45, .25]))
            q[state, action] += alpha * (REWARDS[state, action] + gamma * np.max(q[next_state]) - q[state, action])
            state = next_state
    return q


def train_bundle(path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Re-train all methods offline; do not do this on Streamlit page loads."""
    df = training_data()
    X, y = df.loc[:, FEATURE_COLUMNS], df["risk_label"]
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=.25, random_state=42, stratify=y
    )
    # Pipeline preprocessing is fitted only on the training split: no leakage.
    def get_pipeline(classifier: Any) -> Pipeline:
        preprocessing = ColumnTransformer([
            ("numerics", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), NUMERIC_FEATURES),
            ("categories", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), ["region", "season"]),
        ])
        return Pipeline([("preprocess", preprocessing), ("model", classifier)])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=180, class_weight="balanced", random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }
    trained: dict[str, Pipeline] = {}
    benchmark: list[dict[str, float | str]] = []
    for name, estimator in models.items():
        pipeline = get_pipeline(estimator)
        pipeline.fit(x_train, y_train)
        y_pred = pipeline.predict(x_test)
        row = {
            "model": name,
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "macro_f1": float(f1_score(y_test, y_pred, labels=STATES, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
            "high_risk_recall": float(recall_score(y_test, y_pred, labels=["High"], average="macro", zero_division=0)),
        }
        benchmark.append(row)
        trained[name] = pipeline
        print(f"  {name}: macro F1={row['macro_f1']:.3f}, accuracy={row['accuracy']:.3f}", flush=True)
    # Better than selecting accuracy alone for the notebook's extreme imbalance.
    top = sorted(benchmark, key=lambda r: (r["macro_f1"], r["balanced_accuracy"]), reverse=True)[0]
    best_name = str(top["model"])
    pipe = trained[best_name]
    preprocess = pipe.named_steps["preprocess"]
    # The autoencoder is fitted independently to unlabelled TRAIN features,
    # using the identical fitted feature transformer for inference.
    train_features = _to_dense(preprocess.transform(x_train)).astype(np.float32)
    encoder = MLPRegressor(
        hidden_layer_sizes=(32, 16, 3, 16, 32), activation="relu",
        solver="adam", early_stopping=True, validation_fraction=.15,
        max_iter=250, n_iter_no_change=14, learning_rate_init=.0018,
        random_state=42, batch_size=128,
    )
    encoder.fit(train_features, train_features)
    z_train = _latent(encoder, train_features)
    kmeans = KMeans(n_clusters=4, n_init=12, random_state=42)
    kmeans.fit(z_train)
    pca = PCA(n_components=2, random_state=42)
    pca.fit(z_train)
    q_table = train_q_policy()
    policy = {state: ACTIONS[int(np.argmax(q_table[i]))] for i, state in enumerate(STATES)}
    bundle: dict[str, Any] = {
        "pipeline": pipe,
        "model_name": best_name,
        "benchmarks": benchmark,
        "model_selected_by": "Held-out macro F1, then balanced accuracy",
        "training_examples": len(x_train), "test_examples": len(x_test),
        "class_distribution": y.value_counts().to_dict(),
        "data_sources": df["synthetic_source"].value_counts().to_dict(),
        "autoencoder": encoder,
        "autoencoder_epochs": int(encoder.n_iter_),
        "kmeans": kmeans,
        "pca": pca,
        "q_table": q_table,
        "policy": policy,
        "format_version": 1,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    print(f"Saved trained bundle to {path}; policy={policy}; model={best_name}", flush=True)
    return bundle


def load_bundle(path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Only load the bundled trusted, version-controlled local model artifact."""
    if not path.is_file():
        raise FileNotFoundError(f"Model bundle missing: {path}. Run python train_models.py")
    model = joblib.load(path)
    if model.get("format_version") != 1:
        raise ValueError("Unsupported model bundle version. Run python train_models.py")
    return model


def predict_batch(bundle: dict[str, Any], data: pd.DataFrame) -> pd.DataFrame:
    features = validate_features(data)
    pipeline = bundle["pipeline"]
    predictions = pipeline.predict(features)
    probabilities = pipeline.predict_proba(features)
    classes = pipeline.classes_
    best_probability = probabilities.max(axis=1)
    transformed = _to_dense(pipeline.named_steps["preprocess"].transform(features))
    clusters = bundle["kmeans"].predict(_latent(bundle["autoencoder"], transformed))
    results = features.copy()
    results["predicted_risk"] = predictions
    results["model_confidence_uncalibrated"] = np.round(best_probability, 4)
    results["illustrative_risk_score"] = np.round(synthetic_risk_score(features), 4)
    results["deep_cluster"] = clusters
    results["operational_action"] = [bundle["policy"].get(risk, "Monitor") for risk in predictions]
    for klass in STATES:
        if klass in classes:
            results[f"prob_{klass.lower()}_uncalibrated"] = np.round(
                probabilities[:, list(classes).index(klass)], 4
            )
        else:
            results[f"prob_{klass.lower()}_uncalibrated"] = 0.0
    return results


def cluster_projection(bundle: dict[str, Any], data: pd.DataFrame) -> pd.DataFrame:
    features = validate_features(data)
    pre = bundle["pipeline"].named_steps["preprocess"].transform(features)
    z = _latent(bundle["autoencoder"], _to_dense(pre))
    projected = bundle["pca"].transform(z)
    results = pd.DataFrame({"Axis 1": projected[:, 0], "Axis 2": projected[:, 1]}, index=data.index)
    results["Cluster"] = [f"Cluster {x}" for x in bundle["kmeans"].predict(z)]
    return results


def generate_report(bundle: dict[str, Any], data: pd.DataFrame) -> str:
    """One human-readable report; uses the same prediction path as the website."""
    if len(data) != 1:
        raise ValueError("A text report must contain exactly one observation.")
    prediction = predict_batch(bundle, data).iloc[0]
    features = validate_features(data).iloc[0]
    parts = synthetic_risk_contributions(data).iloc[0].sort_values(ascending=False)
    overview = [
        "OCEAN ENVIRONMENT AI | DEMONSTRATION REPORT",
        "Author: Aryaa Prajapati | Mentor: Dr. Qingyang Xiao",
        "=" * 65,
        f"Region / season: {features['region']} / {features['season']}",
        f"AI-predicted risk level: {prediction['predicted_risk']}",
        f"Uncalibrated model confidence: {100 * prediction['model_confidence_uncalibrated']:.1f}%",
        f"Illustrative rules-based risk score: {prediction['illustrative_risk_score']:.3f} / 1.000",
        f"Neural environmental cluster: {int(prediction['deep_cluster'])}",
        f"Toy decision-policy recommendation: {prediction['operational_action'].replace('_', ' ')}",
        "", "Model probabilities (uncalibrated):",
        *[f"  {s}: {100 * prediction[f'prob_{s.lower()}_uncalibrated']:.1f}%" for s in STATES],
        "", "Synthetic-rule component contributions (NOT model explanations):",
        *[f"  {name}: {weight:.3f}" for name, weight in parts.items()],
        "", "Environmental and community considerations:",
        "  Residents: use this as an educational signal, not a live warning.",
        "  Authorities: corroborate suspected problems using accredited field measurements.",
        "  Researchers: compare synthetic environmental clusters and monitor future trends.",
        "  Engineering: future sensor/IoT, NOAA/EPA/NASA/OBIS/GBIF integrations are planned.",
        "", "IMPORTANT LIMITATION:",
        "  Trained on notebook-inspired SYNTHETIC data with added synthetic stress cases.",
        "  Not calibrated or validated for actual ocean health, safety, regulatory,",
        "  medical, commercial, or emergency use. No live sensor or API readings.",
    ]
    return "\n".join(overview) + "\n"
