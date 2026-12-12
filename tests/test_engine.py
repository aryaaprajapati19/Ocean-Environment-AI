"""Backend tests run without launching Streamlit or accessing an external API."""

import numpy as np
import pandas as pd
import pytest

from ocean_ai.data import (
    FEATURE_COLUMNS, PRESETS, generate_ocean_data, generate_stress_scenarios,
    sample_as_frame, synthetic_risk_contributions, synthetic_risk_score,
    training_data, validate_features,
)
from ocean_ai.engine import (
    STATES, cluster_projection, generate_report, load_bundle, predict_batch,
    train_q_policy,
)


@pytest.fixture(scope="module")
def bundle():
    return load_bundle()


def test_original_generator_matches_source_number_of_features():
    source = generate_ocean_data(n=2500, seed=42)
    assert source.shape == (2500, 16)
    assert set(FEATURE_COLUMNS).issubset(source.columns)
    assert set(source["risk_label"].unique()).issubset({"Low", "Medium", "High"})
    assert source["risk_score"].between(0, 1).all()


def test_deterministic_synthetic_data():
    assert generate_ocean_data(100, 42).equals(generate_ocean_data(100, 42))
    assert generate_stress_scenarios(100, 114).equals(generate_stress_scenarios(100, 114))
    assert training_data().shape[0] == 4000


def test_risk_rule_contributions_sum():
    sample = sample_as_frame(PRESETS["Severe reef stress test"])
    contributions = synthetic_risk_contributions(sample)
    assert contributions.shape == (1, 7)
    assert contributions.ge(0).all().all()
    assert np.isclose(contributions.sum(axis=1).iloc[0], synthetic_risk_score(sample).iloc[0])


def test_predictions_and_reports(bundle):
    for name, preset in PRESETS.items():
        source = sample_as_frame(preset)
        scored = predict_batch(bundle, source)
        assert scored.shape[0] == 1, name
        assert scored.loc[0, "predicted_risk"] in STATES
        assert scored.loc[0, "operational_action"] in bundle["policy"].values()
        assert 0 <= int(scored.loc[0, "deep_cluster"]) <= 3
        assert 0 <= float(scored.loc[0, "illustrative_risk_score"]) <= 1
        probability = sum(float(scored.loc[0, f"prob_{risk.lower()}_uncalibrated"]) for risk in STATES)
        assert np.isclose(probability, 1, atol=.0002)
        report = generate_report(bundle, source)
        for string in ("Aryaa Prajapati", "Dr. Qingyang Xiao", "SYNTHETIC", "Uncalibrated"):
            assert string in report


def test_batch_prediction_and_neural_projection(bundle):
    observations = pd.DataFrame(PRESETS.values())
    scored = predict_batch(bundle, observations)
    assert len(scored) == len(observations)
    assert scored["predicted_risk"].notna().all()
    mapped = cluster_projection(bundle, observations)
    assert len(mapped) == len(observations)
    assert np.isfinite(mapped[["Axis 1", "Axis 2"]].to_numpy()).all()


def test_input_schema_rejects_untrusted_or_invalid_data():
    item = sample_as_frame(PRESETS["Typical coastal sample"])
    with pytest.raises(ValueError, match="Missing required"):
        validate_features(item.drop(columns=["ph"]))
    with pytest.raises(ValueError, match="Invalid region"):
        validate_features(item.assign(region="unrecognized"))
    with pytest.raises(ValueError, match="Invalid ph"):
        validate_features(item.assign(ph=22))
    with pytest.raises(ValueError, match="Invalid nitrate"):
        validate_features(item.assign(nitrate_mg_l="not a number"))
    with pytest.raises(ValueError, match="5,000"):
        validate_features(pd.concat([item] * 5001, ignore_index=True))


def test_policy_reproducible(bundle):
    q = train_q_policy(42)
    assert q.shape == (3, 5)
    assert np.allclose(q, bundle["q_table"])
    assert bundle["policy"] == {
        "Low": "Monitor", "Medium": "Public_Alert", "High": "Deploy_Cleanup",
    }


def test_synthetic_risk_prediction_direction(bundle):
    typical = predict_batch(bundle, sample_as_frame(PRESETS["Typical coastal sample"])).iloc[0]
    severe = predict_batch(bundle, sample_as_frame(PRESETS["Severe reef stress test"])).iloc[0]
    assert typical["predicted_risk"] == "Low"
    assert severe["predicted_risk"] == "High"
    assert severe["illustrative_risk_score"] > typical["illustrative_risk_score"]
