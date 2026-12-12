"""Deterministic synthetic ocean data and feature validation.

The base generator and risk scoring rule are adapted from Aryaa Prajapati's
provided October 23, 2026 research notebook. Synthetic data is illustrative.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

REGIONS = ["Coastal", "Estuary", "Open_Ocean", "Harbor", "Reef"]
SEASONS = ["Spring", "Summer", "Fall", "Winter"]

FEATURE_COLUMNS = [
    "region", "season", "temperature_c", "salinity_psu", "ph",
    "dissolved_oxygen_mg_l", "turbidity_ntu", "nitrate_mg_l",
    "phosphate_mg_l", "chlorophyll_ug_l", "microplastic_particles_m3",
    "biodiversity_index", "public_exposure_people_day", "economic_activity_index",
]
NUMERIC_FEATURES = [f for f in FEATURE_COLUMNS if f not in ("region", "season")]

# Field limits are input-validation bounds, not validated environmental safety thresholds.
INPUT_FIELDS = [
    ("temperature_c", "Water temperature", "°C", -5.0, 55.0, 0.5),
    ("salinity_psu", "Salinity", "PSU", 0.0, 60.0, 0.5),
    ("ph", "Water pH", "", 0.0, 14.0, 0.05),
    ("dissolved_oxygen_mg_l", "Dissolved oxygen", "mg/L", 0.0, 25.0, 0.2),
    ("turbidity_ntu", "Turbidity", "NTU", 0.0, 150.0, 0.5),
    ("nitrate_mg_l", "Nitrate", "mg/L", 0.0, 30.0, 0.1),
    ("phosphate_mg_l", "Phosphate", "mg/L", 0.0, 12.0, 0.02),
    ("chlorophyll_ug_l", "Chlorophyll", "µg/L", 0.0, 250.0, 0.5),
    ("microplastic_particles_m3", "Microplastic particles", "particles/m³", 0.0, 1000.0, 1.0),
    ("biodiversity_index", "Biodiversity index", "0–1", 0.0, 1.0, 0.05),
    ("public_exposure_people_day", "Public exposure", "people/day", 0.0, 1_000_000.0, 100.0),
    ("economic_activity_index", "Economic activity index", "0–100", 0.0, 100.0, 1.0),
]

RISK_FACTORS = {
    "Turbidity": ("turbidity_ntu", 0.22),
    "Nitrate": ("nitrate_mg_l", 0.18),
    "Phosphate": ("phosphate_mg_l", 0.13),
    "Microplastics": ("microplastic_particles_m3", 0.17),
    "Low oxygen": ("dissolved_oxygen_mg_l", 0.14),
    "Low pH": ("ph", 0.10),
    "Biodiversity pressure": ("biodiversity_index", 0.06),
}


def synthetic_risk_contributions(df: pd.DataFrame) -> pd.DataFrame:
    """Return the weighted rule components used in the supplied notebook.

    This is NOT a classifier feature-importance or SHAP attribution.
    """
    d = df
    return pd.DataFrame({
        "Turbidity": .22 * np.clip((d["turbidity_ntu"] - 4) / 8, 0, 1),
        "Nitrate": .18 * np.clip((d["nitrate_mg_l"] - .8) / 1.8, 0, 1),
        "Phosphate": .13 * np.clip((d["phosphate_mg_l"] - .15) / .4, 0, 1),
        "Microplastics": .17 * np.clip((d["microplastic_particles_m3"] - 12) / 35, 0, 1),
        "Low oxygen": .14 * np.clip((6.5 - d["dissolved_oxygen_mg_l"]) / 3, 0, 1),
        "Low pH": .10 * np.clip((8.0 - d["ph"]) / .6, 0, 1),
        "Biodiversity pressure": .06 * np.clip((.55 - d["biodiversity_index"]) / .55, 0, 1),
    }, index=df.index)


def synthetic_risk_score(df: pd.DataFrame) -> pd.Series:
    return synthetic_risk_contributions(df).sum(axis=1).clip(0, 1)


def risk_labels(scores: pd.Series) -> np.ndarray:
    return np.where(scores <= .33, "Low", np.where(scores <= .66, "Medium", "High"))


def generate_ocean_data(n: int = 2500, seed: int = 42) -> pd.DataFrame:
    """Original notebook data-generating equations, with reproducible sampling."""
    rng = np.random.default_rng(seed)
    region = rng.choice(REGIONS, n, p=[.28, .22, .20, .18, .12])
    season = rng.choice(SEASONS, n)
    temp = rng.normal(18, 5, n) + np.where(season == "Summer", 5, 0) - np.where(season == "Winter", 4, 0)
    sal = rng.normal(33, 3, n) - np.where(region == "Estuary", 6, 0) - np.where(region == "Harbor", 2, 0)
    ph = rng.normal(8.05, .18, n) - .015 * (temp - 18) + rng.normal(0, .03, n)
    oxygen = rng.normal(7.2, 1.3, n) - .11 * (temp - 18) - np.where(region == "Harbor", .8, 0)
    turb = np.abs(rng.normal(4.5, 2, n)) + np.where(region == "Harbor", 5, 0) + np.where(region == "Estuary", 3, 0)
    nitrate = np.abs(rng.normal(.9, .45, n)) + np.where(region == "Estuary", .7, 0) + np.where(region == "Harbor", .5, 0)
    phosphate = np.abs(rng.normal(.16, .07, n)) + np.where(region == "Harbor", .12, 0)
    chl = np.abs(rng.normal(2.5, 1.1, n)) + 1.4 * nitrate + 2 * phosphate + rng.normal(0, .4, n)
    micro = np.abs(rng.normal(12, 5, n)) + np.where(region == "Harbor", 16, 0) + np.where(region == "Coastal", 5, 0)
    biod = np.clip(rng.normal(.68, .14, n) - .018 * turb - .012 * micro + .03 * oxygen, 0, 1)
    exposure = rng.gamma(2, 1200, n) + np.where(region == "Coastal", 2000, 0) + np.where(region == "Harbor", 1500, 0)
    econ = np.clip(rng.normal(55, 18, n) + np.where(region == "Harbor", 25, 0) + np.where(region == "Coastal", 10, 0), 0, 100)
    df = pd.DataFrame({
        "region": region, "season": season, "temperature_c": temp,
        "salinity_psu": sal, "ph": ph, "dissolved_oxygen_mg_l": oxygen,
        "turbidity_ntu": turb, "nitrate_mg_l": nitrate,
        "phosphate_mg_l": phosphate, "chlorophyll_ug_l": chl,
        "microplastic_particles_m3": micro, "biodiversity_index": biod,
        "public_exposure_people_day": exposure, "economic_activity_index": econ,
    })
    score = (synthetic_risk_score(df) + rng.normal(0, .05, n)).clip(0, 1)
    df["risk_score"] = score
    df["risk_label"] = risk_labels(score)
    return df


def generate_stress_scenarios(n: int = 1500, seed: int = 114) -> pd.DataFrame:
    """Synthetic environmental stress augmentation to address rare high labels.

    Explicit addition to the source notebook, NOT new measurements or claims of
    scientific validity. Risk labels still follow the notebook's synthetic rule.
    """
    df = generate_ocean_data(n=n, seed=seed)
    rng = np.random.default_rng(seed + 7)
    severity = rng.uniform(.1, 1., n)
    df["turbidity_ntu"] += 24 * severity
    df["nitrate_mg_l"] += 3.8 * severity
    df["phosphate_mg_l"] += .75 * severity
    df["microplastic_particles_m3"] += 67 * severity
    df["dissolved_oxygen_mg_l"] = np.clip(df["dissolved_oxygen_mg_l"] - 5.3 * severity, 0, None)
    df["ph"] = np.clip(df["ph"] - 1.1 * severity, 0, 14)
    df["biodiversity_index"] = np.clip(df["biodiversity_index"] - .50 * severity, 0, 1)
    df["chlorophyll_ug_l"] += 4.5 * severity
    score = (synthetic_risk_score(df) + rng.normal(0, .035, n)).clip(0, 1)
    df["risk_score"] = score
    df["risk_label"] = risk_labels(score)
    return df


def training_data() -> pd.DataFrame:
    basic = generate_ocean_data()
    basic["synthetic_source"] = "Notebook-style baseline"
    stress = generate_stress_scenarios()
    stress["synthetic_source"] = "Added synthetic stress cases"
    return pd.concat([basic, stress], ignore_index=True)


def validate_features(data: pd.DataFrame) -> pd.DataFrame:
    """Validate an uploaded batch without silently altering supplied inputs."""
    missing = [name for name in FEATURE_COLUMNS if name not in data.columns]
    if missing:
        raise ValueError("Missing required CSV columns: " + ", ".join(missing))
    if data.empty:
        raise ValueError("The CSV has no records.")
    if len(data) > 5000:
        raise ValueError("Limit: 5,000 observations per uploaded CSV file.")
    result = data.loc[:, FEATURE_COLUMNS].copy()
    for name, allowed in (("region", REGIONS), ("season", SEASONS)):
        result[name] = result[name].astype("string").str.strip()
        invalid = ~result[name].isin(allowed)
        if invalid.any():
            loc = int(np.flatnonzero(invalid.to_numpy())[0]) + 2
            raise ValueError(f"Invalid {name} on CSV row {loc}. Allowed: {', '.join(allowed)}")
        result[name] = result[name].astype(str)
    for key, _, _, min_value, max_value, _ in INPUT_FIELDS:
        values = pd.to_numeric(result[key], errors="coerce")
        invalid = values.isna() | ~np.isfinite(values.to_numpy()) | (values < min_value) | (values > max_value)
        if invalid.any():
            loc = int(np.flatnonzero(invalid.to_numpy())[0]) + 2
            raise ValueError(f"Invalid {key} on CSV row {loc}. Expected a number from {min_value:g} to {max_value:g}.")
        result[key] = values.astype(float)
    return result


PRESETS: dict[str, dict[str, float | str]] = {
    "Typical coastal sample": dict(region="Coastal", season="Spring", temperature_c=19.0,
        salinity_psu=33.0, ph=8.08, dissolved_oxygen_mg_l=7.1, turbidity_ntu=4.8,
        nitrate_mg_l=.8, phosphate_mg_l=.16, chlorophyll_ug_l=3.5,
        microplastic_particles_m3=13.0, biodiversity_index=.70,
        public_exposure_people_day=4500.0, economic_activity_index=62.0),
    "Elevated harbor pollution": dict(region="Harbor", season="Summer", temperature_c=28.0,
        salinity_psu=30.0, ph=7.70, dissolved_oxygen_mg_l=4.0, turbidity_ntu=17.0,
        nitrate_mg_l=2.0, phosphate_mg_l=.34, chlorophyll_ug_l=7.0,
        microplastic_particles_m3=38.0, biodiversity_index=.35,
        public_exposure_people_day=7800.0, economic_activity_index=82.0),
    "Severe reef stress test": dict(region="Reef", season="Summer", temperature_c=31.0,
        salinity_psu=35.0, ph=7.22, dissolved_oxygen_mg_l=2.5, turbidity_ntu=31.0,
        nitrate_mg_l=4.5, phosphate_mg_l=.85, chlorophyll_ug_l=12.0,
        microplastic_particles_m3=83.0, biodiversity_index=.14,
        public_exposure_people_day=1100.0, economic_activity_index=38.0),
}


def sample_as_frame(sample: Mapping[str, float | str]) -> pd.DataFrame:
    return validate_features(pd.DataFrame([sample]))
