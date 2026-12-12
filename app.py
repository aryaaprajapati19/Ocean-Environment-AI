"""Ocean Environment AI Detection and Decision-Support, by Aryaa Prajapati.

Original notebook by Aryaa Prajapati; mentor Dr. Qingyang Xiao.
Deployment entrypoint for Streamlit Community Cloud: app.py
"""
from __future__ import annotations

import html
import hashlib
import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ocean_ai.data import (
    FEATURE_COLUMNS, INPUT_FIELDS, NUMERIC_FEATURES, PRESETS, REGIONS, SEASONS,
    generate_ocean_data, sample_as_frame, training_data, synthetic_risk_contributions,
    validate_features,
)
from ocean_ai.engine import (
    ACTIONS, STATES, cluster_projection, generate_report, load_bundle, predict_batch,
)
from ocean_ai.visitors import CounterError, count_new_session, create_counter

st.set_page_config(
    page_title="Ocean Environment AI | Aryaa Prajapati",
    page_icon="🌊", layout="wide", initial_sidebar_state="expanded",
)

CSS = """
<style>
.block-container {padding-top: 1.25rem; padding-bottom: 4rem; max-width: 1330px}
[data-testid="stSidebar"] {background: linear-gradient(180deg,#e4f1f5,#f5fafe 65%)}
.ocean-hero {background:linear-gradient(115deg,#092c44 5%,#06596b 60%,#078c91 100%);
  padding:2.3rem 2.25rem; border-radius:18px; color:#fff; position:relative;
  margin-bottom:1.4rem; box-shadow:0 12px 35px rgba(5,60,83,.15)}
.ocean-hero h1 {font-size:clamp(1.65rem,3vw,2.55rem);line-height:1.12;
  color:#fff; margin:.5rem 0 .7rem 0; font-weight:760;letter-spacing:-.02em}
.ocean-hero .eyebrow {text-transform:uppercase;letter-spacing:.19em;font-size:.74rem;
  color:#a4e5ec;font-weight:700}
.ocean-hero .sub {color:#d6eff1;line-height:1.55;max-width:800px;font-size:1.04rem}
.ocean-hero .credits {font-size:.84rem;color:#e6f8fb;margin-top:1rem;display:flex;flex-wrap:wrap;gap:1rem}
.ocean-hero .visit {display:inline-flex;align-items:center;gap:.7rem;margin-top:1.2rem;
  padding:.54rem 1.05rem;border:1px solid #6ab5bb;border-radius:13px;
  background:#073d5480;font-size:.86rem;color:#d8f5fa}
.ocean-hero .visit strong {font-size:1.55rem;color:#fff;line-height:1}
.section-kicker {color:#07768c;font-weight:750;text-transform:uppercase;
  font-size:.76rem;letter-spacing:.12em;margin-bottom:.25rem}
.mini-box {padding:1.25rem;background:#fff;border:1px solid #d9e6ed;
  border-radius:15px;box-shadow:0 3px 12px rgba(8,72,95,.035);margin-bottom:.7rem}
.mini-box h4 {color:#0a3a4c;margin:.1rem 0 .4rem;font-size:1.05rem}
.mini-box p {color:#4a6876; font-size:.91rem; margin:0}
.risk-pill {display:inline-block;border-radius:10px;padding:.35rem .85rem;
  font-size:1.2rem;font-weight:750}
.risk-Low {background:#e4f7f0;color:#136c51}
.risk-Medium {background:#fff3d3;color:#966006}
.risk-High {background:#ffe4df;color:#b82f21}
.warning-strip {padding:12px 16px;border-left:4px solid #d79b31;
  background:#fff8e9;color:#725016;border-radius:7px;font-size:.91rem;margin:.45rem 0 1.15rem}
div[data-testid="stMetric"] {background:#fff;padding:1.1rem;border:1px solid #d9e6ed;
  border-radius:14px;box-shadow:0 2px 12px rgba(8,72,95,.04)}
div.stButton>button[kind="primary"], div.stDownloadButton>button[kind="primary"] {
  background:linear-gradient(115deg,#086989,#0caaa1);color:#fff;border:none;
  font-weight:730;border-radius:10px}
.app-footer {border-top:1px solid #dde9ee; padding:1rem 0; margin-top:2.5rem;
  font-size:.83rem;color:#657e88}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

PLOT_COLORS = ["#07868c", "#f3a744", "#d9544d", "#5478be", "#9b74ca"]


@st.cache_resource(show_spinner="Loading the trained ocean AI models...")
def models():
    return load_bundle()


@st.cache_data(show_spinner=False)
def baseline_data():
    return generate_ocean_data()


@st.cache_data(show_spinner=False)
def all_training_data():
    return training_data()


def secrets_config() -> dict[str, str]:
    # st.secrets may raise FileNotFoundError on installations with no secret file.
    try:
        return {key: str(value) for key, value in st.secrets.items()}
    except Exception:
        # No secrets file or an inaccessible configuration: use local counter.
        return {}


@st.cache_resource(show_spinner=False)
def counter_backend(url: str, token: str, key: str):
    return create_counter({
        "UPSTASH_REDIS_REST_URL": url,
        "UPSTASH_REDIS_REST_TOKEN": token,
        "VISITOR_COUNTER_KEY": key,
    })


def get_visit_status():
    secret = secrets_config()
    import os
    url = secret.get("UPSTASH_REDIS_REST_URL", os.getenv("UPSTASH_REDIS_REST_URL", ""))
    token = secret.get("UPSTASH_REDIS_REST_TOKEN", os.getenv("UPSTASH_REDIS_REST_TOKEN", ""))
    key = secret.get("VISITOR_COUNTER_KEY", os.getenv("VISITOR_COUNTER_KEY", "aryaa_ocean_environment_ai:visits_total"))
    try:
        backend = counter_backend(url, token, key)
        return count_new_session(backend, st.session_state)
    except (CounterError, ValueError):
        return None


visits = get_visit_status()
visit_text = f"{visits.total:,}" if visits and visits.total is not None else "Unavailable"

with st.sidebar:
    st.markdown("### 🌊 Ocean Intelligence")
    st.caption("Environmental AI research dashboard")
    page = st.radio(
        "Explore the app",
        ["🏠  Overview", "🔎  AI Risk Assessment", "📊  Environmental Data",
         "🧬  Deep Clusters", "🎯  Action Intelligence",
         "📁  CSV Batch Analysis", "📘  About & Methods"],
    )
    st.divider()
    st.metric("Total app visits", visit_text)
    st.caption("Counts app sessions, not verified unique people.")
    if visits and visits.backend == "persistent":
        st.caption("✅ Cloud-persistent counter enabled")
    elif visits and visits.backend == "local":
        st.caption("⚠️ Local counter. For persistence after Streamlit Cloud restarts, configure Upstash in Secrets.")
    else:
        st.caption("⚠️ Visit counter unavailable. See README setup instructions.")
    st.divider()
    st.markdown("**Author**  ")
    st.write("Aryaa Prajapati")
    st.markdown("**Mentor**  ")
    st.write("Dr. Qingyang Xiao")
    st.caption("Research prototype • October 2026")

st.markdown(f"""
<div class="ocean-hero">
  <div class="eyebrow">Ocean systems · Machine learning · Decision support</div>
  <h1>Ocean Environment AI<br>Detection & Decision Support</h1>
  <div class="sub">Explore environmental signals, forecast synthetic risk classes,
   discover neural clusters, and evaluate a research-stage operational policy.</div>
  <div class="credits"><span><strong>Author:</strong> Aryaa Prajapati</span>
   <span><strong>Mentor:</strong> Dr. Qingyang Xiao</span></div>
  <div class="visit">🌐&nbsp; Cumulative app visits <strong>{html.escape(visit_text)}</strong>
   <span>new sessions, not unique users</span></div>
</div>
""", unsafe_allow_html=True)

st.markdown("""<div class="warning-strip"><strong>Educational research prototype.</strong>
Models learn from synthetic, notebook-inspired observations plus explicitly generated stress cases.
Outputs are <strong>not</strong> live sensor readings, validated environmental forecasts, official advisories,
or instructions for actual cleanup or activity restrictions.</div>""", unsafe_allow_html=True)

try:
    bundle = models()
except Exception as exc:
    st.error("The bundled AI model could not be loaded. Check requirements.txt, model file, and deployment logs.")
    st.exception(exc)
    st.stop()


def heading(kicker: str, title: str, description: str = ""):
    st.markdown(f'<div class="section-kicker">{html.escape(kicker)}</div>', unsafe_allow_html=True)
    st.title(title)
    if description:
        st.write(description)


def make_chart(fig, height: int | None = None):
    fig.update_layout(
        template="plotly_white", font=dict(family="Arial", color="#17374b"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=46, b=20), legend_title_text="",
    )
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, use_container_width=True)


def overview():
    heading("Mission control", "Understand the ocean, one signal at a time",
            "A working integration of the original research notebook: environmental statistics, "
            "supervised models, neural embeddings, action policy and reports.")
    base = baseline_data()
    best = next(m for m in bundle["benchmarks"] if m["model"] == bundle["model_name"])
    a, b, c, d = st.columns(4)
    a.metric("Notebook-style sample records", f"{len(base):,}")
    b.metric("AI evaluation macro F1", f"{best['macro_f1']:.1%}")
    c.metric("Neural environmental clusters", "4")
    d.metric("Simulated policy actions", "5")
    st.caption("Model performance is measured on a held-out synthetic test set, not real-world observations.")
    st.markdown("#### The end-to-end workflow")
    cells = [
        ("01", "Environmental signals", "14 inputs: region, season, chemistry, water quality, ecology and human activity."),
        ("02", "Supervised AI", "Compare logistic regression, random forest and gradient boosting; choose by macro F1."),
        ("03", "Deep pattern discovery", "A neural autoencoder compresses observations to 3 dimensions; K-Means finds 4 clusters."),
        ("04", "Action & reporting", "A notebook-inspired Q-learning policy generates an illustrative action and report."),
    ]
    cols = st.columns(4)
    for col, (num, label, description) in zip(cols, cells):
        with col:
            st.markdown(f"<div class='mini-box'><div class='section-kicker'>{num}</div>"
                        f"<h4>{label}</h4><p>{description}</p></div>", unsafe_allow_html=True)
    st.divider()
    left, right = st.columns([1.15, 1])
    with left:
        counts = base["risk_label"].value_counts().reindex(STATES, fill_value=0)
        fig = px.bar(x=counts.index, y=counts.values,
                     color=counts.index, color_discrete_map={
                         "Low": "#18a38a", "Medium": "#eab14b", "High": "#d9544d"},
                     labels={"x": "Synthetic environmental risk class", "y": "Baseline records"},
                     title="Original notebook-style data: risk distribution")
        fig.update_layout(showlegend=False)
        make_chart(fig, 345)
    with right:
        st.markdown("#### Why the app has a stress-test dataset")
        st.write("The original notebook's randomly generated sample has very few high-risk labels. "
                 "The trained models therefore use **1,500 additional, explicitly synthetic stress cases** "
                 "to make all three classes learnable. These are not actual NOAA or EPA records.")
        st.info("Select **AI Risk Assessment** in the sidebar to run a live prediction "
                "on editable environmental indicators. Try the severe reef stress test.")
        st.caption("Source notebook included in /notebooks; all trained model files are included in /models.")
    st.markdown("#### At a glance: regional synthetic signal patterns")
    regional = base.groupby("region", as_index=False).agg(
        **{"Average synthetic risk": ("risk_score", "mean"),
           "Average turbidity (NTU)": ("turbidity_ntu", "mean")})
    fig = px.bar(regional, x="region", y="Average synthetic risk", color="Average turbidity (NTU)",
                 color_continuous_scale="Teal", title="Average illustrative risk score by region")
    make_chart(fig, 345)


def manual_input_form() -> tuple[bool, pd.DataFrame]:
    """Render Streamlit input fields without resetting on each widget interaction."""
    names = list(PRESETS)
    chosen = st.selectbox("Load a demonstration scenario", names, key="preset_name")
    if st.button("↺  Load selected preset", help="Fill all fields with the chosen demonstration values"):
        for key, value in PRESETS[chosen].items():
            st.session_state[f"input_{key}"] = value
        st.session_state["prediction_result"] = None
        st.rerun()
    for field, default in PRESETS[names[0]].items():
        state_key = f"input_{field}"
        if state_key not in st.session_state:
            st.session_state[state_key] = default
    with st.form("ocean_prediction_form"):
        region_col, season_col = st.columns(2)
        with region_col:
            region = st.selectbox("Region", REGIONS, key="input_region")
        with season_col:
            season = st.selectbox("Season", SEASONS, key="input_season")
        st.markdown("**Water properties & water chemistry**")
        row = {}
        for i, (field, label, unit, min_val, max_val, step) in enumerate(INPUT_FIELDS):
            if i == 8:
                st.markdown("**Ecosystem and human activity**")
            if i % 2 == 0:
                feature_left, feature_right = st.columns(2)
            col = (feature_left, feature_right)[i % 2]
            with col:
                numeric_step = int(step) if step >= 1 else float(step)
                row[field] = st.number_input(
                    f"{label}{f' ({unit})' if unit else ''}",
                    min_value=float(min_val), max_value=float(max_val),
                    step=float(numeric_step), key=f"input_{field}",
                    format="%.2f" if step < 1 else "%.1f",
                )
        submitted = st.form_submit_button("🔎 Run AI environmental assessment", type="primary", use_container_width=True)
    row["region"], row["season"] = region, season
    return submitted, sample_as_frame(row)


def assessment():
    heading("Live AI inference", "Environmental risk assessment",
            "Enter measurements or load a demonstration scenario. Each result is calculated "
            "from the actual bundled classifier, neural cluster model and learned action policy.")
    left, right = st.columns([.96, 1.04], gap="large")
    with left:
        submitted, row = manual_input_form()
    if submitted:
        try:
            data = predict_batch(bundle, row)
            report = generate_report(bundle, row)
            st.session_state["prediction_result"] = (data, report, row)
        except ValueError as exc:
            st.error(str(exc))
    with right:
        latest = st.session_state.get("prediction_result")
        if latest is None:
            st.markdown("#### Run an analysis to see predictions")
            st.info("Click **Run AI environmental assessment** after entering the conditions. "
                    "The model will assign Low / Medium / High risk, a deep cluster, and an illustrative action.")
            st.markdown("**Available outputs**")
            st.write("Model class probabilities, engineered signal breakdown, "
                     "environmental cluster, policy recommendation, text and CSV exports.")
        else:
            predictions, report, entered = latest
            result = predictions.iloc[0]
            risk = str(result["predicted_risk"])
            st.markdown("### AI findings")
            st.markdown(f"<span class='risk-pill risk-{html.escape(risk)}'>{html.escape(risk)} predicted risk</span>",
                        unsafe_allow_html=True)
            st.write("")
            x, y = st.columns(2)
            x.metric("Neural cluster", f"{int(result['deep_cluster'])}")
            y.metric("Illustrative risk score", f"{result['illustrative_risk_score']:.3f} / 1")
            st.markdown(f"**Toy Q-learning policy action:**  "
                        f"{result['operational_action'].replace('_', ' ')}")
            st.caption("The suggested action is a simulated reward-policy output; not an operational directive.")
            proba = pd.DataFrame({
                "Risk class": STATES,
                "Uncalibrated model probability (%)": [
                    100 * float(result[f"prob_{name.lower()}_uncalibrated"]) for name in STATES
                ],
            })
            fig = px.bar(proba, x="Risk class", y="Uncalibrated model probability (%)",
                         color="Risk class", title="Classifier probabilities (not calibrated)",
                         color_discrete_map={"Low": "#20a890", "Medium": "#efb048", "High": "#d9544d"})
            fig.update_layout(showlegend=False, yaxis_range=[0, 100])
            make_chart(fig, 265)
            contributions = synthetic_risk_contributions(entered).iloc[0].sort_values()
            factor_df = pd.DataFrame({"Component": contributions.index, "Contribution": contributions.values})
            fig = px.bar(factor_df, x="Contribution", y="Component", orientation="h",
                         title="Notebook rules-based risk components (not ML explanations)",
                         color="Contribution", color_continuous_scale="Teal")
            fig.update_layout(showlegend=False, coloraxis_showscale=False)
            make_chart(fig, 340)
            st.download_button("⬇ Download stakeholder report (.txt)", report,
                               file_name="aryaa_ocean_ai_report.txt", mime="text/plain",
                               type="primary", use_container_width=True)
            st.download_button("⬇ Download analysis (.csv)", predictions.to_csv(index=False),
                               file_name="aryaa_ocean_ai_prediction.csv", mime="text/csv",
                               use_container_width=True)


def explore_data():
    heading("Exploratory data analysis", "Environmental data explorer",
            "Filter, plot and download notebook-style synthetic readings or the augmented AI training set.")
    training = st.toggle("Include extra synthetic stress scenarios", value=False,
                         help="The unmodified notebook-style data has 2,500 observations; the ML dataset has 4,000.")
    df = all_training_data() if training else baseline_data()
    l, r = st.columns(2)
    with l:
        regions = st.multiselect("Regions", REGIONS, default=REGIONS)
    with r:
        seasons = st.multiselect("Seasons", SEASONS, default=SEASONS)
    mask = df["region"].isin(regions) & df["season"].isin(seasons)
    filtered = df.loc[mask]
    if filtered.empty:
        st.warning("No records match your selected region / season.")
        return
    m1, m2, m3 = st.columns(3)
    m1.metric("Visible sample observations", f"{len(filtered):,}")
    m2.metric("Mean illustrative risk score", f"{filtered['risk_score'].mean():.3f}")
    m3.metric("Average oxygen (mg/L)", f"{filtered['dissolved_oxygen_mg_l'].mean():.2f}")
    tabs = st.tabs(["Risk distribution", "Relationships", "Correlation", "Preview & download"])
    with tabs[0]:
        left, right = st.columns(2)
        with left:
            hist = px.histogram(filtered, x="risk_score", color="risk_label", nbins=30,
                                category_orders={"risk_label": STATES},
                                title="Illustrative risk score distribution",
                                color_discrete_map={"Low": "#22aa98", "Medium": "#e6aa46", "High": "#d5534c"})
            make_chart(hist, 395)
        with right:
            fig = px.box(filtered, x="region", y="turbidity_ntu", color="region",
                         title="Water turbidity by region", points=False)
            fig.update_layout(showlegend=False)
            make_chart(fig, 395)
    with tabs[1]:
        l, r = st.columns(2)
        with l:
            x_feature = st.selectbox("Horizontal variable", NUMERIC_FEATURES, index=4)
        with r:
            y_feature = st.selectbox("Vertical variable", NUMERIC_FEATURES, index=8)
        fig = px.scatter(filtered.sample(min(len(filtered), 1400), random_state=42),
                         x=x_feature, y=y_feature, color="risk_label", hover_data=["region", "season"],
                         opacity=.65, title="Environmental variable relationships",
                         category_orders={"risk_label": STATES},
                         color_discrete_map={"Low": "#19a68d", "Medium": "#e4ad43", "High": "#d45448"})
        make_chart(fig, 450)
    with tabs[2]:
        correlation = filtered[NUMERIC_FEATURES + ["risk_score"]].corr().round(2)
        fig = px.imshow(correlation, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        labels={"color": "Correlation"}, title="Pearson correlation matrix")
        make_chart(fig, 670)
    with tabs[3]:
        st.dataframe(filtered.head(250), use_container_width=True, hide_index=True)
        st.caption("Preview shows the first 250 rows. Download includes every filtered record.")
        st.download_button("⬇ Download filtered data (.csv)", filtered.to_csv(index=False),
                           file_name="ocean_environment_synthetic_data.csv", mime="text/csv")


def cluster_page():
    heading("Deep representation learning", "Neural environmental clusters",
            "A compact 3-node bottleneck neural autoencoder and four K-Means groups "
            "reproduce the notebook's neural-clustering concept without requiring TensorFlow at app startup.")
    data = baseline_data()
    projected = cluster_projection(bundle, data.loc[:, FEATURE_COLUMNS])
    projection = pd.concat([projected, data[["region", "risk_label", "risk_score"]]], axis=1)
    left, right = st.columns([1.45, .85])
    with left:
        fig = px.scatter(
            projection, x="Axis 1", y="Axis 2", color="Cluster", opacity=.6,
            hover_data=["region", "risk_label"], title="PCA view of the learned 3D latent embedding",
            color_discrete_sequence=PLOT_COLORS,
        )
        make_chart(fig, 520)
    with right:
        st.markdown("#### Cluster characteristics")
        st.write("Clusters indicate **similar synthetic environmental measurements**, "
                 "not a verified ecological category or geographically mapped location.")
        st.metric("Autoencoder training iterations", bundle["autoencoder_epochs"])
        st.metric("Latent feature dimensions", "3")
        st.metric("K-Means clusters", "4")
    cluster_labels = pd.Series(projection["Cluster"].values, index=data.index)
    summaries = data.assign(Cluster=cluster_labels).groupby("Cluster").agg(
        records=("risk_label", "size"), mean_risk=("risk_score", "mean"),
        mean_turbidity=("turbidity_ntu", "mean"),
        mean_oxygen=("dissolved_oxygen_mg_l", "mean"),
        mean_microplastics=("microplastic_particles_m3", "mean"),
    ).round(3)
    st.dataframe(summaries, use_container_width=True)
    st.caption("The neural autoencoder was trained on normalized and one-hot-encoded training features. "
               "Cluster IDs are arbitrary and are not risk categories.")


def policy_page():
    heading("Action policy research", "Reinforcement-learning-style action intelligence",
            "Three synthetic risk states, five actions, a hand-authored reward matrix and "
            "Q-learning produce an illustration of operational decisions.")
    cols = st.columns(3)
    for col, risk in zip(cols, STATES):
        suggested = bundle["policy"][risk].replace("_", " ")
        with col:
            st.markdown(f"<div class='mini-box'><div class='section-kicker'>{risk} risk</div>"
                        f"<h4>{html.escape(suggested)}</h4>"
                        f"<p>Policy action learned within the notebook-inspired toy simulator.</p></div>",
                        unsafe_allow_html=True)
    st.markdown("#### Learned Q-value matrix")
    q_table = pd.DataFrame(bundle["q_table"], index=STATES, columns=ACTIONS)
    nice_labels = [a.replace("_", " ") for a in ACTIONS]
    fig = px.imshow(q_table, x=nice_labels, y=STATES,
                    text_auto=".1f", color_continuous_scale="Teal", aspect="auto",
                    title="Estimated discounted rewards: higher numbers mean better within this simulator")
    make_chart(fig, 415)
    st.dataframe(q_table.round(3), use_container_width=True)
    with st.expander("View the assumed immediate reward matrix"):
        from ocean_ai.engine import REWARDS
        st.dataframe(pd.DataFrame(REWARDS, columns=nice_labels, index=STATES), use_container_width=True)
    st.warning("These actions are NOT real operational instructions. The transition probabilities "
               "and reward values are fictional assumptions from the notebook, not learned from "
               "an agency-approved environmental response dataset.")


def batch_page():
    heading("Batch predictions", "Analyze your own environmental CSV",
            "Download the provided schema, enter measurements, and generate predictions for up to 5,000 rows.")
    st.warning("Uploaded data is processed in app memory, not stored or used to retrain. "
               "Models remain synthetic demonstrations and may not generalize to measured observations.")
    template = pd.DataFrame(list(PRESETS.values()))
    st.download_button("⬇ Download CSV input template", template.to_csv(index=False),
                       file_name="ocean_environment_input_template.csv", mime="text/csv")
    st.markdown("**Required columns (names must match):**")
    st.code(", ".join(FEATURE_COLUMNS), language="text")
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"],
                                help="Maximum file size: 5 MB. Maximum rows: 5,000.")
    if uploaded is None:
        return
    if uploaded.size > 5 * 1024 * 1024:
        st.error("Maximum CSV upload size is 5 MB.")
        return
    file_bytes = uploaded.getvalue()
    file_digest = hashlib.sha256(file_bytes).hexdigest()
    try:
        raw = pd.read_csv(io.BytesIO(file_bytes), low_memory=False)
        cleaned = validate_features(raw)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError, UnicodeError) as exc:
        st.error(f"Cannot process the CSV: {exc}")
        return
    st.success(f"CSV validated: {len(cleaned):,} rows and {len(FEATURE_COLUMNS)} expected features.")
    st.dataframe(cleaned.head(10), use_container_width=True, hide_index=True)
    if st.button("▶ Run batch AI predictions", type="primary"):
        try:
            outcome = predict_batch(bundle, cleaned)
            st.session_state["last_batch_result"] = outcome
            st.session_state["last_batch_digest"] = file_digest
        except ValueError as exc:
            st.error(str(exc))
    if (st.session_state.get("last_batch_digest") == file_digest and
            st.session_state.get("last_batch_result") is not None):
        outcome = st.session_state["last_batch_result"]
        st.markdown("### Batch model results")
        counts = outcome["predicted_risk"].value_counts().reindex(STATES, fill_value=0)
        fig = px.bar(x=counts.index, y=counts.values, color=counts.index,
                     labels={"x": "Predicted risk", "y": "Observations"},
                     color_discrete_map={"Low": "#19a68d", "Medium": "#ecb348", "High": "#d45448"},
                     title="Predicted class distribution")
        fig.update_layout(showlegend=False)
        make_chart(fig, 285)
        st.dataframe(outcome.head(250), use_container_width=True, hide_index=True)
        st.caption("Preview limited to 250 rows; downloaded file includes all analyzed records.")
        st.download_button("⬇ Download scored results (.csv)", outcome.to_csv(index=False),
                           file_name="ocean_environment_scored_results.csv", mime="text/csv",
                           type="primary")


def methodology():
    heading("Research & transparency", "About the project and methods",
            "Built around the supplied 'Ocean Environment AI Detection and Decision-Support App Prototype' notebook.")
    st.markdown("### Project team")
    left, right = st.columns(2)
    with left:
        st.markdown("<div class='mini-box'><div class='section-kicker'>Author</div>"
                    "<h4>Aryaa Prajapati</h4><p>Original notebook and environmental AI research prototype</p></div>",
                    unsafe_allow_html=True)
    with right:
        st.markdown("<div class='mini-box'><div class='section-kicker'>Mentor</div>"
                    "<h4>Dr. Qingyang Xiao</h4><p>Research mentorship and app development guidance</p></div>",
                    unsafe_allow_html=True)
    st.markdown("### Original notebook → deployable Streamlit app")
    st.markdown("""
1. **Synthetic data:** 2,500 baseline observations generated from the notebook's 14-input ocean environment schema and engineered risk score. No live NOAA, EPA, NASA, OBIS or GBIF feeds are included.
2. **Data analysis:** regional distributions, statistical relationships, water-quality indicators, and a numerical correlation matrix.
3. **Supervised learning:** logistic regression, random forest and gradient boosting; 75/25 stratified hold-out. Selection uses macro F1 rather than accuracy alone to reduce distortion from class imbalance.
4. **Synthetic stress augmentation:** 1,500 additional simulated conditions intentionally emphasize unusual pollution and oxygen/pH stress, addressing the original data's scarce high-risk cases. This **changes the training distribution** and does not establish real-world validity.
5. **Neural learning and clustering:** an MLP encoder–decoder learns to reconstruct its preprocessed inputs with a 3-unit bottleneck, followed by four-cluster K-Means. The learned 3D latent space is projected to 2D with PCA. The original notebook used TensorFlow/Keras; the web app uses a smaller pre-trained scikit-learn neural autoencoder to reduce deployment cost.
6. **Decision policy:** Q-learning for three synthetic risk states and five predefined actions, using the notebook's simulated transition probabilities and rewards.
7. **Stakeholder report:** combines class predictions, uncalibrated model probabilities, synthetic-rule component scores, clusters and toy policy outputs.
""")
    st.markdown("### Held-out synthetic model comparison")
    model_table = pd.DataFrame(bundle["benchmarks"]).sort_values("macro_f1", ascending=False)
    st.dataframe(model_table.style.format({
        "accuracy": "{:.1%}", "macro_f1": "{:.1%}",
        "balanced_accuracy": "{:.1%}", "high_risk_recall": "{:.1%}",
    }), use_container_width=True, hide_index=True)
    st.info(f"Selected classifier: **{bundle['model_name']}** ({bundle['model_selected_by']}). "
            f"Training rows: {bundle['training_examples']:,}; held-out synthetic test rows: {bundle['test_examples']:,}.")
    st.markdown("### Future productization roadmap from the notebook")
    st.markdown("""
- **Data integration:** NOAA oceanographic datasets, the EPA Water Quality Portal, NASA remote sensing, and OBIS / GBIF species-occurrence records.
- **Sensor / IoT instrumentation:** pH, salinity, turbidity, temperature, oxygen, chlorophyll and optional microplastic sensing with ESP32, Arduino, Raspberry Pi, Jetson or custom PCB designs.
- **Platform engineering:** validate models using independent field observations, track model drift, expose secure APIs, and consider iOS / SwiftUI clients.
- **Responsible deployment:** scientific benchmarking, uncertainty assessment, privacy reviews and appropriate human/agency oversight.
""")
    st.error("**Important:** This prototype does not detect actual hazards and must not be "
             "used to issue public warnings, regulate activities, or determine environmental compliance.")
    st.markdown("### Visitor counting and privacy")
    st.write("Every new Streamlit browser session increments the visible visit total once. "
             "Buttons, model runs and page switches do not create extra visits. "
             "A browser refresh or new tab can start a new session; therefore this is **visits, not unique humans**. "
             "The app does not collect IP addresses or account IDs for analytics.")
    st.write("On Streamlit Community Cloud, configure the Upstash REST URL and token in app Secrets "
             "for an atomic, cloud-persistent total. Without those, a local JSON counter is used and "
             "can reset after Cloud filesystem recycling; no fake all-time total is shown.")
    st.caption("For instructions, see the README.md included in the downloadable GitHub repository.")


if page.startswith("🏠"):
    overview()
elif page.startswith("🔎"):
    assessment()
elif page.startswith("📊"):
    explore_data()
elif page.startswith("🧬"):
    cluster_page()
elif page.startswith("🎯"):
    policy_page()
elif page.startswith("📁"):
    batch_page()
else:
    methodology()

st.markdown("""<div class='app-footer'>Ocean Environment AI Detection & Decision Support
  · Author: <strong>Aryaa Prajapati</strong> · Mentor: <strong>Dr. Qingyang Xiao</strong><br>
  Synthetic research prototype • Predictions and policy are illustrative, not validated advisories.
</div>""", unsafe_allow_html=True)
