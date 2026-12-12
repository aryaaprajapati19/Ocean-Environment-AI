# 🌊 Ocean Environment AI Detection & Decision-Support

**Author: Aryaa Prajapati**  
**Mentor: Dr. Qingyang Xiao**  
**Project stage:** Educational research prototype · October 23, 2026

A GitHub-ready and Streamlit Community Cloud-ready **working web app**, adapted from the uploaded Google Colab/Jupyter notebook: `102326_Aryaa_Prajapati_Enviroment_Product.ipynb`. The original notebook is included **unchanged** in `notebooks/`.

The app provides exploratory water-quality analyses, three-class supervised environmental risk predictions, neural environmental clusters, a Q-learning-style operational decision module, downloadable reports, CSV batch analysis and a live cumulative visit counter.

> **Scientific limitation:** All included training observations are **synthetic**, not live or historic NOAA, EPA, NASA, OBIS or GBIF measurements. The predictions, probabilities, rule-based risk scores, clusters and action policy are **unvalidated research demonstrations**. **Do not** use the app for environmental hazard detection, emergency warnings, government/regulatory compliance, or operational cleanup and activity decisions.

## 1. Features

| Section | What you can do |
|---|---|
| **Overview** | Explore notebook workflows, regional indicators and illustrative risk distributions. |
| **AI Risk Assessment** | Edit 14 environmental descriptors, run the *actual pre-trained* risk classifier, inspect uncalibrated probability distributions, view the neural cluster and toy policy recommendation, and download a stakeholder `.txt` report or `.csv` predictions. |
| **Environmental Data** | Choose baseline or stress-augmented synthetic data; filter by region/season, plot risk histograms, water-quality relationships and correlation matrices, and download CSV data. |
| **Deep Clusters** | View a two-dimensional PCA projection of learned autoencoder embeddings and four K-Means environmental clusters, including per-cluster statistics. |
| **Action Intelligence** | Inspect a three-state/five-action Q-learning policy, Q-value heatmap and its assumed reward matrix. |
| **CSV Batch Analysis** | Upload up to 5 MB / 5,000 rows of valid measurements, receive bulk model classifications and related outputs, and download results. |
| **About & Methods** | Review model architecture, evaluation metrics, study limitations, development roadmap, and author/mentor credits. |
| **Visitor Counter** | See the number of recorded **app sessions** in the top header and sidebar, across *every page*. An optional Upstash Redis backend keeps the all-time count across cloud restarts and concurrent visitors. |

### Author and mentor visible in the repository and app

The names **Aryaa Prajapati (Author)** and **Dr. Qingyang Xiao (Mentor)** appear in the app header, sidebar, About page, downloadable reports, `AUTHORS.md` and this README.

## 2. Project file structure

```text
Ocean-Environment-AI/
├── app.py                                # Streamlit Cloud main entrypoint
├── requirements.txt                      # Python dependencies
├── train_models.py                       # Optional offline model regeneration
├── start_windows.bat                     # One-click Windows local startup
├── start_local.sh                         # macOS / Linux local startup
├── README.md                             # This guide
├── AUTHORS.md                            # Project and mentor credits
├── .gitignore                             # Never upload real app secrets
├── .streamlit/
│   ├── config.toml                        # Theme and upload size
│   └── secrets.toml.example              # Safe template, not real credentials
├── ocean_ai/
│   ├── __init__.py
│   ├── data.py                            # Notebook equations, CSV validation, stress cases
│   ├── engine.py                          # Pre-trained classifier, autoencoder, policy, report
│   └── visitors.py                        # Local JSON / Upstash session counter
├── models/
│   ├── ocean_ai_bundle.joblib            # INCLUDED trained model artifact
│   └── README.md
├── sample_data/
│   └── example_ocean_conditions.csv      # CSV upload examples
├── notebooks/
│   ├── 102326_Aryaa_Prajapati_Enviroment_Product.ipynb
│   └── README.md
├── tests/
│   ├── test_engine.py
│   └── test_visitors.py
└── .github/workflows/tests.yml           # GitHub Actions Python test workflow
```

**The deployment entrypoint is `app.py`.** Streamlit Community Cloud does **not** need Jupyter, Google Colab, TensorFlow, a browser-to-Python bridge, or a model training run to display predictions. The trained model is already included in `models/`.

## 3. Run locally on Windows (step by step)

**Requirements:** Windows 10/11, Python 3.11+ (recommended Python 3.12), and internet access for the initial package installation. When installing Python, check **Add Python to PATH**.

1. Download and extract the ZIP of this entire repository.
2. Open the extracted folder containing `app.py` and `start_windows.bat`.
3. **Double-click `start_windows.bat`.** This creates `.venv`, installs `requirements.txt`, and launches the app.
4. Open the URL shown in the command window: **http://localhost:8501**.
5. To stop, press `Ctrl+C` in the terminal.

You may also launch manually in PowerShell from the repository root:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If execution-policy settings prevent activation of `.venv\Scripts\Activate.ps1`, no activation is needed: use the complete Python executable path as shown above.

**macOS/Linux:**

```bash
chmod +x start_local.sh
./start_local.sh
```

## 4. Upload the repository to GitHub

### Option A: GitHub website

1. Go to [github.com/new](https://github.com/new).
2. Choose a repository name such as `Aryaa-Ocean-Environment-AI` (or any other name).
3. Choose **Public** or **Private** as desired.
4. For an easy first upload, **do not** initialize the new GitHub repository with another README, `.gitignore`, or license.
5. Create the repository.
6. Extract the downloaded ZIP on your computer. In the GitHub repository, select **Add file → Upload files**.
7. Upload the contents while **preserving the subfolders**. GitHub's web UI may not accept entire folders in all browsers; Git commands (Option B) are more reliable for subdirectories and the `.github` and `.streamlit` folders.
8. Commit the files to the `main` branch. Check that you can see `app.py`, `requirements.txt`, `models/ocean_ai_bundle.joblib`, and `.streamlit/config.toml`.

### Option B: Git Bash on Windows (recommended)

First, create an empty repository on GitHub. Then open Git Bash in your extracted folder and run (replace `YOUR_GITHUB_USERNAME` and `YOUR_REPOSITORY`):

```bash
git init
git branch -M main
git add .
git commit -m "Launch Aryaa Prajapati Ocean Environment AI Streamlit app"
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

If GitHub prompts you to authenticate, use the browser-based Git Credential Manager flow or an approved personal access token; GitHub does not accept account passwords for Git HTTPS authentication.

### Suggested GitHub repository description

`Ocean Environment AI Detection & Decision-Support | Author: Aryaa Prajapati | Mentor: Dr. Qingyang Xiao | Streamlit, supervised ML, neural clustering, Q-learning prototype`

## 5. Deploy to Streamlit Community Cloud

1. Visit [share.streamlit.io](https://share.streamlit.io/), sign in, and link your GitHub account if requested.
2. Click **Create app / New app** → **Deploy a public app from GitHub** (wording may vary).
3. Choose your **repository** (`YOUR_GITHUB_USERNAME/YOUR_REPOSITORY`).
4. Choose the **branch** `main`.
5. For **Main file path**, enter precisely:

   ```text
   app.py
   ```

6. Optionally choose your desired app URL subdomain, then click **Deploy**.
7. Wait for Streamlit Cloud to install `requirements.txt` and start the app. The model loads from `models/ocean_ai_bundle.joblib` without retraining.
8. Open the published URL. Verify the Overview dashboard, `AI Risk Assessment` preset predictions, charts, batch CSV template download and the visitor counter.

**Recommended Python runtime:** Python 3.12 in Streamlit Cloud's advanced settings, if you have a version selector. The model was created with **scikit-learn 1.8.0**, which is pinned in `requirements.txt`; keep the dependency version consistent with the artifact.

### Troubleshooting deployment

- **"Model bundle missing"**: confirm the `models/ocean_ai_bundle.joblib` binary has been committed, not blocked by Git ignore, and Streamlit main file is `app.py`.
- **"No module named ..."**: verify `requirements.txt` is at repository root; reboot/redeploy the app to reinstall dependencies.
- **Version/deserialization warnings**: do not change the `scikit-learn==1.8.0` pin without regenerating the model (`python train_models.py`) and recommitting the artifact.
- **App fails to deploy**: open **Manage app → Logs** on Streamlit Cloud, inspect the actual traceback and verify the GitHub branch and main file path.
- **Notebook is not the app**: the `.ipynb` is preserved for research and reference, but Streamlit should always run `app.py`.

## 6. Visitor counter — important configuration

The app **already has a working local counter**, and a persistent cloud option. The total appears **on every app page**, near the top and in the sidebar.

**Counting rule:** A new Streamlit session records one visit. Switching pages or changing model inputs within that session **does not add extra visits**. Reloading, reconnecting or opening another browser tab may start a new session. Consequently the displayed total is **app visits, not verified unique people or a permanent person registry**. The app does not try to fingerprint visitors or store their personal identifiers.

### Mode A: Default, local JSON (no account/API keys)

- No setup needed; visiting the app automatically adds one to `.localdata/visits.json`.
- The counter does **not** start at an artificial nonzero value. The first successfully recorded session shows `1`.
- Restarting the app on your **own persistent local disk** preserves its count.
- **Not permanent on Streamlit Community Cloud:** Streamlit states that local file storage is not guaranteed to persist and may disappear with hibernation, restarts, or container replacement. If you publish the app, do not rely on local JSON as an accurate all-time count.

### Mode B: Persistent cumulative count for public Streamlit Cloud (recommended)

This mode uses an **atomic Upstash Redis `INCR` command** to avoid losing increments when visitors arrive simultaneously. A working Upstash account, active service and secrets are required. No credentials are bundled in the public repository.

1. Go to [console.upstash.com](https://console.upstash.com/) and sign in / create an account.
2. Create an Upstash **Redis** database with an appropriate region and plan. Review the provider's current plan terms before proceeding.
3. In the database's **REST API** connection details, copy **`UPSTASH_REDIS_REST_URL`** and the **standard REST token** `UPSTASH_REDIS_REST_TOKEN` (the standard token is needed to increment; the read-only token cannot update counts).
4. Open your deployed app at [share.streamlit.io](https://share.streamlit.io/) and go to **Manage app → Settings → Secrets**.
5. Paste the following, replacing the sample URL and token with your actual private values:

   ```toml
   UPSTASH_REDIS_REST_URL = "https://YOUR-DATABASE.upstash.io"
   UPSTASH_REDIS_REST_TOKEN = "PASTE-YOUR-PRIVATE-UPSTASH-REST-TOKEN"
   VISITOR_COUNTER_KEY = "aryaa_ocean_environment_ai:visits_total"
   ```

6. Save secrets. Reboot the app if Streamlit does not automatically restart it.
7. Reopen the app. The sidebar now displays **Cloud-persistent counter enabled** and each new session increments the same shared key, with the total visible to every visitor.
8. Test with two separate browser windows or fresh sessions. The figure should rise by one for each successfully recorded new Streamlit session, not for each widget click.

**Security and reliability:**

- **Never put the real `secrets.toml`, Upstash token or API credentials in GitHub.** `.streamlit/secrets.toml` is in `.gitignore`; the committed `secrets.toml.example` contains only dummy values.
- Do not use an expiring development/test database if your goal is a long-term counter. Upstash persistence is subject to the account and provider retaining that database; no solution can guarantee eternal storage if it is deleted or expires.
- If Upstash is configured but unavailable, the app shows **Unavailable** (or last verified count); it deliberately does **not** switch silently to an inconsistent local zero.
- The two storage modes maintain independent histories. If you switch from local to Upstash after people have visited, the new cloud counter starts from the Upstash key's current value; the app **does not** secretly migrate old local visits. To preserve history, initialize the cloud key from your verified existing count before public launch or configure Upstash before sharing the URL.
- Avoid sharing your token publicly; the app invokes Upstash only from server-side Python code.

**Documentation:** [Streamlit Cloud local storage limitations](https://docs.streamlit.io/develop/concepts/connections/connecting-to-data), [Streamlit secrets](https://docs.streamlit.io/develop/api-reference/connections/st.secrets), [Upstash REST API](https://upstash.com/docs/redis/features/restapi).

## 7. Model and workflow details

### Data schema

Each row requires these exact 14 columns, in any CSV column order:

```text
region
season
temperature_c
salinity_psu
ph
dissolved_oxygen_mg_l
turbidity_ntu
nitrate_mg_l
phosphate_mg_l
chlorophyll_ug_l
microplastic_particles_m3
biodiversity_index
public_exposure_people_day
economic_activity_index
```

`region` must be one of `Coastal`, `Estuary`, `Open_Ocean`, `Harbor`, `Reef`; `season` one of `Spring`, `Summer`, `Fall`, `Winter`. Numeric columns must be finite and within the broad validation ranges defined in `ocean_ai/data.py`. Extra CSV columns are ignored and never used as features. Non-compliant or excessively large files are rejected with a helpful error. Use `sample_data/example_ocean_conditions.csv` or the app's CSV template as a starting point.

### Supervised models

- `LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier` are trained on 4,000 purely synthetic examples (2,500 generated by the notebook-style formulas, plus 1,500 specially generated stress samples).
- The 75% train / 25% test split is **stratified**, with preprocessing fitted **only on the training split** to avoid evaluation leakage.
- The preferred model is selected by **macro F1** (with balanced accuracy as tie-breaker), not raw accuracy alone.
- All probabilities shown in the app are **uncalibrated**; model benchmark scores are from synthetic held-out data and do not establish real-world accuracy.

### Deep learning and clustering

The original source notebook used a TensorFlow/Keras 32-16-3-16-32 autoencoder. To keep Streamlit deployment compact and reliable, this port pretrains a **scikit-learn neural reconstruction network** with the same 32-16-3-16-32 hidden-layer widths. Its 3-node ReLU bottleneck embeddings are grouped using K-Means (`k=4`). PCA projects the latent vectors into the app's 2D clustering chart. TensorFlow is **not** needed for web inference. Exact weights and software implementation therefore **differ from the original notebook**, as explicitly documented in the app.

### Operational decision-support model

The toy three-state/five-action Q-learning simulation retains the original notebook's hand-specified rewards, approximate transition probabilities, and 3,000 episodes. A predictable seed makes it reproducible. This module is **not** a trained or validated environmental intervention policy.

### Reports and source data

You can export a plain-text report and CSV predictions after a single assessment. Bulk CSV predictions are processed in memory and can be downloaded; the app does not persist uploaded CSV files or use them for retraining. The source notebook is unchanged and preserved in `notebooks/` for research recordkeeping.

## 8. Run tests and retrain models (optional)

Install requirements, then run:

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest -q tests
```

The tests verify schema validation, deterministic generated data, model inference and report generation, neural embeddings, toy policy reproduction, visitor-session deduplication, concurrent local writes and mocked Upstash REST handling. `.github/workflows/tests.yml` runs backend tests automatically on GitHub pushes and pull requests.

**Only if you intentionally want to regenerate the bundled model:**

```bash
python train_models.py
```

This retrains three supervised models, an autoencoder, K-Means, PCA and the Q-policy offline and overwrites `models/ocean_ai_bundle.joblib`. Streamlit Cloud itself uses the bundled weights, requiring no initial retraining.

## 9. Roadmap

Future research work proposed in the notebook includes real NOAA/EPA/NASA/OBIS/GBIF datasets, sensor and IoT integration (pH/turbidity/dissolved oxygen/salinity/temperature/chlorophyll and potential microplastic monitoring), user studies, measured-data model validation and potential mobile/iOS interfaces. These are **future directions, not features already integrated** into this repo.

---

**Author:** Aryaa Prajapati  
**Mentor:** Dr. Qingyang Xiao  
**Streamlit deployment:** `app.py`  
**Source notebook:** `notebooks/102326_Aryaa_Prajapati_Enviroment_Product.ipynb`
