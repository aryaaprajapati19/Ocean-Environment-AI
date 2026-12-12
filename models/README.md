# Bundled model

`ocean_ai_bundle.joblib` is a model **pre-trained during repository packaging**. Streamlit loads it directly at startup, avoiding costly training or TensorFlow installation every time a page opens.

**Re-create intentionally:** `python train_models.py`. The experiment uses a deterministic seed, a 75/25 stratified train/test split, scikit-learn 1.8.0, a fitted preprocessing pipeline, three supervised classifiers, a neural bottleneck reconstruction network, K-Means, PCA and a toy Q-learning simulation.

**Security:** the Python `joblib` format is based on pickle and must only be loaded from the trusted version-controlled repository. Do not load an uploaded or unknown `.joblib` file. A model artifact produced with another scikit-learn version may be incompatible; use `requirements.txt` and retrain if necessary.
