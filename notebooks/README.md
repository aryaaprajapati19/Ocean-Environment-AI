# Original source notebook

`102326_Aryaa_Prajapati_Enviroment_Product.ipynb` is the original notebook supplied with this task. It contains synthetic ocean data generation, exploratory analysis, three supervised classifiers, a TensorFlow/Keras autoencoder with clustering, a toy Q-learning policy, a text report function and a placeholder Streamlit snippet.

The Streamlit app preserves the workflow but uses a deployable pre-trained scikit-learn-based bottleneck autoencoder instead of requiring TensorFlow on Streamlit Community Cloud. It also explicitly augments rare synthetic high-risk examples during offline training. The web app's methodology page and `README.md` describe these engineering changes.
