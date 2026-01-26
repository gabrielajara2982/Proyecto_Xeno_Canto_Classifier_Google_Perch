import streamlit as st
import os
import time
import tempfile
import numpy as np
import librosa
import joblib
import tensorflow as tf
import tensorflow_hub as hub
import pandas as pd

# -----------------------------
# 1️⃣ Configuración Streamlit
# -----------------------------
st.set_page_config(page_title="BirdID – PERCH 1280", page_icon="🐦", layout="centered")
st.title("🐦 Identificador de aves por su canto")
st.markdown("Modelo **Google Perch 1280 dims** con clasificador entrenado (`.joblib`). Fuente: XenoCanto")

# -----------------------------
# 2️⃣ Rutas relativas
# -----------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

PIPELINE_FILE = os.path.join(BASE_DIR, "models", "perch_logreg_softmax.joblib")
LABEL_ENCODER_FILE = os.path.join(BASE_DIR, "models", "label_encoder.joblib")
DATASET_PATH = os.path.join(BASE_DIR, "data", "processed", "df_final_filtrado.parquet")

# -----------------------------
# 3️⃣ Cargar clasificador y dataset
# -----------------------------
@st.cache_resource
def load_classifier():
    pipeline = joblib.load(PIPELINE_FILE)
    label_encoder = joblib.load(LABEL_ENCODER_FILE)
    return pipeline, label_encoder

try:
    pipeline, label_encoder = load_classifier()
except Exception as e:
    st.error(f"❌ Error al cargar clasificador: {e}")

# Dataset opcional
try:
    dataset = pd.read_parquet(DATASET_PATH, engine='fastparquet')
except Exception:
    dataset = pd.DataFrame()

# -----------------------------
# 4️⃣ Cargar modelo PERCH desde TF Hub
# -----------------------------
@st.cache_resource(show_spinner=True)
def load_perch_model():
    url = "https://tfhub.dev/google/perch/1"  # Cambiar si hay otra versión
    return hub.load(url)

try:
    perch_model = load_perch_model()
except Exception as e:
    st.error(f"❌ Error al cargar modelo Perch: {e}")

# -----------------------------
# 5️⃣ Funciones de audio y embeddings
# -----------------------------
SR = 32000
WINDOW_SIZE = 160000  # 5 s de audio

def get_embedding(audio_path):
    """Procesa el audio y devuelve embedding promedio de 1280 dims"""
    audio, _ = librosa.load(audio_path, sr=SR, mono=True)
    
    # Limitar audio a 2 minutos para Streamlit Free
    max_samples = SR * 120
    if len(audio) > max_samples:
        audio = audio[:max_samples]

    # Ventanas de 5 segundos
    if len(audio) < WINDOW_SIZE:
        audio = np.pad(audio, (0, WINDOW_SIZE - len(audio)))
        chunks = [audio]
    else:
        chunks = [audio[i:i+WINDOW_SIZE] for i in range(0, len(audio)-WINDOW_SIZE+1, WINDOW_SIZE)]

    all_embeddings = []
    for chunk in chunks:
        tensor = tf.convert_to_tensor(chunk[np.newaxis, :], dtype=tf.float32)
        outputs = perch_model(tensor)
        if isinstance(outputs, dict):
            emb = outputs['embedded_feature']
        else:
            emb = outputs[1] if isinstance(outputs, (list, tuple)) else outputs
        all_embeddings.append(np.mean(emb, axis=0))
        del tensor, outputs, emb  # liberar RAM

    final_embedding = np.mean(all_embeddings, axis=0).reshape(1, -1)
    return final_embedding

# -----------------------------
# 6️⃣ Interfaz Streamlit
# -----------------------------
uploaded = st.file_uploader("Sube un archivo MP3", type=["mp3"])

if uploaded is not None:
    st.audio(uploaded, format="audio/mp3")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tmp.write(uploaded.getbuffer())
        audio_path = tmp.name

    if st.button("🔍 Identificar Especie"):
        with st.spinner("Analizando audio..."):
            start_time = time.time()
            try:
                features = get_embedding(audio_path)
                probs = pipeline.predict_proba(features)
                conf = np.max(probs)
                pred = pipeline.predict(features)
                nombre_cientifico = label_encoder.inverse_transform(pred)[0]

                if conf < 0.25:
                    st.warning(f"⚠️ Confianza baja ({conf:.2%}). Resultado probable: **{nombre_cientifico}**")
                else:
                    st.success(f"✅ Especie identificada: **{nombre_cientifico}**")
                    st.metric("Confianza", f"{conf:.2%}")

                if not dataset.empty:
                    info = dataset[dataset['scientificName'] == nombre_cientifico]
                    if not info.empty:
                        st.write(f"**Nombre común:** {info.iloc[0]['vernacularName']}")
                        st.write(f"**País:** {info.iloc[0]['country']}")
                        st.write(f"**Descripción:** {info.iloc[0]['description']}")
                    else:
                        st.info("⚠️ Información adicional no disponible en el dataset.")

                st.caption(f"⏱ Tiempo de análisis: {time.time() - start_time:.2f}s")

            except Exception as e:
                st.error(f"❌ Error al analizar el audio: {e}")

            finally:
                if os.path.exists(audio_path):
                    os.remove(audio_path)


