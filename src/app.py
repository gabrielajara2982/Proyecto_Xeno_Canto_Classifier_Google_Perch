import streamlit as st
import os
import tempfile
import time
import numpy as np
import librosa
import joblib
import tensorflow as tf
import kagglehub  
import pandas as pd
from pathlib import Path

# -----------------------------
# 1️⃣ Configuración Streamlit
# -----------------------------
st.set_page_config(
    page_title="BirdID – PERCH 1280", 
    page_icon="🐦", 
    layout="centered"
)
st.title("🐦 Identificador de aves por su canto")
st.markdown(
    "Modelo **Google Perch 1280 dims** con clasificador entrenado. Fuente: XenoCanto"
)

# -----------------------------
# 2️⃣ Rutas relativas (base repo)
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"

PIPELINE_FILE = MODELS_DIR / "perch_logreg_softmax.joblib"
LABEL_ENCODER_FILE = MODELS_DIR / "label_encoder.joblib"
DATASET_PATH = DATA_DIR / "df_final_filtrado.parquet"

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

try:
    dataset = pd.read_parquet(DATASET_PATH, engine='fastparquet')
except Exception:
    dataset = pd.DataFrame()

# -----------------------------
# 4️⃣ Cargar modelo PERCH (CORREGIDO PARA RENDER 2026)
# -----------------------------
@st.cache_resource(show_spinner=True)
def load_perch_model():
    try:
        # Descarga el modelo a una carpeta local temporal del servidor
        # Esto evita el error de "valid module" al no usar URLs directas
        with st.spinner("Descargando pesos del modelo Perch desde Kaggle..."):
            model_path = kagglehub.model_download("google/perch/tensorFlow2/perch")
        
        # Carga el modelo desde la ruta física local
        return tf.saved_model.load(model_path)
    except Exception as e:
        st.error(f"❌ Error crítico al cargar el modelo Perch: {e}")
        return None

perch_model = load_perch_model()

# -----------------------------
# 5️⃣ Funciones de audio y embeddings
# -----------------------------
SR = 32000
WINDOW_SIZE = 160000 

def get_embedding(audio_path):
    """Procesa audio y devuelve embedding promedio de 1280 dims"""
    audio, _ = librosa.load(audio_path, sr=SR, mono=True)

    max_samples = SR * 120
    if len(audio) > max_samples:
        audio = audio[:max_samples]

    chunks = (
        [audio] if len(audio) < WINDOW_SIZE
        else [audio[i:i+WINDOW_SIZE] for i in range(0, len(audio)-WINDOW_SIZE+1, WINDOW_SIZE)]
    )

    embeddings = []
    for chunk in chunks:
        if len(chunk) < WINDOW_SIZE:
            chunk = np.pad(chunk, (0, WINDOW_SIZE - len(chunk)))
            
        tensor = tf.convert_to_tensor(chunk[np.newaxis, :], dtype=tf.float32)
        
        # Ejecutar modelo
        outputs = perch_model(tensor)
        
        # Extraer embeddings de 1280 dims
        if isinstance(outputs, dict):
            emb = outputs.get('embedded_feature', None)
        else:
            _, emb = outputs
            
        embeddings.append(np.mean(emb, axis=0))
        
    return np.mean(embeddings, axis=0).reshape(1, -1)

# -----------------------------
# 6️⃣ Interfaz Streamlit
# -----------------------------
uploaded = st.file_uploader("Sube un archivo de audio", type=["mp3", "wav", "m4a"])

if uploaded:
    st.audio(uploaded)
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tmp.write(uploaded.getbuffer())
        audio_path = tmp.name

    if st.button("🔍 Identificar Especie"):
        if perch_model is None:
            st.error("El modelo no está cargado.")
        else:
            with st.spinner("Analizando acústica..."):
                start_time = time.time()
                try:
                    features = get_embedding(audio_path)
                    probs = pipeline.predict_proba(features)
                    conf = np.max(probs)
                    pred = pipeline.predict(features)
                    nombre_cientifico = label_encoder.inverse_transform(pred)[0]

                    st.markdown("---")
                    if conf < 0.25:
                        st.warning(f"⚠️ Confianza baja ({conf:.2%}). Probable: **{nombre_cientifico}**")
                    else:
                        st.success(f"✅ Identificado: **{nombre_cientifico}**")
                        st.metric("Confianza", f"{conf:.2%}")

                    if not dataset.empty:
                        info = dataset[dataset['scientificName'] == nombre_cientifico]
                        if not info.empty:
                            with st.expander("Ver detalles de la especie"):
                                st.write(f"**Nombre común:** {info.iloc[0].get('vernacularName', 'N/A')}")
                                st.write(f"**País:** {info.iloc[0].get('country', 'N/A')}")
                                st.write(f"**Descripción:** {info.iloc[0].get('description', 'Sin descripción')}")

                    st.caption(f"⏱ Tiempo de respuesta: {time.time() - start_time:.2f}s")

                except Exception as e:
                    st.error(f"❌ Error al analizar el audio: {e}")
                finally:
                    if os.path.exists(audio_path):
                        os.remove(audio_path)