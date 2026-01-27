import os
import sys
import time
import tempfile
from pathlib import Path

# --- 1. PARCHE DE COMPATIBILIDAD NUMPY ---
# Debe ejecutarse ANTES de importar TensorFlow o Joblib
import numpy as np
try:
    sys.modules['numpy._core'] = np.core
except AttributeError:
    pass

import streamlit as st
import tensorflow as tf
import pandas as pd
import librosa
import joblib

# --- 2. CONFIGURACIÓN DE RECURSOS (Para 2GB RAM) ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
os.environ['TF_NUM_INTEROP_THREADS'] = '1'
os.environ['TF_NUM_INTRAOP_THREADS'] = '1'

# --- 3. CONFIGURACIÓN DE RUTAS ---
# Como ejecutas desde la raíz: streamlit run src/app.py
BASE_DIR = Path(os.getcwd())
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"
PERCH_MODEL_PATH = BASE_DIR / "perch_model"

PIPELINE_FILE = MODELS_DIR / "perch_logreg_softmax.joblib"
LABEL_ENCODER_FILE = MODELS_DIR / "label_encoder.joblib"
DATASET_PATH = DATA_DIR / "df_final_filtrado.parquet"

# -----------------------------
# 4. CARGA DE MODELOS (Cacheada)
# -----------------------------
@st.cache_resource
def load_classifier():
    pipeline = joblib.load(PIPELINE_FILE)
    label_encoder = joblib.load(LABEL_ENCODER_FILE)
    return pipeline, label_encoder

@st.cache_resource(show_spinner="Cargando Google Perch (1280 dims)...")
def load_perch_model():
    try:
        # Cargamos el modelo descargado y descomprimido en el Build Step
        return tf.saved_model.load(str(PERCH_MODEL_PATH))
    except Exception as e:
        st.error(f"❌ Error al cargar PERCH: {e}")
        return None

# Inicialización
st.set_page_config(page_title="BirdID – PERCH 1280", page_icon="🐦")
st.title("🐦 Identificador de aves por su canto")

pipeline, label_encoder = load_classifier()
perch_model = load_perch_model()

try:
    dataset = pd.read_parquet(DATASET_PATH, engine='pyarrow')
except Exception:
    dataset = pd.DataFrame()

# -----------------------------
# 5. PROCESAMIENTO DE AUDIO
# -----------------------------
SR = 32000
WINDOW_SIZE = 160000

def get_embedding(audio_path):
    audio, _ = librosa.load(audio_path, sr=SR, mono=True)
    
    # Limitar a 2 minutos para no saturar RAM
    if len(audio) > SR * 120:
        audio = audio[:SR * 120]

    chunks = [audio] if len(audio) < WINDOW_SIZE else \
             [audio[i:i+WINDOW_SIZE] for i in range(0, len(audio)-WINDOW_SIZE+1, WINDOW_SIZE)]

    embeddings = []
    for chunk in chunks:
        if len(chunk) < WINDOW_SIZE:
            chunk = np.pad(chunk, (0, WINDOW_SIZE - len(chunk)))

        tensor = tf.convert_to_tensor(chunk[np.newaxis, :], dtype=tf.float32)
        outputs = perch_model(tensor)
        
        # Google Perch suele devolver un dict o una tupla dependiendo de la versión
        if isinstance(outputs, dict):
            emb = outputs.get('embedded_feature', list(outputs.values())[0])
        else:
            emb = outputs[1] if len(outputs) > 1 else outputs[0]

        embeddings.append(np.mean(emb, axis=0))
    
    return np.mean(embeddings, axis=0).reshape(1, -1)

# -----------------------------
# 6. INTERFAZ DE USUARIO
# -----------------------------
uploaded = st.file_uploader("Sube un audio (mp3, wav, m4a)", type=["mp3", "wav", "m4a"])

if uploaded:
    st.audio(uploaded)
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
        tmp.write(uploaded.getbuffer())
        audio_path = tmp.name

    if st.button("🔍 Identificar Especie"):
        if perch_model is None:
            st.error("El modelo no está disponible.")
        else:
            with st.spinner("Analizando acústica..."):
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
                except Exception as e:
                    st.error(f"❌ Error en el análisis: {e}")
                finally:
                    if os.path.exists(audio_path):
                        os.remove(audio_path)