import streamlit as st
import os
import tempfile
import time
import numpy as np
import librosa
import joblib
import tensorflow as tf
import tensorflow_hub as hub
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
    "Modelo **Google Perch 1280 dims** con clasificador entrenado (`.joblib`). Fuente: XenoCanto"
)

# -----------------------------
# 2️⃣ Rutas relativas (base repo)
# -----------------------------
# Al estar en src/app.py, subimos un nivel para encontrar models/ y data/
BASE_DIR = Path(__file__).resolve().parent.parent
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

# Dataset opcional
try:
    dataset = pd.read_parquet(DATASET_PATH, engine='fastparquet')
except Exception:
    dataset = pd.DataFrame()

# -----------------------------
# 4️⃣ Cargar modelo PERCH (URL Corregida 2026)
# -----------------------------
@st.cache_resource(show_spinner=True)
def load_perch_model():
    # URL oficial de la versión 4 que garantiza 1280 dimensiones
    # Se usa la URL canónica que TensorFlow Hub resuelve correctamente
    url = "https://tfhub.dev"
    return hub.load(url)

try:
    perch_model = load_perch_model()
except Exception as e:
    st.error(f"❌ Error al cargar modelo Perch: {e}")
    st.info("Intentando URL alternativa de Kaggle...")
    # URL de respaldo en caso de problemas con el redireccionamiento de tfhub
    url_backup = "https://www.kaggle.com"
    perch_model = hub.load(url_backup)

# -----------------------------
# 5️⃣ Funciones de audio y embeddings
# -----------------------------
SR = 32000
WINDOW_SIZE = 160000  # 5 segundos a 32kHz

def get_embedding(audio_path):
    """Procesa audio y devuelve embedding promedio de 1280 dims"""
    # Cargar audio a la frecuencia que requiere Perch
    audio, _ = librosa.load(audio_path, sr=SR, mono=True)

    # Limitar audio a 2 minutos para no agotar la RAM en Render
    max_samples = SR * 120
    if len(audio) > max_samples:
        audio = audio[:max_samples]

    # Crear ventanas de 5 segundos
    chunks = (
        [audio] if len(audio) < WINDOW_SIZE
        else [audio[i:i+WINDOW_SIZE] for i in range(0, len(audio)-WINDOW_SIZE+1, WINDOW_SIZE)]
    )

    embeddings = []
    for chunk in chunks:
        # Asegurar que el chunk tenga exactamente WINDOW_SIZE
        if len(chunk) < WINDOW_SIZE:
            chunk = np.pad(chunk, (0, WINDOW_SIZE - len(chunk)))
            
        tensor = tf.convert_to_tensor(chunk[np.newaxis, :], dtype=tf.float32)
        
        # El modelo Perch devuelve un diccionario en sus versiones recientes
        outputs = perch_model(tensor)
        
        # Extraer el embedding de 1280 dimensiones
        if isinstance(outputs, dict):
            # En la v4 la clave suele ser 'head' o el segundo elemento de la lista
            emb = outputs.get('embedded_feature', None)
            if emb is None:
                # Si es un modelo de múltiples salidas, el embedding suele estar en el índice 1
                _, emb = perch_model.signatures['serving_default'](tensor)
        else:
            # Comportamiento estándar de TF Hub
            _, emb = outputs
            
        embeddings.append(np.mean(emb, axis=0))
        
        # Limpieza manual de memoria
        del tensor, outputs

    return np.mean(embeddings, axis=0).reshape(1, -1)

# -----------------------------
# 6️⃣ Interfaz Streamlit
# -----------------------------
uploaded = st.file_uploader("Sube un archivo MP3", type=["mp3"])

if uploaded:
    st.audio(uploaded, format="audio/mp3")
    
    # Usar el buffer de Streamlit directamente
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tmp.write(uploaded.getbuffer())
        audio_path = tmp.name

    if st.button("🔍 Identificar Especie"):
        with st.spinner("Generando embedding de 1280 dimensiones y clasificando..."):
            start_time = time.time()
            try:
                # 1. Obtener los 1280 números
                features = get_embedding(audio_path)
                
                # 2. Clasificar con tu modelo .joblib
                probs = pipeline.predict_proba(features)
                conf = np.max(probs)
                pred = pipeline.predict(features)
                nombre_cientifico = label_encoder.inverse_transform(pred)[0]

                # 3. Mostrar resultados
                st.markdown("---")
                if conf < 0.25:
                    st.warning(f"⚠️ Confianza baja ({conf:.2%}). Resultado probable: **{nombre_cientifico}**")
                else:
                    st.success(f"✅ Especie identificada: **{nombre_cientifico}**")
                    st.metric("Nivel de Confianza", f"{conf:.2%}")

                # 4. Info extra del dataset si existe
                if not dataset.empty:
                    info = dataset[dataset['scientificName'] == nombre_cientifico]
                    if not info.empty:
                        with st.expander("Ver detalles de la especie"):
                            st.write(f"**Nombre común:** {info.iloc[0]['vernacularName']}")
                            st.write(f"**País:** {info.iloc[0]['country']}")
                            st.write(f"**Descripción:** {info.iloc[0]['description']}")

                st.caption(f"⏱ Tiempo de análisis: {time.time() - start_time:.2f}s")

            except Exception as e:
                st.error(f"❌ Error al analizar el audio: {e}")
            finally:
                # Limpiar archivo temporal
                if os.path.exists(audio_path):
                    os.remove(audio_path)
