import streamlit as st
import numpy as np
import librosa
import joblib
import tempfile
import time
import os
import pandas as pd
import google.generativeai as genai

# -----------------------------
# CONFIGURACIÓN DE PÁGINA
# -----------------------------
st.set_page_config(page_title="BirdID – MP3", layout="centered")
st.title("🐦 Identificador del canto de aves – desde audio MP3")

# Google API Key en Render Environment Variables
genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

# -----------------------------
# CONSTANTES
# -----------------------------
#EMBED_MODEL = "models/audio-embedding-001" version antigua
EMBED_MODEL = "models/embedding-001"
SR = 32000
WINDOW_SIZE = 160000  # 5 segundos



# -----------------------------
# BASE DIR DEL PROYECTO
# -----------------------------
# Esto asegura que las rutas funcionen tanto local como en Render
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

# -----------------------------
# CARGA DE MODELOS Y DATASET
# -----------------------------
pipeline_path = os.path.join(BASE_DIR, "models", "perch_logreg_softmax.joblib")
label_encoder_path = os.path.join(BASE_DIR, "models", "label_encoder.joblib")

pipeline = joblib.load(pipeline_path)
label_encoder = joblib.load(label_encoder_path)

dataset_path = os.path.join(BASE_DIR, "data", "processed", "df_final_filtrado.parquet")
try:
    dataset = pd.read_parquet(dataset_path, engine='fastparquet')
except FileNotFoundError:
    st.error(f"❌ No se encontró el dataset en {dataset_path}")
    dataset = pd.DataFrame()

# -----------------------------
# FUNCIONES
# -----------------------------
def mp3_to_embedding(audio_path):
    """Convierte un archivo MP3 en un embedding de audio usando Google Generative AI."""
    audio, _ = librosa.load(audio_path, sr=SR, mono=True)
    
    # Padding si el audio es más corto que el tamaño de ventana
    if len(audio) < WINDOW_SIZE:
        audio = np.pad(audio, (0, WINDOW_SIZE - len(audio)))
    
    # Crear chunks
    chunks = [audio[i:i + WINDOW_SIZE] for i in range(0, len(audio) - WINDOW_SIZE + 1, WINDOW_SIZE)]
    if not chunks:  # Audio muy corto
        chunks = [audio]

    embeddings = []
    for chunk in chunks:
        response = genai.embed_content(
            model=EMBED_MODEL,
            content={"mime_type": "audio/wav", "data": chunk.astype(np.float32).tobytes()}
        )
        embeddings.append(response["embedding"])

    return np.mean(embeddings, axis=0).reshape(1, -1)

# -----------------------------
# INTERFAZ STREAMLIT
# -----------------------------
uploaded = st.file_uploader("Sube un archivo MP3", type=["mp3"])

if uploaded is not None:
    st.audio(uploaded, format="audio/mp3")
    audio_path = None

    try:
        # Guardar temporalmente el archivo subido
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
            tmp.write(uploaded.read())
            audio_path = tmp.name

        if st.button("Predict"):
            with st.spinner("Analizando audio..."):
                start = time.time()
                features = mp3_to_embedding(audio_path)

                probs = pipeline.predict_proba(features)
                conf = np.max(probs)
                pred = pipeline.predict(features)
                scientific_name = label_encoder.inverse_transform(pred)[0]

                if conf < 0.40:
                    st.warning(f"❓ No identificable (confianza {conf:.2%})")
                else:
                    st.success(f"🐦 Especie científica: {scientific_name} (confianza {conf:.2%})")

                    if not dataset.empty:
                        info = dataset[dataset['scientificName'] == scientific_name]
                        if not info.empty:
                            st.write(f"**Nombre común:** {info.iloc[0]['vernacularName']}")
                            st.write(f"**País:** {info.iloc[0]['country']}")
                            st.write(f"**Descripción:** {info.iloc[0]['description']}")
                        else:
                            st.info("⚠️ Información adicional no disponible en el dataset.")

                st.caption(f"⏱ Tiempo de análisis: {time.time() - start:.2f}s")

    except Exception as e:
        st.error(f"❌ Error: {e}")

    finally:
        # Asegurar que se borre el archivo temporal
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)
