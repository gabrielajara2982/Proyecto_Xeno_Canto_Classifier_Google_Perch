import os
import sys
import tempfile
import gc
from pathlib import Path

# ============================================================
# 1. PARCHE NUMPY (ANTES DE TF / JOBLIB)
# ============================================================
import numpy as np
try:
    sys.modules["numpy._core"] = np.core
except Exception:
    pass

# ============================================================
# 2. VARIABLES DE ENTORNO (ANTES DE TF)
# ============================================================
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

# ============================================================
# 3. IMPORTS PESADOS
# ============================================================
import streamlit as st
import tensorflow as tf
import librosa
import joblib
import pandas as pd

librosa.set_audio_backend("soundfile")

# ============================================================
# 4. RUTAS
# ============================================================
BASE_DIR = Path(os.getcwd())

MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"
PERCH_MODEL_PATH = BASE_DIR / "perch_model"

PIPELINE_FILE = MODELS_DIR / "perch_logreg_softmax.joblib"
LABEL_ENCODER_FILE = MODELS_DIR / "label_encoder.joblib"
DATASET_PATH = DATA_DIR / "df_final_filtrado.parquet"

# ============================================================
# 5. CONSTANTES AUDIO
# ============================================================
SR = 32000
WINDOW_SIZE = 160000        # esperado por Perch
MAX_AUDIO_SECONDS = 30      # CRÍTICO en 2 GB

# ============================================================
# 6. ESTADO GLOBAL (LAZY LOADING)
# ============================================================
pipeline = None
label_encoder = None
perch_model = None
dataset = None

# ============================================================
# 7. CARGA DE MODELOS
# ============================================================
@st.cache_resource
def load_classifier():
    return (
        joblib.load(PIPELINE_FILE),
        joblib.load(LABEL_ENCODER_FILE)
    )

def get_classifier():
    global pipeline, label_encoder
    if pipeline is None:
        pipeline, label_encoder = load_classifier()
    return pipeline, label_encoder

def get_perch():
    global perch_model
    if perch_model is None:
        perch_model = tf.saved_model.load(str(PERCH_MODEL_PATH))
    return perch_model

def get_dataset():
    global dataset
    if dataset is None and DATASET_PATH.exists():
        dataset = pd.read_parquet(DATASET_PATH)
    return dataset

# ============================================================
# 8. WARM-UP CONTROLADO (EVITA CRASH EN 1ª INFERENCIA)
# ============================================================
def warmup():
    perch = get_perch()
    dummy = tf.zeros((1, WINDOW_SIZE), dtype=tf.float32)
    _ = perch(dummy)
    del dummy
    gc.collect()

# ============================================================
# 9. EXTRACCIÓN DE EMBEDDINGS (OPTIMIZADA)
# ============================================================
def get_embedding(audio_path: str) -> np.ndarray:
    perch = get_perch()

    audio, _ = librosa.load(
        audio_path,
        sr=SR,
        mono=True,
        offset=0.0,
        duration=MAX_AUDIO_SECONDS,
        dtype=np.float32
    )

    acc = None
    count = 0

    for i in range(0, len(audio), WINDOW_SIZE):
        chunk = audio[i:i + WINDOW_SIZE]
        if len(chunk) < WINDOW_SIZE:
            chunk = np.pad(chunk, (0, WINDOW_SIZE - len(chunk)))

        tensor = tf.convert_to_tensor(
            chunk[np.newaxis, :],
            dtype=tf.float32
        )

        outputs = perch(tensor)

        if isinstance(outputs, dict):
            emb = outputs.get("embedded_feature") or list(outputs.values())[0]
        else:
            emb = outputs[-1]

        emb = np.mean(emb, axis=0)
        emb = emb / (np.linalg.norm(emb) + 1e-8)

        acc = emb if acc is None else acc + emb
        count += 1

        del tensor, outputs, emb

    del audio
    gc.collect()

    return (acc / count).reshape(1, -1)

# ============================================================
# 10. STREAMLIT UI
# ============================================================
st.set_page_config(
    page_title="BirdID – PERCH 1280",
    page_icon="🐦"
)

st.title("🐦 Identificador de aves por su canto")

# Warm-up solo una vez
if "warmed" not in st.session_state:
    with st.spinner("Inicializando modelo..."):
        warmup()
    st.session_state["warmed"] = True

pipeline, label_encoder = get_classifier()

uploaded = st.file_uploader(
    "Sube un audio (mp3, wav, m4a)",
    type=["mp3", "wav", "m4a"]
)

if uploaded:
    st.audio(uploaded)

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=Path(uploaded.name).suffix
    ) as tmp:
        tmp.write(uploaded.getbuffer())
        audio_path = tmp.name

    if st.button("🔍 Identificar Especie"):
        with st.spinner("Analizando acústica..."):
            try:
                features = get_embedding(audio_path)

                probs = pipeline.predict_proba(features)
                conf = float(np.max(probs))
                pred = pipeline.predict(features)

                nombre_cientifico = label_encoder.inverse_transform(pred)[0]

                st.markdown("---")

                if conf < 0.25:
                    st.warning(
                        f"⚠️ Confianza baja ({conf:.2%}). "
                        f"Probable: **{nombre_cientifico}**"
                    )
                else:
                    st.success(f"✅ Identificado: **{nombre_cientifico}**")
                    st.metric("Confianza", f"{conf:.2%}")

                data = get_dataset()
                if data is not None and not data.empty:
                    info = data[data["scientificName"] == nombre_cientifico]
                    if not info.empty:
                        with st.expander("Ver detalles de la especie"):
                            st.write(
                                f"**Nombre común:** "
                                f"{info.iloc[0].get('vernacularName', 'N/A')}"
                            )
                            st.write(
                                f"**País:** "
                                f"{info.iloc[0].get('country', 'N/A')}"
                            )

            except Exception as e:
                st.error(f"❌ Error en el análisis: {e}")

            finally:
                if os.path.exists(audio_path):
                    os.remove(audio_path)
                gc.collect()
