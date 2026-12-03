import json
import os
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

app = Flask(__name__, static_folder=str(STATIC_DIR))
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit

MODEL_FILE = Path(os.environ.get("MODEL_PATH", str(MODEL_DIR / "bridge_crack_model.keras")))
CLASS_FILE = Path(os.environ.get("CLASS_NAMES_PATH", str(MODEL_DIR / "class_names.json")))
MODEL_URL = os.environ.get("MODEL_URL", "").strip()

model = None
class_names = []

def fetch_model_if_needed():
    """Optional: download a model or ZIP archive from a direct HTTPS URL."""
    global MODEL_FILE
    if MODEL_FILE.exists() or not MODEL_URL:
        return
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    suffix = ".zip" if MODEL_URL.lower().split("?")[0].endswith(".zip") else MODEL_FILE.suffix
    downloaded = MODEL_FILE.with_suffix(MODEL_FILE.suffix + ".download")
    urlretrieve(MODEL_URL, downloaded)
    if suffix == ".zip":
        with zipfile.ZipFile(downloaded) as archive:
            candidates = [n for n in archive.namelist()
                          if n.lower().endswith((".keras", ".h5", ".hdf5"))]
            if not candidates:
                raise RuntimeError("The model ZIP does not contain a .keras or .h5 file.")
            # Extract only the first Keras model, avoiding arbitrary paths.
            chosen = candidates[0]
            target = MODEL_FILE
            with archive.open(chosen) as src, open(target, "wb") as dst:
                dst.write(src.read())
        downloaded.unlink(missing_ok=True)
    else:
        downloaded.replace(MODEL_FILE)

def load_artifacts():
    global model, class_names
    fetch_model_if_needed()
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_FILE}. Add models/bridge_crack_model.keras "
            "or configure MODEL_URL with a direct model/ZIP download URL."
        )
    if not CLASS_FILE.exists():
        raise FileNotFoundError(
            f"Class labels not found: {CLASS_FILE}. Add models/class_names.json."
        )
    with open(CLASS_FILE, "r", encoding="utf-8") as f:
        class_names = json.load(f)
    # compile=False avoids needing the training-only custom smoothed_loss function.
    model = tf.keras.models.load_model(MODEL_FILE, compile=False)
    if len(class_names) != int(model.output_shape[-1]):
        raise RuntimeError(
            f"Label count ({len(class_names)}) does not match model outputs "
            f"({model.output_shape[-1]}). Use the class_names.json generated during training."
        )

try:
    load_artifacts()
    print(f"Loaded model: {MODEL_FILE}; labels: {class_names}")
except Exception as exc:
    print(f"MODEL LOAD ERROR: {exc}")

@app.get("/")
def home():
    return send_from_directory(STATIC_DIR, "index.html")

@app.get("/health")
def health():
    return jsonify({
        "status": "ok" if model is not None else "model_not_loaded",
        "model_loaded": model is not None,
        "message": "Model ready" if model is not None else "Model files are missing or failed to load."
    }), (200 if model is not None else 503)

@app.post("/predict")
def predict():
    if model is None:
        return jsonify({"error": "The AI model is not loaded. Check Render logs and model files."}), 503
    if "image" not in request.files:
        return jsonify({"error": "No image was uploaded. Use the form field name 'image'."}), 400

    uploaded = request.files["image"]
    if not uploaded.filename:
        return jsonify({"error": "Please select an image."}), 400

    try:
        image = Image.open(uploaded.stream).convert("RGB").resize((224, 224))
        array = np.asarray(image, dtype=np.float32)
        batch = np.expand_dims(array, axis=0)
        # Match the notebook's EfficientNetV2S preprocessing.
        batch = preprocess_input(batch)
        probabilities = model.predict(batch, verbose=0)[0]
        predicted_index = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_index]) * 100.0
        predicted_class = str(class_names[predicted_index])

        normalized = predicted_class.strip().lower()
        if normalized in {"positive", "crack", "cracked", "defective", "defect"}:
            display_label = "Crack detected"
        elif normalized in {"negative", "no crack", "non-crack", "non_crack", "not defective"}:
            display_label = "No crack detected"
        else:
            display_label = predicted_class

        return jsonify({
            "prediction": predicted_class,
            "display_label": display_label,
            "confidence": round(confidence, 2),
            "class_probabilities": {
                str(name): round(float(prob) * 100.0, 2)
                for name, prob in zip(class_names, probabilities)
            }
        })
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "The uploaded file is not a valid supported image."}), 400
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"error": f"Prediction failed: {str(exc)}"}), 500

@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Image exceeds the 10 MB upload limit."}), 413

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "10000")))
