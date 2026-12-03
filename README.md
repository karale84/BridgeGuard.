# BridgeGuard — Flask + Render deployment bundle

This project connects the uploaded BridgeGuard HTML/CSS/JS frontend to the EfficientNetV2S model in your notebook. It uses Flask (not FastAPI). The same Render web service serves the page and the `/predict` endpoint, so no separate frontend/backend URL or CORS setup is required.

## 1. Included trained model

Your uploaded `bridge_crack_model.keras` and `class_names.json` are already placed in the `models/` folder in this bundle. The class order is `Negative`, then `Positive`; do not reorder it.

The model in your notebook is EfficientNetV2S with 224×224 RGB images. The backend uses the same EfficientNetV2 `preprocess_input` function and loads with `compile=False`, so the training-only custom loss is not required at inference.

## 2. Compression advice

- ZIP is lossless: it does not alter model weights or predictions. It may not shrink a neural-network file much.
- For this app, upload the extracted `.keras` model, not the ZIP.
- Do not delete your original `.keras` or `.h5` file.
- Float16 TFLite is a separate lossy/precision-reduced conversion. It can slightly change predictions and this backend does not use TFLite.
- The Colab export code saves `.keras` and `.h5`, zips both, and compares predictions after reloading the `.keras` model.

## 3. Local test (optional)

From this folder, install dependencies and run:

```bash
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:10000. The `/health` endpoint reports whether the model loaded.

## 4. Deploy to Render

1. This bundle already contains `models/bridge_crack_model.keras` and `models/class_names.json`.
2. The model file is 145.14 MB, which exceeds GitHub's normal 100 MB per-file limit. For a normal GitHub deployment, use the external model-hosting method in section 5 and remove the large model file from the Git repository (keep `class_names.json`).
3. Push the project folder contents to a GitHub repository.
4. In Render choose **New → Web Service**, connect that repository.
5. Set:
   - Runtime: Python 3
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn app:app --workers 1 --threads 2 --timeout 180`
   - Health check path: `/health`
5. Deploy. Open the Render URL; the frontend and API are on the same domain.

The included `render.yaml` has these settings as a Blueprint alternative. Render's free service can spin down after inactivity, and the first request after sleeping can take a while. TensorFlow model loading also needs sufficient RAM; if the instance runs out of memory, use a suitable paid instance or a smaller validated model.

## 5. If the model is too large for GitHub

Do not try to push a file over GitHub's normal 100 MB per-file limit. Host the model archive on a service that provides a direct HTTPS download URL (for example, a public Hugging Face file URL), then set Render environment variable `MODEL_URL` to that direct URL. The backend downloads and extracts the first `.keras`/`.h5` model at startup. Keep `class_names.json` in `models/` in the repository. Do not use a sharing-page URL that requires login or a browser confirmation.

## 6. API contract

`POST /predict` with `multipart/form-data`, field name `image`.

Example successful response:

```json
{
  "prediction": "Positive",
  "display_label": "Crack detected",
  "confidence": 98.72,
  "class_probabilities": {
    "Negative": 1.28,
    "Positive": 98.72
  }
}
```

`GET /health` returns model readiness. A missing model causes `/health` to return HTTP 503 and `/predict` to return a clear error.

## Important model-label note

Your notebook discovers labels from folder names and sorts them alphabetically. The generated `class_names.json` preserves the exact order used by training. Do not manually reorder it. The display mapping treats `Positive` as crack and `Negative` as no crack; confirm that your dataset's Positive folder truly contains cracked images.

## Safety note

This is a prototype image classifier, not a certified structural inspection system. Do not use its result as the sole basis for bridge safety decisions.
