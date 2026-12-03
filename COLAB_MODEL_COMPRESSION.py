# RUN THIS IN THE SAME COLAB NOTEBOOK AFTER TRAINING.
# It saves the model in Keras and H5 formats, writes the exact class order,
# creates lossless ZIP archives, and verifies that the saved model predicts
# the same values as the in-memory model on a sample batch.

import os, json, zipfile, hashlib
from pathlib import Path
import numpy as np
import tensorflow as tf
from google.colab import files

OUT = Path("/content/bridgeguard_export")
OUT.mkdir(exist_ok=True)

# The original training notebook defines `model` and `CLASS_NAMES`.
assert "model" in globals(), "Run the training cells first so `model` exists."
assert "CLASS_NAMES" in globals(), "Run the dataset setup cells first so CLASS_NAMES exists."

keras_path = OUT / "bridge_crack_model.keras"
h5_path = OUT / "bridge_crack_model.h5"
labels_path = OUT / "class_names.json"

# Save both formats. This does not retrain or alter model weights.
model.save(keras_path)
model.save(h5_path)
with open(labels_path, "w", encoding="utf-8") as f:
    json.dump([str(x) for x in CLASS_NAMES], f, indent=2)

# Lossless ZIP: exact original bytes can be recovered by extracting.
for source in [keras_path, h5_path]:
    zip_path = OUT / (source.name + ".zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=9) as z:
        z.write(source, arcname=source.name)

# Verify Keras save/reload predictions on a real batch if test_cls_ds exists.
reloaded = tf.keras.models.load_model(keras_path, compile=False)
if "test_cls_ds" in globals():
    sample_images, _ = next(iter(test_cls_ds.take(1)))
    original_pred = model.predict(sample_images, verbose=0)
    saved_pred = reloaded.predict(sample_images, verbose=0)
    max_diff = float(np.max(np.abs(original_pred - saved_pred)))
    print("Maximum absolute prediction difference:", max_diff)
    print("Save/reload check:", "PASS" if np.allclose(original_pred, saved_pred, atol=1e-6) else "CHECK")
else:
    print("No test_cls_ds found; model was saved and reloaded, but sample comparison was skipped.")

def size_mb(p):
    return os.path.getsize(p) / (1024 * 1024)

print("\nExport files:")
for p in sorted(OUT.iterdir()):
    print(f"{p.name:36s} {size_mb(p):8.2f} MB")

print("\nRecommended Render files:")
print("bridge_crack_model.keras")
print("class_names.json")

# Download the Keras model + exact class mapping for the deployment project.
files.download(str(keras_path))
files.download(str(labels_path))

# Optional: download the compressed archive instead if it is smaller.
files.download(str(OUT / "bridge_crack_model.keras.zip"))
