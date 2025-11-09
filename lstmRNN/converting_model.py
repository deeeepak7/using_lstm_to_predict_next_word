import json, h5py
from tensorflow.keras.models import model_from_json

h5_path = "next_word_lstm.h5"
new_path = "next_word_lstm_fixed.keras"

# Step 1 — Read model config safely
with h5py.File(h5_path, "r") as f:
    model_config = f.attrs["model_config"]
    if isinstance(model_config, bytes):
        model_json = model_config.decode()
    else:
        model_json = model_config  # already a string

# Step 2 — Convert JSON to dict and clean legacy fields
config = json.loads(model_json)

def clean(obj):
    if isinstance(obj, dict):
        obj.pop("batch_shape", None)
        for v in obj.values():
            clean(v)
    elif isinstance(obj, list):
        for v in obj:
            clean(v)

clean(config)

# Step 3 — Rebuild model and load weights
model = model_from_json(json.dumps(config))
model.load_weights(h5_path)

# Step 4 — Save in new format (no legacy fields)
model.save(new_path, include_optimizer=False)
print(f"✅ Fixed model saved successfully as {new_path}")

