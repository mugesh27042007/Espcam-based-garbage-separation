import collections
import io
import os
import sys
import time
import urllib.error
import urllib.request
import numpy as np
import tensorflow as tf
from PIL import Image

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

arg = sys.argv[1] if len(sys.argv) > 1 else "http://192.168.1.57/capture"
ESP_CAPTURE_URL = arg if arg.startswith("http") else f"http://{arg}/capture"
MODEL_PATH = "best_waste_model.keras"
IMG_SIZE = (224, 224)
CLASS_NAMES = ["medical_waste", "non_plastic", "plastic"]
THRESHOLDS = {
    "medical_waste": 0.70,
    "non_plastic": 0.70,
    "plastic": 0.85,
}
WINDOW_SIZE = 5
MIN_VOTES = 3
COOLDOWN_SEC = 4.0

model = tf.keras.models.load_model(MODEL_PATH)
history = collections.deque(maxlen=WINDOW_SIZE)
last_triggered = None
last_trigger_time = 0.0

print(f"Model loaded. Polling {ESP_CAPTURE_URL} (plastic threshold={THRESHOLDS['plastic']}) ...")

while True:
    try:
        req = urllib.request.Request(ESP_CAPTURE_URL, headers={"Connection": "close"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = resp.read()

        img = Image.open(io.BytesIO(data)).convert("RGB")
        arr = np.expand_dims(np.array(img.resize(IMG_SIZE), dtype=np.float32), axis=0)
        probs = model.predict(arr, verbose=0)[0]

        order = np.argsort(probs)[::-1]
        top_idx = int(order[0])
        label = CLASS_NAMES[top_idx]
        conf = float(probs[top_idx])

        if label == "plastic" and conf < THRESHOLDS["plastic"]:
            second_idx = int(order[1])
            fallback_label = CLASS_NAMES[second_idx]
            fallback_conf = float(probs[second_idx])
            if fallback_conf >= THRESHOLDS[fallback_label]:
                effective_label, effective_conf = fallback_label, fallback_conf
                history.append(effective_label)
                status = f"Fallback {effective_label.replace('_', ' ')} ({effective_conf:.2f}; plastic {conf:.2f} < {THRESHOLDS['plastic']:.2f})"
            else:
                history.append("uncertain")
                status = f"Uncertain (plastic {conf:.2f} < {THRESHOLDS['plastic']:.2f}, next {fallback_label.replace('_', ' ')} {fallback_conf:.2f})"
        elif conf < THRESHOLDS[label]:
            history.append("uncertain")
            status = f"Uncertain ({conf:.2f}) - best guess: {label.replace('_', ' ')}"
        else:
            effective_label, effective_conf = label, conf
            history.append(effective_label)
            status = f"It is {label.replace('_', ' ')} ({conf:.2f})"

        counts = collections.Counter(x for x in history if x != "uncertain")
        stable_label, votes = counts.most_common(1)[0] if counts else ("uncertain", 0)

        now = time.time()
        if votes >= MIN_VOTES and (stable_label != last_triggered or now - last_trigger_time > COOLDOWN_SEC):
            print(f"[LOCKED] {stable_label.replace('_', ' ')} ({votes}/{WINDOW_SIZE} votes)")
            last_triggered = stable_label
            last_trigger_time = now
        else:
            print(status)

    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.reason}")
    except urllib.error.URLError as e:
        print(f"URL error: {e.reason}")
    except Exception as e:
        print(f"Error ({type(e).__name__}): {e}")

    time.sleep(1.5)
