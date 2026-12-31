import sys
import numpy as np
import tensorflow as tf
from PIL import Image

model = tf.keras.models.load_model("best_waste_model.keras")
classes = ["medical_waste", "non_plastic", "plastic"]

img = Image.open(sys.argv[1]).convert("RGB").resize((224, 224))
arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)

probs = model.predict(arr, verbose=0)[0]
idx = int(np.argmax(probs))
label, conf = classes[idx], float(probs[idx])

print(f"It is plastic ({conf:.2f})" if label == "plastic" else f"It is {label.replace('_', ' ')} ({conf:.2f})")
