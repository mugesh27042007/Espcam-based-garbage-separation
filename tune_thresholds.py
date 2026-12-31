import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, precision_recall_fscore_support

DATA_DIR = "dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

val_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATA_DIR}/val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False,
)
class_names = val_ds.class_names
model = tf.keras.models.load_model("best_waste_model.keras")

y_true = np.concatenate([y.numpy() for _, y in val_ds], axis=0)
y_prob = model.predict(val_ds, verbose=0)

plastic_idx = class_names.index("plastic")
print("Sweeping minimum probability threshold for 'plastic' (fallback to next-best class):")
for t in [0.50, 0.65, 0.75, 0.85, 0.90, 0.95]:
    preds = np.argmax(y_prob, axis=1).copy()
    mask_plastic = preds == plastic_idx
    preds[mask_plastic & (y_prob[:, plastic_idx] < t)] = np.argsort(y_prob[mask_plastic & (y_prob[:, plastic_idx] < t)], axis=1)[:, -2]
    p, r, f1, _ = precision_recall_fscore_support(y_true, preds, average=None, labels=[0, 1, 2])
    acc = np.mean(preds == y_true)
    print(f"t={t:.2f} | acc={acc:.4f} | plastic P={p[plastic_idx]:.4f} R={r[plastic_idx]:.4f} F1={f1[plastic_idx]:.4f}")
