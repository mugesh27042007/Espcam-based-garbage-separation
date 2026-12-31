import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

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
y_pred = np.argmax(y_prob, axis=1)

print("Class order:", class_names)
print("\nConfusion Matrix (rows=actual, cols=predicted):")
print(confusion_matrix(y_true, y_pred))
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
