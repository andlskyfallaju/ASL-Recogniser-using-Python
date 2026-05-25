import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow import keras
from tensorflow.keras import layers

DATA_PATH = "data/sequence_data.npz"
MODEL_PATH = "models/sign_sequence_model.keras"
LABELS_PATH = "models/labels.txt"

SEQUENCE_LENGTH = 20
FEATURES_PER_FRAME = 42

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

data = np.load(DATA_PATH, allow_pickle=True)
X = data["X"].astype("float32")
y = data["y"]

if X.ndim != 3 or X.shape[1] != SEQUENCE_LENGTH or X.shape[2] != FEATURES_PER_FRAME:
    raise ValueError(f"Unexpected X shape: {X.shape}")

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

num_classes = len(label_encoder.classes_)
y_cat = keras.utils.to_categorical(y_encoded, num_classes=num_classes)

X_train, X_val, y_train, y_val = train_test_split(
    X, y_cat, test_size=0.2, random_state=42, stratify=y_encoded
)

model = keras.Sequential([
    layers.Input(shape=(SEQUENCE_LENGTH, FEATURES_PER_FRAME)),
    layers.LSTM(128, return_sequences=True),
    layers.Dropout(0.3),
    layers.LSTM(64),
    layers.Dropout(0.3),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=16,
    verbose=1
)

val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
print(f"\nValidation accuracy: {val_acc:.4f}")

os.makedirs("models", exist_ok=True)
model.save(MODEL_PATH)

with open(LABELS_PATH, "w", encoding="utf-8") as f:
    for label in label_encoder.classes_:
        f.write(label + "\n")

print(f"Saved model to {MODEL_PATH}")
print(f"Saved labels to {LABELS_PATH}")