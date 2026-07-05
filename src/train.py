import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, callbacks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import pickle
import os
from sklearn.utils.class_weight import compute_class_weight


RANDOM_SEED = 42
NOISE_STD = 0.01
SCALE_JITTER = 0.08
NORMALIZATION_EPSILON = 1e-6

DATA_PATH = "data/landmarks.csv"
MODEL_PATH = "models/sign_model.keras"
ENCODER_PATH = "models/label_encoder.pkl"


def load_data():
    df = pd.read_csv(DATA_PATH)
    
    # Filter out classes with too few samples to avoid train_test_split stratify errors
    class_counts = df['label'].value_counts()
    valid_classes = class_counts[class_counts >= 10].index
    df = df[df['label'].isin(valid_classes)]
    X_orig = df.drop("label", axis=1).values.astype(np.float32)
    y_orig = df["label"].values

    points = X_orig.reshape(-1, 21, 3)
    scales = np.max(np.linalg.norm(points[:, 1:, :], axis=2), axis=1, keepdims=True)
    scales = np.where(scales < NORMALIZATION_EPSILON, 1.0, scales)
    X_orig = (X_orig / scales).astype(np.float32)
    
    # Augment data by faking the opposite hand
    # The columns are [x0, y0, z0, x1, y1, z1, ...]
    # So X-coordinates are at indices 0, 3, 6, ..., 60
    X_flipped = np.copy(X_orig)
    X_flipped[:, 0::3] = X_flipped[:, 0::3] * -1
    
    # Combine original and flipped data
    X = np.concatenate((X_orig, X_flipped), axis=0)
    y = np.concatenate((y_orig, y_orig), axis=0)
    
    return X, y


def augment_landmarks(X):
    """Create extra training samples with small noise and scale jitter."""
    scale = np.random.uniform(1.0 - SCALE_JITTER, 1.0 + SCALE_JITTER, size=(X.shape[0], 1)).astype(np.float32)
    noise = np.random.normal(0.0, NOISE_STD, size=X.shape).astype(np.float32)
    X_aug = X * scale + noise
    X_aug[:, 0::3] = np.clip(X_aug[:, 0::3], -1.0, 1.0)
    X_aug[:, 1::3] = np.clip(X_aug[:, 1::3], -1.0, 1.0)
    X_aug[:, 2::3] = np.clip(X_aug[:, 2::3], -1.0, 1.0)
    return X_aug


def build_model(num_classes):
    model = tf.keras.Sequential([
        layers.Input(shape=(63,)),
        layers.BatchNormalization(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation="softmax")
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def plot_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history.history["accuracy"], label="train")
    ax1.plot(history.history["val_accuracy"], label="val")
    ax1.set_title("Accuracy")
    ax1.legend()
    ax2.plot(history.history["loss"], label="train")
    ax2.plot(history.history["val_loss"], label="val")
    ax2.set_title("Loss")
    ax2.legend()
    plt.tight_layout()
    plt.savefig("models/training_history.png", dpi=150)
    plt.show()


def main():
    os.makedirs("models", exist_ok=True)
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)
    print("Loading data...")
    X, y_raw = load_data()

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    with open(ENCODER_PATH, "wb") as f:
        pickle.dump(le, f)

    print(f"Classes: {list(le.classes_)}")
    print(f"Dataset shape: {X.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    X_train_aug = augment_landmarks(X_train)
    X_train = np.concatenate((X_train, X_train_aug), axis=0)
    y_train = np.concatenate((y_train, y_train), axis=0)

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train,
    )
    class_weight_map = {index: weight for index, weight in enumerate(class_weights)}

    model = build_model(len(le.classes_))
    model.summary()

    cb = [
        callbacks.EarlyStopping(patience=15, restore_best_weights=True, monitor="val_accuracy"),
        callbacks.ReduceLROnPlateau(patience=7, factor=0.5, monitor="val_loss"),
        callbacks.ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor="val_accuracy")
    ]

    print("\nTraining...")
    history = model.fit(
        X_train, y_train,
        epochs=100,
        batch_size=64,
        validation_split=0.15,
        callbacks=cb,
        class_weight=class_weight_map,
        verbose=1
    )

    print("\nEvaluating...")
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {acc:.4f}  |  Test loss: {loss:.4f}")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    plot_history(history)
    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()