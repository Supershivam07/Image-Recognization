
"""
Train a simple CNN on CIFAR-10, with augmentation.
Saves:
- models/basic_cnn.h5
- outputs/history_basic_cnn.png
- outputs/confusion_matrix_basic_cnn.png
"""
import os, json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf

from utils import CIFAR10_CLASS_NAMES

DATA_CACHE = "data/cifar10.npz"
MODEL_PATH = "models/basic_cnn.h5"
HISTORY_PNG = "outputs/history_basic_cnn.png"
CM_PNG = "outputs/confusion_matrix_basic_cnn.png"
REPORT_CSV = "outputs/classification_report_basic_cnn.csv"

def build_model(input_shape=(32,32,3), num_classes=10):
    from tensorflow.keras import layers, models
    model = models.Sequential([
        layers.Conv2D(32, (3,3), padding="same", activation="relu", input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3,3), activation="relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3,3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3,3), activation="relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Conv2D(128, (3,3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3,3), activation="relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax")
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model

def plot_history(history, out_path):
    hist = history.history
    epochs = range(1, len(hist["loss"])+1)
    plt.figure()
    plt.plot(epochs, hist["loss"], label="train_loss")
    plt.plot(epochs, hist.get("val_loss", []), label="val_loss")
    plt.plot(epochs, hist["accuracy"], label="train_acc")
    plt.plot(epochs, hist.get("val_accuracy", []), label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.legend()
    plt.title("Training History (Basic CNN)")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

def plot_confusion_matrix(cm, class_names, out_path):
    import itertools
    plt.figure(figsize=(6,5))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix (Basic CNN)")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)
    fmt = "d"
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black",
                 fontsize=8)
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

def main():
    # Load data
    if os.path.exists(DATA_CACHE):
        npz = np.load(DATA_CACHE)
        x_train, y_train = npz["x_train"], npz["y_train"]
        x_test, y_test = npz["x_test"], npz["y_test"]
    else:
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
        x_train = x_train.astype("float32")/255.0
        x_test  = x_test.astype("float32")/255.0
        y_train = y_train.reshape(-1); y_test = y_test.reshape(-1)

    # Augmentation
    datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True
    )
    datagen.fit(x_train)

    model = build_model()
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True)
    ]

    history = model.fit(
        datagen.flow(x_train, y_train, batch_size=64),
        epochs=30,
        validation_data=(x_test, y_test),
        callbacks=callbacks,
        verbose=2
    )

    # Save final model as well
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model.save(MODEL_PATH)

    # Plots
    os.makedirs("outputs", exist_ok=True)
    plot_history(history, HISTORY_PNG)

    # Evaluation
    y_pred = model.predict(x_test, batch_size=128, verbose=0)
    y_pred_labels = np.argmax(y_pred, axis=1)

    cm = confusion_matrix(y_test, y_pred_labels)
    plot_confusion_matrix(cm, CIFAR10_CLASS_NAMES, CM_PNG)

    # Classification report to CSV
    report = classification_report(y_test, y_pred_labels, target_names=CIFAR10_CLASS_NAMES, output_dict=True)
    import pandas as pd
    df = pd.DataFrame(report).transpose()
    df.to_csv(REPORT_CSV, index=True)
    print("Saved:", MODEL_PATH, HISTORY_PNG, CM_PNG, REPORT_CSV)

if __name__ == "__main__":
    main()
