
"""
Transfer learning with MobileNetV2 for CIFAR-10.
Saves:
- models/mobilenetv2_cifar10.h5
- outputs/history_mobilenetv2.png
- outputs/confusion_matrix_mobilenetv2.png
"""
import os, numpy as np, matplotlib.pyplot as plt, tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from utils import CIFAR10_CLASS_NAMES

MODEL_PATH = "models/mobilenetv2_cifar10.h5"
HISTORY_PNG = "outputs/history_mobilenetv2.png"
CM_PNG = "outputs/confusion_matrix_mobilenetv2.png"
REPORT_CSV = "outputs/classification_report_mobilenetv2.csv"

IMG_SIZE = 224

def make_datasets(batch_size=64, shuffle_buffer=10000):
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    x_train = x_train.astype("float32")/255.0
    x_test  = x_test.astype("float32")/255.0
    y_train = y_train.reshape(-1)
    y_test  = y_test.reshape(-1)

    def preprocess(img, label):
        img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
        return img, label

    aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.1),
    ])

    ds_train = tf.data.Dataset.from_tensor_slices((x_train, y_train)).shuffle(shuffle_buffer).map(preprocess).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    ds_train = ds_train.map(lambda x,y: (aug(x, training=True), y))
    ds_test  = tf.data.Dataset.from_tensor_slices((x_test, y_test)).map(preprocess).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds_train, ds_test, (x_test, y_test)

def build_model(num_classes=10):
    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    base.trainable = False
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model, base

def plot_history(history, out_path, title):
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
    plt.title(title)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

def plot_confusion_matrix(cm, class_names, out_path):
    import itertools
    import numpy as np
    plt.figure(figsize=(6,5))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix (MobileNetV2)")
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
    ds_train, ds_test, (x_test, y_test) = make_datasets()
    model, base = build_model()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True)
    ]

    # Warmup with frozen base
    history = model.fit(ds_train, validation_data=ds_test, epochs=10, verbose=2, callbacks=callbacks)
    plot_history(history, HISTORY_PNG, "Transfer Learning (Frozen Base)")

    # Fine-tune top layers
    base.trainable = True
    # Set fine-tuning at a lower LR
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    history_ft = model.fit(ds_train, validation_data=ds_test, epochs=10, verbose=2, callbacks=callbacks)
    plot_history(history_ft, "outputs/history_mobilenetv2_finetune.png", "Transfer Learning (Fine-tune)")

    # Final evaluation
    y_pred = model.predict(x_test, batch_size=128, verbose=0)
    y_pred_labels = np.argmax(y_pred, axis=1)
    cm = confusion_matrix(y_test, y_pred_labels)
    plot_confusion_matrix(cm, CIFAR10_CLASS_NAMES, CM_PNG)

    from sklearn.metrics import classification_report
    import pandas as pd
    report = classification_report(y_test, y_pred_labels, target_names=CIFAR10_CLASS_NAMES, output_dict=True)
    df = pd.DataFrame(report).transpose()
    df.to_csv(REPORT_CSV, index=True)

    model.save(MODEL_PATH)
    print("Saved:", MODEL_PATH)

if __name__ == "__main__":
    main()
