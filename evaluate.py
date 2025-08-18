
"""
Evaluate a saved model (.h5) on CIFAR-10 test set and save metrics & confusion matrix.
"""
import os, argparse, numpy as np, matplotlib.pyplot as plt, tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from utils import CIFAR10_CLASS_NAMES

def plot_confusion_matrix(cm, class_names, out_path, title="Confusion Matrix"):
    import itertools
    plt.figure(figsize=(6,5))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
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

def main(model_path, prefix="model"):
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    x_test = x_test.astype("float32")/255.0
    y_test = y_test.reshape(-1)

    model = tf.keras.models.load_model(model_path)

    # Check input size to decide resize
    input_shape = model.input_shape[1:3]
    if input_shape != (32,32):
        import tensorflow as tf
        x_eval = tf.image.resize(x_test, input_shape)
        x_eval = x_eval.numpy()
    else:
        x_eval = x_test

    y_pred = model.predict(x_eval, batch_size=128, verbose=0)
    y_pred_labels = np.argmax(y_pred, axis=1)

    cm = confusion_matrix(y_test, y_pred_labels)
    os.makedirs("outputs", exist_ok=True)
    plot_confusion_matrix(cm, CIFAR10_CLASS_NAMES, f"outputs/confusion_matrix_{prefix}.png", title=f"Confusion Matrix ({prefix})")

    from sklearn.metrics import classification_report
    import pandas as pd
    report = classification_report(y_test, y_pred_labels, target_names=CIFAR10_CLASS_NAMES, output_dict=True)
    df = pd.DataFrame(report).transpose()
    df.to_csv(f"outputs/classification_report_{prefix}.csv", index=True)

    test_acc = (y_pred_labels == y_test).mean()
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Saved confusion matrix and report with prefix '{prefix}' in outputs/.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to saved .h5 model")
    parser.add_argument("--prefix", type=str, default="model")
    args = parser.parse_args()
    main(args.model, args.prefix)
