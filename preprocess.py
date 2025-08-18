
"""
Preprocess CIFAR-10 and cache to data/cifar10.npz
"""
import os
import numpy as np
import tensorflow as tf

from utils import CIFAR10_CLASS_NAMES

def load_and_preprocess():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    # Normalize to [0,1]
    x_train = x_train.astype("float32") / 255.0
    x_test  = x_test.astype("float32")  / 255.0
    y_train = y_train.reshape(-1)
    y_test  = y_test.reshape(-1)
    return (x_train, y_train), (x_test, y_test)

def save_npz(out_path="data/cifar10.npz"):
    (x_train, y_train), (x_test, y_test) = load_and_preprocess()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path,
                        x_train=x_train, y_train=y_train,
                        x_test=x_test, y_test=y_test)
    print(f"Saved preprocessed CIFAR-10 to: {out_path}")
    print("Class names:", CIFAR10_CLASS_NAMES)

if __name__ == "__main__":
    save_npz()
