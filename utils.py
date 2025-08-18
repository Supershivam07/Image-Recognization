
import numpy as np

CIFAR10_CLASS_NAMES = [
    "airplane","automobile","bird","cat","deer",
    "dog","frog","horse","ship","truck"
]

def one_hot(y, num_classes=10):
    y = y.reshape(-1)
    o = np.zeros((y.size, num_classes), dtype=np.float32)
    o[np.arange(y.size), y] = 1.0
    return o
