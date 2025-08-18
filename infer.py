
"""
Run single-image inference with a saved model.
Usage:
  python src/infer.py --model models/basic_cnn.h5 --image path/to/img.jpg
"""
import argparse, numpy as np, cv2, tensorflow as tf
from utils import CIFAR10_CLASS_NAMES

def load_and_prepare_image(path, target_size):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image at {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img = img.astype("float32")/255.0
    return img

def main(model_path, image_path):
    model = tf.keras.models.load_model(model_path)
    input_shape = model.input_shape[1:3]
    img = load_and_prepare_image(image_path, input_shape)
    x = np.expand_dims(img, axis=0)
    preds = model.predict(x, verbose=0)[0]
    top_idx = int(np.argmax(preds))
    print(f"Predicted: {CIFAR10_CLASS_NAMES[top_idx]} (class {top_idx})  prob={preds[top_idx]:.3f}")
    print("Full probs:", preds)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    args = ap.parse_args()
    main(args.model, args.image)
