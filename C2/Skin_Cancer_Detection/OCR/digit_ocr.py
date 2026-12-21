"""
Digit OCR (0-9) using a neural network written from scratch (numpy only).

Needs:    pip install numpy pandas pillow
Data:     MNIST CSV files, kept next to this script
              mnist_train.csv
              mnist_test.csv

Train:    python digit_ocr.py train
          (or: python digit_ocr.py train path/to/train.csv path/to/test.csv)
Predict:  python digit_ocr.py predict my_digit.png
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image  # used only to open image files

HERE = Path(__file__).resolve().parent
CLASSES = "0123456789"
N_CLASSES = len(CLASSES)
MODEL_FILE = HERE / "digit_model.npz"
TRAIN_CSV = HERE / "mnist_train.csv"
TEST_CSV = HERE / "mnist_test.csv"


# ---------------- data ----------------

def load_mnist(path, per_class=None):
    """Read an MNIST CSV (header row, then label + 784 pixels), optionally keeping at most `per_class` per digit."""
    data = pd.read_csv(path).to_numpy()
    y = data[:, 0].astype(int)
    X = data[:, 1:].astype(np.float32) / 255.0

    if per_class is not None:
        keep = np.concatenate([np.where(y == c)[0][:per_class] for c in range(N_CLASSES)])
        X, y = X[keep], y[keep]
    return X, y


def one_hot(y, classes):
    result = np.zeros((len(y), classes), dtype=np.float32)
    result[np.arange(len(y)), y] = 1
    return result


def split_data(X, y, val_fraction=0.1):
    """Shuffle, then keep a small part aside for validation."""
    order = np.random.permutation(len(X))
    n_val = int(len(X) * val_fraction)
    val, train = order[:n_val], order[n_val:]
    return X[train], y[train], X[val], y[val]


# ---------------- neural network ----------------

def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(np.float32)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)   # avoids overflow
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(probs, targets):
    return -np.mean(np.sum(targets * np.log(probs + 1e-9), axis=1))


def create_network(sizes):
    """sizes = [inputs, hidden1, hidden2, ..., outputs]"""
    weights, biases = [], []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        w = np.random.randn(n_in, n_out) * np.sqrt(2 / n_in)   # He initialisation
        weights.append(w.astype(np.float32))
        biases.append(np.zeros(n_out, dtype=np.float32))
    return weights, biases


def forward(X, weights, biases):
    """Return the output of every layer (needed for backpropagation)."""
    activations = [X]
    sums = []
    for i in range(len(weights)):
        z = activations[i] @ weights[i] + biases[i]
        sums.append(z)
        is_last = i == len(weights) - 1
        activations.append(softmax(z) if is_last else relu(z))
    return activations, sums


def backward(activations, sums, targets, weights):
    """Backpropagation: find how much each weight and bias caused the error."""
    n = len(targets)
    grad_w = [None] * len(weights)
    grad_b = [None] * len(weights)

    error = (activations[-1] - targets) / n     # softmax + cross entropy
    for i in reversed(range(len(weights))):
        grad_w[i] = activations[i].T @ error
        grad_b[i] = error.sum(axis=0)
        if i > 0:
            error = (error @ weights[i].T) * relu_derivative(sums[i - 1])

    return grad_w, grad_b


def predict_probs(X, weights, biases):
    activations, _ = forward(X, weights, biases)
    return activations[-1]


def accuracy(X, y, weights, biases):
    predictions = predict_probs(X, weights, biases).argmax(axis=1)
    return np.mean(predictions == y)


def train(X, y, X_val, y_val, epochs=25, batch_size=128,
          learning_rate=0.1, momentum=0.9, l2=1e-4):
    weights, biases = create_network([784, 256, 128, N_CLASSES])
    speed_w = [np.zeros_like(w) for w in weights]
    speed_b = [np.zeros_like(b) for b in biases]
    targets = one_hot(y, N_CLASSES)

    for epoch in range(epochs):
        order = np.random.permutation(len(X))
        total_loss = 0

        for start in range(0, len(X), batch_size):
            batch = order[start:start + batch_size]

            activations, sums = forward(X[batch], weights, biases)
            grad_w, grad_b = backward(activations, sums, targets[batch], weights)
            total_loss += cross_entropy(activations[-1], targets[batch]) * len(batch)

            # gradient descent with momentum
            for i in range(len(weights)):
                speed_w[i] = momentum * speed_w[i] - learning_rate * (grad_w[i] + l2 * weights[i])
                speed_b[i] = momentum * speed_b[i] - learning_rate * grad_b[i]
                weights[i] += speed_w[i]
                biases[i] += speed_b[i]

        print(f"epoch {epoch + 1:2d}  loss {total_loss / len(X):.3f}  "
              f"val accuracy {accuracy(X_val, y_val, weights, biases):.3f}", flush=True)

        learning_rate *= 0.9    # take smaller steps over time

    return weights, biases


# ---------------- save / load ----------------

def save_model(weights, biases):
    arrays = {}
    for i in range(len(weights)):
        arrays[f"w{i}"] = weights[i]
        arrays[f"b{i}"] = biases[i]
    np.savez(MODEL_FILE, **arrays)


def model_exists():
    return MODEL_FILE.exists()


def load_model():
    data = np.load(MODEL_FILE)
    layers = len(data.files) // 2
    weights = [data[f"w{i}"] for i in range(layers)]
    biases = [data[f"b{i}"] for i in range(layers)]
    return weights, biases


# ---------------- predicting your own image ----------------

def resize(image, new_h, new_w):
    """Bilinear resize."""
    h, w = image.shape
    rows = np.clip((np.arange(new_h) + 0.5) * h / new_h - 0.5, 0, h - 1)
    cols = np.clip((np.arange(new_w) + 0.5) * w / new_w - 0.5, 0, w - 1)

    r0 = np.floor(rows).astype(int)
    c0 = np.floor(cols).astype(int)
    r1 = np.minimum(r0 + 1, h - 1)
    c1 = np.minimum(c0 + 1, w - 1)
    dr = (rows - r0)[:, None]
    dc = (cols - c0)[None, :]

    top = image[np.ix_(r0, c0)] * (1 - dc) + image[np.ix_(r0, c1)] * dc
    bottom = image[np.ix_(r1, c0)] * (1 - dc) + image[np.ix_(r1, c1)] * dc
    return top * (1 - dr) + bottom * dr


def shrink(image, new_h, new_w):
    """Resize large images smoothly by averaging pixels first, so thin strokes survive."""
    factor = max(1, min(image.shape[0] // new_h, image.shape[1] // new_w))
    h = image.shape[0] // factor * factor
    w = image.shape[1] // factor * factor
    blocks = image[:h, :w].reshape(h // factor, factor, w // factor, factor)
    return resize(blocks.mean(axis=(1, 3)), new_h, new_w)


def prepare_image(source):
    """Make a photo or drawing of one digit look like an MNIST image.

    `source` is a file path or an open file object (e.g. a Streamlit upload).
    """
    # transparent PNGs: paste on white so the background isn't read as black ink
    img = Image.open(source)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)
    image = np.array(img.convert("L"), dtype=np.float32) / 255.0

    # MNIST is white ink on black, so invert if the background is light
    border = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    if np.median(border) > 0.5:
        image = 1 - image

    # remove the background and make the ink bright
    image = np.clip(image - np.median(image), 0, None)
    if image.max() == 0:
        raise ValueError("No digit found in the image")
    image /= image.max()

    # crop tightly around the digit
    rows, cols = np.where(image > 0.3)
    image = image[rows.min():rows.max() + 1, cols.min():cols.max() + 1]

    # place it in the middle of a square
    h, w = image.shape
    side = max(h, w)
    square = np.zeros((side, side), dtype=np.float32)
    top, left = (side - h) // 2, (side - w) // 2
    square[top:top + h, left:left + w] = image

    # 20x20 digit with a 4 pixel margin = 28x28 (the MNIST layout)
    final = np.zeros((28, 28), dtype=np.float32)
    final[4:24, 4:24] = shrink(square, 20, 20)
    return final.reshape(1, 784)


def recognise(source, top_k=3, model=None):
    """Return [(digit, probability), ...] for the best guesses, plus the 28x28 image the network saw."""
    weights, biases = model if model is not None else load_model()
    X = prepare_image(source)
    probs = predict_probs(X, weights, biases)[0]
    best = [(CLASSES[i], float(probs[i])) for i in probs.argsort()[::-1][:top_k]]
    return best, X.reshape(28, 28)


# ---------------- main ----------------

def main():
    np.random.seed(42)

    if sys.argv[1:2] == ["train"] and len(sys.argv) in (2, 4):
        train_csv = sys.argv[2] if len(sys.argv) == 4 else TRAIN_CSV
        test_csv = sys.argv[3] if len(sys.argv) == 4 else TEST_CSV

        print("Loading data...")
        X, y = load_mnist(train_csv)
        X_test, y_test = load_mnist(test_csv)
        X_train, y_train, X_val, y_val = split_data(X, y)
        print(f"train {len(X_train)}, validation {len(X_val)}, test {len(X_test)}")

        weights, biases = train(X_train, y_train, X_val, y_val)
        save_model(weights, biases)

        print(f"test accuracy: {accuracy(X_test, y_test, weights, biases):.3f}")

    elif len(sys.argv) == 3 and sys.argv[1] == "predict":
        best, _ = recognise(sys.argv[2])
        for digit, p in best:
            print(f"{digit}  {p * 100:.1f}%")

    else:
        print(__doc__)


if __name__ == "__main__":
    main()
