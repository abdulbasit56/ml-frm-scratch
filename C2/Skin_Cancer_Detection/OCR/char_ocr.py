"""
Character OCR: digits 0-9, capital letters A-Z and small letters a-z (62 classes),
using a neural network written from scratch (numpy only).

Needs:    pip install numpy pandas pillow
Data:     EMNIST ByClass CSV files (Kaggle dataset "crawford/emnist"), kept next to this script
              emnist-byclass-train.csv
              emnist-byclass-test.csv

Train:    python char_ocr.py train
          (or: python char_ocr.py train path/to/train.csv path/to/test.csv)
Predict:  python char_ocr.py predict my_letter.png
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image  # used only to open image files

HERE = Path(__file__).resolve().parent

# EMNIST ByClass labels: 0-9 are digits, 10-35 are A-Z, 36-61 are a-z
CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
N_CLASSES = len(CLASSES)   # 62

MODEL_FILE = HERE / "char_model.npz"
TRAIN_CSV = HERE / "emnist-byclass-train.csv"
TEST_CSV = HERE / "emnist-byclass-test.csv"


# ---------------- data ----------------

def load_emnist(path, per_class):
    """Read an EMNIST ByClass CSV, keeping at most `per_class` images of each character.

    ByClass is very unbalanced (e.g. ~35,000 of each digit but ~2,500 of some
    small letters), so capping each class keeps the network from just
    learning to say "digit".
    """
    counts = np.zeros(N_CLASSES, dtype=int)
    images, labels = [], []

    # the file is large (~700 MB), so read it in pieces
    for chunk in pd.read_csv(path, header=None, chunksize=50000):
        data = chunk.to_numpy()
        y = data[:, 0]
        x = data[:, 1:]

        for c in range(N_CLASSES):
            still_needed = per_class - counts[c]
            rows = np.where(y == c)[0][:still_needed]
            images.append(x[rows].astype(np.uint8))
            labels.append(y[rows])
            counts[c] += len(rows)

        if np.all(counts >= per_class):
            break

    X = np.concatenate(images)
    y = np.concatenate(labels).astype(int)

    # EMNIST images are stored sideways, so swap rows and columns
    X = X.reshape(-1, 28, 28).transpose(0, 2, 1).reshape(-1, 784)

    return X.astype(np.float32) / 255.0, y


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


def case_insensitive_accuracy(X, y, weights, biases):
    """Count 'c' predicted as 'C' (and similar) as correct.

    Many letters look the same in both cases when handwritten (c/C, o/O,
    s/S, x/X ...), so this shows how many mistakes are only about case.
    """
    predictions = predict_probs(X, weights, biases).argmax(axis=1)
    folded = np.array([ord(ch.lower()) for ch in CLASSES])
    return np.mean(folded[predictions] == folded[y])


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
    """Make a photo or drawing of one character look like an EMNIST image.

    `source` is a file path, an open file object (e.g. a Streamlit upload)
    or a PIL image (e.g. a drawing from the Streamlit canvas).
    """
    img = source if isinstance(source, Image.Image) else Image.open(source)

    # transparent PNGs: paste on white so the background isn't read as black ink
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)
    image = np.array(img.convert("L"), dtype=np.float32) / 255.0

    # EMNIST is white ink on black, so invert if the background is light
    border = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    if np.median(border) > 0.5:
        image = 1 - image

    # remove the background and make the ink bright
    image = np.clip(image - np.median(image), 0, None)
    if image.max() == 0:
        raise ValueError("No character found in the image")
    image /= image.max()

    # crop tightly around the character
    rows, cols = np.where(image > 0.3)
    image = image[rows.min():rows.max() + 1, cols.min():cols.max() + 1]

    # place it in the middle of a square
    h, w = image.shape
    side = max(h, w)
    square = np.zeros((side, side), dtype=np.float32)
    top, left = (side - h) // 2, (side - w) // 2
    square[top:top + h, left:left + w] = image

    # 24x24 character with a 2 pixel margin = 28x28 (the EMNIST layout)
    final = np.zeros((28, 28), dtype=np.float32)
    final[2:26, 2:26] = shrink(square, 24, 24)
    return final.reshape(1, 784)


def recognise(source, top_k=3, model=None):
    """Return [(character, probability), ...] for the best guesses, plus the 28x28 image the network saw."""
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

        print("Loading data (this takes a few minutes)...", flush=True)
        X, y = load_emnist(train_csv, per_class=2400)
        X_test, y_test = load_emnist(test_csv, per_class=400)
        X_train, y_train, X_val, y_val = split_data(X, y)
        print(f"train {len(X_train)}, validation {len(X_val)}, test {len(X_test)}", flush=True)

        weights, biases = train(X_train, y_train, X_val, y_val)
        save_model(weights, biases)

        print(f"test accuracy (62 classes): {accuracy(X_test, y_test, weights, biases):.3f}")
        print(f"test accuracy (ignoring case): "
              f"{case_insensitive_accuracy(X_test, y_test, weights, biases):.3f}")

    elif len(sys.argv) == 3 and sys.argv[1] == "predict":
        best, _ = recognise(sys.argv[2])
        for char, p in best:
            print(f"{char}  {p * 100:.1f}%")

    else:
        print(__doc__)


if __name__ == "__main__":
    main()
