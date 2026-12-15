"""Fonctions communes : données, modèles, entraînement, évaluation.

Projet : classification d'images de vêtements (Fashion-MNIST) avec trois
familles de réseaux construits « from scratch » : MLP, CNN, RNN (LSTM/GRU).
"""
import gzip
import json
import os
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models

SEED = 42
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")
DATA_DIR = os.path.join(ROOT, "data")

CLASSES = ["T-shirt", "Pantalon", "Pull", "Robe", "Manteau",
           "Sandale", "Chemise", "Basket", "Sac", "Bottine"]


# ----------------------------------------------------------------- données
def _read_idx(path, images):
    with gzip.open(path, "rb") as f:
        buf = f.read()
    if images:
        return np.frombuffer(buf, np.uint8, offset=16).reshape(-1, 28, 28)
    return np.frombuffer(buf, np.uint8, offset=8)


def load_data(val_size=6000):
    """Retourne (x_train, y_train), (x_val, y_val), (x_test, y_test).

    Images normalisées dans [0,1], forme (N, 28, 28, 1).
    Utilise le dossier data/ s'il existe, sinon keras.datasets (Colab).
    """
    local = os.path.join(DATA_DIR, "train-images-idx3-ubyte.gz")
    if os.path.exists(local):
        x_tr = _read_idx(local, True)
        y_tr = _read_idx(os.path.join(DATA_DIR, "train-labels-idx1-ubyte.gz"), False)
        x_te = _read_idx(os.path.join(DATA_DIR, "t10k-images-idx3-ubyte.gz"), True)
        y_te = _read_idx(os.path.join(DATA_DIR, "t10k-labels-idx1-ubyte.gz"), False)
    else:
        (x_tr, y_tr), (x_te, y_te) = keras.datasets.fashion_mnist.load_data()
    x_tr = (x_tr.astype("float32") / 255.0)[..., None]
    x_te = (x_te.astype("float32") / 255.0)[..., None]
    y_tr, y_te = y_tr.astype("int64"), y_te.astype("int64")
    # séparation train / validation reproductible
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(x_tr))
    va, tr = perm[:val_size], perm[val_size:]
    return (x_tr[tr], y_tr[tr]), (x_tr[va], y_tr[va]), (x_te, y_te)


# ----------------------------------------------------------------- modèles
def build_mlp(hidden=(256, 128), dropout=0.2):
    """Réseau dense (perceptron multicouche)."""
    m = models.Sequential([layers.Input((28, 28, 1)), layers.Flatten()])
    for h in hidden:
        m.add(layers.Dense(h, activation="relu"))
        m.add(layers.Dropout(dropout))
    m.add(layers.Dense(10))  # logits
    return m


def augmentation_block():
    """Data augmentation (active uniquement pendant l'entraînement)."""
    return models.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
    ], name="augmentation")


def build_cnn(augment=False, dropout=0.4):
    """CNN léger (3 blocs Conv-BN-ReLU + pooling, tête dense + dropout)."""
    m = models.Sequential([layers.Input((28, 28, 1))])
    if augment:
        m.add(augmentation_block())
    for f in (16, 32, 64):
        m.add(layers.Conv2D(f, 3, padding="same", use_bias=False))
        m.add(layers.BatchNormalization())
        m.add(layers.Activation("relu"))
        m.add(layers.MaxPooling2D())
    m.add(layers.Flatten())
    m.add(layers.Dense(128, activation="relu"))
    m.add(layers.Dropout(dropout))
    m.add(layers.Dense(10))
    return m


def build_rnn(cell="lstm", units=128, dropout=0.2):
    """L'image est lue ligne par ligne (28 pas de temps x 28 valeurs)."""
    rnn = {"simple": layers.SimpleRNN, "lstm": layers.LSTM, "gru": layers.GRU}[cell]
    return models.Sequential([
        layers.Input((28, 28, 1)),
        layers.Reshape((28, 28)),
        rnn(units),
        layers.Dropout(dropout),
        layers.Dense(64, activation="relu"),
        layers.Dense(10),
    ])


# ------------------------------------------------------------ expériences
EXPERIMENTS = {
    # name: (builder, optimizer, learning rate, max epochs)
    "mlp_adam":    (lambda: build_mlp(),                "adam",    1e-3, 15),
    "mlp_rmsprop": (lambda: build_mlp(),                "rmsprop", 1e-3, 15),
    "mlp_sgd":     (lambda: build_mlp(),                "sgd",     1e-2, 15),
    "cnn":         (lambda: build_cnn(augment=False),   "adam",    1e-3, 6),
    "cnn_aug":     (lambda: build_cnn(augment=True),    "adam",    1e-3, 6),
    "rnn_simple":  (lambda: build_rnn("simple"),        "adam",    1e-3, 8),
    "rnn_gru":     (lambda: build_rnn("gru"),           "adam",    1e-3, 8),
    "rnn_lstm":    (lambda: build_rnn("lstm"),          "adam",    1e-3, 8),
}


def make_optimizer(name, lr):
    if name == "sgd":
        return keras.optimizers.SGD(lr, momentum=0.9)
    return {"adam": keras.optimizers.Adam,
            "rmsprop": keras.optimizers.RMSprop}[name](lr)


def run_experiment(name, epochs=None, batch_size=128):
    keras.utils.set_random_seed(SEED)
    build, opt, lr, max_ep = EXPERIMENTS[name]
    epochs = epochs or max_ep
    (xtr, ytr), (xva, yva), (xte, yte) = load_data()
    model = build()
    model.compile(
        optimizer=make_optimizer(opt, lr),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"])
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                         restore_best_weights=True),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=2, min_lr=1e-5)]
    t0 = time.time()
    h = model.fit(xtr, ytr, validation_data=(xva, yva), epochs=epochs,
                  batch_size=batch_size, callbacks=cbs, verbose=2)
    train_time = time.time() - t0
    te_loss, te_acc = model.evaluate(xte, yte, verbose=0)
    tr_loss, tr_acc = model.evaluate(xtr, ytr, verbose=0)  # mode inférence
    n_params = int(model.count_params())
    res = {
        "name": name, "optimizer": opt, "lr": lr, "params": n_params,
        "epochs_run": len(h.history["loss"]), "train_time_s": round(train_time, 1),
        "train_acc": float(tr_acc), "val_acc": float(max(h.history["val_accuracy"])),
        "test_acc": float(te_acc), "test_loss": float(te_loss),
        "history": {k: [float(v) for v in vs] for k, vs in h.history.items()},
    }
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"{name}.json"), "w") as f:
        json.dump(res, f, indent=1)
    model.save(os.path.join(RESULTS, f"{name}.keras"))
    print(f"[{name}] params={n_params} test_acc={te_acc:.4f} time={train_time:.0f}s")
    return res
