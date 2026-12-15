"""Génère figures et tableaux du rapport à partir de results/*.json."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from common import CLASSES, FIGURES, RESULTS, load_data, keras

os.makedirs(FIGURES, exist_ok=True)
NAMES = ["mlp_adam", "mlp_rmsprop", "mlp_sgd", "cnn", "cnn_aug",
         "rnn_simple", "rnn_gru", "rnn_lstm"]
LABEL = {"mlp_adam": "MLP (Adam)", "mlp_rmsprop": "MLP (RMSprop)", "mlp_sgd": "MLP (SGD+mom.)",
         "cnn": "CNN", "cnn_aug": "CNN + augmentation", "rnn_simple": "SimpleRNN",
         "rnn_gru": "GRU", "rnn_lstm": "LSTM"}
R = {n: json.load(open(f"{RESULTS}/{n}.json")) for n in NAMES}
plt.rcParams.update({"font.size": 9, "figure.dpi": 150})

# 1. échantillons
(xtr, ytr), _, (xte, yte) = load_data()
fig, ax = plt.subplots(2, 10, figsize=(10, 2.6))
for c in range(10):
    idx = np.where(ytr == c)[0][:2]
    for r, i in enumerate(idx):
        ax[r, c].imshow(xtr[i, ..., 0], cmap="gray"); ax[r, c].axis("off")
        if r == 0: ax[r, c].set_title(CLASSES[c], fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIGURES}/echantillons.png"); plt.close()

# 2. courbes d'apprentissage par famille
def curves(names, fname, title):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    for n in names:
        h = R[n]["history"]; e = range(1, len(h["loss"]) + 1)
        l, = ax[0].plot(e, h["val_loss"], label=LABEL[n])
        ax[0].plot(e, h["loss"], "--", color=l.get_color(), alpha=.5)
        ax[1].plot(e, h["val_accuracy"], color=l.get_color(), label=LABEL[n])
        ax[1].plot(e, h["accuracy"], "--", color=l.get_color(), alpha=.5)
    ax[0].set_title("Perte (trait plein : validation, tirets : entraînement)")
    ax[1].set_title("Exactitude"); 
    for a in ax: a.set_xlabel("Époque"); a.grid(alpha=.3)
    ax[1].legend(fontsize=7); plt.suptitle(title); plt.tight_layout()
    plt.savefig(f"{FIGURES}/{fname}.png"); plt.close()
curves(["mlp_adam", "mlp_rmsprop", "mlp_sgd"], "courbes_mlp", "MLP : comparaison des optimiseurs")
curves(["cnn", "cnn_aug"], "courbes_cnn", "CNN : effet de la data augmentation")
curves(["rnn_simple", "rnn_gru", "rnn_lstm"], "courbes_rnn", "RNN : SimpleRNN, GRU, LSTM")

# 3. comparaison globale
fig, ax = plt.subplots(figsize=(7, 3.2))
vals = [100 * R[n]["test_acc"] for n in NAMES]
b = ax.barh([LABEL[n] for n in NAMES][::-1], vals[::-1], color="#3b6ea5")
ax.set_xlim(80, 92); ax.set_xlabel("Exactitude test (%)")
for r, v in zip(b, vals[::-1]): ax.text(v + .1, r.get_y() + r.get_height() / 2, f"{v:.2f}", va="center")
plt.tight_layout(); plt.savefig(f"{FIGURES}/comparaison.png"); plt.close()

# 4. meilleur modèle : matrice de confusion, erreurs
best = max(NAMES, key=lambda n: R[n]["test_acc"])
model = keras.models.load_model(f"{RESULTS}/{best}.keras")
pred = model.predict(xte, verbose=0).argmax(1)
cm = confusion_matrix(yte, pred)
fig, ax = plt.subplots(figsize=(6, 5.2))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.set_xticklabels(CLASSES, rotation=60, ha="right"); ax.set_yticklabels(CLASSES)
for i in range(10):
    for j in range(10):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xlabel("Prédit"); ax.set_ylabel("Réel"); plt.tight_layout()
plt.savefig(f"{FIGURES}/confusion.png"); plt.close()

wrong = np.where(pred != yte)[0][:10]
fig, ax = plt.subplots(2, 5, figsize=(8, 3.6))
for a, i in zip(ax.ravel(), wrong):
    a.imshow(xte[i, ..., 0], cmap="gray"); a.axis("off")
    a.set_title(f"réel : {CLASSES[yte[i]]}\nprédit : {CLASSES[pred[i]]}", fontsize=7)
plt.tight_layout(); plt.savefig(f"{FIGURES}/erreurs.png"); plt.close()

per_class = cm.diagonal() / cm.sum(1)
off = cm.copy(); np.fill_diagonal(off, 0)
top = sorted([(off[i, j], i, j) for i in range(10) for j in range(10)], reverse=True)[:4]
summary = {"best": best, "per_class": dict(zip(CLASSES, map(float, per_class))),
           "top_confusions": [(CLASSES[i], CLASSES[j], int(v)) for v, i, j in top]}
json.dump(summary, open(f"{RESULTS}/summary.json", "w"), indent=1, ensure_ascii=False)

# 5. tableau LaTeX
rows = []
for n in NAMES:
    r = R[n]
    rows.append(f"{LABEL[n]} & {r['params']:,} & {r['epochs_run']} & {r['train_time_s']:.0f} & "
                f"{100*r['train_acc']:.2f} & {100*r['val_acc']:.2f} & {100*r['test_acc']:.2f} \\\\".replace(",", "\\,"))
open(f"{RESULTS}/table.tex", "w").write("\n".join(rows))
print(json.dumps(summary, indent=1, ensure_ascii=False))
