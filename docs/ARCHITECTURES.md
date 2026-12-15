# Architectures

Tous les modèles : entrée (28, 28, 1), sortie 10 logits, perte `SparseCategoricalCrossentropy(from_logits=True)`,
batch 128, graine 42, EarlyStopping (patience 3) + ReduceLROnPlateau.

| Modèle | Architecture |
|---|---|
| MLP | Flatten → Dense(256, ReLU) → Dropout(0.2) → Dense(128, ReLU) → Dropout(0.2) → Dense(10) |
| CNN | 3 × [Conv2D(16/32/64, 3x3, same) → BatchNorm → ReLU → MaxPool 2x2] → Flatten → Dense(128, ReLU) → Dropout(0.4) → Dense(10) |
| CNN + augmentation | Même CNN précédé de : RandomFlip(horizontal), RandomTranslation(0.1), RandomRotation(0.05), RandomZoom(0.1) (actifs à l'entraînement uniquement) |
| RNN | Reshape (28, 28) → SimpleRNN / GRU / LSTM (128) → Dropout(0.2) → Dense(64, ReLU) → Dense(10) |

Optimiseurs : Adam (1e-3), RMSprop (1e-3), SGD (1e-2, moment 0.9).
Époques max : MLP 15, CNN 6, RNN 8.
