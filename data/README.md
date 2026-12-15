# Données : Fashion-MNIST

Les fichiers du jeu de données ne sont pas inclus dans ce dépôt (taille > 25 Mo).
Ils sont **téléchargés automatiquement** au premier lancement par `keras.datasets.fashion_mnist.load_data()`
(connexion Internet requise).

## Référence
- Zalando Research : https://github.com/zalandoresearch/fashion-mnist (licence MIT)
- H. Xiao, K. Rasul, R. Vollgraf. *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*. arXiv:1708.07747, 2017.

## Description
- 70 000 images en niveaux de gris 28x28 : 60 000 d'entraînement, 10 000 de test
- 10 classes équilibrées : T-shirt, Pantalon, Pull, Robe, Manteau, Sandale, Chemise, Basket, Sac, Bottine

## Utilisation hors ligne (optionnel)
Télécharger depuis le dépôt ci-dessus les 4 fichiers du dossier `data/fashion/` :
`train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`, `t10k-labels-idx1-ubyte.gz`
et les placer dans ce dossier `data/` : le code les détecte et les utilise directement.
