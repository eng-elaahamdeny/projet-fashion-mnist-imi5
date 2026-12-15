# Projet IA : classification d'images de vêtements (Fashion-MNIST)

**Matière :** Intelligence artificielle // 
**Prof :** M. Saber Tlili //
**Filière :** 5e année IMI - INSAT, Université de Carthage //
**Année universitaire :** 2026–2027 //

**Réalisé par :** Elaa Hamdani, Ranim Essid, Bochra Rahmen Chebbi, Samar Guizani

## Objectif
Comparer trois familles de réseaux de neurones construits from scratch (sans poids pré-entraînés) sur Fashion-MNIST :
- **MLP** avec trois optimiseurs : Adam, RMSprop, SGD
- **CNN** avec et sans data augmentation
- **RNN** : SimpleRNN, GRU, LSTM (image lue ligne par ligne)

## Résultats (exactitude sur le jeu de test)
| Modèle | Test | Paramètres |
|---|---:|---:|
| CNN | **90,16 %** | 98 778 |
| MLP (RMSprop) | 89,48 % | 235 146 |
| MLP (Adam) | 88,68 % | 235 146 |
| MLP (SGD + moment) | 88,01 % | 235 146 |
| GRU | 87,91 % | 69 578 |
| LSTM | 87,51 % | 89 290 |
| SimpleRNN | 85,42 % | 29 002 |
| CNN + augmentation | 83,90 % | 98 778 |

![Comparaison des modèles](figures/comparaison.png)

Détails, exactitude par classe et limites : [`docs/RESULTATS.md`](docs/RESULTATS.md).

### Apprentissage du CNN (avec / sans augmentation)
![Courbes CNN](figures/courbes_cnn.png)

### Matrice de confusion du CNN
La classe la plus difficile est la chemise (61 %), confondue avec le T-shirt et le manteau.

<img src="figures/confusion.png" width="480" alt="Matrice de confusion">

## Structure du dépôt
```
src/common.py      données, modèles, entraînement, évaluation
src/train.py       lance les expériences
src/analyse.py     génère toutes les figures et la matrice de confusion
figures/           figures principales affichées dans ce README
data/              référence du jeu de données (voir data/README.md)
docs/              résultats détaillés et description des architectures
REFERENCES.md      références bibliographiques
requirements.txt   dépendances Python
```

## Installation et exécution
```bash
pip install -r requirements.txt
python src/train.py all            # entraîne les 8 modèles
python src/train.py cnn rnn_lstm   # ou seulement certains modèles
python src/analyse.py              # figures + matrice de confusion
```
Le jeu de données est téléchargé automatiquement (Internet requis), voir [`data/README.md`](data/README.md).
Un GPU (par exemple Google Colab) est conseillé : les résultats ci-dessus viennent d'entraînements courts sur CPU.
Pour s'approcher de la convergence, augmenter les époques dans le dictionnaire `EXPERIMENTS` de `src/common.py`.

## Références
Voir [`REFERENCES.md`](REFERENCES.md). Jeu de données : Xiao, Rasul, Vollgraf, *Fashion-MNIST*, arXiv:1708.07747 (licence MIT).
