# Résultats détaillés

| Modèle | Paramètres | Époques | Temps (s) | Train (%) | Val. (%) | Test (%) |
|---|---:|---:|---:|---:|---:|---:|
| MLP (Adam) | 235,146 | 15 | 44 | 91.99 | 90.10 | 88.68 |
| MLP (RMSprop) | 235,146 | 15 | 40 | 92.61 | 90.10 | 89.48 |
| MLP (SGD + moment) | 235,146 | 15 | 40 | 90.74 | 89.43 | 88.01 |
| CNN | 98,778 | 6 | 246 | 92.37 | 90.82 | 90.16 |
| CNN + augmentation | 98,778 | 6 | 246 | 85.10 | 84.85 | 83.90 |
| SimpleRNN | 29,002 | 8 | 41 | 86.73 | 86.53 | 85.42 |
| GRU | 69,578 | 8 | 185 | 89.37 | 89.00 | 87.91 |
| LSTM | 89,290 | 8 | 164 | 88.96 | 88.70 | 87.51 |

Entraînements courts sur CPU (6 à 15 époques), une seule graine par modèle : les écarts inférieurs à ~0,5 point ne sont pas significatifs.
L'exactitude d'entraînement est mesurée en mode inférence (sans dropout ni augmentation).

## Meilleur modèle : CNN

Exactitude par classe (test) :

| Classe | Exactitude |
|---|---:|
| T-shirt | 88.8 % |
| Pantalon | 97.4 % |
| Pull | 81.4 % |
| Robe | 92.9 % |
| Manteau | 91.5 % |
| Sandale | 98.1 % |
| Chemise | 61.0 % |
| Basket | 96.7 % |
| Sac | 98.0 % |
| Bottine | 95.8 % |

Confusions les plus fréquentes : Chemise → T-shirt (157), Chemise → Manteau (137), Pull → Manteau (102), T-shirt → Chemise (60)

## Remarque sur la data augmentation
Le CNN avec augmentation obtient un moins bon score après 6 époques car il n'a pas convergé (sous-apprentissage) :
l'augmentation rend la tâche plus difficile et demande plus d'époques. À retester avec ~30 époques (GPU) et une augmentation plus douce.
