# Lab Session 2 — Deep Learning on MNIST & Attention Visualization

**Course:** EPT Thiès — Applied GAAI, Module 0
**Author:** Dr. Papa-Séga WADE

---

## Objectifs

Ce lab couvre deux thèmes complémentaires sur l'architecture Transformer :

| Partie       | Thème                                                                                              | Notebook                         | Durée estimée |
| ------------ | --------------------------------------------------------------------------------------------------- | -------------------------------- | --------------- |
| **A**  | Construire 4 architectures (MLP → CNN → CNN+LSTM → MiniViT) et les comparer sur MNIST            | `lab2_mnist_transformer.ipynb` | ~60 min         |
| **B**  | Visualiser et interpréter l'attention dans un Transformer pré-entraîné (ModernBERT) | `attention/01_baseline.ipynb`  | ~30 min         |
| **B+** | *(Extension)* Calculer l'attention à la main et vérifier contre PyTorch                         | `attention/02_extension.ipynb` | ~20 min         |

## Structure du dépôt

```
lab-session2-MNIST/
├── README.md                           ← ce fichier
├── requirements.txt                    ← dépendances Python
├── faq_pytorch_labs.md                 ← FAQ PyTorch (erreurs courantes)
│
├── lab2_mnist_transformer.ipynb        ← Partie A : MLP → CNN → CNN+LSTM → MiniViT
│
└── attention/                          ← Partie B : Visualisation de l'attention
    ├── 01_baseline.ipynb               ← Notebook principal (attention heatmaps)
    ├── 02_extension.ipynb              ← Extension (calcul manuel)
    └── src/
        ├── attention_viz.py            ← Utilitaires : chargement du modèle, heatmaps
        └── manual_attention.py         ← Fonction d'attention manuelle (Q, K, V)
```

---

## Installation

```bash
# Créer un environnement virtuel (recommandé)
python -m venv .venv && source .venv/bin/activate

# Installer les dépendances
pip install -r requirements.txt
```

> **Note :** La première exécution du notebook d'attention téléchargera le modèle `answerdotai/ModernBERT-base` (~600 MB) depuis le Hub Hugging Face.

---

## Partie A — Architecture Evolution sur MNIST

### Contexte

Vous allez construire et entraîner **4 architectures** sur le même jeu de données (MNIST, chiffres manuscrits 0-9) :

1. **MLP** — Multi-Layer Perceptron : aplatit l'image en vecteur de 784 valeurs
2. **CNN** — Convolutional Neural Network : exploite la structure spatiale
3. **CNN+LSTM** — Hybride : le CNN encode chaque ligne, le LSTM les lit séquentiellement
4. **MiniViT** — Vision Transformer : découpe l'image en patches et utilise l'attention

### Ce que vous devez produire

- Les courbes d'entraînement (accuracy vs epochs) pour chaque modèle
- Les visualisations **t-SNE** de l'espace des embeddings
- Les **cartes d'attention** du MiniViT sur des exemples de chiffres
- Un **tableau comparatif** final (accuracy, nombre de paramètres)

### Questions de réflexion (300 mots)

1. Est-ce que plus de biais inductif (structure CNN, séquence LSTM) mène toujours à une meilleure accuracy sur MNIST ?
2. Quelle architecture produit la meilleure séparation de classes en t-SNE ? Pourquoi ?
3. Les cartes d'attention du MiniViT se concentrent-elles sur les pixels de l'encre ?

## Partie B — Visualisation de l'attention (ModernBERT)

### Contexte

Vous allez charger un modèle Transformer **pré-entraîné** ([ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base), 22 couches, 12 heads, ~149M paramètres) et observer comment les différentes *attention heads* se spécialisent sans supervision.

ModernBERT utilise une architecture d'attention **alternée** : attention globale tous les 3 layers, attention locale (sliding-window) entre. Le chargement force `attn_implementation="eager"` pour matérialiser les poids d'attention (Flash Attention ne les retourne pas).

### Tâches

1. **Phrase canonique** : `"The animal didn't cross the street because it was too tired."`

   - Générer 3 heatmaps d'attention de différentes couches/heads
   - Trouver le head qui résout la coréférence de `"it"` → `"animal"`
2. **Hors-distribution linguistique** : Appliquer le même modèle (entraîné sur l'anglais) sur une phrase en français et une translittération en wolof

   - Observer la dégradation de l'attention sur des langues non vues à l'entraînement
3. **Entropie des heads** : Calculer l'entropie de chaque head (22 couches × 12 heads = 264 heads) pour identifier les heads les plus spécialisés (basse entropie) vs les plus diffus (haute entropie)

### Extension (optionnel mais recommandé)

Calculer l'attention *à la main* sur un exemple de 3 tokens :

- Matrices Q, K, V données
- Calculer Q·K^T, diviser par √d_k, appliquer softmax, multiplier par V
- Comparer numériquement avec `torch.nn.functional.scaled_dot_product_attention`
- Implémenter un **masque causal** (style GPT) et observer la différence

---

## Ce que ce lab démontre

| Concept clé          | Ce que vous apprenez                                                                                                                                |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| Biais inductif        | Le CNN "sait" que les pixels voisins sont liés ; le Transformer doit l'apprendre                                                                   |
| Self-Attention        | Les heads apprennent des rôles différents **sans supervision** : position, coréférence, syntaxe                                            |
| Couverture de données | ModernBERT (English-only) fonctionne sur du français (même script latin) mais produit de l'attention bruitée sur le wolof → problème de **couverture** |
| Attention alternée    | ModernBERT alterne attention globale et locale (sliding-window) — les features sémantiques émergent dans les couches profondes (8+)        |
| Calcul de l'attention | L'attention n'est que 4 opérations matricielles : dot product, scale, softmax, weighted sum                                                        |

---

## Options d'exécution

### Jupyter local

```bash
jupyter notebook lab2_mnist_transformer.ipynb
```

### Google Colab

1. Uploadez le dossier complet (pas seulement le notebook)
2. Exécutez `!pip install -q -r requirements.txt` dans la première cellule
3. Pour un GPU : `Runtime` → `Change runtime type` → `GPU`

### VS Code

Ouvrez directement les fichiers `.ipynb` dans VS Code avec l'extension Jupyter.

## Livrables

Poussez sur GitHub Classroom le dossier contenant :

- ✅ Les notebooks complétés (Parties A et B)
- ✅ 3 heatmaps d'attention avec une interprétation d'une ligne chacune
- ✅ Le tableau comparatif des 4 architectures
- ✅ Les réponses aux questions de réflexion
- ✅ *(Bonus)* Le calcul manuel de l'attention (extension)
