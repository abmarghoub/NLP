
# TP 1 : Prétraitement du texte - De la donnée brute au texte exploitable


### Réalisé par

**Abla MARGHOUB**

### Encadré par

**Pr. Oumaima STITINI**

### Module

**Inteligencia Artificial**

### Établissement

**École Normale Supérieure - Université Cadi Ayyad**

---

## Objectifs pédagogiques

- Nettoyer et prétraiter un texte (Tokeniser, éliminer les stopwords, lemmatiser du texte…)
- Représenter les mots sous forme numérique (Bag of Words, TF-IDF)
- Appliquer une analyse simple
- Utiliser les bibliothèques : NLTK, spaCy, et scikit-learn

---

## Partie 1 — Préparation de l’environnement

### Étapes réalisées

1. Installation et import des bibliothèques :

```
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import spacy
```
2. Téléchargement des ressources NLTK
```
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
````

3. Chargement du dataset `twitter_training.csv` :

```
df = pd.read_csv('twitter_training.csv', header=None, names=['id','film','sentiment','review'], encoding='utf-8', low_memory=False)
```
<img width="828" height="480" alt="image" src="https://github.com/user-attachments/assets/bdd76bc5-350d-4693-8d0f-11fa2085ee7c" />

4. Création de la colonne `polarity` numérique pour les sentiments :

```
df['polarity'] = df['polarity'].replace({'Negative': -1})
df['polarity'] = df['polarity'].replace({'Positive':1})
df['polarity'] = df['polarity'].replace({'Neutral': 0})
df['polarity'] = df['polarity'].replace({'Irrelevant':0})

```

### Questions

* **Quelle est la commande permettant d’installer une bibliothèque avec pip ?**

  ```
  pip install nom_de_la_bibliotheque
  ```

* **Quelle est la différence entre NLTK et spaCy ?**

  * NLTK : bibliothèque académique, riche pour les expérimentations et le TP.
  * spaCy : bibliothèque plus rapide et orientée production, avec des modèles pré-entraînés performants.

---

## Partie 2 — Nettoyage du texte

### Étapes réalisées

1. Fonction pour nettoyer le texte :

```
def clean_text(text):
    text = str(text).lower()  # mettre en minuscules
    text = re.sub(r'[^\w\s]', '', text)  # supprimer ponctuation
    return text

df['cleaned_review'] = df['review'].fillna("").map(clean_text)
```

### Questions

* **Pourquoi est-il important de mettre le texte en minuscules ?**
  Pour éviter que le même mot soit traité différemment selon sa casse (ex: "Good" ≠ "good").

* **Exemple avant et après nettoyage :**

| Avant nettoyage                 | Après nettoyage              |
| ------------------------------- | ---------------------------- |
| "I am coming to Borderlands" | "i am coming to borderlands" |

<img width="867" height="221" alt="image" src="https://github.com/user-attachments/assets/b996e57a-ec7a-4526-a549-468a24ed5353" />

---

## Partie 3 — Tokenisation et Stopwords

### Étapes réalisées

1. Chargement des stopwords et ajout d’un mot personnalisé :

```
stop_words = set(stopwords.words('english'))
stop_words.update(["pic"])  # mot supplémentaire à ignorer
```

2. Tokenisation et filtrage des stopwords :

```
def tokenize_and_remove_stopwords(text):
    tokens = word_tokenize(text)
    filtered_tokens = [w for w in tokens if w not in stop_words]
    return filtered_tokens

df['tokens'] = df['cleaned_review'].map(tokenize_and_remove_stopwords)
```

3. Affichage des résultats :

```
df[['cleaned_review','tokens']].head(5)
```
<img width="771" height="227" alt="image" src="https://github.com/user-attachments/assets/baeca8c9-fe92-414a-a1eb-8be7dcc4d6a8" />

### Questions

* **Que représentent les stopwords ?**
  Ce sont des mots vides qui n’apportent pas de sens significatif au texte, comme "the", "is", "and".

* **Quelle proportion du texte original est supprimée après leur retrait ?**
  Généralement entre 20% et 40% des mots sont supprimés, selon le texte.

---

## Partie 4 — Lemmatisation

### Étapes réalisées

1. Initialisation du lemmatizer NLTK :

```
lemmatizer = WordNetLemmatizer()
```

2. Lemmatisation des tokens :

```
def lemmatize_tokens(tokens):
    return [lemmatizer.lemmatize(token) for token in tokens]

df['lemmatized_tokens'] = df['tokens'].map(lemmatize_tokens)
```

3. Comparaison avant et après lemmatisation :

```python
df[['tokens','lemmatized_tokens']].head(5)
```
<img width="690" height="262" alt="image" src="https://github.com/user-attachments/assets/1749c480-b8f4-4718-83a2-dfd48ec37b75" />

### Questions

* **Quelle est la différence entre stemming et lemmatisation ?**

  * Stemming : coupe les mots pour obtenir la racine brute (ex: "running" → "run", "runner" → "run").
  * Lemmatisation : réduit les mots à leur forme canonique ou dictionnaire (ex: "better" → "good", "running" → "run").

* **Pourquoi cette étape est-elle importante avant l’analyse sémantique ?**
  Pour regrouper différentes formes d’un même mot, afin que le modèle ne considère pas chaque variation comme un mot distinct. Cela améliore la qualité de l’analyse et de la représentation numérique.

---

## Résultat final

Pour chaque review du dataset, nous avons :

| Colonne             | Description                                         |
| ------------------- | --------------------------------------------------- |
| `cleaned_review`    | Texte nettoyé (minuscules, ponctuation supprimée)   |
| `tokens`            | Liste de mots sans stopwords                        |
| `lemmatized_tokens` | Tokens réduits à leur forme de base (lemmatisation) |

---

`
