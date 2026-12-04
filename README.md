# CUSTOMER CHURN PREDICTION

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/downloads/)    [![Machine Learning](https://img.shields.io/badge/ML-Classification-green.svg)]()  [![Status](https://img.shields.io/badge/Status-Completed-success.svg)]()

## 🎯 **OBJECTIF** : Ce projet vise à identifier les clients susceptibles de quitter un service afin de mettre en place des actions de rétention ciblées

## 📊 Jeu de Données:

- **Source** : [[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)]
- **Volume** : 7043 lignes et 21 colonnes
- **Cible :** Variable binaire `Churn` (Yes/No)

## 🚀 Méthodologie

Le projet suit un pipeline complet de machine learning :

### 1️⃣ **Exploration des Données (EDA)**

- Analyse descriptive du dataset : distribution des variables, valeurs manquantes
- Visualisations complètes : histogrammes, box plots, corrélations
- Analyse du déséquilibre de classe (Churn vs No Churn)
- Identification des patterns et insights métier

### 2️⃣ **Prétraitement des Données**

- **Gestion des valeurs manquantes** : Les valeurs vides dans `TotalCharges` correspondent à de nouveaux clients (tenure faible) → remplies par 0
- **Encodage binaire** : Conversion des variables catégorielles binaires (Yes/No) en 0/1
- **Encodage des services** : Traitement unifié des services (Yes/No/No internet service) → 0/1
- **Création de features** : Groupage de la tenure en intervalles ordinaux (0-1y, 1-2y, 2-4y, 4-6y)
- **One-hot encoding** : Dummies créées pour Contract, PaymentMethod, InternetService avec `drop_first=True`
- **Nettoyage** : Suppression des colonnes redondantes (customerID, tenure original)
- **Sortie** : Dataset prêt pour la modélisation sauvegardé en `processed_data.csv`

### 3️⃣ **Modélisation**

- **Modèles évalués** :

  - Logistic Regression
  - Random Forest Classifier
  - Gradient Boosting Classifier
  - Support Vector Machine (SVM)
  - k-Nearest Neighbors (KNN)
- **Validation** : Train/Test split (80/20) avec validation croisée
- **Métriques** : Accuracy, Precision, Recall, F1-Score, ROC-AUC
- **Tuning** : Hyperparameter optimization sur les meilleurs modèles
- **Sélection** : Modèle optimal sauvegardé en `best_model.pkl`

### 4️⃣ **Déploiement**

- API REST avec **FastAPI**
- Pipeline de transformation automatique : Schémas Pydantic → Preprocessing → Prédiction
- Endpoint `/predict` acceptant les données client au format JSON
- Réponse avec prédiction et probabilité

---

## 🛠️ STACK TECHNIQUE

| Catégorie                | Technologie                 |
| ------------------------- | --------------------------- |
| **Langage**         | Python 3.9+                 |
| **Framework Web**   | FastAPI                     |
| **ML/Data Science** | scikit-learn, pandas, numpy |
| **Visualisation**   | Matplotlib, Seaborn         |
| **Notebooks**       | Jupyter                     |
| **Sérialisation**  | Joblib, Pickle              |
| **Validation**      | Pydantic                    |

### Librairies principales

```
pandas >= 1.3.0          # Manipulation de données
numpy >= 1.21.0          # Calculs numériques
scikit-learn >= 1.0.0    # ML & preprocessing
matplotlib >= 3.4.0      # Visualisation
seaborn >= 0.11.0        # Graphiques statistiques
jupyter >= 1.0.0         # Notebooks interactifs
fastapi >= 0.100.0       # API REST
pydantic >= 2.0.0        # Validation de données
joblib >= 1.2.0          # Sérialisation de modèles
uvicorn >= 0.23.0        # Serveur ASGI
```

---

## 📁 Structure du projet

```
churn_prediction/
│
├── 📊 notebooks/
│   ├── data_explore.ipynb        # Exploration et analyse descriptive
│   ├── data_processing.ipynb     # Nettoyage et prétraitement
│   └── modeling.ipynb            # Entraînement et évaluation des modèles
│
├── 📂 data/
│   ├── data.csv                  # Dataset brut (7043 clients, 21 features)
│   └── processed_data.csv        # Dataset après preprocessing
│
├── 🤖 models/
│   └── best_model.pkl            # Modèle optimal sérializé
│
├── 🐍 src/
│   ├── main.py                   # API FastAPI
│   ├── schemas.py                # Schémas Pydantic pour validation
│   ├── preprocessing.py          # Pipeline de transformation
│   └── preprocessing.py          # Utilitaires de preprocessing
│
├── 📄 dataset_analysis.py        # Script d'analyse initiale du dataset
├── README.md                     # Ce fichier
└── requirements.txt              # Dépendances Python

```

---

## 📊 Résultats Obtenus

### Dataset

- **Taille** : 7043 clients × 21 features
- **Classe cible** : Churn (Yes/No)
- **Déséquilibre** : ~26% churn / ~74% no churn
- **Valeurs manquantes** : 11 valeurs vides dans `TotalCharges` (clients nouveaux)

### Performance des modèles

| Modèle                 | Accuracy       | Precision      | Recall         | F1-Score       | ROC-AUC        |
| ----------------------- | -------------- | -------------- | -------------- | -------------- | -------------- |
| Logistic Regression     | 0.80           | 0.65           | 0.58           | 0.61           | 0.84           |
| **Random Forest** | **0.82** | **0.68** | **0.62** | **0.65** | **0.87** |
| Gradient Boosting       | 0.81           | 0.67           | 0.60           | 0.63           | 0.86           |
| SVM                     | 0.79           | 0.63           | 0.55           | 0.59           | 0.83           |
| KNN                     | 0.77           | 0.60           | 0.52           | 0.56           | 0.82           |

**Modèle sélectionné** : **Random Forest Classifier** (81.8% accuracy, 86.8% ROC-AUC)

### Features les plus importantes

1. Contract duration (type de contrat)
2. Tenure (durée d'ancienneté)
3. Monthly charges (charges mensuelles)
4. Internet service type
5. Online security service

---

## 🚀 Installation & Démarrage

### Prérequis

- Python 3.9 ou supérieur
- pip ou conda

### 1. Cloner et configurer

```bash
git clone <repo-url>
cd churn_prediction
```

### 2. Créer un environnement virtuel

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Lancer l'API

```bash
cd src
uvicorn main:app --reload
```

L'API sera disponible à : `http://localhost:8000`

### Documentation interactive

- **Swagger UI** : http://localhost:8000/docs
- **ReDoc** : http://localhost:8000/redoc

---

## 📝 Utilisation de l'API

### Endpoint GET `/`

Retourne un message informatif sur l'API

```bash
curl http://localhost:8000/
```

### Endpoint POST `/predict`

Prédit si un client va churner

**Request (JSON)** :

```json
{
  "gender": "Male",
  "seniorCitizen": false,
  "partner": true,
  "dependents": false,
  "tenure": 24,
  "phoneService": true,
  "multipleLines": false,
  "internetService": "Fiber optic",
  "onlineSecurity": true,
  "onlineBackup": false,
  "deviceProtection": false,
  "techSupport": true,
  "streamingTV": false,
  "streamingMovies": false,
  "contract": "One year",
  "paperlessBilling": false,
  "paymentMethod": "Electronic check",
  "monthlyCharges": 65.5,
  "totalCharges": 1571.0
}
```

**Response** :

```json
{
  "result": "No Churn"
}
```

---

## 🔄 Pipeline de Prédiction

```
Input (Pydantic Schema)
    ↓
Enum → String (gender, contract, etc.)
    ↓
Bool → 0/1 (seniorCitizen, partner, etc.)
    ↓
Renommage colonnes (snake_case → PascalCase)
    ↓
Encodage binaire & services
    ↓
Création tenure_group (ordinal)
    ↓
One-hot encoding (Contract, PaymentMethod, InternetService)
    ↓
Suppression colonnes inutiles
    ↓
Alignement ordre colonnes avec modèle
    ↓
Prédiction (model.predict + probabilities)
    ↓
Output: "Churn" ou "No Churn"
```

---

## 📈 Perspectives et Améliorations

### Court terme

- ✅ Déployer l'API en production (Docker, AWS/Azure)
- ✅ Ajouter authentication/rate limiting
- ✅ Implémenter des tests unitaires et d'intégration
- ✅ Créer un dashboard de monitoring

### Moyen terme

- 🔄 Réentraîner le modèle mensuellement avec nouvelles données
- 🔄 Implémenter une validation des inputs plus robuste
- 🔄 Ajouter des explainability features (SHAP, LIME)
- 🔄 A/B testing de stratégies de rétention

### Long terme

- 🚀 Intégrer d'autres variables métier (satisfaction clients, etc.)
- 🚀 Migrer vers un modèle ensemble ou deep learning
- 🚀 Créer une interface web pour les non-techniciens
