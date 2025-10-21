# Classification des Variétés de Dattes 

Ce projet utilise des techniques d'apprentissage profond pour classifier différentes variétés de dattes tunisiennes à partir d'images.

## Description

Ce projet développe un modèle de classification d'images pour identifier 11 variétés de dattes tunisiennes, en utilisant le jeu de données "Deglet Nour Date Fruit Dataset". L'objectif est de créer un modèle de vision par ordinateur capable de différencier les variétés de dattes sur la base de leurs caractéristiques visuelles.

## Jeu de données

Le jeu de données contient des images représentant 11 variétés de dattes tunisiennes, avec chaque classe comportant entre 300 et 473 images. Les variétés incluent:
- Alig
- Bessra
- Deglet Nour dryer
- Deglet Nour oily
- Deglet Nour oily treated
- Deglet Nour semi-dryer
- Deglet Nour semi-dryer treated
- Deglet Nour semi-oily
- Deglet Nour semi-oily treated
- Kenta
- Kintichi

## Fonctionnalités

- Téléchargement et gestion du jeu de données via KaggleHub
- Prétraitement et amélioration des images
- Modèle CNN pour la classification
- Validation croisée et augmentation de données
- Évaluation des performances avec matrices de confusion et courbes ROC

## Structure du projet

```
classification/
├── AI_project_(4).ipynb      # Notebook principal contenant tout le code
├── README.md                 # Ce fichier
├── requirements.txt          # Dépendances du projet
└── date_classifier.py        # Script Python pour exécuter la classification
```

## Installation

1. Clonez ce dépôt:
```bash
cd classification
```

2. Installez les dépendances:
```bash
pip install -r requirements.txt
```

3. Téléchargez le jeu de données:
Le jeu de données sera automatiquement téléchargé lors de l'exécution du notebook ou du script Python.

## Utilisation

### Via Jupyter Notebook

Ouvrez et exécutez le notebook `AI_project_(4).ipynb`:
```bash
jupyter notebook AI_project_(4).ipynb
```

### Via Script Python

Exécutez le script Python:
```bash
python date_classifier.py
```

## Résultats

Le modèle atteint une précision de test d'environ 58%, avec des performances variables selon les variétés de dattes. Les résultats détaillés sont disponibles dans le notebook, y compris:
- Matrices de confusion
- Rapports de classification
- Courbes d'apprentissage

## Techniques utilisées

- Prétraitement d'images (redimensionnement, normalisation, amélioration du contraste)
- Augmentation de données (rotation, cisaillement, zoom, retournement)
- Réseaux de neurones convolutifs (CNN)
- Validation croisée stratifiée
- Métriques d'évaluation avancées

