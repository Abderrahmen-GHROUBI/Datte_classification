#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Classification des Variétés de Dattes Tunisiennes
================================================
Ce script implémente un modèle de classification d'images pour identifier
différentes variétés de dattes tunisiennes.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, AveragePooling2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# Vérifier si GPU est disponible
print("Num GPUs Available: ", len(tf.config.experimental.list_physical_devices('GPU')))
print("Num CPUs Available: ", len(tf.config.experimental.list_physical_devices('CPU')))

def download_dataset():
    """Télécharge le jeu de données depuis Kaggle."""
    try:
        import kagglehub
        path = kagglehub.dataset_download("rahmaabed/croped-date-dataset")
        print(f"Jeu de données téléchargé à: {path}")
        return path
    except Exception as e:
        print(f"Erreur lors du téléchargement du jeu de données: {e}")
        return None

def count_files_in_subdirs(directory, set_name):
    """Compte le nombre de fichiers dans chaque sous-répertoire."""
    counts = {}
    for item in os.listdir(directory):
        item_path = os.path.join(directory, item)
        if os.path.isdir(item_path):
            counts[item] = len(os.listdir(item_path))
    df = pd.DataFrame(counts, index=[set_name])
    return df

def get_image_paths_and_classes(directory, set_name):
    """Génère un DataFrame avec les noms de classes et chemins de fichiers d'images."""
    data = []
    for class_name in os.listdir(directory):
        class_path = os.path.join(directory, class_name)
        if os.path.isdir(class_path):
            for file_name in os.listdir(class_path):
                file_path = os.path.join(class_path, file_name)
                data.append({"Set": set_name, "Class": class_name, "FilePath": file_path})
    return pd.DataFrame(data)

def enhance_image(image_path, new_width=224, new_height=224):
    """Améliore la qualité de l'image."""
    # Charger l'image
    img = cv2.imread(image_path, cv2.IMREAD_ANYCOLOR)

    if img is None:
        raise ValueError(f"Impossible de charger l'image à {image_path}")

    # Redimensionner l'image
    resized_img = cv2.resize(img, (new_width, new_height))

    # Normaliser pour améliorer le contraste
    normalized_img = cv2.normalize(resized_img, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    # Accentuer l'image à l'aide d'un noyau
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    sharpened_img = cv2.filter2D(normalized_img, -1, kernel)

    # Appliquer CLAHE (Contrast Limited Adaptive Histogram Equalization) pour une meilleure mise au point
    lab = cv2.cvtColor(sharpened_img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    enhanced_img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    return enhanced_img

def build_model(width=224, height=224, num_classes=11):
    """Construit le modèle CNN."""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(width, height, 3)),
        AveragePooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                 loss='sparse_categorical_crossentropy',
                 metrics=['accuracy'])
    
    return model

def plot_training_history(history):
    """Affiche l'historique d'entraînement."""
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']

    epochs_range = range(len(acc))

    plt.figure(figsize=(20, 5))

    # Tracer la précision d'entraînement et de validation
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    # Tracer la perte d'entraînement et de validation
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')

    plt.savefig('training_history.png')
    plt.show()

def main():
    """Fonction principale."""
    # Télécharger le jeu de données
    dataset_path = download_dataset()
    if dataset_path is None:
        print("Impossible de continuer sans le jeu de données.")
        return

    # Chemins vers les sous-répertoires
    dataset_path = os.path.join(dataset_path, 'Date_Dataset')
    train_dir = os.path.join(dataset_path, 'Train')
    test_dir = os.path.join(dataset_path, 'Test')
    val_dir = os.path.join(dataset_path, 'Validation')

    # Compter les fichiers dans chaque sous-ensemble
    train_count = count_files_in_subdirs(train_dir, 'train')
    test_count = count_files_in_subdirs(test_dir, 'test')
    val_count = count_files_in_subdirs(val_dir, 'validation')

    print("Nombre de fichiers dans l'ensemble d'entraînement:\n", train_count)
    print("Nombre de fichiers dans l'ensemble de test:\n", test_count)
    print("Nombre de fichiers dans l'ensemble de validation:\n", val_count)

    # Générer un DataFrame pour les chemins de fichiers et les classes
    train_data = get_image_paths_and_classes(train_dir, 'train')
    test_data = get_image_paths_and_classes(test_dir, 'test')
    val_data = get_image_paths_and_classes(val_dir, 'validation')

    # Combiner toutes les données en un seul DataFrame
    all_data = pd.concat([train_data, test_data, val_data], ignore_index=True)
    
    # Sauvegarder le DataFrame dans un fichier CSV
    all_data.to_csv("dataset_file_paths_and_classes.csv", index=False)

    # Prétraiter les images
    data = []
    width, height = 224, 224
    
    print("Prétraitement des images...")
    for _, row in all_data.iterrows():
        image = enhance_image(row['FilePath'], width, height)
        image_array = img_to_array(image) / 255.0  # Normalisation
        data.append((image_array, row['Class']))

    # Conversion en numpy arrays
    images, labels = zip(*data)
    images = np.array(images)
    labels = np.array(labels)

    # Encodage des labels
    label_encoder = LabelEncoder()
    labels_encoded = label_encoder.fit_transform(labels)

    # Division des ensembles
    train_images = images[all_data['Set'] == 'train']
    train_labels = labels_encoded[all_data['Set'] == 'train']
    val_images = images[all_data['Set'] == 'validation']
    val_labels = labels_encoded[all_data['Set'] == 'validation']
    test_images = images[all_data['Set'] == 'test']
    test_labels = labels_encoded[all_data['Set'] == 'test']

    # Augmentation des données
    datagen = ImageDataGenerator(
        rotation_range=20,
        shear_range=0.2,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    # Construire le modèle
    model = build_model(width, height, len(label_encoder.classes_))
    model.summary()

    # Configuration de la validation croisée
    kfold = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)

    # Effectuer la validation croisée avec augmentation des données
    for train_index, val_index in kfold.split(train_images, train_labels):
        train_images_fold, val_images_fold = train_images[train_index], train_images[val_index]
        train_labels_fold, val_labels_fold = train_labels[train_index], train_labels[val_index]

        # Adapter le générateur de données sur les données d'entraînement
        datagen.fit(train_images_fold)

        # Entraîner le modèle en utilisant les données augmentées
        history = model.fit(
            datagen.flow(train_images_fold, train_labels_fold, batch_size=32),
            validation_data=(val_images_fold, val_labels_fold),
            epochs=8
        )

    # Tracer l'historique d'entraînement
    plot_training_history(history)

    # Évaluer le modèle sur l'ensemble de test
    test_loss, test_accuracy = model.evaluate(test_images, test_labels)
    print(f"Perte de test: {test_loss:.4f}")
    print(f"Précision de test: {test_accuracy:.4f}")

    # Générer des prédictions pour l'ensemble de test
    predictions = model.predict(test_images)
    predicted_classes = np.argmax(predictions, axis=1)

    # Rapport de classification
    class_names = label_encoder.classes_
    print("Rapport de classification:")
    print(classification_report(test_labels, predicted_classes, target_names=class_names))

    # Matrice de confusion
    conf_matrix = confusion_matrix(test_labels, predicted_classes)
    disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=class_names)
    plt.figure(figsize=(12, 10))
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Matrice de confusion")
    plt.savefig('confusion_matrix.png')
    plt.show()

    # Sauvegarder le modèle
    model.save('date_classification_model.h5')
    print("Modèle sauvegardé sous 'date_classification_model.h5'")

if __name__ == "__main__":
    main() 