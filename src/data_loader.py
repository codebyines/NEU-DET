"""
data_loader.py — Chargement reproductible et augmentation du dataset NEU-DET.
Rôle : Nbr1 (Données & Infrastructure)
"""

import os
import cv2
import numpy as np
import pandas as pd


CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]


def load_splits_from_csv(splits_csv, image_dirs):
    """
    Charge les ensembles train / val / test à partir du fichier neu_det_splits.csv
    afin de garantir que tous les membres utilisent exactement le même découpage
    (70% train / 15% val / 15% test, sans fuite de données).

    Args:
        splits_csv (str): Chemin vers neu_det_splits.csv.
        image_dirs (list[str]): Liste des dossiers contenant les sous-dossiers de classes
            (ex: [TRAIN_DIR, VAL_DIR] sur Kaggle).

    Returns:
        dict: Dictionnaire contenant X_train, y_train, X_val, y_val, X_test, y_test.
    """
    df = pd.read_csv(splits_csv)
    splits = {}

    for split_name in ["train", "val", "test"]:
        df_sub = df[df["split"] == split_name]
        images, labels = [], []

        for _, row in df_sub.iterrows():
            cls_name = row["class"]
            fname = row["filename"]
            label = int(row["label"])

            img = None
            for base_dir in image_dirs:
                path = os.path.join(base_dir, cls_name, fname)
                if os.path.exists(path):
                    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                    break

            if img is None:
                raise FileNotFoundError(
                    f"Image introuvable : {cls_name}/{fname} dans {image_dirs}"
                )

            images.append(img)
            labels.append(label)

        splits[f"X_{split_name}"] = np.array(images)
        splits[f"y_{split_name}"] = np.array(labels)

    return splits


def augment_image(image, seed=None):
    """
    Applique 5 transformations à une image (originale + flips + rotations ±90° + bruit gaussien).
    À utiliser uniquement sur l'ensemble d'entraînement.
    """
    if seed is not None:
        np.random.seed(seed)

    h, w = image.shape
    versions = [
        image,
        cv2.flip(image, 1),
        cv2.flip(image, 0),
    ]

    m_pos90 = cv2.getRotationMatrix2D((w // 2, h // 2), 90, 1.0)
    m_neg90 = cv2.getRotationMatrix2D((w // 2, h // 2), -90, 1.0)
    versions.append(cv2.warpAffine(image, m_pos90, (w, h)))
    versions.append(cv2.warpAffine(image, m_neg90, (w, h)))

    noise = np.random.normal(0, 15, image.shape).astype(np.int16)
    noisy_img = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    versions.append(noisy_img)

    return versions


def augment_dataset(X, y, seed=42):
    """Multiplie par 6 un ensemble (images, labels) via augment_image."""
    np.random.seed(seed)
    X_aug, y_aug = [], []

    for img, lbl in zip(X, y):
        for v in augment_image(img):
            X_aug.append(v)
            y_aug.append(lbl)

    return np.array(X_aug), np.array(y_aug)
