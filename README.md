# NEU-DET : reconnaissance des défauts de surface métallique

Projet du module **Pattern Recognition** (Master 2 I2A, UMBB) : un pipeline complet, des descripteurs classiques jusqu'à la détection et la segmentation, sur le dataset industriel NEU-DET.

**Message principal :** classer une image entière de NEU-DET est presque résolu par un modèle pré-entraîné (100 % en test pour DINO et ResNet-50 fine-tuné). Le vrai défi est de **localiser** le défaut : la détection YOLOv8 plafonne à 0,777 en mAP50 et la segmentation U-Net à 0,66 en IoU.

## Dataset

- **NEU-DET** (Northeastern University surface defect database, K. Song et Y. Yan, 2013) : 1 800 images en niveaux de gris, 200 × 200 pixels, 6 classes de 300 images, annotées par boîtes englobantes (XML). Usage académique.
- Copie utilisée : Kaggle [`kaustubhdikshit/neu-surface-defect-database`](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database), placée dans `data/raw/NEU-DET/`.
- Classes : crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches.
- **Split unique** stratifié 70/15/15, seed 42, sans fuite de données : `data/neu_det_splits.csv` (1 260 train, 270 validation, 270 test). Toutes les méthodes utilisent ce même fichier.

## Résultats principaux (jeu de test)

| Famille | Méthode | Résultat test | Détails |
| --- | --- | --- | --- |
| Baseline | HOG + LBP (PCA 150) + SVM RBF | Accuracy 85,6 %, F1 macro 85,2 % | `reports/baseline_metrics.json` |
| Baseline | HOG + LBP (PCA 150) + KNN (K = 5) | Accuracy 72,2 % | idem |
| Représentations apprises | Autoencodeur 128D, linear probing | Accuracy 57,4 % (SVM RBF : 83,7 %) | `reports/nbr2/` |
| Représentations apprises | DINO ViT-S/8, linear probing | Accuracy 100 % | `reports/nbr2/` |
| Robustesse | DINO sur images de test dégradées (flou, bruit, assombrissement) | Accuracy 79,63 % | `notebooks/neu-det-autoencoder-dino-nbr2.ipynb` |
| Représentations apprises | ResNet-50 gelé / fine-tuné | 98,15 % / 100 % | `reports/nbr4_resnet50/` |
| Ensembles | Random Forest / Bagging (HOG/LBP) | 85,56 % / 84,44 % (score OOB 85,56 % / 85,08 %) | `reports/README.md` |
| Ensembles | XGBoost sur HOG/LBP · AE · DINO | 87,04 % · 81,48 % · 99,63 % | `reports/comparison_test.csv` |
| Ensembles | Stacking 5-fold out-of-fold | Accuracy 99,63 % | `reports/comparison_test.csv` |
| CBIR | Recherche par similarité cosinus (requêtes test, galerie train) | P@5 : DINO 0,997 · ResNet-50 0,992 · HOG+LBP 0,756 · AE 0,561 | `reports/CBiR_nbr5/` |
| Détection | YOLOv8n | mAP50 0,777 · mAP50-95 0,461 | `reports/YOLO_Results/` |
| Segmentation | U-Net (pseudo-masques issus des boîtes) | IoU 0,659 · Dice 0,790 | `reports/nbr4_unet/` |
| Explicabilité | ResNet-18 + Grad-CAM | Accuracy 100 % (validation) | `reports/ResNet18_GradCAM_Results/` |

## Challenges et limites

- **Classes proches** : le SVM confond scratches et inclusion (10 erreurs), patches et pitted_surface (9 erreurs).
- **Localisation difficile** : crazing est bien classé mais mal localisé (AP50 0,44 avec YOLOv8, IoU 0,54 avec le U-Net), car ses fissures sont diffuses.
- **Pas de vrais masques** : NEU-DET ne fournit que des boîtes ; le U-Net apprend sur des pseudo-masques rectangulaires, donc ses scores mesurent l'accord avec ces rectangles.
- **Plafond de la classification** : avec DINO, le stacking égale XGBoost sans le dépasser.
- **Robustesse** : DINO passe de 100 % à 79,63 % sur des images de test dégradées ; le modèle n'est pas invariant aux conditions d'acquisition.
- **Doublon dans le dataset d'origine** : `patches_105.jpg` (validation) est identique à `patches_101.jpg` (train). Le test n'est pas touché ; ResNet-50 et U-Net ont utilisé une variante du split sans ce doublon (269 images de validation).
- **Saturation** : avec 270 images de test, une erreur vaut 0,37 point ; l'écart entre 99,63 % et 100 % n'est pas significatif.
- **Grad-CAM** n'est évalué qu'en validation.

## Organisation du dépôt

| Fichier | Membre | Contenu | Où l'exécuter |
| --- | --- | --- | --- |
| `notebooks/neu-det-baseline-nbr1.ipynb` | Nbr1 | Split, HOG + LBP, PCA, SVM et KNN | Kaggle ou local (CPU) |
| `notebooks/neu-det-autoencoder-dino-nbr2.ipynb` | Nbr2 | Autoencodeur convolutif, features DINO, PCA / t-SNE | Kaggle (GPU) |
| `notebooks/nbr2-comparaison-representations.ipynb` | Nbr2 | Linear probing, SVM, KNN, silhouette, t-SNE | Local (CPU) |
| `notebooks/05_ensembles_nbr3.ipynb` | Nbr3 | Random Forest, Bagging (OOB), XGBoost, Gradient Boosting | Local (CPU) |
| `run_complete_nbr3_experiments.py` | Nbr3 | Expériences complètes Nbr3, dont le **stacking 5-fold out-of-fold** officiel | Local (CPU) |
| `notebooks/CBiR_NBR5.ipynb` | Nbr5 | CBIR : 4 représentations, P@k, mAP, ablation des distances, pires requêtes | Local (CPU) |
| `notebooks/nbr4-resnet50-two-experiments-kaggle-1.ipynb` | Nbr4 | ResNet-50 gelé vs fine-tuné | Kaggle (GPU) |
| `notebooks/nbr4-yolov8-experiment.ipynb` | Nbr4 | Détection YOLOv8 | Kaggle (GPU) |
| `notebooks/neu-det-unet-semantic-segmentation.ipynb` | Nbr4 | Segmentation U-Net | Kaggle (GPU) |
| `notebooks/nbr4_ResNet18_GradCAM.ipynb` | Nbr4 | ResNet-18 et cartes Grad-CAM | Kaggle (GPU) |

- `data/` : images brutes, split, features partagées (`features_nbr1/` HOG+LBP, `features_nbr2/` AE et DINO, dans le même ordre que le split).
- `src/` : `data_loader.py` (chargement du split), `ensembles.py` (fonctions d'ensembles).
- `reports/` : métriques (CSV, JSON) et figures de chaque partie.

## Reproduire

```bash
pip install -r requirements.txt
jupyter notebook                          # ouvrir le notebook voulu
python run_complete_nbr3_experiments.py   # ensembles + stacking out-of-fold
```

- Seed fixe partout (`SEED = 42`).
- Les notebooks marqués Kaggle (GPU) attendent le dataset monté dans `/kaggle/input/` : adapter le chemin en tête de notebook pour une exécution locale.
- Les notebooks Nbr3, le CBIR et la comparaison Nbr2 relisent les features déjà calculées dans `data/features_nbr1/` et `data/features_nbr2/`, sans GPU.
