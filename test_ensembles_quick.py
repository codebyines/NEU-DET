"""
test_ensembles_quick.py - Test rapide des ensembles
Responsable: Nbr3
Date: 10 décembre 2024

Ce script teste rapidement le chargement des données et l'entraînement
d'un modèle simple pour vérifier que tout fonctionne.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import sys
import os

# Seed pour reproductibilité
SEED = 42

print("="*80)
print("TEST RAPIDE - ENSEMBLES NBR3")
print("="*80)

# Classes NEU-DET
CLASSES = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']

try:
    # 1. Chargement des features
    print("\n📂 ÉTAPE 1: Chargement des features...")
    
    print("  → Features HOG/LBP (Nbr1)...")
    X_train_hog = np.load('data/features_nbr1/hog_lbp_train.npy')
    X_val_hog = np.load('data/features_nbr1/hog_lbp_val.npy')
    X_test_hog = np.load('data/features_nbr1/hog_lbp_test.npy')
    
    print("  → Features AE (Nbr2)...")
    X_train_ae = np.load('data/features_nbr2/latent_vectors_ae_train.npy')
    X_val_ae = np.load('data/features_nbr2/latent_vectors_ae_val.npy')
    X_test_ae = np.load('data/features_nbr2/latent_vectors_ae_test.npy')
    
    print("  → Features DINO (Nbr2)...")
    X_train_dino = np.load('data/features_nbr2/latent_vectors_dino_train.npy')
    X_val_dino = np.load('data/features_nbr2/latent_vectors_dino_val.npy')
    X_test_dino = np.load('data/features_nbr2/latent_vectors_dino_test.npy')
    
    print("  → Labels...")
    y_train = np.load('data/features_nbr2/y_train.npy')
    y_val = np.load('data/features_nbr2/y_val.npy')
    y_test = np.load('data/features_nbr2/y_test.npy')
    
    print("\n✅ Chargement réussi !")
    
    # 2. Vérification des dimensions
    print("\n📊 ÉTAPE 2: Vérification des dimensions...")
    print(f"\nHOG/LBP:")
    print(f"  Train: {X_train_hog.shape}")
    print(f"  Val:   {X_val_hog.shape}")
    print(f"  Test:  {X_test_hog.shape}")
    
    print(f"\nAutoencodeur (AE):")
    print(f"  Train: {X_train_ae.shape}")
    print(f"  Val:   {X_val_ae.shape}")
    print(f"  Test:  {X_test_ae.shape}")
    
    print(f"\nDINO:")
    print(f"  Train: {X_train_dino.shape}")
    print(f"  Val:   {X_val_dino.shape}")
    print(f"  Test:  {X_test_dino.shape}")
    
    print(f"\nLabels:")
    print(f"  Train: {y_train.shape} - Classes: {np.unique(y_train)}")
    print(f"  Val:   {y_val.shape} - Classes: {np.unique(y_val)}")
    print(f"  Test:  {y_test.shape} - Classes: {np.unique(y_test)}")
    
    # Vérification cohérence
    assert X_train_hog.shape[0] == X_train_ae.shape[0] == X_train_dino.shape[0] == y_train.shape[0]
    assert X_val_hog.shape[0] == X_val_ae.shape[0] == X_val_dino.shape[0] == y_val.shape[0]
    assert X_test_hog.shape[0] == X_test_ae.shape[0] == X_test_dino.shape[0] == y_test.shape[0]
    
    print("\n✅ Toutes les dimensions sont cohérentes !")
    
    # 3. Test d'un Random Forest rapide
    print("\n🌲 ÉTAPE 3: Test d'un Random Forest sur HOG/LBP...")
    
    rf = RandomForestClassifier(
        n_estimators=50,  # Réduit pour le test rapide
        max_depth=10,
        random_state=SEED,
        n_jobs=-1,
        oob_score=True
    )
    
    print("  → Entraînement...")
    rf.fit(X_train_hog, y_train)
    
    print(f"  → OOB Score: {rf.oob_score_:.4f}")
    
    # Prédictions
    y_pred_val = rf.predict(X_val_hog)
    y_pred_test = rf.predict(X_test_hog)
    
    # Métriques
    acc_val = accuracy_score(y_val, y_pred_val)
    acc_test = accuracy_score(y_test, y_pred_test)
    f1_val = f1_score(y_val, y_pred_val, average='macro')
    f1_test = f1_score(y_test, y_pred_test, average='macro')
    
    print(f"\n📊 Résultats:")
    print(f"  Validation - Accuracy: {acc_val:.4f} | F1-macro: {f1_val:.4f}")
    print(f"  Test       - Accuracy: {acc_test:.4f} | F1-macro: {f1_test:.4f}")
    
    # Matrice de confusion
    cm = confusion_matrix(y_test, y_pred_test)
    print(f"\n  Matrice de confusion (Test):")
    print(cm)
    
    print("\n✅ Test réussi !")
    
    # 4. Résumé
    print("\n" + "="*80)
    print("RÉSUMÉ DU TEST")
    print("="*80)
    print("\n✅ SUCCÈS - Tout fonctionne correctement !")
    print("\nVous avez:")
    print(f"  • {X_train_hog.shape[0]} échantillons d'entraînement")
    print(f"  • {X_val_hog.shape[0]} échantillons de validation")
    print(f"  • {X_test_hog.shape[0]} échantillons de test")
    print(f"  • 3 types de features (HOG/LBP: {X_train_hog.shape[1]}D, AE: {X_train_ae.shape[1]}D, DINO: {X_train_dino.shape[1]}D)")
    print(f"  • {len(np.unique(y_train))} classes à prédire")
    
    print("\n🚀 PROCHAINES ÉTAPES:")
    print("  1. Ouvrir Jupyter: jupyter notebook")
    print("  2. Lancer le notebook: notebooks/05_ensembles_nbr3.ipynb")
    print("  3. Exécuter toutes les cellules: Cell → Run All")
    
    print("\n" + "="*80)
    print("✅ Vous êtes prêt à lancer le notebook complet !")
    print("="*80)
    
except FileNotFoundError as e:
    print(f"\n❌ ERREUR: Fichier non trouvé")
    print(f"   {e}")
    print("\n💡 Solution:")
    print("   Vérifiez que vous êtes dans le bon dossier (NEU-DET-main)")
    print("   et que les features ont bien été générées par Nbr1 et Nbr2.")
    sys.exit(1)
    
except Exception as e:
    print(f"\n❌ ERREUR: {type(e).__name__}")
    print(f"   {e}")
    sys.exit(1)
