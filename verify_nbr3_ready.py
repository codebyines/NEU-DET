"""
Script de vérification pour NBR3
Vérifie que toutes les dépendances et données sont présentes
"""

import os
import sys
from pathlib import Path

print("="*80)
print("VÉRIFICATION DE L'ENVIRONNEMENT NBR3")
print("="*80)

errors = []
warnings = []
success = []

# 1. Vérifier Python
print("\n1. Version Python")
print("-"*80)
python_version = sys.version_info
print(f"   Python {python_version.major}.{python_version.minor}.{python_version.micro}")
if python_version.major >= 3 and python_version.minor >= 7:
    success.append("✅ Python version OK (>= 3.7)")
else:
    errors.append("❌ Python version trop ancienne (besoin >= 3.7)")

# 2. Vérifier les librairies
print("\n2. Librairies Python")
print("-"*80)

required_libs = {
    'numpy': 'np',
    'pandas': 'pd',
    'matplotlib': 'plt',
    'seaborn': 'sns',
    'sklearn': 'sklearn',
    'xgboost': 'xgb'
}

for lib_name, import_name in required_libs.items():
    try:
        if import_name == 'plt':
            import matplotlib.pyplot as plt
        elif import_name == 'sns':
            import seaborn as sns
        elif import_name == 'np':
            import numpy as np
        elif import_name == 'pd':
            import pandas as pd
        elif import_name == 'sklearn':
            import sklearn
        elif import_name == 'xgb':
            import xgboost as xgb
        
        print(f"   ✅ {lib_name}")
        success.append(f"✅ {lib_name} installé")
    except ImportError:
        print(f"   ❌ {lib_name} manquant")
        errors.append(f"❌ {lib_name} non installé - pip install {lib_name}")

# 3. Vérifier les données
print("\n3. Fichiers de Features")
print("-"*80)

feature_files = [
    'data/features_nbr1/hog_lbp_train.npy',
    'data/features_nbr1/hog_lbp_val.npy',
    'data/features_nbr1/hog_lbp_test.npy',
    'data/features_nbr2/latent_vectors_ae_train.npy',
    'data/features_nbr2/latent_vectors_ae_val.npy',
    'data/features_nbr2/latent_vectors_ae_test.npy',
    'data/features_nbr2/latent_vectors_dino_train.npy',
    'data/features_nbr2/latent_vectors_dino_val.npy',
    'data/features_nbr2/latent_vectors_dino_test.npy',
    'data/features_nbr2/y_train.npy',
    'data/features_nbr2/y_val.npy',
    'data/features_nbr2/y_test.npy'
]

missing_files = []
for file_path in feature_files:
    if os.path.exists(file_path):
        # Vérifier la taille
        size_mb = os.path.getsize(file_path) / (1024 * 1024)
        print(f"   ✅ {file_path} ({size_mb:.2f} MB)")
        success.append(f"✅ {file_path} présent")
    else:
        print(f"   ❌ {file_path} manquant")
        errors.append(f"❌ {file_path} non trouvé")
        missing_files.append(file_path)

if missing_files:
    warnings.append("⚠️  Fichiers manquants - Contactez Nbr1/Nbr2 pour les features")

# 4. Vérifier les scripts
print("\n4. Scripts NBR3")
print("-"*80)

scripts = [
    'run_complete_nbr3_experiments.py',
    'test_oof_stacking_simple.py',
    'notebooks/05_ensembles_nbr3.ipynb'
]

for script in scripts:
    if os.path.exists(script):
        print(f"   ✅ {script}")
        success.append(f"✅ {script} présent")
    else:
        print(f"   ⚠️  {script} manquant")
        warnings.append(f"⚠️  {script} non trouvé")

# 5. Vérifier le dossier reports
print("\n5. Dossier de Sortie")
print("-"*80)

if os.path.exists('reports'):
    print("   ✅ reports/ existe")
    success.append("✅ Dossier reports/ existe")
else:
    print("   ⚠️  reports/ n'existe pas (sera créé)")
    warnings.append("⚠️  reports/ sera créé lors de l'exécution")

if os.path.exists('reports/nbr3'):
    print("   ⚠️  reports/nbr3/ existe déjà")
    warnings.append("⚠️  reports/nbr3/ existe - les fichiers seront écrasés")
else:
    print("   ✅ reports/nbr3/ sera créé")
    success.append("✅ reports/nbr3/ sera créé")

# 6. Test d'import rapide
print("\n6. Test d'Import des Données")
print("-"*80)

if not missing_files:
    try:
        import numpy as np
        X_train = np.load('data/features_nbr1/hog_lbp_train.npy')
        y_train = np.load('data/features_nbr2/y_train.npy')
        
        print(f"   ✅ Chargement réussi")
        print(f"   ✅ Shape X_train: {X_train.shape}")
        print(f"   ✅ Shape y_train: {y_train.shape}")
        print(f"   ✅ Classes: {np.unique(y_train)}")
        success.append("✅ Import des données OK")
    except Exception as e:
        print(f"   ❌ Erreur lors du chargement: {e}")
        errors.append(f"❌ Impossible de charger les données")
else:
    print("   ⚠️  Impossible de tester (fichiers manquants)")
    warnings.append("⚠️  Test d'import ignoré")

# RÉSUMÉ FINAL
print("\n" + "="*80)
print("RÉSUMÉ")
print("="*80)

print(f"\n✅ Succès: {len(success)}")
print(f"⚠️  Avertissements: {len(warnings)}")
print(f"❌ Erreurs: {len(errors)}")

if errors:
    print("\n" + "="*80)
    print("ERREURS À CORRIGER:")
    print("="*80)
    for error in errors[:10]:  # Limiter à 10
        print(f"  {error}")
    
    if 'numpy' in str(errors) or 'pandas' in str(errors) or 'sklearn' in str(errors):
        print("\n💡 Pour installer les librairies manquantes:")
        print("   pip install numpy pandas matplotlib seaborn scikit-learn xgboost")

if warnings:
    print("\n" + "="*80)
    print("AVERTISSEMENTS:")
    print("="*80)
    for warning in warnings[:10]:
        print(f"  {warning}")

# Verdict final
print("\n" + "="*80)
if not errors:
    print("🎉 ENVIRONNEMENT PRÊT!")
    print("="*80)
    print("\n Vous pouvez lancer:")
    print("   python run_complete_nbr3_experiments.py")
    print("\n   ou")
    print("   python test_oof_stacking_simple.py  (test rapide)")
elif len(errors) <= 3:
    print("⚠️  ENVIRONNEMENT PRESQUE PRÊT")
    print("="*80)
    print("\nCorrection nécessaire (voir erreurs ci-dessus)")
else:
    print("❌ ENVIRONNEMENT PAS PRÊT")
    print("="*80)
    print("\nPlusieurs corrections nécessaires")

print("\n" + "="*80)
