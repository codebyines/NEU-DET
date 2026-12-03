"""
Test simple pour vérifier que le stacking OOF fonctionne
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.base import clone

print("Test du Stacking OOF...")
print("-" * 60)

# Charger les données
print("\n1. Chargement des données...")
X_train = np.load('data/features_nbr1/hog_lbp_train.npy')
y_train = np.load('data/features_nbr2/y_train.npy')
X_test = np.load('data/features_nbr1/hog_lbp_test.npy')
y_test = np.load('data/features_nbr2/y_test.npy')

print(f"   Train: {X_train.shape}, Test: {X_test.shape}")

# Créer un modèle simple
print("\n2. Test OOF avec Random Forest...")
model_template = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)

# Générer les prédictions OOF
n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
oof_train_proba = np.zeros((len(y_train), 6))

print(f"   Génération des prédictions OOF ({n_folds} folds)...")
for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
    X_fold_train, X_fold_val = X_train[train_idx], X_train[val_idx]
    y_fold_train = y_train[train_idx]
    
    model_fold = clone(model_template)
    model_fold.fit(X_fold_train, y_fold_train)
    oof_train_proba[val_idx] = model_fold.predict_proba(X_fold_val)
    
    print(f"     Fold {fold_idx+1}/{n_folds} terminé")

# Vérifier la qualité des prédictions OOF
oof_pred_classes = np.argmax(oof_train_proba, axis=1)
oof_accuracy = accuracy_score(y_train, oof_pred_classes)
print(f"\n   ✅ OOF Accuracy: {oof_accuracy:.4f}")

# Entraîner sur tout le train pour le test
print("\n3. Entraînement sur tout le train...")
model_full = clone(model_template)
model_full.fit(X_train, y_train)
test_proba = model_full.predict_proba(X_test)

# Meta-modèle simple
print("\n4. Entraînement du meta-modèle...")
meta_model = LogisticRegression(max_iter=1000, random_state=42)
meta_model.fit(oof_train_proba, y_train)

# Prédiction finale
y_pred_test = meta_model.predict(test_proba)
test_accuracy = accuracy_score(y_test, y_pred_test)

print(f"\n5. RÉSULTAT FINAL")
print(f"   Test Accuracy (meta-modèle): {test_accuracy:.4f}")

# Comparer avec le modèle de base seul
y_pred_base = model_full.predict(X_test)
base_accuracy = accuracy_score(y_test, y_pred_base)
print(f"   Test Accuracy (modèle de base seul): {base_accuracy:.4f}")

improvement = (test_accuracy - base_accuracy) * 100
print(f"\n   Amélioration: {improvement:+.2f}%")

print("\n" + "=" * 60)
print("✅ Test OOF réussi!")
print("=" * 60)
