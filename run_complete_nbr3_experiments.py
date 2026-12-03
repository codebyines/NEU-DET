"""
Script complet pour les expériences Nbr3 avec stacking OOF correct
Responsable: Nbr3
Date: Décembre 2024

Ce script:
1. Charge toutes les features (HOG/LBP, AE, DINO)
2. Entraîne tous les modèles d'ensemble
3. Implémente le stacking avec 5-fold OOF correct
4. Génère un tableau comparatif complet (Accuracy, Precision, Recall, F1, Training Time)
5. Sauvegarde toutes les matrices de confusion
6. Crée des graphiques comparatifs
7. Sauvegarde tout dans reports/nbr3/
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import time
import os
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier, BaggingClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report)
import warnings
warnings.filterwarnings('ignore')

# Configuration
SEED = 42
np.random.seed(SEED)
CLASSES = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']

# Créer le dossier reports/nbr3
OUTPUT_DIR = Path('reports/nbr3')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("="*80)
print("EXPÉRIENCES COMPLÈTES NBR3 - ENSEMBLES ET STACKING")
print("="*80)


# ========================================
# 1. CHARGEMENT DES FEATURES
# ========================================
print("\n1. CHARGEMENT DES FEATURES")
print("-"*80)

print("  → HOG/LBP (Nbr1)...")
X_train_hog = np.load('data/features_nbr1/hog_lbp_train.npy')
X_val_hog = np.load('data/features_nbr1/hog_lbp_val.npy')
X_test_hog = np.load('data/features_nbr1/hog_lbp_test.npy')

print("  → Autoencodeur (Nbr2)...")
X_train_ae = np.load('data/features_nbr2/latent_vectors_ae_train.npy')
X_val_ae = np.load('data/features_nbr2/latent_vectors_ae_val.npy')
X_test_ae = np.load('data/features_nbr2/latent_vectors_ae_test.npy')

print("  → DINO (Nbr2)...")
X_train_dino = np.load('data/features_nbr2/latent_vectors_dino_train.npy')
X_val_dino = np.load('data/features_nbr2/latent_vectors_dino_val.npy')
X_test_dino = np.load('data/features_nbr2/latent_vectors_dino_test.npy')

print("  → Labels...")
y_train = np.load('data/features_nbr2/y_train.npy')
y_val = np.load('data/features_nbr2/y_val.npy')
y_test = np.load('data/features_nbr2/y_test.npy')

# Features combinées
X_train_combined = np.concatenate([X_train_hog, X_train_ae, X_train_dino], axis=1)
X_val_combined = np.concatenate([X_val_hog, X_val_ae, X_val_dino], axis=1)
X_test_combined = np.concatenate([X_test_hog, X_test_ae, X_test_dino], axis=1)

print(f"\n✅ Features chargées: Train={len(y_train)}, Val={len(y_val)}, Test={len(y_test)}")


# ========================================
# 2. FONCTION D'ÉVALUATION COMPLÈTE
# ========================================
def evaluate_model_complete(y_true, y_pred, model_name):
    """Évalue un modèle et retourne toutes les métriques."""
    return {
        'Model': model_name,
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'Recall': recall_score(y_true, y_pred, average='macro', zero_division=0),
        'F1-Score': f1_score(y_true, y_pred, average='macro', zero_division=0)
    }


# ========================================
# 3. ENTRAÎNEMENT DES MODÈLES
# ========================================
print("\n2. ENTRAÎNEMENT DES MODÈLES")
print("-"*80)

results_val = []
results_test = []
confusion_matrices = {}
all_predictions = {}


# --- Random Forest sur HOG/LBP ---
print("\n  → Random Forest (HOG/LBP)")
start_time = time.time()
rf_hog = RandomForestClassifier(
    n_estimators=100, max_depth=20, min_samples_split=5,
    random_state=SEED, n_jobs=-1, oob_score=True
)
rf_hog.fit(X_train_hog, y_train)
training_time_rf = time.time() - start_time

y_pred_val_rf = rf_hog.predict(X_val_hog)
y_pred_test_rf = rf_hog.predict(X_test_hog)

metrics_val = evaluate_model_complete(y_val, y_pred_val_rf, 'Random Forest (HOG/LBP)')
metrics_val['Training Time (s)'] = training_time_rf
results_val.append(metrics_val)

metrics_test = evaluate_model_complete(y_test, y_pred_test_rf, 'Random Forest (HOG/LBP)')
metrics_test['Training Time (s)'] = training_time_rf
results_test.append(metrics_test)

confusion_matrices['Random Forest (HOG/LBP)'] = confusion_matrix(y_test, y_pred_test_rf)
all_predictions['Random Forest (HOG/LBP)'] = y_pred_test_rf
print(f"     OOB Score: {rf_hog.oob_score_:.4f} | Test Acc: {metrics_test['Accuracy']:.4f} | Time: {training_time_rf:.2f}s")


# --- Bagging sur HOG/LBP ---
print("\n  → Bagging (HOG/LBP)")
start_time = time.time()
bagging_hog = BaggingClassifier(
    n_estimators=100, max_samples=0.8, max_features=0.8,
    random_state=SEED, n_jobs=-1, oob_score=True
)
bagging_hog.fit(X_train_hog, y_train)
training_time_bag = time.time() - start_time

y_pred_val_bag = bagging_hog.predict(X_val_hog)
y_pred_test_bag = bagging_hog.predict(X_test_hog)

metrics_val = evaluate_model_complete(y_val, y_pred_val_bag, 'Bagging (HOG/LBP)')
metrics_val['Training Time (s)'] = training_time_bag
results_val.append(metrics_val)

metrics_test = evaluate_model_complete(y_test, y_pred_test_bag, 'Bagging (HOG/LBP)')
metrics_test['Training Time (s)'] = training_time_bag
results_test.append(metrics_test)

confusion_matrices['Bagging (HOG/LBP)'] = confusion_matrix(y_test, y_pred_test_bag)
all_predictions['Bagging (HOG/LBP)'] = y_pred_test_bag
print(f"     OOB Score: {bagging_hog.oob_score_:.4f} | Test Acc: {metrics_test['Accuracy']:.4f} | Time: {training_time_bag:.2f}s")


# --- XGBoost sur HOG/LBP ---
print("\n  → XGBoost (HOG/LBP)")
start_time = time.time()
xgb_hog = XGBClassifier(
    n_estimators=100, max_depth=6, learning_rate=0.1,
    random_state=SEED, eval_metric='mlogloss', n_jobs=-1
)
xgb_hog.fit(X_train_hog, y_train)
training_time_xgb_hog = time.time() - start_time

y_pred_val_xgb_hog = xgb_hog.predict(X_val_hog)
y_pred_test_xgb_hog = xgb_hog.predict(X_test_hog)

metrics_val = evaluate_model_complete(y_val, y_pred_val_xgb_hog, 'XGBoost (HOG/LBP)')
metrics_val['Training Time (s)'] = training_time_xgb_hog
results_val.append(metrics_val)

metrics_test = evaluate_model_complete(y_test, y_pred_test_xgb_hog, 'XGBoost (HOG/LBP)')
metrics_test['Training Time (s)'] = training_time_xgb_hog
results_test.append(metrics_test)

confusion_matrices['XGBoost (HOG/LBP)'] = confusion_matrix(y_test, y_pred_test_xgb_hog)
all_predictions['XGBoost (HOG/LBP)'] = y_pred_test_xgb_hog
print(f"     Test Acc: {metrics_test['Accuracy']:.4f} | Time: {training_time_xgb_hog:.2f}s")


# --- XGBoost sur Autoencodeur ---
print("\n  → XGBoost (Autoencodeur)")
start_time = time.time()
xgb_ae = XGBClassifier(
    n_estimators=100, max_depth=6, learning_rate=0.1,
    random_state=SEED, eval_metric='mlogloss', n_jobs=-1
)
xgb_ae.fit(X_train_ae, y_train)
training_time_xgb_ae = time.time() - start_time

y_pred_val_xgb_ae = xgb_ae.predict(X_val_ae)
y_pred_test_xgb_ae = xgb_ae.predict(X_test_ae)

metrics_val = evaluate_model_complete(y_val, y_pred_val_xgb_ae, 'XGBoost (Autoencodeur)')
metrics_val['Training Time (s)'] = training_time_xgb_ae
results_val.append(metrics_val)

metrics_test = evaluate_model_complete(y_test, y_pred_test_xgb_ae, 'XGBoost (Autoencodeur)')
metrics_test['Training Time (s)'] = training_time_xgb_ae
results_test.append(metrics_test)

confusion_matrices['XGBoost (Autoencodeur)'] = confusion_matrix(y_test, y_pred_test_xgb_ae)
all_predictions['XGBoost (Autoencodeur)'] = y_pred_test_xgb_ae
print(f"     Test Acc: {metrics_test['Accuracy']:.4f} | Time: {training_time_xgb_ae:.2f}s")


# --- XGBoost sur DINO ---
print("\n  → XGBoost (DINO)")
start_time = time.time()
xgb_dino = XGBClassifier(
    n_estimators=100, max_depth=6, learning_rate=0.1,
    random_state=SEED, eval_metric='mlogloss', n_jobs=-1
)
xgb_dino.fit(X_train_dino, y_train)
training_time_xgb_dino = time.time() - start_time

y_pred_val_xgb_dino = xgb_dino.predict(X_val_dino)
y_pred_test_xgb_dino = xgb_dino.predict(X_test_dino)

metrics_val = evaluate_model_complete(y_val, y_pred_val_xgb_dino, 'XGBoost (DINO)')
metrics_val['Training Time (s)'] = training_time_xgb_dino
results_val.append(metrics_val)

metrics_test = evaluate_model_complete(y_test, y_pred_test_xgb_dino, 'XGBoost (DINO)')
metrics_test['Training Time (s)'] = training_time_xgb_dino
results_test.append(metrics_test)

confusion_matrices['XGBoost (DINO)'] = confusion_matrix(y_test, y_pred_test_xgb_dino)
all_predictions['XGBoost (DINO)'] = y_pred_test_xgb_dino
print(f"     Test Acc: {metrics_test['Accuracy']:.4f} | Time: {training_time_xgb_dino:.2f}s")


# --- Gradient Boosting sur features combinées ---
print("\n  → Gradient Boosting (All Features)")
start_time = time.time()
gbm = GradientBoostingClassifier(
    n_estimators=100, max_depth=5, learning_rate=0.1,
    random_state=SEED
)
gbm.fit(X_train_combined, y_train)
training_time_gbm = time.time() - start_time

y_pred_val_gbm = gbm.predict(X_val_combined)
y_pred_test_gbm = gbm.predict(X_test_combined)

metrics_val = evaluate_model_complete(y_val, y_pred_val_gbm, 'Gradient Boosting (All Features)')
metrics_val['Training Time (s)'] = training_time_gbm
results_val.append(metrics_val)

metrics_test = evaluate_model_complete(y_test, y_pred_test_gbm, 'Gradient Boosting (All Features)')
metrics_test['Training Time (s)'] = training_time_gbm
results_test.append(metrics_test)

confusion_matrices['Gradient Boosting (All Features)'] = confusion_matrix(y_test, y_pred_test_gbm)
all_predictions['Gradient Boosting (All Features)'] = y_pred_test_gbm
print(f"     Test Acc: {metrics_test['Accuracy']:.4f} | Time: {training_time_gbm:.2f}s")


# ========================================
# 4. STACKING AVEC 5-FOLD OOF CORRECT
# ========================================
print("\n3. STACKING AVEC 5-FOLD OUT-OF-FOLD")
print("-"*80)

start_time_stacking = time.time()

# Modèles de base pour le stacking
base_models_config = {
    'RF_HOG': (RandomForestClassifier(n_estimators=100, max_depth=20, random_state=SEED, n_jobs=-1), 
               X_train_hog, X_val_hog, X_test_hog),
    'XGB_HOG': (XGBClassifier(n_estimators=100, max_depth=6, random_state=SEED, eval_metric='mlogloss', n_jobs=-1),
                X_train_hog, X_val_hog, X_test_hog),
    'XGB_AE': (XGBClassifier(n_estimators=100, max_depth=6, random_state=SEED, eval_metric='mlogloss', n_jobs=-1),
               X_train_ae, X_val_ae, X_test_ae),
    'XGB_DINO': (XGBClassifier(n_estimators=100, max_depth=6, random_state=SEED, eval_metric='mlogloss', n_jobs=-1),
                 X_train_dino, X_val_dino, X_test_dino)
}

# Générer les prédictions OOF avec 5-fold CV
print("  → Génération des prédictions Out-of-Fold (5 folds)...")
n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)

oof_train_predictions = []
oof_val_predictions = []
oof_test_predictions = []

for name, (model_template, X_tr, X_v, X_te) in base_models_config.items():
    print(f"     - {name}")
    
    # Prédictions OOF sur train (5-fold CV)
    oof_train_proba = np.zeros((len(y_train), len(CLASSES)))
    
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_tr, y_train)):
        X_fold_train, X_fold_val = X_tr[train_idx], X_tr[val_idx]
        y_fold_train = y_train[train_idx]
        
        # Clone le modèle pour chaque fold
        from sklearn.base import clone
        model_fold = clone(model_template)
        
        model_fold.fit(X_fold_train, y_fold_train)
        oof_train_proba[val_idx] = model_fold.predict_proba(X_fold_val)
    
    # Entraîner sur tout le train pour val et test
    model_full = clone(model_template)
    model_full.fit(X_tr, y_train)
    
    val_proba = model_full.predict_proba(X_v)
    test_proba = model_full.predict_proba(X_te)
    
    oof_train_predictions.append(oof_train_proba)
    oof_val_predictions.append(val_proba)
    oof_test_predictions.append(test_proba)
    
    # Afficher l'accuracy OOF
    oof_acc = accuracy_score(y_train, np.argmax(oof_train_proba, axis=1))
    print(f"       OOF Accuracy: {oof_acc:.4f}")

# Concaténer toutes les prédictions pour créer les meta-features
X_train_meta = np.concatenate(oof_train_predictions, axis=1)
X_val_meta = np.concatenate(oof_val_predictions, axis=1)
X_test_meta = np.concatenate(oof_test_predictions, axis=1)

print(f"\n  → Meta-features shape: {X_train_meta.shape}")

# Entraîner le meta-modèle
print("  → Entraînement du meta-modèle (Logistic Regression)...")
meta_model = LogisticRegression(
    max_iter=1000,
    random_state=SEED,
    solver='lbfgs',
    n_jobs=-1
)
meta_model.fit(X_train_meta, y_train)

# Prédictions finales du stacking
y_pred_val_stack = meta_model.predict(X_val_meta)
y_pred_test_stack = meta_model.predict(X_test_meta)

training_time_stacking = time.time() - start_time_stacking

metrics_val = evaluate_model_complete(y_val, y_pred_val_stack, '🏆 STACKING (5-Fold OOF)')
metrics_val['Training Time (s)'] = training_time_stacking
results_val.append(metrics_val)

metrics_test = evaluate_model_complete(y_test, y_pred_test_stack, '🏆 STACKING (5-Fold OOF)')
metrics_test['Training Time (s)'] = training_time_stacking
results_test.append(metrics_test)

confusion_matrices['STACKING (5-Fold OOF)'] = confusion_matrix(y_test, y_pred_test_stack)
all_predictions['STACKING (5-Fold OOF)'] = y_pred_test_stack

print(f"\n  ✅ Stacking terminé!")
print(f"     Val Acc: {metrics_val['Accuracy']:.4f} | Test Acc: {metrics_test['Accuracy']:.4f}")
print(f"     Total Time: {training_time_stacking:.2f}s")


# ========================================
# 5. CRÉATION DU TABLEAU COMPARATIF
# ========================================
print("\n4. TABLEAU COMPARATIF FINAL")
print("="*80)

df_results_val = pd.DataFrame(results_val)
df_results_test = pd.DataFrame(results_test)

# Arrondir les valeurs
df_results_val = df_results_val.round(4)
df_results_test = df_results_test.round(4)

print("\nRÉSULTATS SUR VALIDATION:")
print(df_results_val.to_string(index=False))

print("\n" + "="*80)
print("RÉSULTATS SUR TEST:")
print(df_results_test.to_string(index=False))
print("="*80)

# Identifier le meilleur modèle
best_idx = df_results_test['Accuracy'].argmax()
best_model_name = df_results_test.iloc[best_idx]['Model']
best_accuracy = df_results_test.iloc[best_idx]['Accuracy']

print(f"\n🏆 MEILLEUR MODÈLE: {best_model_name}")
print(f"   Accuracy: {best_accuracy:.4f}")
print(f"   F1-Score: {df_results_test.iloc[best_idx]['F1-Score']:.4f}")


# ========================================
# 6. SAUVEGARDE DES RÉSULTATS
# ========================================
print("\n5. SAUVEGARDE DES RÉSULTATS")
print("-"*80)

# Sauvegarder les tableaux CSV
df_results_val.to_csv(OUTPUT_DIR / 'comparison_validation.csv', index=False)
df_results_test.to_csv(OUTPUT_DIR / 'comparison_test.csv', index=False)
print(f"  ✅ Tableaux CSV sauvegardés dans {OUTPUT_DIR}/")

# Sauvegarder les résultats en JSON
results_json = {
    'validation': results_val,
    'test': results_test,
    'best_model': {
        'name': best_model_name,
        'accuracy': float(best_accuracy),
        'f1_score': float(df_results_test.iloc[best_idx]['F1-Score'])
    }
}

with open(OUTPUT_DIR / 'results.json', 'w') as f:
    json.dump(results_json, f, indent=2)
print(f"  ✅ Résultats JSON sauvegardés")


# ========================================
# 7. MATRICES DE CONFUSION
# ========================================
print("\n6. GÉNÉRATION DES MATRICES DE CONFUSION")
print("-"*80)

# Créer une figure avec toutes les matrices de confusion
n_models = len(confusion_matrices)
n_cols = 3
n_rows = (n_models + n_cols - 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 6 * n_rows))
axes = axes.flatten() if n_models > 1 else [axes]

for idx, (model_name, cm) in enumerate(confusion_matrices.items()):
    ax = axes[idx]
    
    # Normaliser la matrice pour les pourcentages
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=CLASSES, yticklabels=CLASSES, cbar=False)
    
    # Ajouter l'accuracy dans le titre
    test_metrics = df_results_test[df_results_test['Model'] == model_name.replace('🏆 ', '')]
    if len(test_metrics) > 0:
        acc = test_metrics['Accuracy'].values[0]
        ax.set_title(f'{model_name}\nAccuracy: {acc:.4f}', fontsize=12, fontweight='bold')
    else:
        ax.set_title(model_name, fontsize=12, fontweight='bold')
    
    ax.set_xlabel('Predicted', fontsize=10)
    ax.set_ylabel('True', fontsize=10)
    ax.tick_params(axis='both', labelsize=8)

# Masquer les axes non utilisés
for idx in range(n_models, len(axes)):
    axes[idx].axis('off')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'all_confusion_matrices.png', dpi=300, bbox_inches='tight')
print(f"  ✅ Matrices de confusion sauvegardées: all_confusion_matrices.png")
plt.close()

# Sauvegarder la matrice du meilleur modèle séparément
best_cm = confusion_matrices[best_model_name.replace('🏆 ', '')]
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(best_cm, annot=True, fmt='d', cmap='YlGnBu', ax=ax,
            xticklabels=CLASSES, yticklabels=CLASSES, cbar_kws={'label': 'Count'})
ax.set_title(f'Confusion Matrix - {best_model_name}\nAccuracy: {best_accuracy:.4f}',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Predicted Class', fontsize=12)
ax.set_ylabel('True Class', fontsize=12)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'best_model_confusion_matrix.png', dpi=300, bbox_inches='tight')
print(f"  ✅ Matrice du meilleur modèle: best_model_confusion_matrix.png")
plt.close()


# ========================================
# 8. GRAPHIQUES COMPARATIFS
# ========================================
print("\n7. GÉNÉRATION DES GRAPHIQUES COMPARATIFS")
print("-"*80)

# Graphique de comparaison des métriques
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']

for idx, (metric, color) in enumerate(zip(metrics_to_plot, colors)):
    ax = axes[idx // 2, idx % 2]
    
    models = df_results_test['Model']
    values = df_results_test[metric]
    
    bars = ax.barh(models, values, color=color, alpha=0.7, edgecolor='black')
    
    # Ajouter les valeurs sur les barres
    for bar in bars:
        width = bar.get_width()
        ax.text(width, bar.get_y() + bar.get_height()/2, 
                f'{width:.4f}', ha='left', va='center', fontsize=9, fontweight='bold')
    
    ax.set_xlabel(metric, fontsize=12, fontweight='bold')
    ax.set_title(f'{metric} Comparison (Test Set)', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1.05)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.tick_params(axis='y', labelsize=9)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'metrics_comparison.png', dpi=300, bbox_inches='tight')
print(f"  ✅ Comparaison des métriques: metrics_comparison.png")
plt.close()


# Graphique du temps d'entraînement
fig, ax = plt.subplots(figsize=(12, 6))
models = df_results_test['Model']
times = df_results_test['Training Time (s)']

bars = ax.bar(range(len(models)), times, color='#9b59b6', alpha=0.7, edgecolor='black')
ax.set_xticks(range(len(models)))
ax.set_xticklabels(models, rotation=45, ha='right', fontsize=10)
ax.set_ylabel('Training Time (seconds)', fontsize=12, fontweight='bold')
ax.set_title('Training Time Comparison', fontsize=14, fontweight='bold')
ax.grid(axis='y', alpha=0.3, linestyle='--')

# Ajouter les valeurs sur les barres
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, height,
            f'{height:.2f}s', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'training_time_comparison.png', dpi=300, bbox_inches='tight')
print(f"  ✅ Comparaison des temps: training_time_comparison.png")
plt.close()


# Graphique Accuracy vs Training Time
fig, ax = plt.subplots(figsize=(12, 8))
accuracies = df_results_test['Accuracy']
times = df_results_test['Training Time (s)']
models = df_results_test['Model']

scatter = ax.scatter(times, accuracies, s=200, c=range(len(models)), 
                     cmap='viridis', alpha=0.7, edgecolors='black', linewidth=2)

# Ajouter les labels des modèles
for i, model in enumerate(models):
    ax.annotate(model, (times.iloc[i], accuracies.iloc[i]), 
                xytext=(10, 5), textcoords='offset points', 
                fontsize=9, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.7))

ax.set_xlabel('Training Time (seconds)', fontsize=12, fontweight='bold')
ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
ax.set_title('Accuracy vs Training Time Trade-off', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'accuracy_vs_time.png', dpi=300, bbox_inches='tight')
print(f"  ✅ Trade-off accuracy/temps: accuracy_vs_time.png")
plt.close()


# ========================================
# 9. RAPPORT FINAL
# ========================================
print("\n" + "="*80)
print("RAPPORT FINAL - NBR3")
print("="*80)

report_lines = [
    "# RAPPORT D'EXPÉRIMENTATION - NBR3",
    "## Ensembles et Stacking pour NEU-DET",
    "",
    "### Modèles Évalués",
    ""
]

for i, row in df_results_test.iterrows():
    report_lines.append(f"{i+1}. **{row['Model']}**")
    report_lines.append(f"   - Accuracy: {row['Accuracy']:.4f}")
    report_lines.append(f"   - Precision: {row['Precision']:.4f}")
    report_lines.append(f"   - Recall: {row['Recall']:.4f}")
    report_lines.append(f"   - F1-Score: {row['F1-Score']:.4f}")
    report_lines.append(f"   - Training Time: {row['Training Time (s)']:.2f}s")
    report_lines.append("")

report_lines.extend([
    "### Meilleur Modèle",
    f"**{best_model_name}**",
    f"- Accuracy: {best_accuracy:.4f}",
    f"- F1-Score: {df_results_test.iloc[best_idx]['F1-Score']:.4f}",
    "",
    "### Fichiers Générés",
    "- `comparison_validation.csv` - Résultats sur validation",
    "- `comparison_test.csv` - Résultats sur test",
    "- `results.json` - Résultats en format JSON",
    "- `all_confusion_matrices.png` - Toutes les matrices de confusion",
    "- `best_model_confusion_matrix.png` - Matrice du meilleur modèle",
    "- `metrics_comparison.png` - Comparaison des métriques",
    "- `training_time_comparison.png` - Comparaison des temps d'entraînement",
    "- `accuracy_vs_time.png` - Trade-off accuracy vs temps",
    "",
    "### Notes",
    "- Le stacking utilise des prédictions Out-of-Fold (5-fold CV) correctement implémentées",
    "- Toutes les évaluations utilisent les mêmes splits train/val/test",
    "- Les temps incluent l'entraînement complet (y compris CV pour le stacking)",
])

report_text = "\n".join(report_lines)
with open(OUTPUT_DIR / 'README.md', 'w', encoding='utf-8') as f:
    f.write(report_text)

print(report_text)
print("\n" + "="*80)
print(f"✅ TERMINÉ! Tous les résultats sont dans: {OUTPUT_DIR}/")
print("="*80)
