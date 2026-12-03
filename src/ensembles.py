"""
ensembles.py - Framework de stacking et ensembles pour NEU-DET
Responsable: Nbr3
Date: 10 décembre 2024

Ce module fournit des fonctions pour:
- Entraîner des modèles d'ensemble (Random Forest, Bagging, XGBoost)
- Générer des prédictions out-of-fold (OOF) pour le stacking
- Évaluer et comparer les modèles
"""

import numpy as np
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

# Seed globale pour la reproductibilité
SEED = 42


def train_base_models(X_train, y_train, models_config, verbose=True):
    """
    Entraîne plusieurs modèles de base.
    
    Args:
        X_train: Features d'entraînement (numpy array)
        y_train: Labels d'entraînement (numpy array)
        models_config: Dict {nom_modèle: instance_sklearn}
        verbose: Afficher les scores d'entraînement
    
    Returns:
        Dict {nom_modèle: modèle_entraîné}
    """
    trained_models = {}
    
    for name, model in models_config.items():
        if verbose:
            print(f"Entraînement de {name}...")
        
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        if verbose:
            train_pred = model.predict(X_train)
            train_acc = accuracy_score(y_train, train_pred)
            print(f"  → Accuracy train: {train_acc:.4f}")
    
    return trained_models


def get_oof_predictions(X_train, y_train, models_config, n_folds=5, verbose=True):
    """
    Génère les prédictions out-of-fold pour le stacking.
    
    Cette fonction utilise la validation croisée pour générer des prédictions
    sur l'ensemble d'entraînement sans overfitting, essentielles pour le stacking.
    
    Args:
        X_train: Features d'entraînement
        y_train: Labels d'entraînement
        models_config: Dict {nom_modèle: instance_sklearn}
        n_folds: Nombre de folds pour la CV
        verbose: Afficher les scores OOF
    
    Returns:
        Dict {nom_modèle: array_predictions_oof}
        Les prédictions sont des probabilités (shape: n_samples x n_classes)
    """
    oof_predictions = {}
    
    for name, model in models_config.items():
        if verbose:
            print(f"Génération OOF pour {name}...")
        
        # Prédictions out-of-fold avec probabilités
        oof_pred = cross_val_predict(
            model, 
            X_train, 
            y_train, 
            cv=StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED),
            method='predict_proba',
            n_jobs=-1
        )
        
        oof_predictions[name] = oof_pred
        
        if verbose:
            # Accuracy OOF (en prenant la classe la plus probable)
            oof_classes = np.argmax(oof_pred, axis=1)
            oof_acc = accuracy_score(y_train, oof_classes)
            print(f"  → Accuracy OOF: {oof_acc:.4f}")
    
    return oof_predictions


def evaluate_model(model, X_test, y_test, model_name="Modèle", class_names=None):
    """
    Évalue un modèle et affiche les métriques complètes.
    
    Args:
        model: Modèle sklearn entraîné
        X_test: Features de test
        y_test: Labels de test
        model_name: Nom du modèle pour l'affichage
        class_names: Liste des noms de classes
    
    Returns:
        Dict contenant:
            - 'accuracy': float
            - 'f1_macro': float
            - 'confusion_matrix': array 2D
            - 'predictions': array 1D
            - 'classification_report': str
    """
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"\n{'='*60}")
    print(f"{model_name}")
    print('='*60)
    print(f"Accuracy: {acc:.4f}")
    print(f"F1-score macro: {f1:.4f}")
    print(f"\nMatrice de confusion:")
    print(cm)
    
    if class_names:
        print(f"\nRapport de classification:")
        print(classification_report(y_test, y_pred, target_names=class_names, digits=4))
    
    return {
        'accuracy': acc,
        'f1_macro': f1,
        'confusion_matrix': cm,
        'predictions': y_pred,
        'classification_report': classification_report(y_test, y_pred, target_names=class_names, digits=4) if class_names else None
    }


def train_stacking_model(oof_predictions_dict, y_train, meta_model=None):
    """
    Entraîne un meta-modèle pour le stacking.
    
    Args:
        oof_predictions_dict: Dict {nom_modèle: predictions_oof}
        y_train: Labels d'entraînement
        meta_model: Modèle sklearn à utiliser (défaut: LogisticRegression)
    
    Returns:
        Tuple (meta_model_entraîné, X_meta)
        X_meta contient les prédictions concaténées de tous les modèles de base
    """
    # Concaténer toutes les prédictions OOF
    X_meta = np.concatenate(list(oof_predictions_dict.values()), axis=1)
    
    # Meta-modèle par défaut
    if meta_model is None:
        meta_model = LogisticRegression(
            max_iter=1000,
            random_state=SEED,
            multi_class='multinomial',
            n_jobs=-1
        )
    
    print(f"Entraînement du meta-modèle sur {X_meta.shape[1]} features...")
    meta_model.fit(X_meta, y_train)
    
    # Score sur train
    train_pred = meta_model.predict(X_meta)
    train_acc = accuracy_score(y_train, train_pred)
    print(f"  → Accuracy meta-modèle (train): {train_acc:.4f}")
    
    return meta_model, X_meta


def predict_stacking(base_models, features_dict, meta_model, X_test_dict):
    """
    Fait des prédictions avec le modèle de stacking complet.
    
    Args:
        base_models: Dict {nom_modèle: modèle_entraîné}
        features_dict: Dict {nom_modèle: nom_features}
        meta_model: Meta-modèle entraîné
        X_test_dict: Dict {nom_features: array_features_test}
    
    Returns:
        Array de prédictions finales
    """
    # Générer les prédictions de chaque modèle de base
    base_predictions = []
    
    for name, model in base_models.items():
        feature_name = features_dict[name]
        X_test = X_test_dict[feature_name]
        pred_proba = model.predict_proba(X_test)
        base_predictions.append(pred_proba)
    
    # Concaténer et prédire avec le meta-modèle
    X_meta_test = np.concatenate(base_predictions, axis=1)
    final_predictions = meta_model.predict(X_meta_test)
    
    return final_predictions


def compare_models(results_dict, metric='accuracy'):
    """
    Compare les performances de plusieurs modèles.
    
    Args:
        results_dict: Dict {nom_modèle: dict_metriques}
        metric: Métrique à comparer ('accuracy' ou 'f1_macro')
    
    Returns:
        Tuple (meilleur_modèle_nom, meilleur_score)
    """
    scores = {name: results[metric] for name, results in results_dict.items()}
    best_model = max(scores, key=scores.get)
    best_score = scores[best_model]
    
    print(f"\n{'='*60}")
    print(f"COMPARAISON DES MODÈLES ({metric})")
    print('='*60)
    
    # Trier par score décroissant
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    
    for i, (name, score) in enumerate(sorted_scores, 1):
        prefix = "🏆" if name == best_model else f"{i}."
        print(f"{prefix} {name:30s} : {score:.4f}")
    
    print('='*60)
    print(f"\n🏆 Meilleur modèle: {best_model} ({best_score:.4f})")
    
    return best_model, best_score


def get_default_models():
    """
    Retourne un dictionnaire de modèles par défaut pour les ensembles.
    
    Returns:
        Dict {nom_modèle: instance_sklearn}
    """
    models = {
        'Random_Forest': RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=5,
            random_state=SEED,
            n_jobs=-1,
            oob_score=True
        ),
        'Bagging': BaggingClassifier(
            n_estimators=100,
            max_samples=0.8,
            max_features=0.8,
            random_state=SEED,
            n_jobs=-1,
            oob_score=True
        ),
        'XGBoost': XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=SEED,
            eval_metric='mlogloss',
            n_jobs=-1
        ),
        'Gradient_Boosting': GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=SEED
        )
    }
    
    return models


if __name__ == "__main__":
    print("Module ensembles.py - Framework de stacking pour NEU-DET")
    print("Responsable: Nbr3")
    print("\nFonctions disponibles:")
    print("  - train_base_models()")
    print("  - get_oof_predictions()")
    print("  - evaluate_model()")
    print("  - train_stacking_model()")
    print("  - predict_stacking()")
    print("  - compare_models()")
    print("  - get_default_models()")
