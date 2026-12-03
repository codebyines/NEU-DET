# RAPPORT D'EXPÉRIMENTATION - NBR3
## Ensembles et Stacking pour NEU-DET

### Modèles Évalués

1. **Random Forest (HOG/LBP)**
   - Accuracy: 0.8556
   - Precision: 0.8576
   - Recall: 0.8556
   - F1-Score: 0.8522
   - Training Time: 0.86s

2. **Bagging (HOG/LBP)**
   - Accuracy: 0.8444
   - Precision: 0.8455
   - Recall: 0.8444
   - F1-Score: 0.8428
   - Training Time: 8.29s

3. **XGBoost (HOG/LBP)**
   - Accuracy: 0.8704
   - Precision: 0.8700
   - Recall: 0.8704
   - F1-Score: 0.8698
   - Training Time: 4.09s

4. **XGBoost (Autoencodeur)**
   - Accuracy: 0.8148
   - Precision: 0.8227
   - Recall: 0.8148
   - F1-Score: 0.8120
   - Training Time: 7.06s

5. **XGBoost (DINO)**
   - Accuracy: 0.9963
   - Precision: 0.9964
   - Recall: 0.9963
   - F1-Score: 0.9963
   - Training Time: 10.29s

6. **Gradient Boosting (All Features)**
   - Accuracy: 0.9778
   - Precision: 0.9782
   - Recall: 0.9778
   - F1-Score: 0.9777
   - Training Time: 348.45s

7. **🏆 STACKING (5-Fold OOF)**
   - Accuracy: 0.9963
   - Precision: 0.9964
   - Recall: 0.9963
   - F1-Score: 0.9963
   - Training Time: 57.63s

### Meilleur Modèle
**XGBoost (DINO)**
- Accuracy: 0.9963
- F1-Score: 0.9963

### Fichiers Générés
- `comparison_validation.csv` - Résultats sur validation
- `comparison_test.csv` - Résultats sur test
- `results.json` - Résultats en format JSON
- `all_confusion_matrices.png` - Toutes les matrices de confusion
- `best_model_confusion_matrix.png` - Matrice du meilleur modèle
- `metrics_comparison.png` - Comparaison des métriques
- `training_time_comparison.png` - Comparaison des temps d'entraînement
- `accuracy_vs_time.png` - Trade-off accuracy vs temps

### Notes
- Le stacking utilise des prédictions Out-of-Fold (5-fold CV) correctement implémentées
- Toutes les évaluations utilisent les mêmes splits train/val/test
- Les temps incluent l'entraînement complet (y compris CV pour le stacking)