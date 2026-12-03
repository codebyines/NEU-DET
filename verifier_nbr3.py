"""
verifier_nbr3.py - Vérification rapide de tous les fichiers pour Nbr3
Exécutez: python verifier_nbr3.py
"""

import os
import sys

print("="*80)
print("🔍 VÉRIFICATION DES FICHIERS - NBR3 (Ensembles et Stacking)")
print("="*80)

# Compteurs
total = 0
present = 0
manquant = 0

def verifier_fichier(chemin, description):
    """Vérifie si un fichier existe"""
    global total, present, manquant
    total += 1
    
    existe = os.path.exists(chemin)
    statut = "✅" if existe else "❌"
    
    if existe:
        present += 1
        taille = os.path.getsize(chemin)
        if taille > 1024*1024:
            taille_str = f"{taille/(1024*1024):.2f} MB"
        elif taille > 1024:
            taille_str = f"{taille/1024:.2f} KB"
        else:
            taille_str = f"{taille} B"
        print(f"{statut} {description:50s} ({taille_str})")
    else:
        manquant += 1
        print(f"{statut} {description:50s} (MANQUANT)")
    
    return existe

print("\n📦 1. CODE SOURCE (Créé par vous)")
print("-" * 80)
verifier_fichier("src/ensembles.py", "Module Python ensembles.py")
verifier_fichier("notebooks/05_ensembles_nbr3.ipynb", "Notebook principal")
verifier_fichier("test_ensembles_quick.py", "Script de test rapide")

print("\n📚 2. DOCUMENTATION (Créée pour vous)")
print("-" * 80)
verifier_fichier("LISEZ_MOI_NBR3.txt", "Guide démarrage simple")
verifier_fichier("START_HERE_NBR3.md", "Guide démarrage rapide")
verifier_fichier("INSTRUCTIONS_NBR3.md", "Guide détaillé complet")
verifier_fichier("RESUME_NBR3.md", "Résumé de tout")
verifier_fichier("EXECUTION_NBR3.txt", "Guide d'exécution")
verifier_fichier("VERIFICATION_COMPLETE_NBR3.md", "Vérification livrables")

print("\n📥 3. DONNÉES DE NBR1 (HOG/LBP)")
print("-" * 80)
verifier_fichier("data/features_nbr1/hog_lbp_train.npy", "HOG/LBP train")
verifier_fichier("data/features_nbr1/hog_lbp_val.npy", "HOG/LBP validation")
verifier_fichier("data/features_nbr1/hog_lbp_test.npy", "HOG/LBP test")
verifier_fichier("src/data_loader.py", "Data loader (Nbr1)")

print("\n📥 4. DONNÉES DE NBR2 (AE + DINO)")
print("-" * 80)
verifier_fichier("data/features_nbr2/latent_vectors_ae_train.npy", "AE train")
verifier_fichier("data/features_nbr2/latent_vectors_ae_val.npy", "AE validation")
verifier_fichier("data/features_nbr2/latent_vectors_ae_test.npy", "AE test")
verifier_fichier("data/features_nbr2/latent_vectors_dino_train.npy", "DINO train")
verifier_fichier("data/features_nbr2/latent_vectors_dino_val.npy", "DINO validation")
verifier_fichier("data/features_nbr2/latent_vectors_dino_test.npy", "DINO test")
verifier_fichier("data/features_nbr2/y_train.npy", "Labels train")
verifier_fichier("data/features_nbr2/y_val.npy", "Labels validation")
verifier_fichier("data/features_nbr2/y_test.npy", "Labels test")

print("\n📁 5. DOSSIERS REQUIS")
print("-" * 80)
dossiers = [
    ("src", "Dossier source"),
    ("notebooks", "Dossier notebooks"),
    ("data", "Dossier data"),
    ("reports", "Dossier reports"),
    ("data/features_nbr1", "Features Nbr1"),
    ("data/features_nbr2", "Features Nbr2")
]

for dossier, desc in dossiers:
    total += 1
    if os.path.isdir(dossier):
        present += 1
        print(f"✅ {desc:50s} (OK)")
    else:
        manquant += 1
        print(f"❌ {desc:50s} (MANQUANT)")

print("\n" + "="*80)
print("📊 RÉSUMÉ")
print("="*80)
print(f"Total de fichiers/dossiers vérifiés : {total}")
print(f"✅ Présents : {present}")
print(f"❌ Manquants : {manquant}")

if manquant == 0:
    print("\n" + "="*80)
    print("🎉 PARFAIT ! TOUS LES FICHIERS SONT PRÉSENTS !")
    print("="*80)
    print("\n🚀 PROCHAINE ÉTAPE :")
    print("\n   python test_ensembles_quick.py")
    print("\n" + "="*80)
    sys.exit(0)
else:
    print("\n" + "="*80)
    print("⚠️ ATTENTION : Certains fichiers sont manquants")
    print("="*80)
    
    if not os.path.exists("data/features_nbr1/hog_lbp_train.npy"):
        print("\n❌ Features HOG/LBP de Nbr1 manquantes")
        print("   → Contactez Nbr1 pour les obtenir")
    
    if not os.path.exists("data/features_nbr2/latent_vectors_ae_train.npy"):
        print("\n❌ Features AE de Nbr2 manquantes")
        print("   → Contactez Nbr2 pour les obtenir")
    
    if not os.path.exists("src/ensembles.py"):
        print("\n❌ Module ensembles.py manquant")
        print("   → Il devrait avoir été créé automatiquement")
    
    if not os.path.exists("notebooks/05_ensembles_nbr3.ipynb"):
        print("\n❌ Notebook principal manquant")
        print("   → Il devrait avoir été créé automatiquement")
    
    print("\n" + "="*80)
    sys.exit(1)
