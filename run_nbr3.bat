@echo off
REM Script Windows pour lancer les expériences NBR3
REM Double-cliquez sur ce fichier pour l'exécuter

echo ================================================================================
echo LANCEMENT DES EXPERIENCES NBR3
echo ================================================================================
echo.

REM Vérifier l'environnement
echo Etape 1/3: Verification de l'environnement...
echo --------------------------------------------------------------------------------
python verify_nbr3_ready.py
if errorlevel 1 (
    echo.
    echo [ERREUR] Verification echouee. Corrigez les erreurs ci-dessus.
    echo.
    pause
    exit /b 1
)

echo.
echo.
echo Etape 2/3: Lancement des experiences (2-3 minutes)...
echo --------------------------------------------------------------------------------
python run_complete_nbr3_experiments.py
if errorlevel 1 (
    echo.
    echo [ERREUR] Experiences echouees.
    echo.
    pause
    exit /b 1
)

echo.
echo.
echo Etape 3/3: Verification des resultats...
echo --------------------------------------------------------------------------------
if exist "reports\nbr3\comparison_test.csv" (
    echo [OK] comparison_test.csv cree
) else (
    echo [ERREUR] comparison_test.csv manquant
)

if exist "reports\nbr3\all_confusion_matrices.png" (
    echo [OK] all_confusion_matrices.png cree
) else (
    echo [ERREUR] all_confusion_matrices.png manquant
)

if exist "reports\nbr3\results.json" (
    echo [OK] results.json cree
) else (
    echo [ERREUR] results.json manquant
)

echo.
echo ================================================================================
echo TERMINE!
echo ================================================================================
echo.
echo Les resultats sont dans: reports\nbr3\
echo.
echo Prochaine etape: 
echo   git add reports/nbr3/*
echo   git commit -m "NBR3: Stacking OOF + resultats complets"
echo   git push origin main
echo.
pause
