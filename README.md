# ML-Pipeline-prédiction-du-churn-client

## Description du projet:

Ce projet a pour objectif de prédire le churn des clients (résiliation d’un abonnement) à partir d’un jeu de données churn.csv.<br><br>
-L’objectif est de construire un pipeline complet de Machine Learning permettant de :<br>
-charger et nettoyer les données,<br>
-prétraiter les variables,<br>
-entraîner plusieurs modèles (Random Forest, Logistic Regression, SVM),<br> 
-évaluation de la performance des modèles.<br>

## Structure du projet:

─ pipeline.py          
─ test_pipeline.py     
─ churn.csv            
─ README.md            
─ notebooks/EDA.ipynb

## Installation et configuration:

#### 1-Créer un environnement virtuel:<br>
    python3 -m venv myvenv<br>
        .(Mac/Linux) : source myvenv/bin/activate<br>
        .(Windows)   : myvenv\Scripts\activate   


#### 2-Installer les dépendances:<br>
    .pip install pandas scikit-learn numpy pytest
    .pip install matplotlib
    .pip install numpy


## Exécution du pipeline:
    .Lancer le pipeline principal
        python3 pipeline.py


#### tapes du pipeline :
    
    chargement des donnés:
        def load_data():
            data = pd.read_csv("churn.csv")
            return data

    Nettoyage :
        def data_clean(data):
            data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
            data['TotalCharges'] = data['TotalCharges'].fillna(data['TotalCharges'].mean())
            return data

    Prétraitement :
        def preprocess(data):
            # Suppression, encodage, et scaling


    Découpage des données :
        def split_data(data):
            X_train, X_test, y_train, y_test = train_test_split(...)
            return X_train, X_test, y_train, y_test

    Modèles entraînés :
        Trois modèles sont testés :
         -RandomForestClassifier
         -LogisticRegression
         -SVC (kernel='rbf')  

    Évaluation :
       def evaluate_model(model, X_test, y_test):
            y_pred = model.predict(X_test)
            print(accuracy_score, precision_score, recall_score, f1_score)


## Analyse exploratoire (EDA) :

Dans Jupyter Notebook (EDA.ipynb), on réalise :<br>
    .Visualisations avec countplot (ex. répartition des churn)<br>
    .Matrice de corrélation pour identifier les relations entre variables.


#### Tests unitaires :

Le fichier test_pipeline.py permet de vérifier le bon fonctionnement du pipeline avec pytest.<br><br>
    Exécuter les tests :<br>
        pytest -v<br><br>
    Les tests vérifient :<br>
        .le chargement correct des données,<br>
        .la bonne suppression des valeurs manquantes,<br>
        .l’encodage correct,<br>
        .la cohérence du split.<br>



## Résultats attendus :

À la fin, le terminal affichera les scores (accuracy, precision, recall, F1) pour chaque modèle, afin de comparer leurs performances.


## Auteur👩‍💻 :    Miriam Benali

Projet réalisé dans le cadre d’un apprentissage de Machine Learning et pipelines de données.