'''
Ce fichier contient des fonctions séparées pour chaque étape:
- load_data
- data cleaning
- preprocess (encodage, scaling)
- split_data?
- train_model
- evaluate_model
- save_model

'''
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report


def load_data():
    data = pd.read_csv("churn.csv")
    return data
print(load_data())


def data_clean(data):
    data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')  #convert TotalCharges to numeric, forcing errors to NaN
    data['TotalCharges'] = data['TotalCharges'].fillna(data['TotalCharges'].mean())  #replace mean of TotalCharges for NaN values
    return data

data= load_data()
data_cleaned = data_clean(data)
print(data_cleaned)


def preprocess(data):
    data = data.drop(columns=['customerID', 'gender', 'Partner']) # Convert categorical variables to dummy/indicator variables
    data['Churn'] = data['Churn'].map({'Yes': 1, 'No': 0})        # Encode categorical variables with yes/no values to 1/0
   
    le = LabelEncoder()                                            # Encode categorical variables using LabelEncoder
    cat_cols = data.select_dtypes(include=['object']).columns
    data[cat_cols] = data[cat_cols].apply(lambda col: le.fit_transform(col))

    scaler = StandardScaler()                                       # Scale numerical features
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    data[num_cols] = scaler.fit_transform(data[num_cols])
    return data

data_processing = preprocess(data_cleaned)
print(data_processing)


def split_data(data):
    X = data.drop(columns=['Churn'])
    y = data['Churn']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test
   
X_train, X_test, y_train, y_test = split_data(data_processing)
print(X_train.shape, X_test.shape)



def model_random(X_train, y_train):
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

model_random = model_random(X_train, y_train)

def model_SVC(X_train, y_train):
    model = SVC(kernel='rbf', random_state=42) 
    model.fit(X_train, y_train)
    return model

model_SVC = model_SVC(X_train, y_train)


def model_logistic(X_train, y_train):
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model    

model_logistic = model_logistic(X_train, y_train)


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    
print("📊 Random Forest Results:")
evaluate_model(model_random, X_test, y_test)
print("\n📊 Logistic Regression Results:")
evaluate_model(model_logistic, X_test, y_test)
print("\n📊 SVC Results:")
evaluate_model(model_SVC, X_test, y_test)






