'''
-test load_data function
-test data_cleaning function
-test preprocess function
-test split_data function
-test model_random function
-test model_SVC function
-test model_logistic function
-test evaluate_model function
- test the entire pipeline     
'''

from pipeline import load_data, data_clean, preprocess, split_data, model_random, model_SVC, model_logistic, evaluate_model
import numpy as np
from sklearn.ensemble import RandomForestClassifier


def test_load_data():
    data = load_data()
    assert data is not None
    assert not data.empty


def test_data_cleaning():
    data = load_data()
    cleaned_df = data_clean(data)
    assert cleaned_df is not None
    assert cleaned_df["TotalCharges"].isna().sum() == 0


def test_preprocessing():
    data = load_data()
    data1 = data_clean(data)
    data_preprocessed = preprocess(data1)
    assert 'customerID' not in data_preprocessed.columns
    assert data_preprocessed.select_dtypes(include=['object']).empty
    for col in data_preprocessed.columns:
        assert np.issubdtype(data_preprocessed[col].dtype, np.number)
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    means = data_preprocessed[num_cols].mean().round(0)
    stds = data_preprocessed[num_cols].std().round(0)
    

def test_split():
    data = load_data()
    data1 = data_clean(data)
    data2 = preprocess(data_clean(data1))
    X_train, X_test, y_train, y_test = split_data(data2)
    assert len (X_train) == len (y_train)
    assert len (X_test) == len (y_test)

    






