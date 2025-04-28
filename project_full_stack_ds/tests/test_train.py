from project_full_stack_ds.train import stratified_split,prepare_data,train_linear_model,train_decision_tree_model,train_random_forest
import pandas as pd
import numpy as np
import os

# to save a sample data for the first
from project_full_stack_ds.data_ingestion import load_housing_data
df_sample = load_housing_data()
df_sample = df_sample[~df_sample.total_bedrooms.isna()].sample(n=1000, random_state=42)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # This points to project-full-stack-ds/tests
file_path = os.path.join(BASE_DIR, 'sample_df.csv')
df_sample.to_csv(file_path,index = False)

def test_stratified_split():
    df = pd.read_csv(file_path)
    train_df,test_df = stratified_split(df)
    assert train_df is not None
    assert len(train_df) > 0
    assert test_df is not None
    assert len(test_df) > 0


def test_prepare_data():
    df = pd.read_csv('./tests/sample_df.csv')
    df_x,df_y = prepare_data(df)
    assert df_x is not None
    assert df_y is not None
    assert len(df_x) == len(df)
    assert len(df_y) == len(df)

def test_linear_model():
    df = pd.read_csv('./tests/sample_df.csv')
    df_x,df_y = prepare_data(df)
    model = train_linear_model(df_x,df_y)
    assert model is not None

def test_decision_tree_model():
    df = pd.read_csv('./tests/sample_df.csv')
    df_x,df_y = prepare_data(df)
    model = train_decision_tree_model(df_x,df_y)
    assert model is not None

def test_random_forest_model():
    df = pd.read_csv('./tests/sample_df.csv')
    df_x,df_y = prepare_data(df)
    rs_model = train_random_forest(df_x,df_y,method = 'RandomizedSearchCV')
    assert rs_model is not None
    gs_model = train_random_forest(df_x,df_y,method = 'GridSearchCV')
    assert gs_model is not None


