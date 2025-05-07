from project_full_stack_ds.train import stratified_split,prepare_data,train_linear_model,train_decision_tree_model,train_random_forest
from project_full_stack_ds.scoring import evaluate_model
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # This points to project-full-stack-ds/tests
file_path = os.path.join(BASE_DIR, 'sample_df.csv')

def test_scoring():
    df = pd.read_csv(file_path)
    train_df,test_df = stratified_split(df)
    df_x,df_y = prepare_data(train_df)
    columns = df_x.columns
    df_test_x,df_test_y = prepare_data(test_df)
    df_test_x = df_test_x[columns]
    rs_model = train_random_forest(df_x,df_y,method = 'RandomizedSearchCV')
    rmse_score = evaluate_model(rs_model, df_test_x, df_test_y)
    assert rmse_score is not None

    rs_model = train_linear_model(df_x,df_y)
    rmse_score = evaluate_model(rs_model, df_test_x, df_test_y)
    assert rmse_score is not None

    rs_model = train_decision_tree_model(df_x,df_y)
    rmse_score = evaluate_model(rs_model, df_test_x, df_test_y)
    assert rmse_score is not None