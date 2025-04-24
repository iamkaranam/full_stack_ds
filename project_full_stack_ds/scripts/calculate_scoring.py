import os
import argparse
from project_full_stack_ds.train import prepare_data
from project_full_stack_ds.scoring import evaluate_model
import pandas as pd
import pickle



def run_evaluation(config_dict):
    input_df = pd.read_csv(config_dict['input_data_path'])
    test_x, test_y = prepare_data(input_df)
    with open(config_dict['model_path'], "rb") as f:
        model = pickle.load(f)
    rmse = evaluate_model(model,test_x,test_y)
    print("The root mean square error of the model is : ", rmse)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_data_path",required=True,type=str,help="Path to read input data from")
    parser.add_argument("--model_path",required=True,type=str,help="Path to read Model")
    args = parser.parse_args()
    config_dict = {}
    config_dict['input_data_path'] = args.input_data_path
    config_dict['model_path'] = args.model_path
    run_evaluation(config_dict)
