import argparse
from project_full_stack_ds.train import train_model
import os
import pickle

def run_training(config_dict):
    model,test_set = train_model(config_dict)
    output_path = config_dict['output_model_path']
    os.makedirs(output_path,exist_ok=True)
    with open(os.path.join(output_path,f"model_{config_dict['model_name']}.pkl"), "wb") as f:
        pickle.dump(model, f)
    if config_dict['make_test_data'] and test_set is not None and not test_set.empty:
        test_set.to_csv(os.path.join(output_path,"test_set.csv"),index = False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_data_path",required=True,type=str,help="Path to read input data from")
    parser.add_argument("--output_model_path",required=True,type=str,help="Path to save model")
    parser.add_argument("--model_name",required=False,default='LinearRegression',type=str,help="Name of the model to train. Default is Linear Model")
    parser.add_argument("--method",required=False,default='RandomizedSearchCV',type=str,help="If it is random forest, specify the method also. Default is RandomizedSearchCV")
    parser.add_argument("--make_test_data",required=False,default=False,type=bool,help="Do you need the input data to split into test and train for testing the model ?")
    args = parser.parse_args()
    config_dict = {}
    config_dict['input_data_path'] = args.input_data_path
    config_dict['output_model_path'] = args.output_model_path
    config_dict['model_name'] = args.model_name
    config_dict['method'] = args.method
    config_dict['make_test_data'] = args.make_test_data
    run_training(config_dict)





