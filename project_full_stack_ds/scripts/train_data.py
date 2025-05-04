import argparse
from project_full_stack_ds.train import train_model
import os
import pickle
from project_full_stack_ds.logger import get_logging
from project_full_stack_ds.common import str2bool
import mlflow

def run_training(config_dict):
    model,test_set = train_model(config_dict)
    output_path = config_dict['output_model_path']
    os.makedirs(output_path,exist_ok=True)
    with open(os.path.join(output_path,f"model_{config_dict['model_name']}.pkl"), "wb") as f:
        pickle.dump(model, f)
    model_path = os.path.join(output_path,f"model_{config_dict['model_name']}.pkl")
    logger.info(f"Model saved to - {model_path} ")
    mlflow.log_param("model_path",model_path)
    if config_dict['make_test_data'] and test_set is not None and not test_set.empty:
        test_set.to_csv(os.path.join(output_path,"test_set.csv"),index = False)
        logger.info(f'Test Data Set Saved to - {os.path.join(output_path,"test_set.csv")} ')



if __name__ == '__main__':

    parent_id = os.environ.get("MLFLOW_PARENT_RUN_ID")
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mlflow.set_tracking_uri(f"file:{os.path.join(PROJECT_ROOT, 'mlruns')}")
    mlflow.start_run(run_name="train", nested=True)
    current_run_id = mlflow.active_run().info.run_id
    mlflow.log_param("Run Id for train data script",current_run_id)

    parser = argparse.ArgumentParser()
    parser.add_argument("--input_data_path",required=True,type=str,help="Path to read input data from")
    parser.add_argument("--output_model_path",required=True,type=str,help="Path to save model")
    parser.add_argument("--model_name",required=False,default='LinearRegression',type=str,help="Name of the model to train. Default is Linear Model")
    parser.add_argument("--method",required=False,default='RandomizedSearchCV',type=str,help="If it is random forest, specify the method also. Default is RandomizedSearchCV")
    parser.add_argument("--make_test_data",required=False,default=False,type=bool,help="Do you need the input data to split into test and train for testing the model ?")
    # logging arguments
    parser.add_argument('--log_level',type = str,required = False,choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],default = 'INFO',help = 'Set the logging level')
    parser.add_argument('--save_logs_to_file',type = str2bool,required=False,default = False,help = 'Flag to control saving logs to a file.')
    parser.add_argument('--console_log',type = str2bool,required=False,default = True,help = 'Flag to control showing logs to screen.')

    args = parser.parse_args()
    config_dict = {}
    config_dict['input_data_path'] = args.input_data_path
    config_dict['output_model_path'] = args.output_model_path
    config_dict['model_name'] = args.model_name
    config_dict['method'] = args.method
    config_dict['make_test_data'] = args.make_test_data

    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log_dir = os.path.join(PROJECT_ROOT, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = os.path.join(log_dir, "train_data.log")
    logger = get_logging('train_data',log_path = log_file_path,save_logs_to_file = args.save_logs_to_file,log_level = args.log_level,console_log = args.console_log)

    mlflow.log_param("Training Config",config_dict)

    run_training(config_dict)

    mlflow.end_run()





