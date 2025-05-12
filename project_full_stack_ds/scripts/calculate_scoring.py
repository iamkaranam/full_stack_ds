import os
import argparse
from project_full_stack_ds.train import prepare_data
from project_full_stack_ds.scoring import evaluate_model
import pandas as pd
import pickle
from project_full_stack_ds.logger import get_logging
from project_full_stack_ds.common import str2bool
import mlflow


def run_evaluation(config_dict):
    input_df = pd.read_csv(config_dict['input_data_path'])
    test_x, test_y = prepare_data(input_df)
    with open(config_dict['model_path'], "rb") as f:
        model = pickle.load(f)
    rmse = evaluate_model(model,test_x,test_y)
    logger.info(f"The root mean square error of the model is : {rmse} ")
    mlflow.log_metric("RMSE",rmse)


if __name__ == '__main__':
    parent_id = os.environ.get("MLFLOW_PARENT_RUN_ID")
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mlflow.set_tracking_uri(f"file:{os.path.join(PROJECT_ROOT, 'mlruns')}")
    mlflow.start_run(run_name="scoring", nested=True)
    current_run_id = mlflow.active_run().info.run_id
    mlflow.log_param("Run Id for scoring script",current_run_id)

    parser = argparse.ArgumentParser()
    parser.add_argument("--input_data_path",required=True,type=str,help="Path to read input data from")
    parser.add_argument("--model_path",required=True,type=str,help="Path to read Model")
    # logging arguments
    parser.add_argument('--log_level',type = str,required = False,choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],default = 'INFO',help = 'Set the logging level')
    parser.add_argument('--save_logs_to_file',type = str2bool,required=False,default = False,help = 'Flag to control saving logs to a file.')
    parser.add_argument('--console_log',type = str2bool,required=False,default = True,help = 'Flag to control showing logs to screen.')

    args = parser.parse_args()
    config_dict = {}
    config_dict['input_data_path'] = args.input_data_path
    config_dict['model_path'] = args.model_path

    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log_dir = os.path.join(PROJECT_ROOT, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = os.path.join(log_dir, "calculate_scoring.log")
    logger = get_logging('calculate_scoring',log_path = log_file_path,save_logs_to_file = args.save_logs_to_file,log_level = args.log_level,console_log = args.console_log)

    run_evaluation(config_dict)

    mlflow.end_run()
