import argparse
from project_full_stack_ds.data_ingestion import fetch_housing_data, load_housing_data
from project_full_stack_ds.logger import get_logging
import os
from project_full_stack_ds.common import str2bool


def run_data_ingestion(output_file_path):
    data = load_housing_data(housing_path = output_file_path)
    os.makedirs(output_file_path,exist_ok=True)
    logger.info(f"Saving the dataset to : {os.path.join(output_file_path,"housing.csv")} ")
    data.to_csv(os.path.join(output_file_path,"housing.csv"),index = False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_path",type = str,required=True,help="Path to save the dataset")
    parser.add_argument('--log_level',type = str,required = False,choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],default = 'INFO',help = 'Set the logging level')
    parser.add_argument('--save_logs_to_file',type = str2bool,required=False,default = False,help = 'Flag to control saving logs to a file.')
    parser.add_argument('--console_log',type = str2bool,required=False,default = True,help = 'Flag to control showing logs to screen.')
    args = parser.parse_args()

    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log_dir = os.path.join(PROJECT_ROOT, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = os.path.join(log_dir, "ingest_data_test.log")
    logger = get_logging('data_ingestion_script',log_path = log_file_path,save_logs_to_file = args.save_logs_to_file,log_level = args.log_level,console_log = args.console_log)

    run_data_ingestion(args.output_path)