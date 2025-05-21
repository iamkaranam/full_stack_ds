from project_full_stack_ds.data_monitoring import run_data_monitoring

import argparse
import os

import mlflow

if __name__ == '__main__':

    parent_id = os.environ.get("MLFLOW_PARENT_RUN_ID")
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mlflow.set_tracking_uri(f"file:{os.path.join(PROJECT_ROOT, 'mlruns')}")
    mlflow.start_run(run_name="data_monitoring", nested=True)
    current_run_id = mlflow.active_run().info.run_id
    mlflow.log_param("Run Id for data monitoring script",current_run_id)
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference_data_path",required=False,type=str,help="Path to read reference data from")
    parser.add_argument("--production_data_path",required=False,type=str,help="Path to read production data from")

    args = parser.parse_args()
    config_dict = {}
    config_dict['reference_data_path'] = args.reference_data_path
    config_dict['production_data_path'] = args.production_data_path
    
    drift_status = run_data_monitoring(config_dict)
    
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    drift_status_folder_path = os.path.join(PROJECT_ROOT, "data_monitoring")
    os.makedirs(drift_status_folder_path, exist_ok=True)
    drift_status_file_path = os.path.join(drift_status_folder_path, "drift_status.txt")
    
    if drift_status:
        with open(drift_status_file_path, "w") as f:
            f.write("True")
    else:
        with open(drift_status_file_path, "w") as f:
            f.write("False")
    