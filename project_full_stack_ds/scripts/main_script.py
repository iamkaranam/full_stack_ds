import mlflow
import subprocess
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mlflow.set_tracking_uri(f"file:{os.path.join(PROJECT_ROOT, 'mlruns')}")
mlflow.start_run(run_name="main_script")

parent_run_id = mlflow.active_run().info.run_id
env = dict(os.environ, MLFLOW_PARENT_RUN_ID=parent_run_id)

mlflow.log_param("Run Id for main script",parent_run_id)

# run ingest_data.py

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ingest_script_path = os.path.join(CURRENT_DIR, "ingest_data.py")

subprocess.run([
        "python", ingest_script_path,
        "--output_path", "./sample_testing/",
        "--log_level", "DEBUG",
        "--save_logs_to_file", "True",
        "--console_log", "False"
    ], env=env)

# run train_data.py

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
train_script_path = os.path.join(CURRENT_DIR, "train_data.py")

subprocess.run([
        "python", train_script_path,
        "--input_data_path", "./sample_testing/housing.csv",
        "--output_model_path", "./sample_testing/",
        "--make_test_data", "True"
    ], env=env)

# run scoring.py

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
scoring_script_path = os.path.join(CURRENT_DIR, "calculate_scoring.py")

subprocess.run([
        "python", scoring_script_path,
        "--input_data_path", "./sample_testing/test_set.csv",
        "--model_path", "./sample_testing/model_LinearRegression.pkl"
    ], env=env)

mlflow.end_run()



