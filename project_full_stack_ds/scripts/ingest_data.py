import argparse
from project_full_stack_ds.data_ingestion import fetch_housing_data, load_housing_data
import os

def run_data_ingestion(output_file_path):
    data = load_housing_data(housing_path = output_file_path)
    os.makedirs(output_file_path,exist_ok=True)
    data.to_csv(os.path.join(output_file_path,"housing.csv"),index = False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_path",type = str,required=True,help="Path to save the dataset")
    args = parser.parse_args()
    run_data_ingestion(args.output_path)