# Full Stack Machine Learning Project with MLflow Tracking

This repository contains a modular and extensible full-stack machine learning pipeline, including data ingestion, model training, scoring, and MLflow experiment tracking.

## Project Structure
<pre> <code>```
├── env_dev.yml
└── project_full_stack_ds
    ├── README.md
    ├── dist
    │   ├── project_full_stack_ds-0.1.0-py3-none-any.whl
    │   └── project_full_stack_ds-0.1.0.tar.gz
    ├── main.py
    ├── pyproject.toml
    ├── scripts
    │   ├── calculate_scoring.py
    │   ├── ingest_data.py
    │   ├── main_script.py
    │   └── train_data.py
    ├── src
    │   ├── project_full_stack_ds
    │      ├── __init__.py
    │      ├── common.py
    │      ├── data_ingestion.py
    │      ├── logger.py
    │      ├── nonstandardcode.py
    │      ├── scoring.py
    │      └── train.py
    │       
    └── tests
        ├── test_data_ingestion.py
        ├── test_import.py
        ├── test_score.py
        └── test_train.py
```</code> </pre>

## Getting Started

These steps will guide you through cloning the repo, setting up the environment, and running the project end-to-end.

### 1. Clone the Repository

# Run the following in your terminal
git clone https://github.com/vamsikaranamtiger/Full-Stack-DS.git
cd Full-Stack-DS/project_full_stack_ds

# Create and activate a virtual environment (Used uv here)
pip install uv
uv --version
uv venv .venv-dev
.venv-dev/Scripts/activate.ps1 # windows
source .venv-dev/bin/activate     # linux

# install the package
pip install -e .

# it has three different modules
# data_ingestion.py
this gives you sample data for testing. if you already have a input data set, you can ignore this script.
refer to the script for input details

# train.py
you feed in the data, build test data(optional) and train the data on a model required and save the model to the path specified

# scoring.py
once the model is saved from train.py, you feed in the test data and get the rmse

# Package is already made available through .whl or .tar.gz file. You can just download those files to install or download the entire repo for package and sample scripts to run the entire flow

# Individual Scripts are available to run or test each module in project_full_stack_ds/scripts folder.

# All the tracking is done through mlflow. 
