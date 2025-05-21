import datetime

import pandas as pd
from sklearn import datasets

from evidently import Dataset
from evidently import DataDefinition
from evidently import Report
from evidently.presets import DataSummaryPreset,DataDriftPreset


def run_data_monitoring(config_dict):
    
    reference_data_set = pd.read_csv(config_dict['reference_data_path'])
    production_data_set = pd.read_csv(config_dict['production_data_path'])
    numerical_columns = [
        "longitude",
        "latitude",
        "housing_median_age",
        "total_rooms",
        "total_bedrooms",
        "population",
        "households",
        "median_income",
        "median_house_value"
        ]
    categorical_columns = [
        "ocean_proximity"
    ]
    
    schema = DataDefinition(
        numerical_columns=config_dict.get('numerical_columns',numerical_columns),
        categorical_columns=config_dict.get('categorical_columns',categorical_columns)
        )

    reference_data_set = Dataset.from_pandas(
        pd.DataFrame(reference_data_set),
        data_definition=schema
    )
    
    production_data_set = Dataset.from_pandas(
        pd.DataFrame(production_data_set),
        data_definition=schema
    )
    
    report_title = f"Drift Report - {datetime.date.today().isoformat()}"
    
    data_drift_report = Report(
            [
            DataDriftPreset()
        ],
    tags=["drift"],
    metadata = {
        "report_title": report_title
    },
    include_tests="True"
        )
    
    data_drift_evaluation = data_drift_report.run(reference_data_set, production_data_set)
    
    columns_with_drift = data_drift_evaluation.dict()['metrics'][0]['value']['count']
    
    if columns_with_drift > 0:
        return True
    else:
        return False
        

