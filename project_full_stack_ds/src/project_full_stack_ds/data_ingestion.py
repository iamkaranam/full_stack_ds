import os
import tarfile

import pandas as pd
from six.moves import urllib
from project_full_stack_ds.logger import get_logging

DOWNLOAD_ROOT = "https://raw.githubusercontent.com/ageron/handson-ml/master/"
HOUSING_PATH = os.path.join("datasets", "housing")
HOUSING_URL = DOWNLOAD_ROOT + "datasets/housing/housing.tgz"

logger = get_logging(__name__)


def fetch_housing_data(housing_url=HOUSING_URL, housing_path=HOUSING_PATH):
    logger.info(f"Saving dataset to path - {housing_path}")
    os.makedirs(housing_path, exist_ok=True)
    tgz_path = os.path.join(housing_path, "housing.tgz")
    urllib.request.urlretrieve(housing_url, tgz_path)
    housing_tgz = tarfile.open(tgz_path)
    housing_tgz.extractall(path=housing_path,filter = 'data')
    housing_tgz.close()


def load_housing_data(housing_path=HOUSING_PATH):
    fetch_housing_data(HOUSING_URL,housing_path)
    print("finished fetch housing data")
    csv_path = os.path.join(housing_path, "housing.csv")
    return pd.read_csv(csv_path)
