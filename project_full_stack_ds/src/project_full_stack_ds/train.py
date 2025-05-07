import numpy as np
import pandas as pd
from scipy.stats import randint
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedShuffleSplit,
)
from sklearn.tree import DecisionTreeRegressor


def stratified_split(housing):
    # splits the input data in train and test using stratified shuffle split
    # Arguments
    # housing : input dataframe
    housing["income_cat"] = pd.cut(
        housing["median_income"],
        bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=[1, 2, 3, 4, 5],
    )
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    for train_index, test_index in split.split(housing, housing["income_cat"]):
        strat_train_set = housing.loc[train_index]
        strat_test_set = housing.loc[test_index]
    strat_train_set = strat_train_set.drop('income_cat',axis = 1)
    strat_test_set = strat_test_set.drop('income_cat',axis = 1)
    return strat_train_set, strat_test_set


def add_custom_features(df):
    df["rooms_per_household"] = df["total_rooms"] / df["households"]
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
    df["population_per_household"] = df["population"] / df["households"]
    return df


def prepare_data(input_df):
    # takes the input dataframe (be it test or train) and does the following steps 
    # to prepare the data for final modelling
    # returns training data and target data
    # 1. Drops the target column for training data (x)
    # 2. Stores the target column for y
    # 3. Removes the ocean_proximity column to get df with numerical columns (df_num)
    # 4. Imputes the missing values in df_num using mean method
    # 5. Adds custom columns to df_num : from add_custom_features function
    # 6. Finally add the ocean_proximity column by converting into dummies to df_num

    df = input_df.drop("median_house_value", axis=1)
    y = input_df["median_house_value"].copy()

    df_num = df.drop("ocean_proximity", axis=1)

    # fill missing values with median
    imputer = SimpleImputer(strategy="median")
    imputer.fit(df_num)
    X = imputer.transform(df_num)

    df_tr = pd.DataFrame(X, columns=df_num.columns, index=df.index)
    df_tr = add_custom_features(df_tr)
    df_cat = df[["ocean_proximity"]]
    df_prepared = df_tr.join(pd.get_dummies(df_cat, drop_first=True))
    return df_prepared, y


def train_linear_model(X, y):
    model = LinearRegression()
    model.fit(X, y)
    return model


def train_decision_tree_model(X, y):
    model = DecisionTreeRegressor(random_state=42)
    model.fit(X, y)
    return model


def train_random_forest(X, y, method="RandomizedSearchCV"):
    if method == "RandomizedSearchCV":
        param_distribs = {
            "n_estimators": randint(low=1, high=200),
            "max_features": randint(low=1, high=8),
        }
        rnd_search = RandomizedSearchCV(
            RandomForestRegressor(random_state=42),
            param_distributions=param_distribs,
            n_iter=10,
            cv=5,
            scoring="neg_mean_squared_error",
            random_state=42,
        )
        rnd_search.fit(X, y)
        best_model = rnd_search.best_estimator_
    elif method == "GridSearchCV":
        param_grid = [
            {"n_estimators": [3, 10, 30], "max_features": [2, 4, 6, 8]},
            {"bootstrap": [False], "n_estimators": [3, 10], "max_features": [2, 3, 4]},
        ]
        grid_search = GridSearchCV(
            RandomForestRegressor(random_state=42),
            param_grid,
            cv=5,
            scoring="neg_mean_squared_error",
            return_train_score=True,
        )
        grid_search.fit(X, y)
        best_model = grid_search.best_estimator_
    else:
        print(f"Method - {method} is not available.")
        best_model = None

    return best_model

def train_model(config_dict):
    input_df = pd.read_csv(config_dict['input_data_path'])
    if config_dict['make_test_data']:
        strat_train_set, strat_test_set = stratified_split(input_df)
    else:
        strat_train_set = input_df
        strat_test_set = None
    x_train, y_train = prepare_data(strat_train_set)
    model = config_dict['model_name']
    if model == 'LinearRegression':
        train_model = train_linear_model(x_train,y_train)
    elif model == "DecisionTree":
        train_model = train_decision_tree_model(x_train,y_train)
    elif model == "RandomForest":
        method = config_dict['method']
        if method == "GridSearchCV":
            train_model = train_random_forest(x_train,y_train,method = 'GridSearchCV')
        else:
            train_model = train_random_forest(x_train,y_train)
    
    return train_model,strat_test_set
