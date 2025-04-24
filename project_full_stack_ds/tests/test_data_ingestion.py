from project_full_stack_ds.data_ingestion import load_housing_data

def test_load_housing_data():
    df = load_housing_data()
    assert df is not None
    assert len(df) > 0