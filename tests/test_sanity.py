from src.data import load_dataset
from src.features import fit_preprocessor


def test_target_column_exists_and_data_loads():
    ds = load_dataset("properties_database_STAR_MISSE2_Filtered.csv", "MISSE-2 erosion yield (cm^3/atom)")
    assert ds.n_rows > 20
    assert len(ds.feature_names) > 10


def test_no_nan_after_preprocessing():
    ds = load_dataset("properties_database_STAR_MISSE2_Filtered.csv", "MISSE-2 erosion yield (cm^3/atom)")
    pre = fit_preprocessor(ds.X)
    transformed = pre.transform(ds.X)
    for row in transformed:
        for value in row:
            assert value == value
