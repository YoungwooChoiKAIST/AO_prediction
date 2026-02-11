import numpy as np

from src.data import load_dataset
from src.features import fit_preprocessor
from src.train_eval import make_target_transformer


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


def test_log10_transform_falls_back_for_non_positive_targets():
    transformer, used, note = make_target_transformer("log10", [1.0, 0.0, 2.0], y_scale_factor=1e24, y_log10_eps=1e-30)
    assert used == "standardize"
    assert note is not None
    assert transformer.__class__.__name__ == "StandardScaler"


def test_scale_transform_round_trip():
    transformer, used, note = make_target_transformer("scale", [1e-24, 2e-24], y_scale_factor=1e24, y_log10_eps=1e-30)
    assert used == "scale"
    assert note is None
    y = np.array([1e-24, 2e-24]).reshape(-1, 1)
    yt = transformer.transform(y)
    yr = transformer.inverse_transform(yt)
    assert np.allclose(y, yr)
