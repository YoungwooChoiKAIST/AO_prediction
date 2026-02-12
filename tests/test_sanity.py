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


def test_log10_transform_uses_positive_epsilon_for_non_positive_targets():
    spec = make_target_transformer([1.0, 0.0, 2.0])
    assert spec.transform_name == "log10(y + eps)"
    assert spec.epsilon > 0.0
    y = np.array([1.0, 0.0, 2.0]).reshape(-1, 1)
    yt = spec.transformer.transform(y)
    yr = spec.transformer.inverse_transform(yt)
    assert np.allclose(y, yr)


def test_log10_transform_zero_epsilon_for_positive_targets():
    spec = make_target_transformer([1e-24, 2e-24])
    assert spec.epsilon == 0.0
