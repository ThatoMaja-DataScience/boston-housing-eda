import numpy as np
import pandas as pd

from boston_eda import eda, modelling
from conftest import DATA


def test_data_shape_and_columns():
    df = pd.read_csv(DATA)
    assert df.shape == (506, 14)
    assert "MEDV" in df.columns and df["MEDV"].max() == 50.0


def test_clean_data_imputes_missing_with_median():
    df = pd.read_csv(DATA)
    df.loc[:9, "CRIM"] = np.nan
    out = eda.clean_data(df)
    assert out.isna().sum().sum() == 0
    assert np.allclose(out.loc[:9, "CRIM"], df["CRIM"].median())


def test_outlier_table_has_every_feature():
    df = pd.read_csv(DATA)
    table = eda.detect_outliers(df)
    assert set(table.index) == set(df.columns)


def test_b_is_excluded_from_model_features():
    df = pd.read_csv(DATA)
    assert "B" not in modelling.features(df)
    assert "B" in modelling.features(df, include_b=True)
    assert "MEDV" not in modelling.features(df, include_b=True)


def test_models_beat_the_mean_baseline():
    df = pd.read_csv(DATA)
    res = modelling.evaluate(df, folds=3).set_index("model")
    assert res.loc["Mean baseline", "r2"] < 0.05
    assert res.loc["Linear Regression", "r2"] > 0.6
    assert res["rmse"].idxmin() in {"Gradient Boosting", "Random Forest"}
