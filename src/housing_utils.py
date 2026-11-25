# src/housing_utils.py
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def load_housing(path: str) -> pd.DataFrame:
    """Загружает CSV с данными California Housing."""
    return pd.read_csv(path)


def clean_housing(df: pd.DataFrame) -> pd.DataFrame:
    """Базовая очистка и feature engineering для California Housing."""
    df = df.copy()

    # дубликаты
    df = df.drop_duplicates()

    # пропуски в total_bedrooms заполняем медианой по ocean_proximity
    df["total_bedrooms"] = (
        df.groupby("ocean_proximity")["total_bedrooms"]
        .transform(lambda s: s.fillna(s.median()))
    )
    df["total_bedrooms"] = df["total_bedrooms"].fillna(df["total_bedrooms"].median())

    # полезные отношения
    df["rooms_per_household"] = df["total_rooms"] / df["households"]
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
    df["population_per_household"] = df["population"] / df["households"]

    return df


def regression_metrics(y_true, y_pred, model_name: str = "model") -> dict:
    """Считает MAE, MSE, RMSE, MAPE, R2."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

    return {
        "model": model_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "MAPE": mape,
        "R2": r2,
    }