from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import boxcox1p
from scipy.stats import skew
from sklearn.preprocessing import LabelEncoder


@dataclass
class PreparedData:
    train_features: pd.DataFrame
    test_features: pd.DataFrame
    target_log: pd.Series
    test_ids: pd.Series
    full_dataframe: pd.DataFrame


def preprocess_house_prices(train_df: pd.DataFrame, test_df: pd.DataFrame) -> PreparedData:
    """Готовит фичи для задачи

    Объединяем train/test, одинаково обрабатываем пропуски, кодируем ordinal-
    признаки, уменьшаем skewness у численных колонок и затем делаем one-hot.
    """
    combined = pd.concat([train_df, test_df], ignore_index=True)

    cols_cat = [
        "PoolQC", "MiscFeature", "Alley", "Fence", "MasVnrType", "FireplaceQu",
        "GarageCond", "GarageFinish", "GarageQual", "GarageType", "BsmtExposure",
        "BsmtCond", "BsmtQual", "BsmtFinType2", "BsmtFinType1",
    ]
    cols_numerical = [
        "GarageYrBlt", "MasVnrArea", "BsmtFinSF2", "BsmtFinSF1", "TotalBsmtSF",
        "BsmtUnfSF", "BsmtFullBath", "BsmtHalfBath", "GarageCars", "GarageArea",
    ]
    mode_fill_columns = [
        "MSZoning", "Functional", "SaleType", "Exterior2nd", "KitchenQual",
        "Electrical", "Exterior1st",
    ]

    combined = combined.drop(columns=["Utilities"], errors="ignore")

    for column in cols_cat:
        if column in combined.columns:
            combined[column] = combined[column].fillna("None")

    if "LotFrontage" in combined.columns and "Neighborhood" in combined.columns:
        combined["LotFrontage"] = combined.groupby("Neighborhood")["LotFrontage"].transform(
            lambda values: values.fillna(values.median())
        )

    if "Functional" in combined.columns:
        combined["Functional"] = combined["Functional"].fillna("Typ")

    for column in cols_numerical:
        if column in combined.columns:
            combined[column] = combined[column].fillna(0)

    for column in mode_fill_columns:
        if column in combined.columns:
            combined[column] = combined[column].fillna(combined[column].mode()[0])

    for column in ["MSSubClass", "OverallCond", "YrSold", "MoSold"]:
        if column in combined.columns:
            combined[column] = combined[column].astype(str)

    ordinal_columns = [
        "FireplaceQu", "BsmtQual", "BsmtCond", "GarageQual", "GarageCond",
        "ExterQual", "ExterCond", "HeatingQC", "PoolQC", "KitchenQual",
        "BsmtFinType1", "BsmtFinType2", "Functional", "Fence", "BsmtExposure",
        "GarageFinish", "LandSlope", "LotShape", "PavedDrive", "Street",
        "Alley", "CentralAir", "MSSubClass", "OverallCond", "YrSold", "MoSold",
    ]
    for column in ordinal_columns:
        if column in combined.columns:
            encoder = LabelEncoder()
            combined[column] = encoder.fit_transform(combined[column].astype(str))

    if {"TotalBsmtSF", "1stFlrSF", "2ndFlrSF"}.issubset(combined.columns):
        combined["TotalSF"] = combined["TotalBsmtSF"] + combined["1stFlrSF"] + combined["2ndFlrSF"]

    if "TotalBsmtSF" in combined.columns:
        combined["HasBsmt"] = 0
        combined.loc[combined["TotalBsmtSF"] > 0, "HasBsmt"] = 1
        combined["TotalBsmtSF"] = combined["TotalBsmtSF"].astype(float)

    numeric_columns = combined.select_dtypes(include=[np.number]).columns
    skewness = combined[numeric_columns].apply(lambda values: skew(values.dropna())).sort_values(ascending=False)
    skewed_features = skewness[skewness > 0.75].index
    skewed_features = skewed_features.drop(["SalePrice", "Id"], errors="ignore")

    for feature in skewed_features:
        combined[feature] = boxcox1p(combined[feature], 0.15)

    combined = pd.get_dummies(combined)

    train_mask = combined["SalePrice"].notna()
    target_log = np.log1p(combined.loc[train_mask, "SalePrice"])
    train_features = combined.loc[train_mask].drop(columns=["SalePrice", "Id"])
    test_features = combined.loc[~train_mask].drop(columns=["SalePrice", "Id"])
    test_ids = combined.loc[~train_mask, "Id"].astype(int)

    return PreparedData(
        train_features=train_features,
        test_features=test_features,
        target_log=target_log,
        test_ids=test_ids,
        full_dataframe=combined,
    )
