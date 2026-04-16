from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNet, Lasso
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler


def build_models(config: dict[str, Any], random_state: int) -> dict[str, Any]:
    """Создаёт baseline- и boosting-модели из конфига."""
    return {
        "lasso": make_pipeline(
            RobustScaler(),
            Lasso(alpha=config["lasso"]["alpha"], random_state=random_state),
        ),
        "elastic_net": make_pipeline(
            RobustScaler(),
            ElasticNet(
                alpha=config["elastic_net"]["alpha"],
                l1_ratio=config["elastic_net"]["l1_ratio"],
                random_state=random_state,
            ),
        ),
        "kernel_ridge": make_pipeline(
            RobustScaler(),
            KernelRidge(
                alpha=config["kernel_ridge"]["alpha"],
                kernel=config["kernel_ridge"]["kernel"],
                degree=config["kernel_ridge"]["degree"],
                coef0=config["kernel_ridge"]["coef0"],
            ),
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=config["gradient_boosting"]["n_estimators"],
            learning_rate=config["gradient_boosting"]["learning_rate"],
            max_depth=config["gradient_boosting"]["max_depth"],
            max_features=config["gradient_boosting"]["max_features"],
            min_samples_leaf=config["gradient_boosting"]["min_samples_leaf"],
            min_samples_split=config["gradient_boosting"]["min_samples_split"],
            loss=config["gradient_boosting"]["loss"],
            random_state=random_state,
        ),
        "xgboost": xgb.XGBRegressor(
            colsample_bytree=config["xgboost"]["colsample_bytree"],
            gamma=config["xgboost"]["gamma"],
            learning_rate=config["xgboost"]["learning_rate"],
            max_depth=config["xgboost"]["max_depth"],
            min_child_weight=config["xgboost"]["min_child_weight"],
            n_estimators=config["xgboost"]["n_estimators"],
            reg_alpha=config["xgboost"]["reg_alpha"],
            reg_lambda=config["xgboost"]["reg_lambda"],
            subsample=config["xgboost"]["subsample"],
            verbosity=config["xgboost"]["verbosity"],
            random_state=random_state,
            nthread=config["xgboost"]["nthread"],
        ),
        "lightgbm": lgb.LGBMRegressor(
            objective=config["lightgbm"]["objective"],
            num_leaves=config["lightgbm"]["num_leaves"],
            learning_rate=config["lightgbm"]["learning_rate"],
            n_estimators=config["lightgbm"]["n_estimators"],
            max_bin=config["lightgbm"]["max_bin"],
            bagging_fraction=config["lightgbm"]["bagging_fraction"],
            bagging_freq=config["lightgbm"]["bagging_freq"],
            feature_fraction=config["lightgbm"]["feature_fraction"],
            feature_fraction_seed=config["lightgbm"]["feature_fraction_seed"],
            bagging_seed=config["lightgbm"]["bagging_seed"],
            min_data_in_leaf=config["lightgbm"]["min_data_in_leaf"],
            min_sum_hessian_in_leaf=config["lightgbm"]["min_sum_hessian_in_leaf"],
            verbose=-1,
        ),
    }


def evaluate_model_cv(model, features: pd.DataFrame, target: pd.Series, n_folds: int, random_state: int) -> dict[str, float]:
    """Считает CV RMSE и возвращает агрегированные метрики."""
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    rmse_values = np.sqrt(-cross_val_score(model, features, target, scoring="neg_mean_squared_error", cv=kfold))
    return {"rmse_mean": float(rmse_values.mean()), "rmse_std": float(rmse_values.std())}
