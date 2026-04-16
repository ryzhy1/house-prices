from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split

from src.data import load_raw_data
from src.features import preprocess_house_prices
from src.models.classical import build_models, evaluate_model_cv
from src.models.neural_net import get_device, train_neural_network_cv
from src.models.stacking import StackingAveragedModels
from src.utils.io import ensure_directories, save_submission


def run_pipeline(config: dict) -> dict:
    """Запускает полный ML-пайплайн проекта"""
    paths = config["paths"]
    ensure_directories(paths["artifacts_dir"], paths["models_dir"], paths["submissions_dir"])

    train_df, test_df = load_raw_data(paths["train_csv"], paths["test_csv"])
    prepared = preprocess_house_prices(train_df, test_df)

    models = build_models(config["models"], random_state=config["random_state"])
    scores = []
    test_predictions = {}

    model_execution_order = []
    if config["training"]["run_baselines"]:
        model_execution_order.extend(["lasso", "elastic_net", "kernel_ridge"])
    if config["training"]["run_boostings"]:
        model_execution_order.extend(["gradient_boosting", "xgboost", "lightgbm"])

    total_stages = len(model_execution_order)
    if config["training"]["run_stacking"]:
        total_stages += 1
    if config["training"]["run_neural_net"]:
        total_stages += 1

    current_stage = 0
    for model_name in model_execution_order:
        current_stage += 1
        print(f"[{current_stage}/{total_stages}] Обучение модели {model_name}...")
        model = models[model_name]
        metrics = evaluate_model_cv(
            model=model,
            features=prepared.train_features,
            target=prepared.target_log,
            n_folds=config["n_folds"],
            random_state=config["random_state"],
            xgboost_early_stopping_rounds=config["models"]["xgboost"].get("early_stopping_rounds") if model_name == "xgboost" else None,
        )

        xgb_early_stop = config["models"]["xgboost"].get("early_stopping_rounds") if model_name == "xgboost" else None
        if model_name == "xgboost" and xgb_early_stop is not None:
            train_X, val_X, train_y, val_y = train_test_split(
                prepared.train_features,
                prepared.target_log,
                test_size=0.1,
                random_state=config["random_state"],
            )
            dtrain = xgb.DMatrix(train_X, label=train_y)
            dval = xgb.DMatrix(val_X, label=val_y)
            params = model.get_xgb_params()
            num_boost_round = model.get_params()["n_estimators"]
            booster = xgb.train(
                params,
                dtrain,
                num_boost_round=num_boost_round,
                evals=[(dval, "validation_0")],
                early_stopping_rounds=xgb_early_stop,
                verbose_eval=False,
            )
            model._Booster = booster
            model._le = None
        else:
            model.fit(prepared.train_features, prepared.target_log)

        prediction = np.expm1(model.predict(prepared.test_features))

        scores.append(
            {
                "model": model_name,
                "rmse_mean": metrics["rmse_mean"],
                "rmse_std": metrics["rmse_std"],
                "model_type": "baseline" if model_name in {"lasso", "elastic_net", "kernel_ridge"} else "boosting",
            }
        )
        test_predictions[model_name] = prediction
        joblib.dump(model, Path(paths["models_dir"]) / f"{model_name}.joblib")

        if config["training"]["create_submission"]:
            save_submission(prepared.test_ids, prediction, Path(paths["submissions_dir"]) / f"submission_{model_name}.csv")

        print(f"[{current_stage}/{total_stages}] Модель {model_name} обучена.")

    if config["training"]["run_stacking"]:
        current_stage += 1
        print(f"[{current_stage}/{total_stages}] Обучение stacking...")
        stacking_model = StackingAveragedModels(
            base_models=(models["elastic_net"], models["gradient_boosting"], models["kernel_ridge"]),
            meta_model=models["lasso"],
            n_folds=config["n_folds"],
            random_state=config["random_state"],
        )
        stacking_metrics = evaluate_model_cv(
            model=stacking_model,
            features=prepared.train_features,
            target=prepared.target_log,
            n_folds=config["n_folds"],
            random_state=config["random_state"],
        )
        stacking_model.fit(prepared.train_features, prepared.target_log)
        stacking_pred = np.expm1(stacking_model.predict(prepared.test_features))
        test_predictions["stacking"] = stacking_pred
        scores.append(
            {
                "model": "stacking",
                "rmse_mean": stacking_metrics["rmse_mean"],
                "rmse_std": stacking_metrics["rmse_std"],
                "model_type": "ensemble",
            }
        )
        joblib.dump(stacking_model, Path(paths["models_dir"]) / "stacking.joblib")
        if config["training"]["create_submission"]:
            save_submission(prepared.test_ids, stacking_pred, Path(paths["submissions_dir"]) / "submission_stacking.csv")

        print(f"[{current_stage}/{total_stages}] Stacking завершён.")

    if config["training"]["run_neural_net"]:
        current_stage += 1
        print(f"[{current_stage}/{total_stages}] Обучение нейросети...")
        nn_result = train_neural_network_cv(
            train_features=prepared.train_features,
            target_log=prepared.target_log,
            test_features=prepared.test_features,
            nn_config=config["models"]["neural_net"],
            n_splits=config["n_folds"],
            random_state=config["random_state"],
            device=get_device(),
        )
        test_predictions["nn"] = nn_result.test_prediction
        scores.append(
            {
                "model": "neural_net",
                "rmse_mean": nn_result.cv_rmse_mean,
                "rmse_std": nn_result.cv_rmse_std,
                "model_type": "deep_learning",
            }
        )
        with open(Path(paths["artifacts_dir"]) / "nn_history.json", "w", encoding="utf-8") as file:
            json.dump(nn_result.history, file)

        if config["training"]["create_submission"]:
            save_submission(prepared.test_ids, nn_result.test_prediction, Path(paths["submissions_dir"]) / "submission_neural_net.csv")

        print(f"[{current_stage}/{total_stages}] Нейросеть обучена.")

    scores_df = pd.DataFrame(scores).sort_values(by="rmse_mean", ascending=True)
    scores_df.to_csv(Path(paths["artifacts_dir"]) / "model_scores.csv", index=False)

    markdown_lines = [
        "| model | rmse_mean | rmse_std |",
        "|---|---|---|",
    ]
    for _, row in scores_df.iterrows():
        markdown_lines.append(
            f"| {row['model']} | {row['rmse_mean']:.6f} | {row['rmse_std']:.6f} |"
        )
    with open(Path(paths["artifacts_dir"]) / "model_scores.md", "w", encoding="utf-8") as file:
        file.write("\n".join(markdown_lines))

    weights = config["ensemble"]["weights"]
    if all(name in test_predictions for name in ["stacking", "xgboost", "lightgbm", "nn"]):
        ensemble_prediction = (
            test_predictions["stacking"] * weights["stacking"]
            + test_predictions["xgboost"] * weights["xgb"]
            + test_predictions["lightgbm"] * weights["lgb"]
            + test_predictions["nn"] * weights["nn"]
        )
        save_submission(
            prepared.test_ids,
            ensemble_prediction,
            Path(paths["submissions_dir"]) / config["ensemble"]["final_submission_name"],
        )

    summary = {
        "n_train_rows": int(prepared.train_features.shape[0]),
        "n_test_rows": int(prepared.test_features.shape[0]),
        "n_features": int(prepared.train_features.shape[1]),
        "best_model": scores_df.iloc[0]["model"] if not scores_df.empty else None,
        "best_rmse": float(scores_df.iloc[0]["rmse_mean"]) if not scores_df.empty else None,
        "scores_path": str(Path(paths["artifacts_dir"]) / "model_scores.csv"),
    }
    with open(Path(paths["artifacts_dir"]) / "run_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    return summary
