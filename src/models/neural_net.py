from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import RobustScaler
from torch._prims_common import Tensor
from tqdm import tqdm

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
except ImportError as exc:  # pragma: no cover
    raise ImportError("Для запуска нейросети требуется установить torch.") from exc


class HousePricesDataset(Dataset):
    """Dataset-обёртка для табличных данных"""

    def __init__(self, X: np.ndarray, y: np.ndarray | None):
        self.X = torch.tensor(np.array(X, dtype=np.float32).copy(), dtype=torch.float32)
        self.y = None if y is None else torch.tensor(np.array(y, dtype=np.float32).copy(), dtype=torch.float32)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        if self.y is None:
            return self.X[index], torch.tensor(0.0)
        return self.X[index], self.y[index]


class HousePricesNN(nn.Module):
    """Простая полносвязная сеть для табличной регрессии"""

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 1,
        hidden_dim_1: int = 256,
        hidden_dim_2: int = 128,
        dropout_1: float = 0.3,
        dropout_2: float = 0.2,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim_1),
            nn.BatchNorm1d(hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(dropout_1),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.BatchNorm1d(hidden_dim_2),
            nn.ReLU(),
            nn.Dropout(dropout_2),
            nn.Linear(hidden_dim_2, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class RMSELoss(nn.Module):
    """RMSE как функция потерь"""

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, y_pred, y_true):
        return torch.sqrt(torch.mean((y_pred - y_true) ** 2) + self.eps)


@dataclass
class NeuralNetTrainingResult:
    cv_rmse_mean: float
    cv_rmse_std: float
    test_prediction: np.ndarray
    history: dict[str, list[list[float]]]


def _log_nn_epoch_progress(
    epoch: int,
    total_epochs: int,
    fold_idx: int,
    n_folds: int,
    last_reported_percent: int,
    train_loss: float,
    val_loss: float,
) -> int:
    """Печатает прогресс обучения нейросети каждые 10% и в конце."""
    percent = min(100, int((epoch + 1) * 100 / total_epochs))
    if percent >= last_reported_percent + 10 or epoch == total_epochs - 1:
        print(
            f"    NN fold {fold_idx}/{n_folds}: {percent}% ({epoch + 1}/{total_epochs})",
            f"- train_loss={train_loss:.4f}, val_loss={val_loss:.4f}",
        )
        return percent
    return last_reported_percent


def train_neural_network_cv(
    train_features: pd.DataFrame,
    target_log: pd.Series,
    test_features: pd.DataFrame,
    nn_config: dict,
    n_splits: int,
    random_state: int,
    device: str,
) -> NeuralNetTrainingResult:
    """Обучает нейросеть по фолдам и усредняет test-предсказания.

    Для каждого фолда scaler обучается отдельно. Это чтобы статистики нормализации не утекали из валидации обратно в train.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_val_scores = []
    train_history = []
    val_history = []
    lr_history = []
    test_predictions = []

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(train_features, target_log), start=1):
        print(f"Запуск обучения нейросети: фолд {fold_idx}/{n_splits}")
        model = HousePricesNN(
            input_dim=train_features.shape[1],
            hidden_dim_1=nn_config["hidden_dim_1"],
            hidden_dim_2=nn_config["hidden_dim_2"],
            dropout_1=nn_config["dropout_1"],
            dropout_2=nn_config["dropout_2"],
        ).to(device)

        loss_function = RMSELoss()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=nn_config["learning_rate"],
            weight_decay=nn_config["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer=optimizer,
            patience=nn_config["scheduler_patience"],
        )

        X_train_fold = train_features.iloc[train_idx].to_numpy()
        y_train_fold = target_log.iloc[train_idx].to_numpy()
        X_val_fold = train_features.iloc[val_idx].to_numpy()
        y_val_fold = target_log.iloc[val_idx].to_numpy()

        scaler = RobustScaler()
        X_train_fold = scaler.fit_transform(X_train_fold)
        X_val_fold = scaler.transform(X_val_fold)
        X_test_fold = scaler.transform(test_features.to_numpy())

        train_loader = DataLoader(
            HousePricesDataset(X_train_fold, y_train_fold),
            batch_size=nn_config["batch_size"],
            shuffle=True,
        )
        val_loader = DataLoader(
            HousePricesDataset(X_val_fold, y_val_fold),
            batch_size=nn_config["batch_size"],
            shuffle=False,
        )
        test_loader = DataLoader(
            HousePricesDataset(X_test_fold, None),
            batch_size=nn_config["batch_size"],
            shuffle=False,
        )

        fold_train_losses = []
        fold_val_losses = []
        fold_lr = []
        best_loss = float("inf")
        epochs_without_improvement = 0
        best_state = None
        last_reported_percent = 0

        for _epoch in range(nn_config["epochs"]):
            model.train()
            train_loss_sum = 0.0
            for x_batch, y_batch in tqdm(train_loader, leave=False):
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device).unsqueeze(1)

                prediction = model(x_batch)
                loss = loss_function(prediction, y_batch)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_loss_sum += loss.item()

            avg_train_loss = train_loss_sum / len(train_loader)

            model.eval()
            val_loss_sum = 0.0
            with torch.no_grad():
                for x_batch, y_batch in val_loader:
                    x_batch = x_batch.to(device)
                    y_batch = y_batch.to(device).unsqueeze(1)

                    prediction = model(x_batch)
                    loss = loss_function(prediction, y_batch)
                    val_loss_sum += loss.item()

            avg_val_loss = val_loss_sum / len(val_loader)
            scheduler.step(avg_val_loss)

            fold_train_losses.append(avg_train_loss)
            fold_val_losses.append(avg_val_loss)
            fold_lr.append(optimizer.param_groups[0]["lr"])
            last_reported_percent = _log_nn_epoch_progress(
                _epoch,
                nn_config["epochs"],
                fold_idx,
                n_splits,
                last_reported_percent,
                avg_train_loss,
                avg_val_loss,
            )

            if avg_val_loss < best_loss:
                best_loss = avg_val_loss
                epochs_without_improvement = 0
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= nn_config["early_stopping_rounds"]:
                break

        if best_state is None:
            best_state = model.state_dict()

        model.load_state_dict(best_state)
        fold_val_scores.append(best_loss)
        print(f"Фолд {fold_idx}/{n_splits} завершён: лучший val_loss={best_loss:.4f}, epochs={len(fold_train_losses)}")
        train_history.append(fold_train_losses)
        val_history.append(fold_val_losses)
        lr_history.append(fold_lr)

        model.eval()
        fold_test_predictions = []
        with torch.no_grad():
            for x_batch, _ in test_loader:
                prediction = model(x_batch.to(device))
                fold_test_predictions.append(prediction.cpu().numpy())

        test_predictions.append(np.concatenate(fold_test_predictions).flatten())

    mean_test_pred_log = np.mean(test_predictions, axis=0)
    final_test_prediction = np.expm1(mean_test_pred_log)

    return NeuralNetTrainingResult(
        cv_rmse_mean=float(np.mean(fold_val_scores)),
        cv_rmse_std=float(np.std(fold_val_scores)),
        test_prediction=final_test_prediction,
        history={"train_loss": train_history, "val_loss": val_history, "lr": lr_history},
    )


def get_device() -> str:
    """Возвращает устройство для обучения нейросети"""
    return "cuda" if torch.cuda.is_available() else "cpu"
