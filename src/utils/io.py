from __future__ import annotations

from pathlib import Path

import pandas as pd


def ensure_directories(*paths: str | Path) -> None:
    """Создаёт директории, если они отсутствуют"""
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def save_submission(ids: pd.Series, predictions, path: str | Path) -> pd.DataFrame:
    submission = pd.DataFrame({"Id": ids.astype(int), "SalePrice": predictions})
    submission.to_csv(path, index=False)
    return submission
