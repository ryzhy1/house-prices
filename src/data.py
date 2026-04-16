from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_raw_data(train_path: str | Path, test_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Читает train и test из CSV-файлов"""
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df
