from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.utils.config import load_config
from src.pipeline import run_pipeline
from src.utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Запуск ML-пайплайна для House Prices.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Путь до YAML-конфига.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)

    seed_everything(config["random_state"])
    summary = run_pipeline(config)

    print("Пайплайн завершён.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
