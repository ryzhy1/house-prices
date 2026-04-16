# House Prices ML Project

Полноценный ML-проект для задачи регрессии **Kaggle House Prices**.

Репозиторий оформлен в формате, удобном для сдачи:
- основной код вынесен из ноутбука в отдельные модули
- есть конфиг
- есть единая точка входа `main.py`
- есть отдельный EDA-ноутбук
- есть README, Makefile и список зависимостей

## Что реализовано

- воспроизводимый запуск через `main.py`
- конфиг `configs/default.yaml` для гиперпараметров и управления пайплайном
- EDA в отдельном ноутбуке `notebooks/01_eda_house_prices.ipynb`
- baseline-модели:
  - Lasso
  - ElasticNet
  - Kernel Ridge
- бустинги:
  - Gradient Boosting
  - XGBoost
  - LightGBM
- DL-модель:
  - табличная нейросеть на PyTorch
- стекинг
- финальный взвешенный ансамбль
- сохранение таблицы результатов и submission-файлов

## Структура проекта

```text
.
├── configs/
│   └── default.yaml
├── data/
│   └── raw/
├── notebooks/
│   └── 01_eda_house_prices.ipynb
├── src/
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   ├── pipeline.py
│   ├── models/
│   │   ├── classical.py
│   │   ├── neural_net.py
│   │   └── stacking.py
│   └── utils/
│       ├── io.py
│       └── repro.py
├── main.py
├── Makefile
└── requirements.txt
```

## Как запустить

### 1. Подготовить данные

Положите файлы соревнования в папку:

```text
data/raw/train.csv
data/raw/test.csv
```

### 2. Установить зависимости

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

или через Makefile:

```bash
make install
```

### 3. Запустить обучение

```bash
python main.py --config configs/default.yaml
```

или:

```bash
make run
```

## Что получится после запуска

В папке `artifacts/` будут сохранены:

- `model_scores.csv` — таблица с CV-метриками по моделям
- `model_scores.md` — та же таблица в Markdown-формате
- `run_summary.json` — краткая сводка запуска
- `nn_history.json` — история обучения нейросети
- `models/` — сериализованные модели
- `submissions/` — submission-файлы по отдельным моделям и ансамблю

## Таблица моделей и метрик

Ниже показана структура таблицы с результатами по моделям. После запуска значения будут записаны в `artifacts/model_scores.csv` и `artifacts/model_scores.md`.

[artifacts/model_scores.md](artifacts/model_scores.md)

## Основные выводы по EDA

- таргет `SalePrice` имеет заметную правостороннюю скошенность, поэтому используется `log1p`
- самые сильные признаки связаны с качеством дома, жилой площадью и площадью подвала
- пропуски в ряде колонок означают отсутствие сущности и заполняются осмысленно
- для уменьшения skewness численных признаков используется `boxcox1p`
- сочетание feature engineering, бустингов и ансамблей даёт лучший результат, чем baseline

## Что регулируется через конфиг

В `configs/default.yaml` можно управлять:
- количеством фолдов
- random seed
- гиперпараметрами моделей
- включением и выключением отдельных частей пайплайна
- путями до данных и артефактов
- весами финального ансамбля

## Итог

Проект соответствует типовым требованиям к сдаче ML-проекта:
- есть воспроизводимый запуск
- есть отдельный EDA
- есть baseline
- есть минимум два бустинга
- есть DL-модель
- есть README и конфиг
- код разбит по модулям и пригоден для чтения


![alt text](image.png)