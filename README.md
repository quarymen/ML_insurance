# ML_insurance
Проект для предсказания, купит ли человек страховку на основе ML.

**Впервые в проекте?** [Пошаговая инструкция для команды: открыть форму, проверить прогноз и запустить обучение](docs/quickstart-ru.md).

## Загрузка датасета

Из корневой папки проекта выполните:

```bash
python3 scripts/download_dataset.py
```

Скрипт скачает датасет с Яндекс.Диска и сохранит его в `data/train.csv`. Для работы требуется доступ в интернет. Файл занимает около 663 МБ.

## Обучение и MLflow

Для проекта нужен Python 3.12.

Установите ML-зависимости отдельно от веб-приложения:

```bash
pip install -r requirements-ml.txt
```

Подготовьте фиксированные разбиения:

```bash
python -m src.data.split
```

В другом терминале запустите обучение:

```bash
python -m src.training.train --config configs/train.yaml
```

Pipeline без отдельного сервера записывает эксперименты напрямую в локальную базу
`mlflow.db`, а артефакты — в `mlruns/`. Логируются параметры, validation-метрики,
модель, конфигурация и bundle `models/model_bundle.joblib`. Путь к другому MLflow
backend при необходимости задаётся через `MLFLOW_TRACKING_URI`. Финальная
test-выборка при обучении не используется.

### Три GPU-эксперимента: CatBoost, XGBoost и LightGBM

Все три модели используют одни и те же признаки, разбиения и метрику выбора
гиперпараметров. Каждый запуск попадает в отдельный MLflow experiment:
`insurance-catboost-gpu`, `insurance-xgboost-gpu` или `insurance-lightgbm-gpu`.

Baseline без подбора параметров:

```bash
python -m src.training.run_gpu_baselines
```

Единый скрипт последовательно запускает CatBoost, XGBoost, LightGBM на GPU и Random Forest на CPU,
выводит итоговый статус и MLflow `run_id` для каждой модели. Если одна модель упала,
остальные всё равно запускаются, а итоговый exit code будет ненулевым. Для остановки
после первой ошибки добавьте `--fail-fast`. Можно запустить выбранные модели:

```bash
python -m src.training.run_gpu_baselines --models catboost xgboost
```

Запустить только Random Forest на CPU:

```bash
python -m src.training.run_gpu_baselines --models random_forest
```

Конфиг `configs/random_forest.yaml` использует `sklearn.ensemble.RandomForestClassifier`
со 100 деревьями. Validation AP сохраняется в MLflow experiment `insurance-random-forest`.

Отдельные команды baseline:

```bash
python -m src.training.train_catboost --mode baseline --config configs/catboost_gpu.yaml
python -m src.training.train_xgboost --mode baseline --config configs/xgboost_gpu.yaml
python -m src.training.train_lightgbm --mode baseline --config configs/lightgbm_gpu.yaml
```

Подбор параметров с Optuna и стратифицированной кросс-валидацией:

```bash
python -m src.training.train_catboost --mode tune --config configs/catboost_gpu.yaml
python -m src.training.train_xgboost --mode tune --config configs/xgboost_gpu.yaml
python -m src.training.train_lightgbm --mode tune --config configs/lightgbm_gpu.yaml
```

### Stacking трёх XGBoost

Отдельный pipeline объединяет три XGBoost разной сложности через логистическую
метамодель. Метамодель обучается на отдельной meta-части каждого training fold,
а качество измеряется на внешнем fold, поэтому validation-таргет не попадает в
обучение. Baseline стека:

```bash
python -m src.training.train_xgboost_stack --mode baseline
```

Совместный подбор параметров трёх XGBoost и коэффициента регуляризации метамодели:

```bash
python -m src.training.train_xgboost_stack --mode tune
```

По умолчанию используются 15 trials, 3 внешних фолда и 300 000 строк. Один trial
обучает девять XGBoost-моделей, поэтому этот подбор заметно дольше одиночной модели.
Результаты записываются в отдельный experiment `insurance-xgboost-stack-gpu`, а
bundle сохраняется в `models/xgboost_stack_gpu.joblib`.

В стандартных конфигах на каждом trial минимизируется
`mean_logloss + stability_weight × std_logloss`.
Среднее, стандартное отклонение и значения LogLoss каждого фолда записываются
в отдельный вложенный MLflow run. Финальная модель обучается с лучшими параметрами
и логируется вместе с конфигом, метриками и feature importance. Лимиты строк,
число фолдов, число trial и границы поиска задаются в соответствующем YAML-файле.
Значение `null` для лимита строк включает всю обучающую выборку.

Расширенный XGBoost-поиск, ориентированный на PR-AUC, запускается отдельно:

```bash
python -m src.training.train_xgboost \
  --mode tune \
  --config configs/xgboost_pr_auc_gpu.yaml
```

Он выполняет 40 trials на 500 000 строках и максимизирует
`mean_average_precision − stability_weight × std_average_precision` по трём фолдам.
Лимит деревьев увеличен до 1500, а результат сохраняется отдельно от предыдущей
модели и MLflow experiment.

GPU выбирается прямо в конфигах: CatBoost использует `task_type: GPU`, XGBoost —
`device: cuda:0`, LightGBM — `device_type: gpu`. PyPI wheel LightGBM для Linux и
Windows включает OpenCL GPU backend; на машине должен быть установлен OpenCL runtime
из драйвера видеокарты. Для CUDA-сборки LightGBM на Linux замените параметр на
`device_type: cuda` и установите CUDA-вариант LightGBM. GPU-обучение CatBoost может
давать небольшие расхождения между повторными запусками из-за порядка операций с
плавающей точкой.

В минимальном Debian/Ubuntu-контейнере для LightGBM также установите OpenMP runtime:
`apt-get install -y libgomp1`.

Если нужен CPU-запуск CatBoost, сохранён прежний конфиг `configs/catboost.yaml`.

### Сохранение результатов эксперимента в Git

Параметры, validation-метрики и лучший CV trial можно экспортировать из локальной
базы MLflow в JSON:

```bash
python -m src.training.export_mlflow_run \
  --run-id RUN_ID \
  --output results/experiment_name.json
```

JSON-файл можно добавить в Git. База `mlflow.db`, каталог `mlruns/` и бинарные
модели остаются локальными и не коммитятся.

## Веб-интерфейс (Django)

Проект включает в себя веб-интерфейс для предсказания вероятности покупки страховки.

### Запуск локально (для разработки)
1. Создайте виртуальное окружение: `python -m venv .venv`
2. Активируйте его: 
   - Windows: `.venv\Scripts\activate`
   - Linux/Mac: `source .venv/bin/activate`
3. Установите зависимости: `pip install -r requirements.txt`
4. Перейдите в папку с Django: `cd app`
5. Запустите сервер: `python manage.py runserver`
6. Откройте `http://127.0.0.1:8000/`

### Запуск через Docker
1. Убедитесь, что у вас установлен Docker Desktop.
2. В корне проекта выполните:
   ```bash
   docker compose up --build
   ```

Для прогноза Django использует tuned XGBoost на CPU. Перед запуском приложения
или сборкой Docker скачайте модель из корня репозитория:

```bash
git lfs pull --include="trained_models/xgboost_tuned/bundle/xgboost_gpu_model.json"
```

Маршрут `/health/` возвращает MLflow run ID загруженной модели.
