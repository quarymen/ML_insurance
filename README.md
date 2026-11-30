# ML_insurance
Проект для предсказания, купит ли человек страховку на основе ML.

## Загрузка датасета

Из корневой папки проекта выполните:

```bash
python3 scripts/download_dataset.py
```

Скрипт скачает датасет с Яндекс.Диска и сохранит его в `data/train.csv`. Для работы требуется доступ в интернет. Файл занимает около 663 МБ.

## Обучение и MLflow

Для проекта нужен Python 3.12 (минимально допустимая версия — 3.10).

Установите ML-зависимости отдельно от веб-приложения:

```bash
pip install -r requirements-ml.txt
```

Подготовьте фиксированные разбиения и запустите MLflow UI:

```bash
python -m src.data.split
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000
```

В другом терминале запустите обучение:

```bash
python -m src.training.train --config configs/train.yaml
```

Эксперимент появится на `http://127.0.0.1:5000`. Pipeline логирует параметры,
метрики validation, sklearn-модель, конфигурацию и bundle
`models/model_bundle.joblib`. Tracking server можно заменить через
`MLFLOW_TRACKING_URI`. Финальная test-выборка при обучении не используется.

### CatBoost baseline и подбор параметров

Быстрый baseline запускается с нативной обработкой категориальных признаков CatBoost:

```bash
python -m src.training.train_catboost --mode baseline --config configs/catboost.yaml
```

Подбор параметров использует Optuna и стратифицированную кросс-валидацию:

```bash
python -m src.training.train_catboost --mode tune --config configs/catboost.yaml
```

На каждом trial минимизируется `mean_logloss + stability_weight × std_logloss`.
Среднее, стандартное отклонение и значения LogLoss каждого фолда записываются
в отдельный вложенный MLflow run. Лимиты строк, число фолдов, число trial и границы
поиска задаются в `configs/catboost.yaml`. Значение `null` для лимита строк включает
всю обучающую выборку.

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
