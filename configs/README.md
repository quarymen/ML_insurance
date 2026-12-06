# configs

Конфигурационные файлы проекта:

- `catboost_gpu.yaml` — CatBoost на первой GPU;
- `xgboost_gpu.yaml` — XGBoost на `cuda:0`;
- `xgboost_pr_auc_gpu.yaml` — расширенный XGBoost tuning по PR-AUC;
- `xgboost_stack_gpu.yaml` — stacking трёх XGBoost на `cuda:0`;
- `lightgbm_gpu.yaml` — LightGBM через OpenCL GPU backend;
- `catboost.yaml` — CPU-конфиг CatBoost для локальной проверки;
- `train.yaml` — линейный baseline;
- `split.yaml` — фиксированное разбиение данных.

У каждого GPU-конфига отдельное имя MLflow experiment и отдельный путь модели.
MLflow работает без сервера: runs записываются в `mlflow.db`, артефакты — в
локальный каталог `mlruns/`.
