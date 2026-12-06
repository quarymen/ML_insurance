# Experiment results

Версионируемые отчёты экспериментов сохраняются в эту папку командой:

```bash
python -m src.training.export_mlflow_run \
  --run-id RUN_ID \
  --output results/experiment_name.json
```

Отчёт содержит параметры и метрики родительского MLflow run, а для tuning run —
также параметры и CV-метрики лучшего вложенного trial. Бинарные модели и локальная
база `mlflow.db` в Git не добавляются.
