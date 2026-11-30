from src.training.train_boosting import cli


if __name__ == "__main__":
    cli("xgboost", "configs/xgboost_gpu.yaml")
