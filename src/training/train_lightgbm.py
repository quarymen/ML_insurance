from src.training.train_boosting import cli


if __name__ == "__main__":
    cli("lightgbm", "configs/lightgbm_gpu.yaml")
