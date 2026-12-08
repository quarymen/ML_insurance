from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from typing import Callable

from src.training.train import load_config, train

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Baseline:
    name: str
    config_path: str
    runner: Callable[[dict], str]


@dataclass(frozen=True)
class Result:
    name: str
    status: str
    run_id: str
    seconds: float


def run_xgboost(config: dict) -> str:
    from src.training.train_boosting import run_baseline

    return run_baseline(config, expected_framework="xgboost")


def run_lightgbm(config: dict) -> str:
    from src.training.train_boosting import run_baseline

    return run_baseline(config, expected_framework="lightgbm")


def run_catboost_baseline(config: dict) -> str:
    from src.training.train_catboost import run_baseline

    return run_baseline(config)


def run_random_forest(config: dict) -> str:
    _, metrics, run_id = train(config)
    logger.info("Random Forest validation AP=%.6f", metrics["validation_average_precision"])
    return run_id


BASELINES = {
    "catboost": Baseline(
        name="catboost",
        config_path="configs/catboost_gpu.yaml",
        runner=run_catboost_baseline,
    ),
    "xgboost": Baseline(
        name="xgboost",
        config_path="configs/xgboost_gpu.yaml",
        runner=run_xgboost,
    ),
    "lightgbm": Baseline(
        name="lightgbm",
        config_path="configs/lightgbm_gpu.yaml",
        runner=run_lightgbm,
    ),
    "random_forest": Baseline("random_forest", "configs/random_forest.yaml", run_random_forest),
}


def run_baselines(model_names: list[str], fail_fast: bool = False) -> list[Result]:
    results: list[Result] = []
    for model_name in model_names:
        baseline = BASELINES[model_name]
        started = time.perf_counter()
        logger.info("Запуск baseline: %s", model_name)
        try:
            run_id = baseline.runner(load_config(baseline.config_path))
        except Exception:
            elapsed = time.perf_counter() - started
            logger.exception("Baseline %s завершился с ошибкой", model_name)
            results.append(Result(model_name, "FAILED", "-", elapsed))
            if fail_fast:
                break
        else:
            elapsed = time.perf_counter() - started
            results.append(Result(model_name, "OK", run_id, elapsed))
            logger.info("Baseline %s завершён за %.1f сек.", model_name, elapsed)
    return results


def print_summary(results: list[Result]) -> None:
    print("\nBaseline summary")
    print(f"{'model':<12} {'status':<8} {'seconds':>10}  run_id")
    print("-" * 68)
    for result in results:
        print(
            f"{result.name:<12} {result.status:<8} "
            f"{result.seconds:>10.1f}  {result.run_id}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run baselines sequentially"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=tuple(BASELINES),
        default=list(BASELINES),
        help="Models to run in the specified order",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately after the first failed baseline",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    results = run_baselines(args.models, fail_fast=args.fail_fast)
    print_summary(results)
    if any(result.status == "FAILED" for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
