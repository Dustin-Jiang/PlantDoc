import json
import logging
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import cast

import numpy as np
from scipy.stats import loguniform
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from classifier.classifier import Classifier
from classifier.mlp import MLPClassifier
from classifier.sdg import SDGClassifier
from classifier.svm import SVMClassifier
from dataset import Dataset
from metrics.metrics import ClassifierResult
from processor.bovw import BoVWProcessor
from processor.efficientnet import EfficientNetProcessor
from processor.lbp import LBP_Processor
from processor.merge import MergeProcessor
from processor.orb import ORB_Processor
from metrics import (
    plot_confusion_matrix_for_result,
    plot_comparison,
    visualize_intermediate_samples,
)


logger = logging.getLogger(__name__)


def _build_classifiers() -> list[tuple[str, Callable[[], Classifier]]]:
    builders: list[tuple[str, Callable[[], Classifier]]] = []

    if enabled["svm"]:
        param_distributions = {
            "C": loguniform(0.1, 100),
            "gamma": ["scale", "auto"] + list(loguniform(0.001, 1).rvs(4)),
            "kernel": ["rbf", "linear"],
        }
        builders.append(
            (
                "SVM",
                lambda pd=param_distributions: SVMClassifier(
                    param_distributions=pd, n_iter=50
                ),
            )
        )

    if enabled["sdg"]:
        param_distributions = {
            "alpha": loguniform(1e-6, 1e-1),
            "learning_rate": ["constant", "optimal", "adaptive"],
            "eta0": loguniform(1e-4, 1.0),
            "max_iter": [1000, 20000],
            "tol": [1e-3, 1e-4],
        }
        builders.append(
            (
                "SGDClassifier",
                lambda pd=param_distributions: SDGClassifier(param_distributions=pd),
            )
        )

    if enabled["mlp"]:
        param_distributions = {
            "learning_rate_init": loguniform(1e-4, 1e-1),
            "alpha": loguniform(1e-6, 1e-2),
            "solver": ["adam", "sgd"],
            "batch_size": [16, 32, 64, 128, 256],
            "max_iter": [512, 2048, 8192, 32768],
            "hidden_layer_sizes": [(128,), (256, 128), (512, 256, 128)],
        }
        builders.append(
            (
                "MLPClassifier",
                lambda pd=param_distributions: MLPClassifier(
                    param_distributions=pd, validation_fraction=0.1
                ),
            )
        )

    return builders


def _train_and_evaluate(
    name: str,
    classifier: Classifier,
    trains: Dataset,
    tests: Dataset,
    label_names: list[str],
) -> ClassifierResult:
    logger.info("训练 %s 分类器...", name)
    start = time.perf_counter()
    classifier.train(trains.get_data(), trains.get_labels())
    train_time = time.perf_counter() - start

    logger.info("评估 %s 分类器...", name)
    start = time.perf_counter()
    y_pred = classifier.predict(tests.get_data(), tests.get_labels())
    predict_time = time.perf_counter() - start

    accuracy = float(accuracy_score(tests.get_labels(), y_pred))
    conf_mat = confusion_matrix(tests.get_labels(), y_pred, labels=label_names)
    report = cast(
        dict[str, float | dict[str, float]],
        classification_report(
            tests.get_labels(), y_pred, output_dict=True, zero_division=0
        ),
    )

    random_search = getattr(classifier, "random_search", None)
    best_params = getattr(random_search, "best_params_", None)

    logger.info(
        "%s Accuracy: %.4f | 训练耗时 %.2fs | 预测耗时 %.2fs",
        name,
        accuracy,
        train_time,
        predict_time,
    )

    return ClassifierResult(
        name=name,
        train_time=train_time,
        predict_time=predict_time,
        accuracy=accuracy,
        confusion_matrix=conf_mat,
        labels=label_names,
        processors=trains.get_processors_name(),
        classification_report=report,
        y_true=tests.get_labels().tolist(),
        y_pred=y_pred.tolist(),
        best_params=best_params,
    )


def run(trains: Dataset, tests: Dataset) -> list[ClassifierResult]:
    test_labels = tests.get_labels()
    label_names = sorted(set(test_labels.tolist()))

    results: list[ClassifierResult] = []
    for name, builder in _build_classifiers():
        classifier = builder()
        result = _train_and_evaluate(
            name,
            classifier,
            trains,
            tests,
            label_names,
        )
        results.append(result)

    if not results:
        logger.warning("没有启用任何分类器。")

    return results


enabled = {
    "svm": True,
    "sdg": True,
    "mlp": True,
}


def main():
    results = []

    lbp = LBP_Processor()
    orb = ORB_Processor()
    logger.info("ORB 特征维度: %d", orb.get_orb_shape())

    bovw = BoVWProcessor(orb_shape=orb.get_orb_shape(), k=128)
    trains = Dataset("./datasets/train").apply(MergeProcessor([lbp, orb]))
    tests = Dataset("./datasets/test").apply(MergeProcessor([lbp, orb]))

    efficientnet = EfficientNetProcessor()
    efficientnet_trains = Dataset("./datasets/train").apply(efficientnet)
    efficientnet_tests = Dataset("./datasets/test").apply(efficientnet)

    logger.info("使用原始特征的数据")
    results = results + run(trains, tests)

    logger.info("使用 EfficientNet 处理器的数据")
    results = results + run(efficientnet_trains, efficientnet_tests)

    figure_root = Path("./logs/figures") / datetime.now().strftime("%Y%m%d_%H%M%S")
    figure_root.mkdir(parents=True, exist_ok=True)

    bovw.fit(trains.get_data())
    visualize_intermediate_samples(trains, lbp, orb, bovw, figure_root / "intermediate")

    logger.info("应用 BoVW 处理器:")
    trains = trains.apply(bovw, cache=False)
    tests = tests.apply(bovw, cache=False)

    logger.info("使用 BoVW 处理器的数据")
    results = results + run(trains, tests)

    logger.info("使用 EfficientNet + BoVW 处理器的数据")
    results = results + run(efficientnet_trains + trains, efficientnet_tests + tests)

    if results:
        plot_comparison(results, figure_root / "comparison.png")
        best_result = max(results, key=lambda res: res.accuracy)
        plot_confusion_matrix_for_result(
            best_result, figure_root / "best_confusion_matrix.png"
        )
        with open(figure_root / "results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4, ensure_ascii=False)
    else:
        logger.warning("无可用模型结果，跳过统计图绘制。")


if __name__ == "__main__":
    logging_path = Path("./logs")
    if logging_path.exists() is False:
        logging_path.mkdir(parents=True)

    logger = logging.getLogger()

    console_handler = logging.StreamHandler(sys.stdout)
    file_handler = logging.FileHandler(logging_path / f"{int(time.time())}.log")
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.setLevel(logging.DEBUG)
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    main()
