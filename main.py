import logging
from pathlib import Path
import sys
import time

from classifier.sdg import SDGClassifier
from classifier.svm import SVMClassifier
from classifier.mlp import MLPClassifier
from dataset import Dataset
from processor.bovw import BoVWProcessor
from processor.lbp_orb import LBP_ORB_Processor
from scipy.stats import loguniform

def run(trains: Dataset, tests: Dataset) -> None:
    if enabled["svm"]:
        # 定义参数分布
        param_distributions = {
            "C": loguniform(0.1, 100),  # 正则化参数
            "gamma": ["scale", "auto"] + list(loguniform(0.001, 1).rvs(4)),  # RBF核参数
            "kernel": ["rbf", "linear"],  # 核函数类型
        }
        svm_classifier = SVMClassifier(param_distributions=param_distributions, n_iter=50)
        logger.info("训练 SVM 分类器...")
        svm_classifier.train(trains.get_data(), trains.get_labels())
        logger.info("评估 SVM 分类器...")
        svm_classifier.predict(tests.get_data(), tests.get_labels())

    if enabled["sdg"]:
        param_distributions = {
            'alpha': loguniform(1e-6, 1e-1),          # L2 正则化强度（越小正则越弱）
            'learning_rate': ['constant', 'optimal', 'adaptive'],
            'eta0': loguniform(1e-4, 1.0),            # 初始学习率（仅在 constant/adaptive 时有效）
            'max_iter': [1000, 20000],
            'tol': [1e-3, 1e-4]
        }
        sgd_classifier = SDGClassifier(param_distributions=param_distributions)
        logger.info("训练 SGD 分类器...")
        sgd_classifier.train(trains.get_data(), trains.get_labels())
        logger.info("评估 SGD 分类器...")
        sgd_classifier.predict(tests.get_data(), tests.get_labels())

    if enabled["mlp"]:
        param_distributions = {
            'learning_rate_init': loguniform(1e-4, 1e-1),   # 初始学习率
            'alpha': loguniform(1e-6, 1e-2),                # L2 正则化参数
            'solver': ['adam', 'sgd'],             # 优化算法
            'batch_size': [16, 32, 64, 128, 256],           # 批大小
            'max_iter': [512, 2048, 8192, 32768],                     # 最大迭代次数
            'hidden_layer_sizes': [(128,), (256, 128), (512, 256, 128)],  # 隐藏层结构
        }
        mlp_classifier = MLPClassifier(
            param_distributions=param_distributions,
            validation_fraction=0.1
        )
        logger.info("训练 MLP 分类器...")
        mlp_classifier.train(trains.get_data(), trains.get_labels())
        logger.info("评估 MLP 分类器...")
        mlp_classifier.predict(tests.get_data(), tests.get_labels())

enabled = {
    "svm": True,
    "sdg": True,
    "mlp": True,
}

def main():
    lbp_orb = LBP_ORB_Processor()
    logger.info("LBP_ORB 特征维度: %d", lbp_orb.get_orb_shape())

    bovw = BoVWProcessor(orb_shape=lbp_orb.get_orb_shape(), k=128)
    # 使用整个训练集进行训练，并在独立的测试集上评估
    trains = Dataset("./datasets/train", lbp_orb)
    tests = Dataset("./datasets/test", lbp_orb)
    # 不使用BoVW, 维度较高, 分类效果欠佳
    # logger.info("未使用 BoVW 处理器:")
    # run(trains, tests)

    # 使用BoVW之后, 维度降低的同时分类效果能得到一定的提升
    bovw.fit(trains.get_data())
    trains = trains.apply(bovw, cache=False)
    tests = tests.apply(bovw, cache=False)
    logger.info("应用 BoVW 处理器:")
    run(trains, tests)


if __name__ == "__main__":
    logging_path = Path("./logs")
    if logging_path.exists() is False:
        logging_path.mkdir(parents=True)
    
    logger = logging.getLogger()

    console_handler = logging.StreamHandler(sys.stdout)
    file_handler = logging.FileHandler(logging_path / f'{int(time.time())}.log')
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.setLevel(logging.DEBUG)
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    main()
