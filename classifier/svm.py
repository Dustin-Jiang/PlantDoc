import logging
import time
from typing import Sequence
import numpy as np
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.svm import SVC
from classifier.classifier import Classifier

logger = logging.getLogger(__name__)


class SVMClassifier(Classifier):
    def __init__(self, param_distributions: dict, n_iter: int = 20):
        super().__init__("SVM")
        self.svm_base = SVC(random_state=int(time.time()))
        self.param_distributions = param_distributions
        self.n_iter = n_iter

    def train(self, data: np.ndarray, labels: np.ndarray):
        self.random_search = RandomizedSearchCV(
            self.svm_base,
            self.param_distributions,
            n_iter=self.n_iter,  # 随机搜索的迭代次数
            cv=3,  # 3折交叉验证
            scoring="accuracy",
            n_jobs=-1,  # 使用所有CPU核心
            verbose=2,  # 显示详细信息
            random_state=int(time.time()),
        )

        # 在训练集上进行随机搜索
        self.random_search.fit(data, labels)

        # 输出最优参数
        logger.info("最优参数: %s", self.random_search.best_params_)
        logger.info("交叉验证最高准确率: %f", self.random_search.best_score_)

    def predict(self, data: np.ndarray, labels: np.ndarray) -> np.ndarray:
        best_svm = self.random_search.best_estimator_
        y_pred = best_svm.predict(data) # type: ignore
        logger.info("Accuracy on independent test set: %f", accuracy_score(labels, y_pred))
        logger.info(
            "Classification Report (test set):\n%s",
            classification_report(labels, y_pred, zero_division=0),
        )
        return y_pred