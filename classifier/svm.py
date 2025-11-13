import logging
from typing import Sequence
import numpy as np
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from classifier.classifier import Classifier

logger = logging.getLogger(__name__)


class SVMClassifier(Classifier):
    def __init__(self, param_grid: Sequence[dict]):
        super().__init__("SVM")
        self.svm_base = SVC(random_state=42)
        self.param_grid = param_grid

    def train(self, data: np.ndarray, labels: np.ndarray):
        # 使用GridSearchCV进行参数搜索（使用3折交叉验证）
        self.grid_search = GridSearchCV(
            self.svm_base,
            self.param_grid,
            cv=3,  # 3折交叉验证
            scoring="accuracy",
            n_jobs=-1,  # 使用所有CPU核心
            verbose=2,  # 显示详细信息
        )

        # 在训练集上进行网格搜索
        self.grid_search.fit(data, labels)

        # 输出最优参数
        logger.info("最优参数: %s", self.grid_search.best_params_)
        logger.info("交叉验证最高准确率: %f", self.grid_search.best_score_)

    def predict(self, data: np.ndarray, labels: np.ndarray) -> np.ndarray:
        best_svm = self.grid_search.best_estimator_
        y_pred = best_svm.predict(data)
        logger.info("Accuracy on independent test set: %f", accuracy_score(labels, y_pred))
        logger.info(
            "Classification Report (test set):\n%s",
            classification_report(labels, y_pred, zero_division=0),
        )