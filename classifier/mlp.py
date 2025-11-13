from typing import Literal

import logging
import time
import numpy as np
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neural_network import MLPClassifier as MLP
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder

from classifier.classifier import Classifier

logger = logging.getLogger(__name__)

class MLPClassifier(Classifier):
    def __init__(
        self, param_distributions: dict,
        activation: Literal["identity", "logistic", "tanh", "relu"] = "relu",
        validation_fraction: float = 0.1
    ):
        super().__init__("MLPClassifier")
        self.label_encoder = LabelEncoder()
        self.mlp = MLP(
            activation=activation, 
            random_state=int(time.time()),
            early_stopping=True,
            validation_fraction=validation_fraction
        )
        self.random_search = RandomizedSearchCV(
            estimator=self.mlp,
            param_distributions=param_distributions,
            n_iter=30,              # 随机尝试 30 组参数
            cv=3,                   # 3 折交叉验证（加快速度，适合大数据）
            scoring='accuracy',     # 评估指标
            n_jobs=-1,              # 使用所有 CPU 核心
            verbose=2,              # 打印进度
        )

    def train(self, data: np.ndarray, labels: np.ndarray):
        logger.info("开始训练 MLPClassifier…")
        encoded_labels = self.label_encoder.fit_transform(labels)
        self.random_search.fit(data, encoded_labels)
        logger.info("MLPClassifier 训练最佳参数: %s", self.random_search.best_params_)
    
    def predict(self, data: np.ndarray, labels: np.ndarray) -> np.ndarray:
        encoded_pred = self.random_search.best_estimator_.predict(data) # type: ignore
        y_pred = self.label_encoder.inverse_transform(encoded_pred)
        logger.info(classification_report(labels, y_pred, zero_division=0))
        return y_pred
