import logging
import time
from typing import Literal
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report
import numpy as np

from classifier.classifier import Classifier
logger = logging.getLogger(__name__)

class SDGClassifier(Classifier):
    def __init__(
        self, 
        param_distributions, 
        loss: Literal['hinge', 'log_loss', 'log', 'modified_huber', 'squared_hinge', 'perceptron', 'squared_error', 'huber', 'epsilon_insensitive', 'squared_epsilon_insensitive']='log_loss',
        validation_fraction=0.1
    ):
        super().__init__("SGDClassifier")
        self.param_distributions = param_distributions
        self.sgd = SGDClassifier(
            loss=loss,
            random_state=int(time.time()),
            early_stopping=True,    # 可选：启用早停（需提供 validation_fraction）
            validation_fraction=validation_fraction # 早停用的验证比例
        )
        self.random_search = RandomizedSearchCV(
            estimator=self.sgd,
            param_distributions=param_distributions,
            n_iter=30,              # 随机尝试 30 组参数
            cv=3,                   # 3 折交叉验证（加快速度，适合大数据）
            scoring='accuracy',     # 评估指标
            n_jobs=-1,              # 使用所有 CPU 核心
            verbose=2,              # 打印进度
            random_state=42,
            error_score='raise'     # 出错时提示
        )
    
    def train(self, data: np.ndarray, labels: np.ndarray):
        # 6. 在训练集上执行参数搜索（仅使用 X_train, y_train）
        logger.info("开始超参数搜索...")
        self.random_search.fit(data, labels)
                
        logger.info("最佳参数:")
        logger.info(self.random_search.best_params_)
        logger.info(f"最佳交叉验证准确率: {self.random_search.best_score_:.4f}")

    def predict(self, data: np.ndarray, labels: np.ndarray) -> np.ndarray:
        best_sgd = self.random_search.best_estimator_
        y_pred = best_sgd.predict(data) # type: ignore
        logger.info(classification_report(labels, y_pred, zero_division=0))
        return y_pred
