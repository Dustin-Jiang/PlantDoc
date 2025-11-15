import logging
from typing import Optional

import numpy as np
from sklearn.cluster import KMeans

from processor.processor import Processor

logger = logging.getLogger(__name__)


class BoVWProcessor(Processor):
    def __init__(self, orb_shape: int, k: int = 128, random_state: Optional[int] = 0):
        super().__init__("BoVW")
        self.orb_shape = orb_shape
        self.k = k
        self.random_state = random_state
        self._kmeans: Optional[KMeans] = None
        self._effective_k: Optional[int] = None

    def get_name(self):
        return self.name + f"_k{self.k}"

    def process(self, vecs: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "BoVW process() is not implemented. Use iter() instead."
        )

    def iter(self, vecs: list[np.ndarray]) -> list[np.ndarray]:
        if self._kmeans is None:
            logger.error("BoVW 词汇未初始化. 请先调用 fit().")
            raise RuntimeError("BoVW 词汇未初始化. 请先调用 fit().")

        logger.info("开始编码 BoVW 特征…")
        return [self._transform_vector(vec) for vec in vecs]

    def fit(self, vecs: np.ndarray) -> None:
        orb_features = self._collect_orb_features(vecs)
        n_descriptors = orb_features.shape[0]

        if n_descriptors == 0:
            raise ValueError("未找到任何 ORB 描述子，无法构建 BoVW 词汇表。")

        effective_k = min(self.k, n_descriptors)
        if effective_k < self.k:
            logger.warning(
                "ORB 描述子数量不足 (%d) 无法支持 %d 个视觉词，退化为 %d 个聚类。",
                n_descriptors,
                self.k,
                effective_k,
            )

        kmeans = KMeans(n_clusters=effective_k, random_state=self.random_state)
        logger.debug("使用 %d 个聚类拟合 K-Means。", effective_k)
        kmeans.fit(orb_features)

        self._kmeans = kmeans
        self._effective_k = effective_k
        logger.info("BoVW 词汇构建完成。")

    def _collect_orb_features(self, vecs: np.ndarray) -> np.ndarray:
        collected: list[np.ndarray] = []
        for vec in vecs:
            orb_feats: np.ndarray = vec[-self.orb_shape :]
            if orb_feats.size == 0:
                continue
            collected.append(orb_feats.reshape(-1, 32))

        if collected:
            orb_features = np.vstack(collected)
        else:
            orb_features = np.empty((0, 32))

        logger.info("聚类前 ORB 特征数量: %d", orb_features.shape[0])
        return orb_features

    def _transform_vector(self, vec: np.ndarray) -> np.ndarray:
        if self._kmeans is None or self._effective_k is None:
            raise RuntimeError("BoVWProcessor 尚未拟合，请先调用 fit().")

        orb_feats: np.ndarray = vec[-self.orb_shape :]
        lbp_feats: np.ndarray = vec[: -self.orb_shape]

        if orb_feats.size == 0:
            logger.warning("输入向量缺少 ORB 特征，返回零直方图。")
            hist = np.zeros(self.k, dtype=np.float64)
        else:
            orb_feat = orb_feats.reshape(-1, 32)
            labels = self._kmeans.predict(orb_feat)
            hist, _ = np.histogram(labels, bins=np.arange(self.k + 1), density=True)

        feature = np.concatenate([lbp_feats, hist])
        return feature

    def transform_single(self, vec: np.ndarray) -> np.ndarray:
        """公开的单样本转换接口，便于可视化等场景。"""

        return self._transform_vector(vec)
