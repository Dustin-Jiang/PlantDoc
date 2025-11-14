import logging
from pathlib import Path
import cv2
import numpy as np
from skimage.feature import local_binary_pattern

from .processor import Processor

logger = logging.getLogger(__name__)


class LBP_ORB_Processor(Processor):
    def __init__(
        self,
        n_keypoints=100,
        scaleFactor=1.1,
        nlevels=10,
        edgeThreshold=15,
        firstLevel=0,
    ):
        super().__init__("LBP_ORB")
        self.n_keypoints = n_keypoints
        self.scaleFactor = scaleFactor
        self.nlevels = nlevels
        self.edgeThreshold = edgeThreshold
        self.firstLevel = firstLevel

    def get_name(self):
        return (
            self.name
            + f"_kp{self.n_keypoints}_sf{self.scaleFactor}_nl{self.nlevels}_et{self.edgeThreshold}_fl{self.firstLevel}"
        )

    def process(self, vecs: np.ndarray) -> np.ndarray:
        try:
            feat = self.extract_combined_features(vecs)
            logger.debug("联合特征向量维度: %s", feat.shape)
            logger.debug("特征向量前10维: %s", feat[:10])
            return feat
        except Exception as e:
            logger.error("错误: %s", e)
            raise e

    def extract_lbp_features(
        self, image: np.ndarray, radius=1, n_points=8, method="uniform"
    ):
        """
        提取 LBP 直方图特征（固定维度）
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        lbp = local_binary_pattern(gray, n_points, radius, method)
        n_bins = n_points + 2 if method == "uniform" else 256
        hist, _ = np.histogram(
            lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True
        )
        return hist  # shape: (n_bins,)

    def extract_orb_features(self, image: np.ndarray):
        """
        提取 ORB 描述子并转换为固定长度向量
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        orb = cv2.ORB_create(  # type: ignore
            nfeatures=self.n_keypoints,
            scaleFactor=self.scaleFactor,  # 降低缩放因子，增加金字塔层级
            nlevels=self.nlevels,  # 增加金字塔层数
            edgeThreshold=self.edgeThreshold,  # 可根据需要调整
            firstLevel=self.firstLevel,  # 从原始图像开始
        )
        _, descriptors = orb.detectAndCompute(gray, None)

        # ORB 描述子维度为 32
        orb_dim = 32
        if descriptors is None:
            # 无关键点时返回零向量
            return np.zeros(self.n_keypoints * orb_dim)

        # 截断或填充至固定数量关键点
        if descriptors.shape[0] < self.n_keypoints:
            pad = np.zeros(
                (self.n_keypoints - descriptors.shape[0], orb_dim), dtype=np.uint8
            )
            descriptors = np.vstack([descriptors, pad])
        else:
            descriptors = descriptors[: self.n_keypoints]

        return descriptors.flatten()  # shape: (n_keypoints * 32,)

    def extract_combined_features(self, image: np.ndarray):
        """
        从图像路径加载图片并提取 LBP + ORB 联合特征
        """
        if image is None:
            raise ValueError("输入图像为空")

        lbp_feat = self.extract_lbp_features(image)
        orb_feat = self.extract_orb_features(image)

        combined = np.hstack([lbp_feat, orb_feat])
        return combined

    def get_orb_shape(self):
        return self.n_keypoints * 32
