import logging
import cv2
import numpy as np
from skimage.feature import local_binary_pattern

from .processor import Processor

logger = logging.getLogger(__name__)


class LBP_Processor(Processor):
    def __init__(
        self,
    ):
        super().__init__("LBP_ORB")

    def get_name(self):
        return self.name

    def process(self, vecs: np.ndarray) -> np.ndarray:
        try:
            feat = self.extract_lbp_features(vecs)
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
