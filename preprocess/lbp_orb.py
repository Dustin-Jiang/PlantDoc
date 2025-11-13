import logging
from pathlib import Path
import cv2
import numpy as np
from skimage.feature import local_binary_pattern

from .preprocessor import Preprocessor

logger = logging.getLogger(__name__)


class LBP_ORB_Preprocessor(Preprocessor):
    def __init__(self):
        super().__init__("LBP_ORB_Preprocessor")

    def process(self, image: Path) -> np.ndarray:
        logger.debug("处理图像: %s", image)
        try:
            feat = extract_combined_features(image)
            logger.debug("联合特征向量维度: %s", feat.shape)
            logger.debug("特征向量前10维: %s", feat[:10])
            return feat
        except Exception as e:
            logger.error("错误: %s", e)
            raise e


def extract_lbp_features(image, radius=1, n_points=8, method="uniform"):
    """
    提取 LBP 直方图特征（固定维度）
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    lbp = local_binary_pattern(gray, n_points, radius, method)
    n_bins = n_points + 2 if method == "uniform" else 256
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    return hist  # shape: (n_bins,)


def extract_orb_features(image, n_keypoints=100):
    """
    提取 ORB 描述子并转换为固定长度向量
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    orb = cv2.ORB_create(nfeatures=n_keypoints)
    _, descriptors = orb.detectAndCompute(gray, None)

    # ORB 描述子维度为 32
    orb_dim = 32
    if descriptors is None:
        # 无关键点时返回零向量
        return np.zeros(n_keypoints * orb_dim)

    # 截断或填充至固定数量关键点
    if descriptors.shape[0] < n_keypoints:
        pad = np.zeros((n_keypoints - descriptors.shape[0], orb_dim), dtype=np.uint8)
        descriptors = np.vstack([descriptors, pad])
    else:
        descriptors = descriptors[:n_keypoints]

    return descriptors.flatten()  # shape: (n_keypoints * 32,)


def extract_combined_features(image_path):
    """
    从图像路径加载图片并提取 LBP + ORB 联合特征
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")

    lbp_feat = extract_lbp_features(image)
    orb_feat = extract_orb_features(image)

    combined = np.hstack([lbp_feat, orb_feat])
    return combined
