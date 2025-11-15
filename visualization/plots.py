from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Sequence, TYPE_CHECKING

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

from metrics import ClassifierResult

if TYPE_CHECKING:  # pragma: no cover - 避免运行期开销
    from dataset import Dataset
    from processor.lbp import LBP_Processor
    from processor.orb import ORB_Processor
    from processor.bovw import BoVWProcessor

logger = logging.getLogger(__name__)
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("PIL.PngImagePlugin").setLevel(logging.WARNING)


def plot_time_comparison(
    results: Sequence[ClassifierResult], output_path: Path
) -> Path:
    if not results:
        raise ValueError("没有可视化的分类器结果。")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    names = [result.name for result in results]
    train_times = [result.train_time for result in results]
    predict_times = [result.predict_time for result in results]
    totals = [result.total_time for result in results]
    indexes = np.arange(len(results))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(indexes, train_times, label="Train", color="#4C72B0")
    ax.bar(indexes, predict_times, bottom=train_times, label="Predict", color="#55A868")
    ax.set_xticks(indexes)
    ax.set_xticklabels(names)
    ax.set_ylabel("Time (s)")
    ax.set_title("Classifier Time Comparison")
    ax.legend(loc="upper right")
    # 旋转 x 轴标签，避免重叠
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    y_offset = max(totals) * 0.02 if totals else 0.05
    for idx, total in enumerate(totals):
        ax.text(
            indexes[idx],
            train_times[idx] + predict_times[idx] + y_offset,
            f"{total:.2f}s",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("耗时对比图已保存至 %s", output_path)
    return output_path


def plot_confusion_matrix_for_result(
    result: ClassifierResult, output_path: Path
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 10))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=result.confusion_matrix, display_labels=result.labels
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")

    # 旋转 x 轴标签，避免重叠
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    ax.set_title(f"{result.name} Confusion Matrix (Accuracy: {result.accuracy:.2%})")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("混淆矩阵图已保存至 %s", output_path)
    return output_path


def visualize_intermediate_samples(
    dataset: "Dataset",
    lbp: "LBP_Processor",
    orb: "ORB_Processor",
    bovw: "BoVWProcessor",
    output_dir: Path,
    samples: int = 4,
) -> list[Path]:
    """展示若干样本的原图、ORB 关键点、LBP 直方图以及 BoVW 视觉词分布。"""

    entries = list(dataset.data.values())
    if not entries:
        logger.warning("数据集为空，无法进行中间结果可视化。")
        return []

    sample_count = min(samples, len(entries))
    selected = random.sample(entries, sample_count)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    for entry in selected:
        image = cv2.imread(str(entry.path))
        if image is None:
            logger.warning("无法读取图像: %s", entry.path)
            continue

        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        orb_detector = cv2.ORB_create(nfeatures=getattr(orb, "n_keypoints", 100))  # type: ignore[attr-defined]
        keypoints, _ = orb_detector.detectAndCompute(gray_image, None)
        kp_viz = cv2.drawKeypoints(
            rgb_image,
            keypoints,
            rgb_image.copy(),
            color=(255, 0, 0),
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )

        lbp_hist = lbp.extract_lbp_features(image)
        lbp_bins = np.arange(len(lbp_hist))

        try:
            bovw_vec = bovw.transform_single(entry.data)
        except RuntimeError as exc:  # BoVW 未拟合
            logger.error("BoVW 词典尚未构建，跳过样本 %s: %s", entry.path, exc)
            continue

        bovw_hist = bovw_vec[len(lbp_hist) :]
        bovw_bins = np.arange(len(bovw_hist))

        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        axes[0, 0].imshow(rgb_image)
        axes[0, 0].set_title(f"Original · {entry.label}")
        axes[0, 0].axis("off")

        axes[0, 1].imshow(kp_viz)
        axes[0, 1].set_title("ORB Keypoints")
        axes[0, 1].axis("off")

        axes[1, 0].bar(lbp_bins, lbp_hist, color="#4C72B0")
        axes[1, 0].set_title("LBP Histogram")
        axes[1, 0].set_xlabel("Bin")
        axes[1, 0].set_ylabel("Frequency")

        axes[1, 1].plot(bovw_bins, bovw_hist, color="#55A868")
        axes[1, 1].fill_between(bovw_bins, bovw_hist, alpha=0.3, color="#55A868")
        axes[1, 1].set_title("BoVW Codewords")
        axes[1, 1].set_xlabel("Codeword Index")
        axes[1, 1].set_ylabel("Density")

        fig.suptitle(f"{entry.label} · Feature Pipeline", fontsize=14)
        fig.tight_layout()

        output_file = output_dir / f"{entry.path.stem}_pipeline.png"
        fig.savefig(output_file, dpi=300)
        plt.close(fig)
        saved_paths.append(output_file)
        logger.info("已保存中间结果可视化: %s", output_file)

    return saved_paths
