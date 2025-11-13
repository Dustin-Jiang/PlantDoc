from concurrent.futures import ProcessPoolExecutor
import logging
from pathlib import Path

import numpy as np

from preprocess.preprocessor import Preprocessor

logger = logging.getLogger(__name__)


class Data:
    def __init__(self, path: Path, label: str, data: np.ndarray):
        self.path = path
        self.label = label
        self.data = data


class Dataset:
    def __init__(self, path, preprocessor: Preprocessor):
        self.path = Path(path)
        self.cache_path = Path(path) / f"cache_{preprocessor.name}.npz"
        self.data: dict[Path, Data] = {}
        self.preprocessor = preprocessor
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            logger.error("数据集路径不存在: %s", self.path)
            raise FileNotFoundError(f"数据集路径不存在: {self.path}")

        if (self.cache_path).exists():
            logger.info("加载缓存数据: %s", self.cache_path)
            cache = np.load(self.cache_path)
            labels = cache["labels"]
            data = cache["data"]
            paths = cache["path"]
            if len(labels) != len(data):
                logger.error("缓存数据标签和数据长度不匹配")
                raise ValueError("缓存数据标签和数据长度不匹配")
            for label, datum, path in zip(labels, data, paths):
                self.data[Path(path)] = Data(Path(path), label, datum)
            logger.debug("缓存数据加载完成, 共%d条数据", len(self.data))
            return

        if not self.path.is_dir():
            logger.error("数据集路径不是一个目录: %s", self.path)
            raise NotADirectoryError(f"数据集路径不是一个目录: {self.path}")

        for item in self.path.iterdir():
            logger.debug("遍历目录: %s", item)
            if item.is_dir():
                files = list(item.glob("*.jpg"))
                with ProcessPoolExecutor() as executor:
                    results = list(executor.map(self.preprocessor.process, files))
                    for img, feat in zip(files, results):
                        self.data[img] = Data(img, item.name, feat)

        if not self.data:
            logger.error("数据集为空，请检查数据集路径。")
            raise ValueError("数据集为空，请检查数据集路径。")

        logger.info("缓存数据保存至: %s", self.cache_path)
        np.savez_compressed(
            self.cache_path,
            labels=np.array([data.label for data in self.data.values()]),
            data=np.array([data.data for data in self.data.values()]),
            path=np.array([str(data.path) for data in self.data.values()]),
        )

    def get_labels(self) -> np.ndarray:
        return np.array([data.label for data in self.data.values()])

    def get_data(self) -> np.ndarray:
        return np.array([data.data for data in self.data.values()])
