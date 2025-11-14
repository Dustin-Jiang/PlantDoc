from concurrent.futures import ProcessPoolExecutor
import logging
from pathlib import Path

import cv2
import numpy as np

from processor.processor import Processor

logger = logging.getLogger(__name__)


class Data:
    def __init__(self, path: Path, label: str, data: np.ndarray):
        self.path = path
        self.label = label
        self.data = data


class Dataset:
    def __init__(self, path, preprocessor: Processor | None = None):
        self.path = Path(path)
        self.data: dict[Path, Data] = {}
        self.processors: list[Processor] = [preprocessor] if preprocessor else []
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            logger.error("数据集路径不存在: %s", self.path)
            raise FileNotFoundError(f"数据集路径不存在: {self.path}")

        if (self.get_cache_path()).exists():
            logger.info("加载缓存数据: %s", self.get_cache_path())
            cache = np.load(self.get_cache_path())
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
                images = [cv2.imread(str(f)) for f in files]
                if len(self.processors) > 0:
                    logger.debug("使用处理器 %s 进行预处理", self.processors[0].name)
                    with ProcessPoolExecutor() as executor:
                        results = list(executor.map(self.processors[0].process, images))
                        for img, feat in zip(files, results):
                            self.data[img] = Data(img, item.name, feat)
                else:
                    for img, feat in zip(files, images):
                        self.data[img] = Data(img, item.name, feat)  # type: ignore

        if not self.data:
            logger.error("数据集为空，请检查数据集路径。")
            raise ValueError("数据集为空，请检查数据集路径。")

        if len(self.processors) > 0:
            logger.info("缓存数据保存至: %s", self.get_cache_path())
            np.savez_compressed(
                self.get_cache_path(),
                labels=np.array([data.label for data in self.data.values()]),
                data=np.array([data.data for data in self.data.values()]),
                path=np.array([str(data.path) for data in self.data.values()]),
            )

    def get_labels(self) -> np.ndarray:
        return np.array([data.label for data in self.data.values()])

    def get_data(self) -> np.ndarray:
        return np.array([data.data for data in self.data.values()])

    def get_data_list(self) -> list[np.ndarray]:
        return [data.data for data in self.data.values()]

    def get_cache_path(self) -> Path:
        processors = [proc.get_name() for proc in self.processors]
        return Path(self.path) / f"cache_{'_'.join(processors)}.npz"

    def apply(self, processor: Processor, cache=True) -> "Dataset":
        self.processors.append(processor)
        cache_path = self.get_cache_path()
        if cache and cache_path.exists():
            logger.info("加载缓存数据: %s", cache_path)
            cache = np.load(cache_path)
            labels = cache["labels"]
            data = cache["data"]
            paths = cache["path"]
            if len(labels) != len(data):
                logger.error("缓存数据标签和数据长度不匹配")
                raise ValueError("缓存数据标签和数据长度不匹配")
            for label, datum, path in zip(labels, data, paths):
                self.data[Path(path)] = Data(Path(path), label, datum)
            logger.debug("缓存数据加载完成, 共%d条数据", len(self.data))
            return self

        logger.info("应用处理器: %s", processor.name)
        vecs = self.get_data_list()
        results = processor.iter(vecs)
        for data, result in zip(self.data.values(), results):
            data.data = result

        if cache:
            logger.info("缓存数据保存至: %s", self.get_cache_path())
            np.savez_compressed(
                self.get_cache_path(),
                labels=np.array([data.label for data in self.data.values()]),
                data=np.array([data.data for data in self.data.values()]),
                path=np.array([str(data.path) for data in self.data.values()]),
            )
        return self
