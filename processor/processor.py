from abc import ABC, abstractmethod
from concurrent.futures import ProcessPoolExecutor

import numpy as np


class Processor(ABC):
    def __init__(self, name="BaseProcessor"):
        self.name = name

    @abstractmethod
    def get_name(self) -> str:
        raise NotImplementedError()

    def iter(self, vecs: list[np.ndarray]) -> list[np.ndarray]:
        with ProcessPoolExecutor() as executor:
            results = list(executor.map(self.process, vecs))
        return results

    @abstractmethod
    def process(self, vecs: np.ndarray) -> np.ndarray:
        raise NotImplementedError()

    def cacheable(self) -> bool:
        return True
