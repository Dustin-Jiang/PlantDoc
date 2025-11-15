import logging
import numpy as np
from processor.processor import Processor

logger = logging.getLogger(__name__)


class MergeProcessor(Processor):
    def __init__(self, processors: list[Processor]):
        self.processors = processors
        super().__init__(self.get_name())

    def get_name(self) -> str:
        return "_".join([processor.get_name() for processor in self.processors])

    def process(self, vecs: np.ndarray) -> np.ndarray:
        results = [processor.process(vecs) for processor in self.processors]
        results = np.concatenate(results)
        logger.debug("Merged features shape: %s", results.shape)
        return results
