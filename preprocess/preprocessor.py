from abc import ABC, abstractmethod


class Preprocessor(ABC):
    def __init__(self, name = "BasePreprocessor"):
        self.name = name

    def name(self):
        return self.name

    @abstractmethod
    def process(self, image):
        raise NotImplementedError()