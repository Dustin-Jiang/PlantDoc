from abc import ABC, abstractmethod


class Classifier(ABC):
    def __init__(self, name: str):
        self.name = name
    
    @abstractmethod
    def train(self, data, labels):
        raise NotImplementedError("Subclasses must implement this method.")

    @abstractmethod
    def predict(self, data, labels):
        raise NotImplementedError("Subclasses must implement this method.")