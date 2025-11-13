from abc import ABC, abstractmethod


class Classifier(ABC):
    def __init__(self, name: str):
        self.name = name
    
    @abstractmethod
    def train(self, X, y):
        raise NotImplementedError("Subclasses must implement this method.")

    @abstractmethod
    def predict(self, X):
        raise NotImplementedError("Subclasses must implement this method.")