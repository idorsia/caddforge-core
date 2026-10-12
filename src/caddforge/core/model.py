"""Model abstractions for predictive tasks."""

from __future__ import annotations

from abc import ABC, abstractmethod

from .dataset import Dataset, MoleculeSet


class Model(ABC):
    """Abstract base class for models used across tools."""

    @abstractmethod
    def fit(self, dataset: Dataset) -> None:
        """Train the model with the provided dataset.

        Args:
            dataset: Dataset containing training data.
        """

    @abstractmethod
    def predict(self, data: Dataset | MoleculeSet):
        """Generate predictions for a dataset or molecule set.

        Args:
            data: Dataset or MoleculeSet to predict on.

        Returns:
            Any: Tool-specific prediction output.
        """
