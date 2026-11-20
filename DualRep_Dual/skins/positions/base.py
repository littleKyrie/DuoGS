# Position strategy contract for evaluation, losses, state, and diagnostics.

from abc import ABC, abstractmethod

from torch import nn


class PositionStrategy(nn.Module, ABC):
    strategy_id: str
    schema_version = 1

    @abstractmethod
    def evaluate(self, frame):
        """Return SpatialState for an observed frame without modifying joints."""

    @abstractmethod
    def regularizers(self):
        """Return differentiable scalar loss terms, keyed independently of trainer internals."""

    @abstractmethod
    def construction_state(self):
        """CPU tensor/primitive state required to construct the strategy before restore."""

    @abstractmethod
    def optimizer_groups(self):
        """Own parameter groups and rates; do not expose private names to trainer configuration."""

    @property
    def needs_neighbor(self):
        return False

    def temporal_regularizers(self, state, neighbor):
        return {}

    @abstractmethod
    def diagnostics(self, frame):
        """Return CPU/primitive diagnostics; never retained autograd graphs."""
