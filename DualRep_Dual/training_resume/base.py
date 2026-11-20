"""Minimal shared contract for safe-boundary training snapshots."""
from abc import ABC, abstractmethod

from DualRep_Dual.training_resume.dispatch import identify_resume
from DualRep_Dual.utils.io import atomic_torch


class TrainingResume(ABC):
    stage = None
    checkpoint_format = None

    def validate_header(self, payload):
        info = identify_resume(payload)
        if info.stage != self.stage or info.checkpoint_format != self.checkpoint_format:
            raise ValueError("Expected a " + str(self.stage) + " training checkpoint")
        return info

    def save(self, path, context):
        # The caller selects a safe boundary; subclasses capture only their own state.
        payload = self.capture_state(context)
        self.validate_header(payload)
        atomic_torch(path, payload)

    @abstractmethod
    def capture_state(self, context):
        """Capture a snapshot from the stage's explicit runtime context."""

    @abstractmethod
    def validate_state(self, payload, context):
        """Validate stage-specific inputs before reconstructing training state."""

    @abstractmethod
    def restore_state(self, payload, context):
        """Restore the state permitted at the stage's current lifecycle boundary."""
