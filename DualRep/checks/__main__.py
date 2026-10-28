"""Run synthetic checks with explicit guards against actual training/update calls."""
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

from DualRep.utils.io import PROJECT_ROOT


def forbidden_update(*args, **kwargs):
    raise AssertionError("Logic checks must not update parameters or start real training")


def main():
    original_process = subprocess.run

    def guarded_process(command, *args, **kwargs):
        if isinstance(command, (list, tuple)) and any(str(item) in (str(PROJECT_ROOT/"train.py"),
                str(PROJECT_ROOT/"DualRep"/"joints"/"baseline_train.py"), "DualRep.joints.stage1",
                "DualRep.joints.baseline_train") for item in command):
            raise AssertionError("Logic checks must not launch the baseline training process")
        return original_process(command, *args, **kwargs)

    suite = unittest.defaultTestLoader.discover(str(Path(__file__).parent), pattern="test_*.py")
    with mock.patch.object(torch.optim.Adam, "step", forbidden_update), \
         mock.patch("DualRep.skins.trainer.train_skins", forbidden_update), \
         mock.patch("subprocess.run", guarded_process):
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
