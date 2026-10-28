import builtins
import subprocess
import sys
import unittest


class ImportChecks(unittest.TestCase):
    def test_optional_strategy_and_cuda_absence_do_not_break_shared_imports(self):
        script = '''
import builtins, sys
original = builtins.__import__
def blocked(name, *args, **kwargs):
    if 'local_anchor' in name or name.startswith(('scene', 'gaussian_renderer', 'diff_gaussian_rasterization')):
        raise ImportError('blocked optional implementation: '+name)
    return original(name, *args, **kwargs)
builtins.__import__ = blocked
import DualRep.train
import DualRep.skins.temporal
import DualRep.skins.trainer
from DualRep.skins.positions.factory import create_position
try:
    create_position('removed', None, None, None)
except ValueError:
    pass
else:
    raise AssertionError('Missing strategy was silently accepted')
assert not any('local_anchor' in name for name in sys.modules)
'''
        subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)
