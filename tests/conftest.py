import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "eval")]


@pytest.fixture(scope="session")
def toolbox():
    from f1.ai.toolbox import Toolbox
    return Toolbox()
