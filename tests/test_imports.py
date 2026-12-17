import pkgutil
import subprocess
import sys

import airbnb_requirements_optimizer


def _all_modules():
    return [m.name for m in pkgutil.walk_packages(airbnb_requirements_optimizer.__path__, "airbnb_requirements_optimizer.")]

import pytest


@pytest.mark.parametrize("name", _all_modules())
def test_module_imports_standalone(name):
    r = subprocess.run([sys.executable, "-c", f"import {name}"], capture_output=True, text=True, check = False)
    assert r.returncode == 0, r.stderr