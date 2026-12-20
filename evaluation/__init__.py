"""Policy-driven evaluation over an initialized RoboSandbox session."""

import sys
from importlib.util import find_spec
from pathlib import Path

# Editable installs can use the pinned SDK checkout. An installed SDK takes
# precedence. Keep its repository root (including demos and adapters) off sys.path.
if find_spec("robosandbox_api") is None:
    _sdk_src = Path(__file__).resolve().parents[1] / "third_party/robosandbox_api/src"
    if (_sdk_src / "robosandbox_api/__init__.py").is_file():
        sys.path.append(str(_sdk_src))

from .managers import EnvManager, PolicyManager

__all__ = ["EnvManager", "PolicyManager"]
