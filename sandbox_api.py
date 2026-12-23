"""The RoboSandbox SDK, under the name by which policies import it.

    from XPolicyLab.sandbox_api import check_action, hold_action

Every name of ``robosandbox_api`` is available here. An installed SDK is used
if there is one, and otherwise the checkout in ``third_party/robosandbox_api``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import evaluation as _evaluation  # noqa: F401  puts the pinned SDK on sys.path

import robosandbox_api as _sdk

if TYPE_CHECKING:
    from robosandbox_api import *  # noqa: F403

__all__ = list(_sdk.__all__)


def __getattr__(name: str) -> Any:
    # Looked up on use, so the SDK's optional RPC and Docker parts stay unloaded.
    return getattr(_sdk, name)
