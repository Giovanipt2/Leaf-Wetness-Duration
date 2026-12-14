"""Pytest configuration: keep PyTorch and LightGBM in separate processes on macOS (DEC-026).

On macOS, ``tests/networks`` (the only tests that load PyTorch) is not collected by the main
session; ``tests/test_networks_isolated.py`` runs it in a child pytest process instead. Setting
:data:`NETWORK_TESTS_ENV` (done by that child) collects it normally. On Linux everything runs
in one session.
"""

import os
import sys

NETWORK_TESTS_DIR = "networks"
"""Folder of the tests that load PyTorch."""

NETWORK_TESTS_ENV = "LEAFWET_NETWORK_TESTS"
"""Environment variable set by the child process that runs the network tests."""

MACOS_PLATFORM = "darwin"
"""``sys.platform`` value of macOS."""

ISOLATE_NETWORK_TESTS = sys.platform == MACOS_PLATFORM and not os.environ.get(NETWORK_TESTS_ENV)
"""Whether the network tests must run in a child process."""

collect_ignore = [NETWORK_TESTS_DIR] if ISOLATE_NETWORK_TESTS else []
