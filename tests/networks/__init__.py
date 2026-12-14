"""Tests that load PyTorch (network training, seeding, device).

On macOS they run in a separate pytest process (see ``tests/conftest.py``): PyTorch and LightGBM
ship two OpenMP runtimes that crash when loaded in the same process (DEC-026).
"""
