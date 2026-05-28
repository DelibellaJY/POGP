"""Top-level pytest configuration for the POGP test suite.

We currently only ship unit tests under :mod:`tests.unit`. The unit
tests use lightweight, pure-torch helpers and avoid loading the full
training stack, so this conftest stays minimal.
"""
