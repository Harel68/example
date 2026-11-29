"""Shared helpers for the figure scripts: paths and the IEEE style of the original code."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from spec_null.run_cells import ARTICLE, GENERATED, HERE, REFERENCE      # noqa: E402,F401  (also sets the Agg backend)


def ieee_style():
    """configure_ieee_style() from spec_null/sensing_operation_claude.py (the original style)."""
    import importlib.util, io, contextlib
    spec = importlib.util.spec_from_file_location("so", os.path.join(HERE, "sensing_operation_claude.py"))
    so = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(so)
    so.configure_ieee_style()
    return so


def out(name):
    os.makedirs(GENERATED, exist_ok=True)
    return os.path.join(GENERATED, name)
