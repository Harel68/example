"""
Runs the original notebook cells (stored verbatim in spec_null/notebook_cells/) in order,
like "Run All" in Jupyter, sharing one namespace between cells.

The only thing a caller may change is what a person would type into the notebook by hand
before running it (a beta value, the number of iterations, a file name). Each such edit is
given as an exact (old_text, new_text) pair or as a "name = value" line, and must match the
cell text exactly once - otherwise the run stops. No other line of the original code changes.
"""
import contextlib
import io
import os
import re
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = os.path.join(HERE, "notebook_cells")
ROOT = os.path.dirname(HERE)
REFERENCE = os.path.join(ROOT, "results", "reference")
ARTICLE = os.path.join(ROOT, "results", "article_data")
GENERATED = os.path.join(ROOT, "results", "generated")

if HERE not in sys.path:                 # the cells do "import helper_functions", "from OFDM_2 import ..."
    sys.path.insert(0, HERE)

import matplotlib                        # noqa: E402
matplotlib.use("Agg")                    # plt.show() becomes a no-op; figures are only saved
import logging                           # noqa: E402
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=UserWarning)


def cell_source(name):
    with open(os.path.join(CELLS, name), encoding="utf-8") as fh:
        return fh.read()


def set_line(name, value):
    """Edit 'name = <anything>' (a whole line at the start of a line) to 'name = value'."""
    return ("line", name, value)


def run_cell(name, g, edits=(), stop_before=None, quiet=True, cwd=None):
    """Execute one stored cell in namespace g.

    edits       : (old_text, new_text) pairs or set_line(...) entries; each must match exactly once
    stop_before : run the cell only up to this exact text (e.g. skip a study launch at its end)
    quiet       : hide the cell's prints
    cwd         : directory the cell runs in (files it saves land there)
    """
    src = cell_source(name)
    if stop_before is not None:
        if src.count(stop_before) != 1:
            raise RuntimeError(f"{name}: marker {stop_before!r} found {src.count(stop_before)} times")
        src = src.split(stop_before)[0]
    for e in edits:
        if e[0] == "line":
            _, var, value = e
            pattern = rf"^{re.escape(var)}\s*=.*$"
            n = len(re.findall(pattern, src, flags=re.M))
            if n != 1:
                raise RuntimeError(f"{name}: line '{var} = ...' found {n} times")
            src = re.sub(pattern, f"{var} = {value}", src, count=1, flags=re.M)
        else:
            old, new = e
            if src.count(old) != 1:
                raise RuntimeError(f"{name}: text {old!r} found {src.count(old)} times")
            src = src.replace(old, new)
    g.setdefault("__name__", "notebook")
    old_cwd = os.getcwd()
    if cwd:
        os.makedirs(cwd, exist_ok=True)
        os.chdir(cwd)
    try:
        out = io.StringIO() if quiet else sys.stdout
        with contextlib.redirect_stdout(out):
            exec(compile(src, os.path.join(CELLS, name), "exec"), g)
    finally:
        os.chdir(old_cwd)
        import matplotlib.pyplot as plt
        plt.close("all")
    return g


def load_reference(name):
    import numpy as np
    return np.load(os.path.join(REFERENCE, name))
