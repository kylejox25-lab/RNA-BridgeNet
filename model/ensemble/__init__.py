"""Selectable ensemble heads.

Each module in this package declares the implementation name used by the
stacking engine.  Keeping the numerical implementations in ``stacking.py``
preserves the existing training and prediction behaviour while making the
ensemble choice an explicit script-level interface.
"""

