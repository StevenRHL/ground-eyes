"""Streamlit viewer (GE-0023).

Reads everything from the API (:mod:`ge_viewer.client`); the pictures are pure
functions in :mod:`ge_viewer.plots`. Run it with::

    uv run streamlit run apps/viewer/src/ge_viewer/app.py
"""

from ge_viewer.client import ApiError, GroundEyesClient, Strip, Verdict

__all__ = ["ApiError", "GroundEyesClient", "Strip", "Verdict"]
