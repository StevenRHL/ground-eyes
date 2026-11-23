"""Ground Eyes FastAPI service (GE-0022).

``create_app`` takes its collaborators as arguments so the endpoints can be
tested without a borehole; ``default_services`` is the wiring a deployment
uses. See :mod:`ge_api.app`.
"""

from ge_api.app import Services, create_app, default_services

__all__ = ["Services", "create_app", "default_services"]
