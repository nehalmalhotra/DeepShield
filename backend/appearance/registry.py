"""Registry of appearance checks.

Every module in appearance/checks/ is imported once, on first use; a module
registers its check with @register on the class (or register(instance)).
A module that fails to import is logged and skipped, so one broken check
never stops the server.
"""
from __future__ import annotations

import importlib
import logging
import pkgutil
import re
import threading

from appearance.interface import AppearanceCheck

logger = logging.getLogger("deepshield.appearance")

NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
_REGISTRY: dict[str, AppearanceCheck] = {}
_LOADED = False
_LOAD_LOCK = threading.Lock()


def register(check):
    """Register an AppearanceCheck subclass (instantiated with no arguments)
    or instance. Returns its argument, so it works as a class decorator."""
    instance = check() if isinstance(check, type) else check
    if not isinstance(instance, AppearanceCheck):
        raise TypeError("an appearance check must subclass AppearanceCheck")
    name = instance.name
    if not isinstance(name, str) or not NAME_PATTERN.match(name):
        raise ValueError(f"appearance check name must be lower_snake_case: {name!r}")
    if type(instance.version) is not int or instance.version < 1:
        raise ValueError(f"appearance check {name}: version must be a positive int")
    if not isinstance(instance.needs_baseline, bool):
        raise ValueError(f"appearance check {name}: needs_baseline must be a bool")
    if name in _REGISTRY and type(_REGISTRY[name]) is not type(instance):
        raise ValueError(f"appearance check {name} is registered twice")
    _REGISTRY[name] = instance
    return check


def unregister(name):
    """Tests only."""
    _REGISTRY.pop(name, None)


def load_checks():
    """Import every module in appearance/checks/ (once)."""
    global _LOADED
    if _LOADED:
        return
    with _LOAD_LOCK:
        if _LOADED:
            return
        package = importlib.import_module("appearance.checks")
        for module in pkgutil.iter_modules(package.__path__):
            if module.name.startswith("_"):
                continue
            try:
                importlib.import_module(f"appearance.checks.{module.name}")
            except Exception:
                logger.exception("Appearance check module %s failed to load; skipped.",
                                 module.name)
        _LOADED = True


def registered_checks():
    """{name: check} of every registered check."""
    load_checks()
    return dict(_REGISTRY)


def baseline_checks():
    return {name: c for name, c in registered_checks().items() if c.needs_baseline}
