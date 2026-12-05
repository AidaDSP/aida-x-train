#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model registry.

Models are built from the config rather than selected in code, so that a new
topology is a configuration change. Each model declares whether it can be
deployed, i.e. whether the runtime engine can represent it; research-only
topologies are allowed to train but refused at export.

Copyright (c) 2026 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

import torch.nn as nn

_REGISTRY: Dict[str, Callable[..., nn.Module]] = {}


class ModelError(ValueError):
    pass


def register(name: str) -> Callable:
    def decorator(factory: Callable[..., nn.Module]) -> Callable[..., nn.Module]:
        _REGISTRY[name.lower()] = factory
        return factory

    return decorator


def available() -> List[str]:
    return sorted(_REGISTRY)


def build(config: Dict[str, Any], input_size: int = 1) -> nn.Module:
    """Builds a model from a `model_config` block."""
    name = str(config.get("model") or config.get("architecture") or "").lower()
    if not name:
        raise ModelError("model config must declare 'model' or 'architecture'")
    if name not in _REGISTRY:
        raise ModelError(
            f"unknown model '{name}'. Available: {', '.join(available())}"
        )
    return _REGISTRY[name](config, input_size=input_size)


def deployability(model: nn.Module) -> Tuple[bool, List[str]]:
    """Reports whether a built model can be exported to the runtime engine.

    Returns (deployable, reasons). Models opt in by implementing
    `deployability_report()`; anything that does not is assumed deployable.
    """
    report = getattr(model, "deployability_report", None)
    if report is None:
        return True, []
    return report()


# Importing the implementations registers them.
from . import recurrent  # noqa: E402,F401
from . import wavenet  # noqa: E402,F401
