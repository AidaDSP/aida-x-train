#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Edge Impulse packaging.

Kept available behind an explicit `edge-impulse` subcommand so that the project
can be resumed later, but never part of the normal workflow. The existing
implementation lives in utils/dataset.py and is wired up here.

Copyright (c) 2026 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

from __future__ import annotations


def run(*args, **kwargs):
    raise NotImplementedError(
        "Edge Impulse packaging is not wired up to the new CLI yet; "
        "utils/dataset.py:generate_edge_impulse_dataset() still works standalone"
    )
