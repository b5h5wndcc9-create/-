#!/usr/bin/env python3
"""Stable presentation contract for selecting published prediction probabilities."""

from __future__ import annotations


PUBLISHED_PROBABILITY_FIELDS = (
    "blended_probabilities",
    "calibrated_probabilities",
    "probabilities",
)


def preferred_probabilities(prediction: dict) -> dict:
    """Return display probabilities using the canonical publication precedence."""
    for field in PUBLISHED_PROBABILITY_FIELDS:
        probabilities = prediction.get(field)
        if isinstance(probabilities, dict) and probabilities:
            return probabilities
    return {}
