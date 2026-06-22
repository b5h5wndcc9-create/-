#!/usr/bin/env python3
"""Canonical football prediction model core: dataclasses and pure functions.

This module contains only stateless domain objects and side-effect-free
mathematical helpers.  Parameter loading, providers, orchestration, CLI,
output formatting and all live-data adapters live in worldcup_predictor.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TeamInput:
    name: str
    elo: float
    gf: float | None = None
    ga: float | None = None
    code: str | None = None


@dataclass(frozen=True)
class MatchContext:
    home_elo_delta: float = 0.0
    away_elo_delta: float = 0.0
    home_xg_delta: float = 0.0
    away_xg_delta: float = 0.0
    home_xg_multiplier: float = 1.0
    away_xg_multiplier: float = 1.0
    total_goals_multiplier: float = 1.0
    draw_probability_multiplier: float = 1.0
    dixon_coles_rho: float = 0.0
    home_recent_xg: float | None = None
    away_recent_xg: float | None = None
    home_recent_xg_for: float | None = None
    home_recent_xg_against: float | None = None
    home_recent_xg_matches: int | None = None
    away_recent_xg_for: float | None = None
    away_recent_xg_against: float | None = None
    away_recent_xg_matches: int | None = None
    home_recent_xg_weight: float = 0.0
    away_recent_xg_weight: float = 0.0
    summary: dict | None = None


@dataclass(frozen=True)
class ModelParams:
    base_total_goals: float = 2.55
    home_advantage_elo: float = 55.0
    mismatch_boost_cap: float = 0.60
    mismatch_boost_divisor: float = 800.0
    draw_multiplier: float = 1.0
    dixon_coles_rho: float = 0.0
    recent_xg_max_weight: float = 0.35
    recent_xg_full_sample: int = 10
    favorite_late_goal_elo_threshold: float = 140.0
    favorite_late_goal_xg: float = 0.12
    underdog_consolation_xg: float = 0.05


def poisson(k: int, lam: float) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def logistic(diff: float, scale: float = 400.0) -> float:
    return 1.0 / (1.0 + 10 ** (-diff / scale))


def safe_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_optional_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_optional_int(value: object) -> int | None:
    parsed = safe_optional_float(value)
    if parsed is None:
        return None
    return int(parsed)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def expected_goals(
    home: TeamInput,
    away: TeamInput,
    neutral: bool,
    params: ModelParams | None = None,
    context: MatchContext | None = None,
    home_advantage_elo: float | None = None,
    base_total_goals: float | None = None,
) -> tuple[float, float]:
    context = context or MatchContext()
    params = params or ModelParams()
    effective_home_advantage = params.home_advantage_elo if home_advantage_elo is None else home_advantage_elo
    effective_base_total = params.base_total_goals if base_total_goals is None else base_total_goals
    adjusted_home_elo = home.elo + context.home_elo_delta
    adjusted_away_elo = away.elo + context.away_elo_delta
    elo_diff = adjusted_home_elo - adjusted_away_elo + (0.0 if neutral else effective_home_advantage)

    # Big mismatches tend to create more open scorelines.
    mismatch_boost = min(params.mismatch_boost_cap, abs(elo_diff) / params.mismatch_boost_divisor)
    total_goals = (effective_base_total + mismatch_boost) * context.total_goals_multiplier

    if home.gf is not None and home.ga is not None and away.gf is not None and away.ga is not None:
        home_attack = max(0.2, (home.gf + away.ga) / 2.0)
        away_attack = max(0.2, (away.gf + home.ga) / 2.0)
        form_total = home_attack + away_attack
        if form_total > 0:
            total_goals = 0.65 * total_goals + 0.35 * form_total
            elo_share = logistic(elo_diff, 400.0)
            form_share = home_attack / form_total
            home_share = 0.65 * elo_share + 0.35 * form_share
        else:
            home_share = logistic(elo_diff, 400.0)
    else:
        home_share = logistic(elo_diff, 400.0)

    home_xg = max(0.05, total_goals * home_share)
    away_xg = max(0.05, total_goals - home_xg)
    home_xg = max(0.05, home_xg * context.home_xg_multiplier + context.home_xg_delta)
    away_xg = max(0.05, away_xg * context.away_xg_multiplier + context.away_xg_delta)
    if abs(elo_diff) >= params.favorite_late_goal_elo_threshold:
        scale = clamp((abs(elo_diff) - params.favorite_late_goal_elo_threshold) / 220.0, 0.0, 1.0)
        favorite_boost = params.favorite_late_goal_xg * scale
        underdog_boost = params.underdog_consolation_xg * scale
        if elo_diff >= 0:
            home_xg += favorite_boost
            if away_xg < 0.85:
                away_xg += underdog_boost
        else:
            away_xg += favorite_boost
            if home_xg < 0.85:
                home_xg += underdog_boost
    return home_xg, away_xg


def dixon_coles_tau(home_goals: int, away_goals: int, home_xg: float, away_xg: float, rho: float) -> float:
    """Low-score correlation correction from the Dixon-Coles family.

    Negative rho raises 0-0 and 1-1 probability, which is useful for conservative
    tournament openers where independent Poisson often overstates favorites.
    """
    if rho == 0.0:
        return 1.0
    if home_goals == 0 and away_goals == 0:
        return max(0.01, 1.0 - home_xg * away_xg * rho)
    if home_goals == 0 and away_goals == 1:
        return max(0.01, 1.0 + home_xg * rho)
    if home_goals == 1 and away_goals == 0:
        return max(0.01, 1.0 + away_xg * rho)
    if home_goals == 1 and away_goals == 1:
        return max(0.01, 1.0 - rho)
    return 1.0


def score_probability(
    home_goals: int,
    away_goals: int,
    home_xg: float,
    away_xg: float,
    poisson_model: str,
    rho: float,
) -> float:
    independent = poisson(home_goals, home_xg) * poisson(away_goals, away_xg)
    if poisson_model == "independent":
        return independent
    dc = independent * dixon_coles_tau(home_goals, away_goals, home_xg, away_xg, rho)
    if poisson_model == "dixon-coles":
        return dc
    # Blend keeps the transparent independent Poisson core while allowing
    # conservative low-score correction to influence volatile tournament games.
    return 0.65 * independent + 0.35 * dc


def favorite_confidence(home_win: float, draw: float, away_win: float, top_score_probability: float) -> str:
    values = sorted([home_win, draw, away_win], reverse=True)
    lead_gap = values[0] - values[1]
    if lead_gap >= 0.45 and top_score_probability >= 0.12:
        return "high"
    if lead_gap >= 0.22:
        return "medium"
    return "low"


def shrink_probs(probabilities: dict[str, float], alpha: float) -> dict[str, float]:
    """Shrink outcome probabilities toward an even baseline."""
    labels = ("home_win", "draw", "away_win")
    clean = {label: max(0.0, safe_float(probabilities.get(label), 0.0)) for label in labels}
    total = sum(clean.values())
    if total <= 0:
        return {label: 1.0 / 3.0 for label in labels}
    clean = {label: value / total for label, value in clean.items()}
    baseline = 1.0 / len(labels)
    bounded_alpha = clamp(alpha, 0.0, 1.0)
    adjusted = {label: (1.0 - bounded_alpha) * clean[label] + bounded_alpha * baseline for label in labels}
    adjusted_total = sum(adjusted.values())
    return {label: adjusted[label] / adjusted_total for label in labels}


def calibrate_probabilities(probabilities: dict[str, float]) -> dict[str, float]:
    """Dynamically shrink very high favorite probabilities to reduce overconfidence."""
    labels = ("home_win", "draw", "away_win")
    clean = {label: max(0.0, safe_float(probabilities.get(label), 0.0)) for label in labels}
    total = sum(clean.values())
    if total <= 0:
        return {label: 1.0 / 3.0 for label in labels}
    clean = {label: value / total for label, value in clean.items()}
    favorite = max(clean, key=clean.get)
    max_prob = clean[favorite]
    if max_prob >= 0.80:
        alpha = 0.14
    elif max_prob >= 0.70:
        alpha = 0.10
    elif max_prob >= 0.60:
        alpha = 0.05
    else:
        alpha = 0.02
    return shrink_probs(clean, alpha)


def calibrate_outcome_probs(probabilities: dict[str, float]) -> dict[str, float]:
    return calibrate_probabilities(probabilities)


def implied_probs_from_odds(live_odds: dict | None) -> dict | None:
    if not live_odds:
        return None
    implied = {}
    for key in ("home_win", "draw", "away_win"):
        odds = safe_float(live_odds.get(key), 0.0)
        if odds <= 1.0:
            return None
        implied[key] = 1.0 / odds
    margin = sum(implied.values())
    if margin <= 0:
        return None
    return {key: value / margin for key, value in implied.items()}


def blend_market_probs(model_probs: dict[str, float], market_probs: dict | None, market_weight: float = 0.20) -> dict[str, float]:
    labels = ("home_win", "draw", "away_win")
    if not market_probs:
        return {label: model_probs[label] for label in labels}
    weight = clamp(market_weight, 0.0, 0.50)
    blended = {
        label: (1.0 - weight) * model_probs[label] + weight * safe_float(market_probs.get(label), model_probs[label])
        for label in labels
    }
    total = sum(blended.values())
    if total <= 0:
        return {label: model_probs[label] for label in labels}
    return {label: value / total for label, value in blended.items()}
