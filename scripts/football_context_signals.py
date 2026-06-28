#!/usr/bin/env python3
"""Pure match-context signal calculations for football prediction.

This module contains only stateless, side-effect-free functions that compute
match-context adjustments (motivation, fatigue, playstyle, climate, market
value, competition table, tournament context, recent xG, etc.) from raw input
data.

Imports from football_model_core only; does not import worldcup_predictor.
"""

from __future__ import annotations

import math

from football_model_core import (  # noqa: E402
    TeamInput,
    ModelParams,
    safe_float,
    safe_optional_float,
    safe_optional_int,
    clamp,
)

ALLOWED_PLAYSTYLES = {"balanced", "possession", "low_block", "high_press", "counter_attack"}
HOT_CLIMATE_ZONES = {"hot", "humid", "hot_humid", "tropical", "desert", "subtropical"}
COLD_CLIMATE_ZONES = {"cold", "winter", "nordic"}
HIGH_ALTITUDE_ZONES = {"altitude", "high_altitude"}


def _normalized_set(value: object) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        raw = [value]
    elif isinstance(value, (list, tuple, set)):
        raw = [str(item) for item in value]
    else:
        raw = [str(value)]
    return {item.strip().lower().replace(" ", "_").replace("-", "_") for item in raw if item and item.strip()}


def normalize_team_key(value: str | None) -> str:
    return (value or "").strip().lower()


def team_matches_context(team: TeamInput, label: str | None) -> bool:
    key = normalize_team_key(label)
    if not key:
        return False
    return key in {normalize_team_key(team.name), normalize_team_key(team.code)}


def impact_from_absences(absences: list[dict]) -> tuple[float, float]:
    elo_delta = 0.0
    xg_delta = 0.0
    for absence in absences:
        elo_delta += safe_float(absence.get("impact_elo", absence.get("elo_delta", -6.0)), -6.0)
        xg_delta += safe_float(absence.get("impact_xg", absence.get("xg_delta", -0.025)), -0.025)
    return max(-80.0, elo_delta), max(-0.45, xg_delta)


def player_value_to_impact(value_eur: float, role: str, status: str) -> tuple[float, float]:
    """Convert player availability and market value into conservative Elo/xG deltas.

    Market value is only a proxy for squad importance. The coefficient is capped
    so one player cannot dominate the team-level Elo feed.
    """
    value_m = max(0.0, value_eur) / 1_000_000.0
    importance = clamp(math.log10(value_m + 1.0) * 7.5, 1.5, 22.0)
    role_key = role.strip().lower()
    if role_key in {"forward", "striker", "winger", "attacker", "前锋", "边锋"}:
        xg_weight = 0.0065
    elif role_key in {"midfielder", "playmaker", "中场", "前腰"}:
        xg_weight = 0.0045
    elif role_key in {"defender", "centre-back", "center-back", "fullback", "后卫"}:
        xg_weight = 0.0025
    else:
        xg_weight = 0.0035

    status_key = status.strip().lower()
    if status_key in {"out", "injured", "suspended", "absent", "缺阵", "伤停", "停赛"}:
        factor = -1.0
    elif status_key in {"doubtful", "limited", "questionable", "fitness test", "出战成疑", "受限"}:
        factor = -0.45
    elif status_key in {"fit", "available", "returned", "recovering", "复出", "可出场"}:
        factor = 0.25
    else:
        factor = 0.0
    return factor * importance, factor * importance * xg_weight


def impact_from_player_status(players: list[dict]) -> tuple[float, float, list[dict]]:
    elo_delta = 0.0
    xg_delta = 0.0
    details = []
    for player in players:
        if "impact_elo" in player or "impact_xg" in player:
            p_elo = safe_float(player.get("impact_elo"), 0.0)
            p_xg = safe_float(player.get("impact_xg"), 0.0)
        else:
            value_eur = safe_float(
                player.get("market_value_eur", player.get("value_eur", player.get("market_value", 0.0))),
                0.0,
            )
            p_elo, p_xg = player_value_to_impact(
                value_eur=value_eur,
                role=str(player.get("role", "")),
                status=str(player.get("status", "")),
            )
        elo_delta += p_elo
        xg_delta += p_xg
        details.append(
            {
                "player": player.get("name", "unknown"),
                "status": player.get("status", "unknown"),
                "role": player.get("role"),
                "market_value_eur": player.get("market_value_eur", player.get("value_eur", player.get("market_value"))),
                "elo_delta": round(p_elo, 2),
                "xg_delta": round(p_xg, 3),
            }
        )
    return clamp(elo_delta, -90.0, 45.0), clamp(xg_delta, -0.50, 0.20), details


def competition_table_adjustment(team_data: dict, side: str) -> dict:
    enabled = bool(team_data.get("enable_competition_table_adjustment", True))
    if not enabled:
        return {"applied": False, "reasons": [f"{side}: competition table adjustment disabled"]}

    elo_delta = 0.0
    xg_delta = 0.0
    xg_multiplier = 1.0
    total_goals_multiplier = 1.0
    draw_probability_multiplier = 1.0
    reasons: list[str] = []
    details: dict = {"standings": None, "shooters": [], "assists": []}

    standings = team_data.get("standings") if isinstance(team_data.get("standings"), dict) else {}
    if standings:
        position = safe_optional_int(standings.get("position", standings.get("rank")))
        played = safe_optional_int(standings.get("played"))
        points = safe_optional_int(standings.get("points"))
        goal_difference = safe_float(standings.get("goal_difference"), 0.0)
        goals_for = safe_float(standings.get("goals_for"), 0.0)
        goals_against = safe_float(standings.get("goals_against"), 0.0)
        details["standings"] = {
            "position": position,
            "played": played,
            "points": points,
            "goal_difference": goal_difference,
            "goals_for": goals_for,
            "goals_against": goals_against,
        }
        if position is not None:
            if position <= 2:
                elo_delta += 3.0
                draw_probability_multiplier *= 1.02
                reasons.append(f"{side}: standings top-half signal")
            elif position >= 3:
                elo_delta -= 2.0
                reasons.append(f"{side}: standings pressure signal")
        if goal_difference:
            gd_delta = clamp(goal_difference * 1.5, -6.0, 6.0)
            elo_delta += gd_delta
            reasons.append(f"{side}: group goal difference {goal_difference:+.0f}")
        if played and points is not None and played > 0:
            points_per_match = points / played
            if points_per_match < 1.0:
                xg_multiplier *= 1.03
                total_goals_multiplier *= 1.015
                draw_probability_multiplier *= 0.98
                reasons.append(f"{side}: low points-per-match raises urgency")
            elif points_per_match >= 2.0:
                draw_probability_multiplier *= 1.03
                reasons.append(f"{side}: strong points position allows more control")

    shooter_rows = team_data.get("shooters") or team_data.get("scorers") or []
    if isinstance(shooter_rows, list):
        for row in shooter_rows[:5]:
            if not isinstance(row, dict):
                continue
            rank = safe_optional_int(row.get("rank"))
            goals = safe_float(row.get("goals"), 0.0)
            if (rank is not None and rank <= 10) or goals >= 2:
                player_xg = clamp(0.018 * max(1.0, goals), 0.018, 0.06)
                player_elo = 1.5 if rank is None else clamp((11 - rank) * 0.35, 0.5, 3.0)
                xg_delta += player_xg
                elo_delta += player_elo
                details["shooters"].append(
                    {
                        "player": row.get("player") or row.get("name"),
                        "rank": rank,
                        "goals": goals,
                        "elo_delta": round(player_elo, 2),
                        "xg_delta": round(player_xg, 3),
                    }
                )
        if details["shooters"]:
            reasons.append(f"{side}: active scorer-rank signal")

    assist_rows = team_data.get("assists") or team_data.get("assistants") or []
    if isinstance(assist_rows, list):
        for row in assist_rows[:5]:
            if not isinstance(row, dict):
                continue
            rank = safe_optional_int(row.get("rank"))
            assists = safe_float(row.get("assists"), 0.0)
            if (rank is not None and rank <= 10) or assists >= 2:
                player_xg = clamp(0.012 * max(1.0, assists), 0.012, 0.04)
                player_elo = 1.0 if rank is None else clamp((11 - rank) * 0.25, 0.4, 2.5)
                xg_delta += player_xg
                elo_delta += player_elo
                details["assists"].append(
                    {
                        "player": row.get("player") or row.get("name"),
                        "rank": rank,
                        "assists": assists,
                        "elo_delta": round(player_elo, 2),
                        "xg_delta": round(player_xg, 3),
                    }
                )
        if details["assists"]:
            reasons.append(f"{side}: active assist-rank signal")

    elo_delta = clamp(elo_delta, -10.0, 12.0)
    xg_delta = clamp(xg_delta, -0.08, 0.14)
    applied = bool(reasons)
    return {
        "applied": applied,
        "elo_delta": round(elo_delta, 2),
        "xg_delta": round(xg_delta, 3),
        "xg_multiplier": round(xg_multiplier, 4),
        "total_goals_multiplier": round(total_goals_multiplier, 4),
        "draw_probability_multiplier": round(draw_probability_multiplier, 4),
        "reasons": reasons,
        "details": details,
        "formula": "conservative context layer: standings +/- Elo/urgency; top scorer/assist rows add capped xG/Elo",
    }


def market_value_elo_delta(home_data: dict, away_data: dict) -> tuple[float, float, dict]:
    home_value = safe_float(
        home_data.get("squad_market_value_eur", home_data.get("team_market_value_eur", home_data.get("market_value_eur"))),
        0.0,
    )
    away_value = safe_float(
        away_data.get("squad_market_value_eur", away_data.get("team_market_value_eur", away_data.get("market_value_eur"))),
        0.0,
    )
    if home_value <= 0 or away_value <= 0:
        return 0.0, 0.0, {"applied": False}

    # Squad value is a quality proxy, but Elo already contains most team strength.
    # Keep the value layer shallow to avoid double counting reputation.
    log_ratio = math.log(home_value / away_value)
    home_delta = clamp(log_ratio * 18.0, -45.0, 45.0)
    away_delta = -home_delta
    return (
        home_delta,
        away_delta,
        {
            "applied": True,
            "home_squad_market_value_eur": home_value,
            "away_squad_market_value_eur": away_value,
            "home_elo_delta": round(home_delta, 2),
            "away_elo_delta": round(away_delta, 2),
            "formula": "delta_elo=clamp(ln(home_value/away_value)*18,-45,45)",
        },
    )


def tournament_context_adjustment(home: TeamInput, away: TeamInput, match_data: dict) -> dict:
    tournament = str(match_data.get("fixture_tournament", match_data.get("tournament", ""))).upper()
    stage = str(match_data.get("stage", match_data.get("round", ""))).lower()
    enabled = bool(match_data.get("enable_tournament_adjustment", True))
    if not enabled:
        return {"applied": False, "total_goals_multiplier": 1.0, "draw_probability_multiplier": 1.0, "dixon_coles_rho": 0.0}

    total_multiplier = 1.0
    draw_multiplier = 1.0
    rho = 0.0
    reasons = []
    is_world_cup = tournament in {"WC", "WORLD CUP", "FIFA WORLD CUP"}
    is_group_or_unknown = not stage or "group" in stage or "round 1" in stage or "opener" in stage
    elo_gap = abs(home.elo - away.elo)

    if is_world_cup and is_group_or_unknown:
        if elo_gap >= 300:
            total_multiplier *= 1.03
            draw_multiplier *= 1.02
            rho -= 0.012
            reasons.append("World Cup group/opener with strong favorite: allow late-game separation")
        elif elo_gap >= 200:
            total_multiplier *= 1.01
            draw_multiplier *= 1.04
            rho -= 0.018
            reasons.append("World Cup group/opener with clear favorite: balanced tempo, avoid over-suppressing goals")
        else:
            total_multiplier *= 0.92
            draw_multiplier *= 1.14
            rho -= 0.055
            reasons.append("World Cup group/opener: lower tempo and higher draw resistance")
    if elo_gap >= 260:
        total_multiplier *= 1.02 if elo_gap >= 300 else 1.0
        draw_multiplier *= 1.02
        rho -= 0.01
        reasons.append("Large mismatch: keep upset path but allow favorite to stretch scoreline")

    return {
        "applied": bool(reasons),
        "total_goals_multiplier": round(total_multiplier, 4),
        "draw_probability_multiplier": round(draw_multiplier, 4),
        "dixon_coles_rho": round(rho, 4),
        "reasons": reasons,
    }


def motivation_value(value: str | None) -> str:
    return (value or "normal").strip().lower().replace(" ", "_")


def team_motivation_adjustment(team_data: dict, side: str) -> dict:
    """Convert group-stage incentives into conservative team-level modifiers."""
    motivation = motivation_value(team_data.get("motivation"))
    already_qualified = bool(team_data.get("already_qualified", False))
    eliminated = bool(team_data.get("eliminated", False))
    rotation_expected = bool(team_data.get("rotation_expected", False))
    draw_enough = bool(team_data.get("draw_enough", False))
    must_win = bool(team_data.get("must_win", False))

    elo_delta = 0.0
    xg_multiplier = 1.0
    xg_delta = 0.0
    total_goals_multiplier = 1.0
    draw_probability_multiplier = 1.0
    rho = 0.0
    reasons = []

    if motivation in {"qualified", "already_qualified", "rotation"} or already_qualified:
        elo_delta -= 10.0
        xg_multiplier *= 0.92
        total_goals_multiplier *= 0.94
        draw_probability_multiplier *= 1.08
        rho -= 0.02
        reasons.append(f"{side}: already qualified / lower urgency")

    if motivation in {"must_win", "need_win"} or must_win:
        elo_delta += 6.0
        xg_multiplier *= 1.08
        total_goals_multiplier *= 1.06
        draw_probability_multiplier *= 0.92
        reasons.append(f"{side}: must win / higher attacking urgency")

    if motivation in {"draw_enough", "avoid_loss"} or draw_enough:
        xg_multiplier *= 0.94
        total_goals_multiplier *= 0.94
        draw_probability_multiplier *= 1.16
        rho -= 0.03
        reasons.append(f"{side}: draw is acceptable")

    if motivation in {"eliminated", "low_motivation"} or eliminated:
        elo_delta -= 8.0
        xg_multiplier *= 0.95
        reasons.append(f"{side}: eliminated / lower competitive incentive")

    if motivation in {"rest", "heavy_rotation"} or rotation_expected:
        elo_delta -= 12.0
        xg_delta -= 0.08
        xg_multiplier *= 0.90
        total_goals_multiplier *= 0.96
        reasons.append(f"{side}: rotation expected")

    return {
        "applied": bool(reasons),
        "elo_delta": round(elo_delta, 2),
        "xg_delta": round(xg_delta, 3),
        "xg_multiplier": round(xg_multiplier, 4),
        "total_goals_multiplier": round(total_goals_multiplier, 4),
        "draw_probability_multiplier": round(draw_probability_multiplier, 4),
        "dixon_coles_rho": round(rho, 4),
        "reasons": reasons,
    }


def group_stage_context_adjustment(home_data: dict, away_data: dict, match_data: dict) -> dict:
    enabled = bool(match_data.get("enable_group_context_adjustment", True))
    if not enabled:
        return {
            "applied": False,
            "home": {},
            "away": {},
            "total_goals_multiplier": 1.0,
            "draw_probability_multiplier": 1.0,
            "dixon_coles_rho": 0.0,
        }

    home_adj = team_motivation_adjustment(home_data, "home")
    away_adj = team_motivation_adjustment(away_data, "away")
    total_goals_multiplier = safe_float(home_adj.get("total_goals_multiplier"), 1.0) * safe_float(
        away_adj.get("total_goals_multiplier"),
        1.0,
    )
    draw_probability_multiplier = safe_float(home_adj.get("draw_probability_multiplier"), 1.0) * safe_float(
        away_adj.get("draw_probability_multiplier"),
        1.0,
    )
    rho = safe_float(home_adj.get("dixon_coles_rho"), 0.0) + safe_float(away_adj.get("dixon_coles_rho"), 0.0)
    return {
        "applied": bool(home_adj.get("applied") or away_adj.get("applied")),
        "home": home_adj,
        "away": away_adj,
        "total_goals_multiplier": round(total_goals_multiplier, 4),
        "draw_probability_multiplier": round(draw_probability_multiplier, 4),
        "dixon_coles_rho": round(rho, 4),
        "supported_motivation_values": [
            "normal",
            "must_win",
            "draw_enough",
            "already_qualified",
            "rotation",
            "heavy_rotation",
            "eliminated",
            "low_motivation",
        ],
    }


def motivation_elo_adjustment(home_motivation: str, away_motivation: str) -> tuple[float, float, list[str]]:
    home_status = motivation_value(home_motivation)
    away_status = motivation_value(away_motivation)
    home_adj = 0.0
    away_adj = 0.0
    reasons: list[str] = []

    if home_status == "already_qualified" and away_status == "must_win":
        home_adj -= 45.0
        away_adj += 20.0
        reasons.append("home already qualified vs away must win: home -45 Elo, away +20 Elo")
    elif away_status == "already_qualified" and home_status == "must_win":
        home_adj += 20.0
        away_adj -= 45.0
        reasons.append("away already qualified vs home must win: home +20 Elo, away -45 Elo")

    if home_status == "eliminated" and away_status == "must_win":
        home_adj -= 30.0
        away_adj += 15.0
        reasons.append("home eliminated vs away must win: home -30 Elo, away +15 Elo")
    elif away_status == "eliminated" and home_status == "must_win":
        home_adj += 15.0
        away_adj -= 30.0
        reasons.append("away eliminated vs home must win: home +15 Elo, away -30 Elo")

    return home_adj, away_adj, reasons


def fatigue_adjustment(home_rest_days: int | None, away_rest_days: int | None) -> tuple[float, float, list[str]]:
    home_elo_adj = 0.0
    away_elo_adj = 0.0
    reasons: list[str] = []
    if home_rest_days is None or away_rest_days is None:
        return home_elo_adj, away_elo_adj, reasons

    rest_diff = home_rest_days - away_rest_days
    if rest_diff <= -2:
        home_elo_adj -= 15.0
        away_elo_adj += 10.0
        reasons.append("home has at least 2 fewer rest days: home -15 Elo, away +10 Elo")
    elif rest_diff >= 2:
        away_elo_adj -= 15.0
        home_elo_adj += 10.0
        reasons.append("away has at least 2 fewer rest days: away -15 Elo, home +10 Elo")
    return home_elo_adj, away_elo_adj, reasons


def playstyle_evidence_present(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set)):
        return any(playstyle_evidence_present(item) for item in value)
    if isinstance(value, dict):
        return any(playstyle_evidence_present(item) for item in value.values())
    return bool(value)


def playstyle_signal(team_data: dict, side: str) -> dict:
    style = str(team_data.get("playstyle", "balanced")).strip().lower()
    if style not in ALLOWED_PLAYSTYLES:
        style = "balanced"
    confidence = str(team_data.get("playstyle_confidence", "")).strip().lower()
    evidence_present = playstyle_evidence_present(team_data.get("playstyle_evidence"))

    if style == "balanced":
        strength = 0.0
        effective_style = "balanced"
        reason = f"{side}: balanced/default playstyle"
    elif not evidence_present and confidence not in {"medium", "high"}:
        strength = 0.0
        effective_style = "balanced"
        reason = f"{side}: playstyle label ignored because confidence/evidence is missing"
    elif confidence == "high":
        strength = 1.0 if evidence_present else 0.45
        effective_style = style
        reason = f"{side}: high-confidence playstyle signal"
    elif confidence == "medium":
        strength = 0.65 if evidence_present else 0.35
        effective_style = style
        reason = f"{side}: medium-confidence playstyle signal"
    else:
        strength = 0.35 if evidence_present else 0.0
        effective_style = style if evidence_present else "balanced"
        reason = f"{side}: low-confidence playstyle signal downweighted"

    return {
        "raw_playstyle": style,
        "effective_playstyle": effective_style,
        "playstyle_confidence": confidence or None,
        "playstyle_evidence_present": evidence_present,
        "playstyle_strength": round(strength, 4),
        "reason": reason,
    }


def tactical_matchup_adjustment(home_style: str, away_style: str, home_strength: float = 1.0, away_strength: float = 1.0) -> dict:
    home_key = (home_style or "balanced").strip().lower()
    away_key = (away_style or "balanced").strip().lower()
    signal_strength = clamp(min(home_strength, away_strength), 0.0, 1.0)
    total_goals_multiplier = 1.0
    rho = 0.0
    reasons: list[str] = []

    if signal_strength <= 0:
        reasons.append("Playstyle matchup ignored: no reliable evidence for both teams.")
    elif {home_key, away_key} == {"possession", "low_block"}:
        total_goals_multiplier = 1.0 - (0.15 * signal_strength)
        rho = -0.04 * signal_strength
        reasons.append("Possession vs Low-Block: Expected fewer goals and higher draw probability.")
    elif (home_key == "high_press" and away_key == "high_press") or {home_key, away_key} == {
        "counter_attack",
        "high_press",
    }:
        total_goals_multiplier = 1.0 + (0.10 * signal_strength)
        reasons.append("High pace tactical matchup: Expected more open game.")

    return {
        "applied": bool(reasons) and signal_strength > 0 and total_goals_multiplier != 1.0,
        "home_playstyle": home_key,
        "away_playstyle": away_key,
        "signal_strength": round(signal_strength, 4),
        "total_goals_multiplier": round(total_goals_multiplier, 4),
        "dixon_coles_rho": round(rho, 4),
        "reasons": reasons,
    }


def climate_adaptation_adjustment(home_data: dict, away_data: dict, match_data: dict) -> dict:
    """Convert explicit venue-climate evidence into conservative team deltas.

    This only activates when the context supplies climate fields. It should not
    infer heat, humidity, cold, or altitude from a venue label alone.
    """
    enabled = bool(match_data.get("enable_climate_adjustment", True))
    climate = match_data.get("climate") if isinstance(match_data.get("climate"), dict) else {}
    if not enabled:
        return {"applied": False, "reasons": ["climate adjustment disabled"]}

    climate_zones = _normalized_set(
        climate.get("zone", climate.get("climate_zone", match_data.get("climate_zone")))
    )
    temperature_c = safe_optional_float(climate.get("temperature_c", match_data.get("temperature_c")))
    humidity_pct = safe_optional_float(climate.get("humidity_percent", match_data.get("humidity_percent")))
    altitude_m = safe_optional_float(climate.get("altitude_m", match_data.get("altitude_m")))

    stressors: dict[str, float] = {}
    if climate_zones & HOT_CLIMATE_ZONES or (temperature_c is not None and temperature_c >= 30.0):
        stressors["heat"] = 8.0 if temperature_c is None else clamp((temperature_c - 27.0) * 1.8, 4.0, 12.0)
    if humidity_pct is not None and humidity_pct >= 70.0 and (temperature_c is None or temperature_c >= 26.0):
        stressors["humidity"] = clamp((humidity_pct - 60.0) * 0.18, 2.0, 7.0)
    if climate_zones & HIGH_ALTITUDE_ZONES or (altitude_m is not None and altitude_m >= 1200.0):
        stressors["altitude"] = 7.0 if altitude_m is None else clamp((altitude_m - 900.0) / 120.0, 3.0, 12.0)
    if climate_zones & COLD_CLIMATE_ZONES or (temperature_c is not None and temperature_c <= 3.0):
        stressors["cold"] = 4.0 if temperature_c is None else clamp((6.0 - temperature_c) * 0.9, 2.0, 8.0)

    def side_adjustment(team_data: dict, side: str) -> dict:
        team_zones = _normalized_set(team_data.get("climate_zone", team_data.get("home_climate_zone")))
        adapted_zones = _normalized_set(team_data.get("adapted_climate_zones", team_data.get("climate_adapted_to")))
        acclimatization_days = safe_optional_int(
            team_data.get("acclimatization_days", team_data.get("days_in_venue"))
        )
        explicit = str(team_data.get("climate_adaptation", "")).strip().lower()
        factor = 1.0
        reasons: list[str] = []

        if not stressors:
            return {
                "applied": False,
                "elo_delta": 0.0,
                "xg_multiplier": 1.0,
                "adaptation_factor": 0.0,
                "reasons": [f"{side}: no explicit climate stressor"],
            }
        if explicit in {"high", "good", "adapted", "native"}:
            factor *= 0.35
            reasons.append(f"{side}: explicit high climate adaptation")
        elif explicit in {"medium", "moderate"}:
            factor *= 0.65
            reasons.append(f"{side}: explicit medium climate adaptation")
        elif explicit in {"low", "poor", "unadapted"}:
            factor *= 1.15
            reasons.append(f"{side}: explicit low climate adaptation")

        if climate_zones and (climate_zones & (team_zones | adapted_zones)):
            factor *= 0.45
            reasons.append(f"{side}: team climate profile overlaps venue")
        elif climate_zones and (team_zones or adapted_zones):
            factor *= 1.05
            reasons.append(f"{side}: venue climate differs from team profile")

        if acclimatization_days is not None:
            if acclimatization_days >= 7:
                factor *= 0.45
                reasons.append(f"{side}: acclimatization days >= 7")
            elif acclimatization_days >= 4:
                factor *= 0.70
                reasons.append(f"{side}: acclimatization days 4-6")
            elif acclimatization_days <= 2:
                factor *= 1.15
                reasons.append(f"{side}: acclimatization days <= 2")

        factor = clamp(factor, 0.0, 1.25)
        raw_penalty = sum(stressors.values()) * factor
        elo_delta = -clamp(raw_penalty, 0.0, 22.0)
        xg_multiplier = 1.0 - clamp(raw_penalty * 0.0022, 0.0, 0.055)
        return {
            "applied": raw_penalty > 0,
            "elo_delta": round(elo_delta, 2),
            "xg_multiplier": round(xg_multiplier, 4),
            "adaptation_factor": round(factor, 4),
            "raw_penalty": round(raw_penalty, 2),
            "reasons": reasons or [f"{side}: climate stressor with unknown adaptation"],
        }

    home_adj = side_adjustment(home_data, "home")
    away_adj = side_adjustment(away_data, "away")
    total_penalty = abs(safe_float(home_adj.get("elo_delta"), 0.0)) + abs(safe_float(away_adj.get("elo_delta"), 0.0))
    shared_stress = bool(home_adj.get("applied") or away_adj.get("applied"))
    total_goals_multiplier = 1.0 - clamp(total_penalty / 900.0, 0.0, 0.035) if shared_stress else 1.0
    draw_probability_multiplier = 1.0 + clamp(total_penalty / 1100.0, 0.0, 0.025) if shared_stress else 1.0
    return {
        "applied": shared_stress,
        "stressors": {key: round(value, 2) for key, value in stressors.items()},
        "temperature_c": temperature_c,
        "humidity_percent": humidity_pct,
        "altitude_m": altitude_m,
        "climate_zones": sorted(climate_zones),
        "home": home_adj,
        "away": away_adj,
        "total_goals_multiplier": round(total_goals_multiplier, 4),
        "draw_probability_multiplier": round(draw_probability_multiplier, 4),
        "reasons": [*home_adj.get("reasons", []), *away_adj.get("reasons", [])],
        "formula": "explicit climate stressors apply capped Elo penalty and small xG/tempo drag; no venue-name inference",
    }


def underdog_control_adjustment(home: TeamInput, away: TeamInput, home_data: dict, away_data: dict) -> dict:
    """Model an evidenced underdog plan to lower variance through possession/control.

    This is separate from generic possession-vs-low-block tactics. It requires a
    material Elo gap and explicit strategy evidence for the weaker side.
    """
    home_signal = playstyle_signal(home_data, "home")
    away_signal = playstyle_signal(away_data, "away")
    elo_gap = home.elo - away.elo
    if abs(elo_gap) < 150.0:
        return {
            "applied": False,
            "reason": "ignored: Elo gap below underdog-control threshold",
            "elo_gap": round(elo_gap, 2),
            "home_signal": home_signal,
            "away_signal": away_signal,
            "total_goals_multiplier": 1.0,
            "draw_probability_multiplier": 1.0,
            "dixon_coles_rho": 0.0,
        }

    underdog_side = "away" if elo_gap > 0 else "home"
    favorite_side = "home" if underdog_side == "away" else "away"
    underdog_data = away_data if underdog_side == "away" else home_data
    underdog_signal = away_signal if underdog_side == "away" else home_signal
    strategy_values = _normalized_set(
        underdog_data.get("strategy", underdog_data.get("tactical_plan", underdog_data.get("game_plan")))
    )
    explicit_control = bool(
        underdog_data.get("underdog_control")
        or underdog_data.get("avoid_stronger_opponent")
        or strategy_values
        & {"control_tempo", "reduce_variance", "avoid_stronger_opponent", "possession_to_defend", "protect_draw"}
    )
    effective_style = str(underdog_signal.get("effective_playstyle", "balanced"))
    signal_strength = safe_float(underdog_signal.get("playstyle_strength"), 0.0)

    if effective_style != "possession" or signal_strength <= 0 or not explicit_control:
        return {
            "applied": False,
            "reason": "ignored: underdog possession-control plan lacks style strength or explicit strategy evidence",
            "elo_gap": round(elo_gap, 2),
            "underdog_side": underdog_side,
            "home_signal": home_signal,
            "away_signal": away_signal,
            "total_goals_multiplier": 1.0,
            "draw_probability_multiplier": 1.0,
            "dixon_coles_rho": 0.0,
        }

    gap_strength = clamp((abs(elo_gap) - 150.0) / 250.0, 0.25, 1.0)
    strength = clamp(signal_strength * gap_strength, 0.0, 1.0)
    favorite_xg_multiplier = 1.0 - 0.055 * strength
    underdog_xg_multiplier = 1.0 - 0.030 * strength
    total_goals_multiplier = 1.0 - 0.090 * strength
    draw_probability_multiplier = 1.0 + 0.120 * strength
    rho = -0.030 * strength

    return {
        "applied": True,
        "elo_gap": round(elo_gap, 2),
        "underdog_side": underdog_side,
        "favorite_side": favorite_side,
        "signal_strength": round(strength, 4),
        "home_xg_multiplier": round(underdog_xg_multiplier if underdog_side == "home" else favorite_xg_multiplier, 4),
        "away_xg_multiplier": round(underdog_xg_multiplier if underdog_side == "away" else favorite_xg_multiplier, 4),
        "total_goals_multiplier": round(total_goals_multiplier, 4),
        "draw_probability_multiplier": round(draw_probability_multiplier, 4),
        "dixon_coles_rho": round(rho, 4),
        "home_signal": home_signal,
        "away_signal": away_signal,
        "reasons": [
            f"{underdog_side}: evidenced possession-control plan against stronger opponent",
            "Lower total goals, raise draw resistance, and slightly suppress favorite xG.",
        ],
    }


def recent_xg_matchup(home_data: dict, away_data: dict) -> tuple[float | None, float | None, dict]:
    home_for = safe_optional_float(home_data.get("recent_xg_for"))
    home_against = safe_optional_float(home_data.get("recent_xg_against"))
    away_for = safe_optional_float(away_data.get("recent_xg_for"))
    away_against = safe_optional_float(away_data.get("recent_xg_against"))

    home_recent = None
    away_recent = None
    if home_for is not None and away_against is not None:
        home_recent = (home_for + away_against) / 2.0
    if away_for is not None and home_against is not None:
        away_recent = (away_for + home_against) / 2.0

    return (
        home_recent,
        away_recent,
        {
            "home_recent_xg_for": home_for,
            "home_recent_xg_against": home_against,
            "away_recent_xg_for": away_for,
            "away_recent_xg_against": away_against,
            "home_recent_matchup_xg": round(home_recent, 3) if home_recent is not None else None,
            "away_recent_matchup_xg": round(away_recent, 3) if away_recent is not None else None,
        },
    )


def recent_xg_blend_weight(team_data: dict, params: ModelParams) -> tuple[float, dict]:
    matches = safe_optional_int(team_data.get("recent_xg_matches"))
    source = str(team_data.get("recent_xg_source", "")).strip()
    if matches is None or matches <= 0 or not source:
        return 0.0, {
            "matches": matches,
            "source": source or None,
            "weight": 0.0,
            "status": "disabled_missing_matches_or_source",
        }
    weight = min(params.recent_xg_max_weight, matches / params.recent_xg_full_sample)
    return weight, {
        "matches": matches,
        "source": source,
        "weight": round(weight, 4),
        "status": "available",
    }


def blend_recent_xg(base_xg: float, recent_xg: float | None, weight: float) -> float:
    if recent_xg is None or weight <= 0:
        return base_xg
    return (1.0 - weight) * base_xg + weight * recent_xg
