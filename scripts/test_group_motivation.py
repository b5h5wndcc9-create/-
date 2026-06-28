from one_click_predict import infer_group_motivation


GROUP_L = [
    {"group": "L", "position": 1, "team": "England", "played": 2, "points": 4, "goal_difference": 2},
    {"group": "L", "position": 2, "team": "Ghana", "played": 2, "points": 4, "goal_difference": 1},
    {"group": "L", "position": 3, "team": "Croatia", "played": 2, "points": 3, "goal_difference": -1},
    {"group": "L", "position": 4, "team": "Panama", "played": 2, "points": 0, "goal_difference": -2},
]

GROUP_J = [
    {"group": "J", "position": 1, "team": "Argentina", "played": 2, "points": 6, "goal_difference": 5},
    {"group": "J", "position": 2, "team": "Austria", "played": 2, "points": 3, "goal_difference": 0},
    {"group": "J", "position": 3, "team": "Algeria", "played": 2, "points": 3, "goal_difference": -2},
    {"group": "J", "position": 4, "team": "Jordan", "played": 2, "points": 0, "goal_difference": -3},
]


def main() -> None:
    assert infer_group_motivation(GROUP_L[2], GROUP_L)["must_win"] is True
    ghana = infer_group_motivation(GROUP_L[1], GROUP_L)
    assert ghana["draw_enough"] is True
    assert ghana["path_control_shadow"]["applied_to_model"] is False
    assert infer_group_motivation(GROUP_J[0], GROUP_J)["already_qualified"] is True
    assert infer_group_motivation({"group": "X", "position": 1, "played": 1, "points": 3}, []) == {}


if __name__ == "__main__":
    main()
