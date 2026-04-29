PROMPT_STEPS = {

    "blink_smile": ["blink", "smile"],
    "blink_turn_left": ["blink", "turn_left"],
    "blink_turn_right": ["blink", "turn_right"],
    "blink_nod": ["blink", "nod"],

    "smile_turn_left": ["smile", "turn_left"],
    "smile_turn_right": ["smile", "turn_right"],
    "smile_nod": ["smile", "nod"],

    "nod_turn_left": ["nod", "turn_left"],
    "nod_turn_right": ["nod", "turn_right"],

    "raise_eyebrows_left": [
        "raise_eyebrows",
        "turn_left"
    ],

    "raise_eyebrows_right": [
        "raise_eyebrows",
        "turn_right"
    ],

    "raise_eyebrows_smile": [
        "raise_eyebrows",
        "smile"
    ],

    "raise_eyebrows_nod": [
        "raise_eyebrows",
        "nod"
    ],

    "raise_eyebrows_blink": [
        "raise_eyebrows",
        "blink"
    ],

    "open_mouth_blink": [
        "open_mouth",
        "blink"
    ],

    "open_mouth_smile": [
        "open_mouth",
        "smile"
    ],

    "open_mouth_turn_left": [
        "open_mouth",
        "turn_left"
    ],

    "open_mouth_turn_right": [
        "open_mouth",
        "turn_right"
    ],

    "open_mouth_nod": [
        "open_mouth",
        "nod"
    ],
}


SIMULTANEOUS_PROMPTS = {
    "nod_smile_together",
    "blink_smile_together",
    "raise_eyebrows_smile_together",
    "nod_open_mouth_together",
    "blink_open_mouth_together",
    "raise_eyebrows_open_mouth_together",
    "blink_raise_eyebrows_together",
}


TIME_BASED_PROMPTS = {
    "smile_hold_2sec",
    "blink_hold_3sec",
    "move_closer",
    "continuous_blink_5sec",
    "slow_smile",
}