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

    "raise_eyebrows_left": ["raise_eyebrows"],
    "raise_eyebrows_right": ["raise_eyebrows"],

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

PROMPT_LABELS = {
    "blink_smile": "Blink, then smile",
    "blink_turn": "Blink, then turn your head",
    "blink_nod": "Blink, then nod",
    "smile_turn": "Smile, then turn your head",
    "smile_nod": "Smile, then nod",
    "nod_turn": "Nod and turn your head",
    "raise_eyebrows": "Raise eyebrows",
    "raise_eyebrows_smile": "Raise eyebrows and smile",
    "raise_eyebrows_nod": "Raise eyebrows and nod",
    "raise_eyebrows_blink": "Raise eyebrows and blink",
    "open_mouth_blink": "Open mouth and blink",
    "open_mouth_smile": "Open mouth and smile",
    "open_mouth_turn": "Open mouth and turn your head",
    "open_mouth_nod": "Open mouth and nod",
    "nod_smile_together": "Nod and smile together",
    "blink_smile_together": "Blink and smile together",
    "raise_eyebrows_smile_together": "Raise eyebrows and smile together",
    "nod_open_mouth_together": "Nod and open mouth together",
    "blink_open_mouth_together": "Blink and open mouth together",
    "raise_eyebrows_open_mouth_together": "Raise eyebrows and open mouth",
    "blink_raise_eyebrows_together": "Blink and raise eyebrows together",
    "smile_hold_2sec": "Smile and hold for 2 seconds",
    "blink_hold_3sec": "Blink continuously for 3 seconds",
    "move_closer": "Move closer to the camera",
    "continuous_blink_5sec": "Continuously blink for 5 seconds",
    "slow_smile": "Smile slowly",
    "occlusion": "Briefly cover part of your face with your hand, then show it again.",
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