"""Settings for the hands-free mouse: which face does what, and how sure and how long.

Holding is what makes a gesture deliberate. Everyday faces (a quick smile while talking, a
blink) are short; an action needs the face held. Longer holds = fewer accidental clicks, but
slower clicking. Each value says what it trades off.
"""

# The hub's five gestures (firmware/src/meshstate/meshstate.h). Don't reorder.
GESTURES = ['Neutral', 'Brows raised', 'Smile', 'Wink', 'Mouth open']
NEUTRAL, BROWS, SMILE, WINK, MOUTH = 0, 1, 2, 3, 4

# Which gesture does what. Swap these to remap (e.g. ROLE_CLICK = WINK if smiling is hard).
ROLE_CLICK = SMILE   # hold, then relax: left click.  Hold longer: grab (drag) until the next one.
ROLE_RIGHT = WINK    # hold: right click
ROLE_SCROLL = MOUTH  # hold: scroll mode while it stays open; tilt the head up/down to scroll
ROLE_PAUSE = BROWS   # hold: pause / resume (talk, eat, think without clicking anything)

CLICK_HOLD_MS = 350        # click face held at least this long, then relaxed: click
DRAG_HOLD_MS = 1100        # click face held this long: the button stays down (drag) until the next click face
RIGHT_HOLD_MS = 450        # right-click face held this long
SCROLL_HOLD_MS = 300       # scroll face held this long before scrolling starts
PAUSE_HOLD_MS = 1200       # pause face held this long toggles pause
MIN_PROBABILITY = 700      # of 1000: below this the hub is "not sure" and nothing happens
FLICKER_MS = 120           # a held face survives one or two frames of another label
CLICK_COOLDOWN_MS = 600    # no second click this soon (higher = no double-fires, but no fast double-click)

# Scrolling: head pitch (the pointer's 2nd number, radians x1000) relative to where scrolling began.
SCROLL_DEADZONE = 40       # ignore pitch changes smaller than this (about 2.3 degrees)
SCROLL_GAIN = 0.02         # scroll steps per frame per unit of pitch beyond the dead zone
SCROLL_MAX_STEPS = 3       # per frame

# The cursor
FREEZE_BACK_MS = 120       # when a face starts, the cursor goes back to where it was this long before
                           # (a smile moves the head a little) and stays there until the face ends
FILTER_MIN_CUTOFF = 0.6    # One Euro filter, Hz: lower = steadier when still, but laggier
FILTER_BETA = 0.004        # higher = less lag when moving fast, but more jitter at speed
FINE_MODE = True           # slow, relative movement once the cursor settles, for small targets
FINE_ENTER_SPEED = 120     # px/s: slower than this for FINE_ENTER_MS switches to fine mode
FINE_ENTER_MS = 300
FINE_GAIN = 0.35           # fine mode: the cursor moves this fraction of the head's movement
FINE_EXIT_PX = 90          # the head points this far from the cursor: back to normal pointing
DWELL_CLICK_MS = 0         # > 0: holding the cursor still this long also clicks (0 = off)
DWELL_RADIUS_PX = 18
HANDS_OFF_PX = 40          # the real mouse/trackpad moved the cursor this far from where we put it:
HANDS_OFF_MS = 1500        # someone else is using it, leave the cursor alone this long

# Pointer: 'relative' moves the cursor by how much your head moves, like a mouse (the method
# Google's Project Gameface uses; no pointer calibration needed). The calibrated absolute models
# put the cursor where the head points: 'ridge' (exact shared sums, CRDT), 'mlp' (network trained
# in Raft-coordinated rounds), 'auto' (the network when ready, else ridge). Absolute pointing
# measured 13-20% of the screen off in our tests: head angles jitter and drift with posture.
POINTER_MODEL = 'relative'

# Relative pointing (head movement -> cursor movement)
RELATIVE_LANDMARK = 8      # MediaPipe point between the eyebrows (Gameface's default: steadier than the iris)
RELATIVE_SPEED = 12        # cursor points per camera pixel of head movement (higher = less head turning)
RELATIVE_SMOOTHING = 1.0   # One Euro cutoff in Hz: lower = steadier but laggier
RELATIVE_DEADZONE = 0.12   # camera pixels per frame ignored (sensor jitter when holding still)
ACCEL_SHIFT = 10.0         # acceleration curve (Gameface's, per 30 Hz frame): slow moves are scaled
ACCEL_SLOPE = 0.15         # down for precision (~0.2x), fast moves up to ACCEL_MAX for reach
ACCEL_MAX = 1.2

# --output ble: the hub is a Bluetooth mouse, which can only say "move by (dx, dy)". The computer
# then applies its own pointer acceleration, so the cursor drifts from where the app thinks it is.
BLE_GAIN = 1.0             # report units per screen point; lower it if the cursor overshoots

# Calibration
POINTER_DOTS = 9           # 9 (3x3), 5 (corners + center) or 3 (a diagonal)
DOT_SETTLE_MS = 800        # time to turn the head to a new dot before recording
DOT_RECORD_MS = 1200        # longer = more samples per dot, steadier pointing
GESTURE_SETTLE_MS = 1200
GESTURE_RECORD_MS = 2000
