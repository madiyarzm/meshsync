"""Hands-free mouse: the parts that don't need a camera or a screen, so they can be tested.

- settings (one place, each with the trade-off it controls)
- face features: 12 gesture numbers (same as web/features.js) and 12 pointer numbers
- the One Euro filter that steadies the cursor
- the rules that turn gestures into clicks and pause, safely (GestureActions)
- the hub link: the USB text protocol from firmware/face_app.h, over serial or the simulator
- Tracker: one camera frame in, cursor moves and clicks out

The hub runs both models. The pointer model is the hub's ridge regression (slot type "gaze"):
12 pointer numbers in, a screen position out, merged exactly across the mesh like the gestures.
"""

import math
import queue
import subprocess
import threading

# ======================================================================================
# Settings
# ======================================================================================

GESTURES = ['Neutral', 'Brows raised', 'Smile']
NEUTRAL, BROWS, SMILE = 0, 1, 2

# What each gesture does. Holding is what makes a gesture deliberate: a normal smile while
# talking is short, a click needs the smile held. Longer holds = fewer accidental clicks but
# slower clicking.
ACTIONS = {
    SMILE: {'action': 'click', 'hold_ms': 350},
    BROWS: {'action': 'pause', 'hold_ms': 1200},  # toggles pause/resume, also while paused
}
MIN_PROBABILITY = 700      # of 1000: below this the gesture counts as "not sure" (no action)
FLICKER_MS = 120           # a gesture survives a different label this short (one or two bad frames)
CLICK_COOLDOWN_MS = 600    # no second click this soon after one (higher = no double-fires, slower double-click)
FREEZE_BACK_MS = 120       # when a gesture starts, the cursor goes back to where it was this long
                           # before (smiling moves the head a little) and stays there until it ends
DWELL_CLICK_MS = 0         # > 0: holding the cursor still this long also clicks (0 = off)
DWELL_RADIUS_PX = 18       # "still" for dwell clicks
HANDS_OFF_PX = 40          # if the real mouse/trackpad moved the cursor this far from where we put
HANDS_OFF_MS = 1500        # it, someone else is using it: leave the cursor alone this long

# One Euro filter on the cursor (in pixels). min_cutoff: lower = steadier when you hold still,
# but laggier. beta: higher = less lag when you move fast, but more jitter at speed.
FILTER_MIN_CUTOFF = 0.6
FILTER_BETA = 0.004

# Calibration
POINTER_DOTS = 9           # 9 (3x3) or 5 (corners + center) or 3 (a diagonal)
DOT_SETTLE_MS = 800        # time to move the head to a new dot before recording
DOT_RECORD_MS = 900
GESTURE_SETTLE_MS = 1200
GESTURE_RECORD_MS = 2000

MAX_VALUE = 2000           # the hub rejects |feature| > 2000

# ======================================================================================
# Face features (MediaPipe Face Landmarker output -> integers x1000)
# ======================================================================================

# The same 12 face scores and order as web/features.js, so a calibration made on the web page
# works here and the other way round.
BLENDSHAPE_NAMES = [
    'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight', 'browDownLeft', 'browDownRight',
    'mouthSmileLeft', 'mouthSmileRight', 'cheekSquintLeft', 'cheekSquintRight', 'jawOpen',
    'eyeBlinkLeft', 'eyeBlinkRight',
]

POINTER_NAMES = [
    'yaw', 'pitch', 'roll', 'noseX', 'noseY',
    'irisXRight', 'irisYRight', 'irisXLeft', 'irisYLeft',
    'faceSize', 'eyesLookX', 'eyesLookY',
]

# MediaPipe face mesh points ("right"/"left" = the person's own side).
RIGHT_EYE_OUTER, RIGHT_EYE_INNER, LEFT_EYE_OUTER, LEFT_EYE_INNER = 33, 133, 263, 362
NOSE_TIP = 1
RIGHT_IRIS, LEFT_IRIS = 468, 473   # iris centers (only in the 478-point model)


def clamp_feature(value):
    return max(-MAX_VALUE, min(MAX_VALUE, int(round(value))))


def largest_face(face_landmarks):
    """Index of the widest face, or -1 if there is none."""
    best, best_width = -1, 0.0
    for index, points in enumerate(face_landmarks):
        xs = [p.x for p in points]
        width = max(xs) - min(xs)
        if width > best_width:
            best, best_width = index, width
    return best


def blend_features(scores):
    """scores: {name: 0-1}. Returns 12 ints, like features.js."""
    return [clamp_feature(scores.get(name, 0.0) * 1000) for name in BLENDSHAPE_NAMES]


def head_angles(matrix):
    """Yaw, pitch, roll in radians from MediaPipe's 4x4 face transformation matrix (rows)."""
    # Third column = where the face points; first column = the face's own x axis.
    forward_x, forward_y, forward_z = matrix[0][2], matrix[1][2], matrix[2][2]
    yaw = math.atan2(forward_x, forward_z)
    pitch = math.atan2(-forward_y, math.hypot(forward_x, forward_z))
    roll = math.atan2(matrix[1][0], matrix[0][0])
    return yaw, pitch, roll


def pointer_features(points, width, height, matrix, scores):
    """12 ints for the pointer model, or None if the face is unusable.

    points: 478 landmarks with .x/.y normalized to the image; matrix: 4x4 (rows); scores: blendshapes.
    Head angles carry most of the pointing; the rest lets the model correct for where you sit
    (nose position, face size) and for the eyes.
    """
    if len(points) < 478 or matrix is None:
        return None

    def at(i):
        return points[i].x * width, points[i].y * height

    def iris_offset(corner_a, corner_b, iris):
        # Iris position relative to the eye's center, along the eye line and across it, in eye
        # widths (so it doesn't depend on how close you sit). corner_a is the corner on the
        # person's right for both eyes, so both eyes give the same signs when they look the same way.
        (ax_, ay_), (bx, by), (cx, cy) = at(corner_a), at(corner_b), at(iris)
        eye_width = math.hypot(bx - ax_, by - ay_)
        if eye_width < 1:
            return None
        ax, ay = (bx - ax_) / eye_width, (by - ay_) / eye_width   # toward the person's left
        dx, dy = cx - (ax_ + bx) / 2, cy - (ay_ + by) / 2
        along = (dx * ax + dy * ay) / eye_width
        across = (-dx * ay + dy * ax) / eye_width
        return along, across

    right = iris_offset(RIGHT_EYE_OUTER, RIGHT_EYE_INNER, RIGHT_IRIS)
    left = iris_offset(LEFT_EYE_INNER, LEFT_EYE_OUTER, LEFT_IRIS)
    (rx, ry), (lx, ly) = at(RIGHT_EYE_OUTER), at(LEFT_EYE_OUTER)
    eye_distance = math.hypot(lx - rx, ly - ry)
    if right is None or left is None or eye_distance < 1:
        return None

    yaw, pitch, roll = head_angles(matrix)
    nose = points[NOSE_TIP]
    s = lambda name: scores.get(name, 0.0)
    look_x = (s('eyeLookOutLeft') + s('eyeLookInRight') - s('eyeLookInLeft') - s('eyeLookOutRight')) / 2
    look_y = (s('eyeLookUpLeft') + s('eyeLookUpRight') - s('eyeLookDownLeft') - s('eyeLookDownRight')) / 2
    raw = [
        yaw * 1000, pitch * 1000, roll * 1000,
        (nose.x - 0.5) * 2000, (nose.y - 0.5) * 2000,
        right[0] * 2000, right[1] * 4000, left[0] * 2000, left[1] * 4000,
        eye_distance / width * 4000,
        look_x * 1000, look_y * 1000,
    ]
    return [clamp_feature(v) for v in raw]


# ======================================================================================
# One Euro filter (Casiez, Roussel, Vogel, CHI 2012)
# ======================================================================================

class OneEuro:
    """Low-pass filter whose cutoff rises with speed: steady when still, quick when moving."""

    def __init__(self, min_cutoff=FILTER_MIN_CUTOFF, beta=FILTER_BETA, derivative_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivative_cutoff = derivative_cutoff
        self.reset()

    def reset(self):
        self.value = None
        self.speed = 0.0
        self.last_s = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, value, t_s):
        if self.value is None or t_s <= self.last_s:
            if self.value is None:
                self.value = value
            self.last_s = t_s if self.last_s is None else max(self.last_s, t_s)
            return self.value
        dt = t_s - self.last_s
        self.last_s = t_s
        raw_speed = (value - self.value) / dt
        a = self._alpha(self.derivative_cutoff, dt)
        self.speed = a * raw_speed + (1 - a) * self.speed
        cutoff = self.min_cutoff + self.beta * abs(self.speed)
        a = self._alpha(cutoff, dt)
        self.value = a * value + (1 - a) * self.value
        return self.value


# ======================================================================================
# Gestures -> actions, with protection against accidental clicks
# ======================================================================================

class GestureActions:
    """Turns the hub's gesture predictions (one per frame) into actions.

    A gesture counts only when the hub is sure (MIN_PROBABILITY) and only after it is held
    (ACTIONS hold_ms); each held gesture fires once and must end before it can fire again.
    progress() says how far the current hold is, for the ring around the cursor.
    """

    def __init__(self):
        self.paused = False
        self.current = None        # gesture being held (None = no confident gesture)
        self.started_ms = 0
        self.other_since_ms = None # when a different label started interrupting it
        self.fired = False
        self.last_click_ms = -10**9

    def update(self, label, probability, now_ms):
        """label: 0-2 or None (no face / no prediction). Returns a list of actions."""
        confident = label if (label is not None and probability >= MIN_PROBABILITY) else None
        if confident == self.current:
            self.other_since_ms = None
        else:
            if self.other_since_ms is None:
                self.other_since_ms = now_ms
            if self.current is None or now_ms - self.other_since_ms >= FLICKER_MS:
                # The old gesture really ended: the new one started when the interruption did.
                start = now_ms if self.current is None else self.other_since_ms
                self.current, self.started_ms = confident, start
                self.other_since_ms = None
                self.fired = False

        actions = []
        rule = ACTIONS.get(self.current)
        # Fires only on a frame where the gesture is really seen, never during an interruption.
        seen = self.other_since_ms is None
        if rule and seen and not self.fired and now_ms - self.started_ms >= rule['hold_ms']:
            self.fired = True
            if rule['action'] == 'pause':
                self.paused = not self.paused
                actions.append('resume' if not self.paused else 'pause')
            elif not self.paused and now_ms - self.last_click_ms >= CLICK_COOLDOWN_MS:
                self.last_click_ms = now_ms
                actions.append(rule['action'])
        return actions

    def holding(self):
        """The gesture being held toward an action, or None."""
        if self.current in ACTIONS and not self.fired:
            if ACTIONS[self.current]['action'] == 'pause' or not self.paused:
                return self.current
        return None

    def progress(self, now_ms):
        held = self.holding()
        if held is None:
            return 0.0
        return min(1.0, (now_ms - self.started_ms) / ACTIONS[held]['hold_ms'])


# ======================================================================================
# Hub link (protocol: firmware/face_app.h)
# ======================================================================================

class HubError(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


class SerialTransport:
    def __init__(self, port):
        import serial  # pyserial; imported here so the tests don't need it
        self.serial = serial.Serial()
        self.serial.port = port
        self.serial.baudrate = 115200
        self.serial.timeout = 0.5
        # Before open(): on ESP32 dev boards DTR/RTS wired to reset would hold the board in reset.
        self.serial.dtr = False
        self.serial.rts = False
        self.serial.open()

    def write(self, data):
        self.serial.write(data)

    def readline(self):
        """One line without the newline, '' on timeout, None when the port is gone."""
        try:
            raw = self.serial.readline()
        except Exception:
            return None
        return raw.decode('ascii', 'replace').strip()

    def close(self):
        self.serial.close()


class SimTransport:
    """The simulator's --hub mode: the same FaceApp code as the board, on stdin/stdout."""

    def __init__(self, program, hubs=3):
        self.process = subprocess.Popen([program, '--hub', str(hubs)], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, bufsize=0)

    def write(self, data):
        self.process.stdin.write(data)

    def readline(self):
        raw = self.process.stdout.readline()
        if not raw:
            return None
        return raw.decode('ascii', 'replace').strip()

    def close(self):
        try:
            self.process.stdin.close()
            self.process.wait(timeout=2)
        except Exception:
            self.process.kill()
        self.process.stdout.close()


class Hub:
    """Requests with ids; replies matched by id; id-0 lines (BOOT, EVENT) kept for the caller."""

    def __init__(self, transport):
        self.transport = transport
        self.lock = threading.Lock()
        self.next_id = 1
        self.waiting = {}          # id -> Queue for its reply
        self.events = queue.Queue(maxsize=1000)
        self.connected = True
        self.reader = threading.Thread(target=self._read_loop, daemon=True)
        self.reader.start()

    def _read_loop(self):
        while True:
            line = self.transport.readline()
            if line is None:
                self.connected = False
                return
            if not line or line.startswith('#'):
                continue
            head, _, rest = line.partition(' ')
            if not head.isdigit():
                continue
            if head == '0':
                try:
                    self.events.put_nowait(rest)
                except queue.Full:
                    pass  # nobody reads events: drop them
                continue
            with self.lock:
                waiter = self.waiting.get(int(head))
            if waiter is not None:
                waiter.put(rest)

    def send(self, text):
        """Sends one request, returns its id (wait for the reply with wait())."""
        with self.lock:
            request_id = self.next_id
            self.next_id = self.next_id % 65535 + 1   # 1..65535; 0 is the hub's own lines
            self.waiting[request_id] = queue.Queue()
        self.transport.write(f'{request_id} {text}\n'.encode('ascii'))
        return request_id

    def wait(self, request_id, timeout=1.0):
        """The reply's fields after 'OK <COMMAND>'. Raises HubError on ERR or timeout."""
        with self.lock:
            waiter = self.waiting[request_id]
        try:
            while True:
                reply = waiter.get(timeout=timeout).split()
                if reply[:1] == ['OK']:
                    return reply[2:]
                if reply[:1] == ['ERR']:
                    raise HubError(reply[1] if len(reply) > 1 else 'ERR')
                # other lines with our id (SLOT ...) come before the OK: skip
        except queue.Empty:
            raise HubError('TIMEOUT') from None
        finally:
            with self.lock:
                self.waiting.pop(request_id, None)

    def request(self, text, timeout=1.0):
        return self.wait(self.send(text), timeout)

    def close(self):
        self.transport.close()


def parse_user(text):
    """'A3' -> 1003 (the hub hands out (hub + 1) * 1000 + n), or a plain number."""
    text = text.strip().upper()
    if text[:1].isalpha() and text[1:].isdigit():
        return (ord(text[0]) - ord('A') + 1) * 1000 + int(text[1:])
    return int(text)


def user_name(user):
    if 1000 <= user < 9000:  # hubs A-H
        return f"{chr(ord('A') + user // 1000 - 1)}{user % 1000}"
    return str(user)


# ======================================================================================
# Calibration plan
# ======================================================================================

def dot_targets(count=POINTER_DOTS):
    """Dot positions in hub units (0-1000), 10% in from the screen edges."""
    lo, mid, hi = 100, 500, 900
    if count == 3:
        return [(lo, lo), (mid, mid), (hi, hi)]
    if count == 5:
        return [(mid, mid), (lo, lo), (hi, lo), (hi, hi), (lo, hi)]
    return [(x, y) for y in (lo, mid, hi) for x in (lo, mid, hi)]


# ======================================================================================
# Tracker: one frame in, cursor out
# ======================================================================================

class Tracker:
    """Pointer and gesture predictions from the hub -> cursor moves and clicks.

    mouse: needs position (get/set) and click(); the real app passes pynput's mouse, tests a fake.
    Call frame() once per camera frame with the two feature lists (None if no face).
    """

    def __init__(self, hub, mouse, screen_width, screen_height):
        self.hub = hub
        self.mouse = mouse
        self.width = screen_width
        self.height = screen_height
        self.filter_x = OneEuro()
        self.filter_y = OneEuro()
        self.actions = GestureActions()
        self.history = []          # (ms, x, y) of recent cursor positions, for freezing
        self.frozen = None         # (x, y) while a gesture is being held
        self.dwell_start = None    # (ms, x, y)
        self.status = 'starting'   # tracking / paused / no face / not calibrated / hub error
        self.cursor = None
        self.placed = None         # where we last put the cursor
        self.hands_until_ms = 0
        self.log = []              # actions taken, (ms, action, x, y)

    def frame(self, pointer, gesture, now_ms):
        if pointer is None or gesture is None:
            self.status = 'no face'
            self.actions.update(None, 0, now_ms)
            self.frozen = None
            self.filter_x.reset()
            self.filter_y.reset()
            return
        # Both requests go out before either reply is awaited: one round trip per frame, not two.
        pointer_id = self.hub.send('PREDICT gaze ' + ' '.join(map(str, pointer)))
        gesture_id = self.hub.send('PREDICT gest_blend ' + ' '.join(map(str, gesture)))
        try:
            point = self.hub.wait(pointer_id)
        except HubError as error:
            point = None
            self.status = 'not calibrated' if error.code == 'NOT_READY' else 'hub error ' + error.code
        try:
            reply = self.hub.wait(gesture_id)
            label, probability = int(reply[1]), int(reply[2 + int(reply[1])])
        except HubError:
            label, probability = None, 0

        for action in self.actions.update(label, probability, now_ms):
            self._do(action, now_ms)
        if point is None:
            return
        self.status = 'paused' if self.actions.paused else 'tracking'
        x = min(max(int(point[1]) / 1000, 0.0), 1.0) * (self.width - 1)
        y = min(max(int(point[2]) / 1000, 0.0), 1.0) * (self.height - 1)
        x, y = self.filter_x.filter(x, now_ms / 1000), self.filter_y.filter(y, now_ms / 1000)
        self.cursor = (x, y)
        self.history.append((now_ms, x, y))
        while self.history and now_ms - self.history[0][0] > 1000:
            self.history.pop(0)

        if self.actions.paused:
            self.frozen = None
            self.placed = None  # the real mouse may be used while paused; that's not "hands on"
            return
        if self._hands_on(now_ms):
            self.status = 'hands on mouse'
            return
        if self.actions.holding() is not None:
            if self.frozen is None:
                self.frozen = self._position_before(now_ms - FREEZE_BACK_MS)
                self._move(self.frozen)
            return
        self.frozen = None
        self._move((x, y))
        self._dwell(x, y, now_ms)

    def _move(self, where):
        self.mouse.position = where
        self.placed = where

    def _hands_on(self, now_ms):
        """True while the real mouse/trackpad is in use (it moved the cursor away from us)."""
        if self.placed is not None:
            actual = self.mouse.position
            if math.hypot(actual[0] - self.placed[0], actual[1] - self.placed[1]) > HANDS_OFF_PX:
                self.hands_until_ms = now_ms + HANDS_OFF_MS
                self.placed = None
        return now_ms < self.hands_until_ms

    def _position_before(self, ms):
        for t, x, y in reversed(self.history):
            if t <= ms:
                return (x, y)
        return self.history[0][1:] if self.history else self.cursor

    def _dwell(self, x, y, now_ms):
        if DWELL_CLICK_MS <= 0:
            return
        if self.dwell_start is None or math.hypot(x - self.dwell_start[1], y - self.dwell_start[2]) > DWELL_RADIUS_PX:
            self.dwell_start = (now_ms, x, y)
        elif now_ms - self.dwell_start[0] >= DWELL_CLICK_MS:
            self._do('click', now_ms)
            self.dwell_start = (float('inf'), x, y)  # one click per stop; moving away re-arms it

    def _do(self, action, now_ms):
        where = self.frozen or self.cursor
        if action == 'click':
            if where is None or self.status != 'tracking':
                return  # never click somewhere the pointer model didn't put the cursor
            self._move(where)
            self.mouse.click()
        x, y = where if where else (-1, -1)
        self.log.append((now_ms, action, round(x), round(y)))
