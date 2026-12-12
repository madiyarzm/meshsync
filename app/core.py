"""Hands-free mouse: the parts that don't need a camera or a screen, so they can be tested.

- face features: 12 gesture numbers (same as web/features.js) and 12 pointer numbers
- the One Euro filter that steadies the cursor
- the rules that turn held faces into clicks, drags, scrolling and pause (GestureActions)
- the hub link: the USB text protocol from firmware/face_app.h, over serial or the simulator
- Tracker: one camera frame in, cursor moves and clicks out
Settings (what each face does, hold times, filter) are in settings.py.

The hub runs every model. Pointer: the ridge model (slot type "gaze", exact sums merged by the
CRDT) or the MLP (trained in Raft-coordinated FedAvg rounds). Gestures: the CRDT-merged classifier.
"""

import math
import queue
import subprocess
import threading
import time

from settings import *  # noqa: F401,F403  (one place for everything a person may want to change)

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
# Held faces -> actions, with protection against accidental clicks
# ======================================================================================

class GestureActions:
    """Turns the hub's gesture predictions (one per frame) into actions.

    A face counts only when the hub is sure (MIN_PROBABILITY) and only once it's held long
    enough; each hold does one thing. Actions: click, drag_start, drag_end, right_click,
    scroll_start, scroll_end, pause, resume. hold_state() feeds the ring next to the cursor.
    """

    def __init__(self):
        self.paused = False
        self.dragging = False
        self.scrolling = False
        self.current = None         # face being held (None = no confident face)
        self.started_ms = 0
        self.other_since_ms = None  # when something else started interrupting it
        self.fired = False          # this hold already did its one thing
        self.last_click_ms = -10**9

    def update(self, label, probability, now_ms, face=True):
        """label: 0-4, or None. face=False: no face in the frame (never counts as relaxing)."""
        confident = label if (face and label is not None and probability >= MIN_PROBABILITY) else None
        actions = []
        if confident == self.current:
            self.other_since_ms = None
        else:
            if self.other_since_ms is None:
                self.other_since_ms = now_ms
            if self.current is None or now_ms - self.other_since_ms >= FLICKER_MS:
                # The held face really ended, when the interruption began.
                if self.current is not None:
                    actions += self._ended(self.other_since_ms, relaxed=face)
                self.started_ms = now_ms if self.current is None else self.other_since_ms
                self.current = confident
                self.other_since_ms = None
                self.fired = False
        if self.other_since_ms is None:  # really seen this frame: the hold continues
            actions += self._holding(now_ms)
        return actions

    def _holding(self, now_ms):
        held = now_ms - self.started_ms
        face = self.current
        if face is None or self.fired:
            return []
        if face == ROLE_PAUSE and held >= PAUSE_HOLD_MS:
            self.fired = True
            self.paused = not self.paused
            return (self._stop_modes() + ['pause']) if self.paused else ['resume']
        if self.paused:
            return []
        if face in (ROLE_CLICK, ROLE_RIGHT) and held >= WINK_HOLD_MS and now_ms - self.last_click_ms >= CLICK_COOLDOWN_MS:
            self.fired = True
            self.last_click_ms = now_ms
            return ['click' if face == ROLE_CLICK else 'right_click']
        if face == ROLE_SMILE:
            if self.dragging and held >= CLICK_HOLD_MS:
                self.fired = True
                self.dragging = False
                return ['drag_end']
            if not self.dragging and held >= DRAG_HOLD_MS:
                self.fired = True
                self.dragging = True
                return ['drag_start']
        if face == ROLE_SCROLL and held >= SCROLL_HOLD_MS and not self.scrolling:
            self.fired = True
            self.scrolling = True
            return ['scroll_start']
        return []

    def _ended(self, end_ms, relaxed):
        held = end_ms - self.started_ms
        actions = []
        if self.current == ROLE_SCROLL and self.scrolling:
            self.scrolling = False
            actions.append('scroll_end')
        # A click happens when the face is relaxed, not when the face is lost (looked away).
        if (self.current == ROLE_SMILE and relaxed and not self.fired and not self.paused and not self.dragging
                and held >= CLICK_HOLD_MS and end_ms - self.last_click_ms >= CLICK_COOLDOWN_MS):
            self.last_click_ms = end_ms
            actions.append(SMILE_ACTION)
        return actions

    def _stop_modes(self):
        actions = []
        if self.dragging:
            self.dragging = False
            actions.append('drag_end')  # never leave the button held down while paused
        if self.scrolling:
            self.scrolling = False
            actions.append('scroll_end')
        return actions

    def release_all(self):
        """The person grabbed the real mouse: let go of anything held."""
        return self._stop_modes()

    def hold_state(self, now_ms):
        """(what, fraction 0-1) for the ring, or None. what: smile / drop / left / right / scroll / pause.
        For 'smile' the fraction runs to the drag threshold; letting go clicks past CLICK_HOLD_MS / DRAG_HOLD_MS."""
        if self.scrolling:
            return ('scroll', 1.0)
        if self.current is None or self.fired:
            return None
        # While another label interrupts, the hold isn't over yet (it may be the face relaxing into a
        # click): keep the ring, and the cursor frozen, until the end is confirmed.
        held = (self.other_since_ms if self.other_since_ms is not None else now_ms) - self.started_ms
        if self.current == ROLE_PAUSE:
            return ('pause', min(1.0, held / PAUSE_HOLD_MS))
        if self.paused:
            return None
        if self.current == ROLE_SMILE:
            if self.dragging:
                return ('drop', min(1.0, held / CLICK_HOLD_MS))
            return ('smile', min(1.0, held / DRAG_HOLD_MS))
        if self.current == ROLE_CLICK:
            return ('left', min(1.0, held / WINK_HOLD_MS))
        if self.current == ROLE_RIGHT:
            return ('right', min(1.0, held / WINK_HOLD_MS))
        if self.current == ROLE_SCROLL:
            return ('scroll', min(1.0, held / SCROLL_HOLD_MS))
        return None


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

    def post(self, text):
        """Sends a request whose reply nobody waits for (the reader drops it)."""
        with self.lock:
            request_id = self.next_id
            self.next_id = self.next_id % 65535 + 1
        self.transport.write(f'{request_id} {text}\n'.encode('ascii'))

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


def refine_face(label, probability, gesture):
    """The hub's prediction, checked against two unambiguous face scores (the way Google's
    Project Gameface triggers actions): which eye is closed for a wink, and how far the jaw is open.
    gesture: the 12 face scores x1000 (BLENDSHAPE_NAMES: 9 jawOpen, 10/11 eyeBlinkLeft/Right)."""
    if gesture is None:
        return label, probability
    left, right = (gesture[11], gesture[10]) if WINK_SWAP else (gesture[10], gesture[11])
    unsure = label is None or probability < MIN_PROBABILITY or label == NEUTRAL
    if abs(left - right) >= WINK_GAP and max(left, right) >= WINK_CLOSED:
        if unsure or label == WINK:
            return (WINK_LEFT if left > right else WINK_RIGHT), max(probability, 900)
    elif label == WINK:
        return NEUTRAL, probability  # both eyes closed: a blink, never a click
    if unsure and gesture[9] >= MOUTH_JAW:
        return MOUTH, max(probability, 800)
    return label, probability


# ======================================================================================
# Tracker: one frame in, cursor out
# ======================================================================================

class Tracker:
    """Pointer and gesture predictions from the hub -> cursor moves, clicks, drags and scrolling.

    mouse: position (get/set), click(button), press(button), release(button), scroll(dx, dy),
    with button 'left' or 'right'. The real app passes pynput's mouse, tests a fake.
    Call frame() once per camera frame with the two feature lists (None if no face).
    """

    def __init__(self, hub, mouse, screen_width, screen_height, pointer_model=None):
        self.hub = hub
        self.mouse = mouse
        self.width = screen_width
        self.height = screen_height
        self.pointer_model = pointer_model or POINTER_MODEL
        self.filter_x = OneEuro()
        self.filter_y = OneEuro()
        self.actions = GestureActions()
        self.history = []          # (ms, x, y) of recent cursor positions, for freezing
        self.frozen = None         # (x, y) while a face is being held
        self.absolute = None       # filtered position the pointer model gives
        self.cursor = None         # where the cursor should be (fine mode moves it slowly)
        self.fine = False
        self.slow_since = None
        self.scroll_pitch = 0
        self.dwell_start = None
        self.placed = None         # where we last put the cursor
        self.hands_until_ms = 0
        self.status = 'starting'   # tracking / fine / dragging / scrolling / paused / no face / not calibrated / ...
        self.pointer_used = '-'    # which pointer model answered: ridge / mlp
        self.gesture = None        # (label, probability x1000) of the last frame
        self.hub_ms = 0.0          # round trip of this frame's requests
        self.ridge_counts = (0, 0)  # pointer samples in the ridge model: yours, shared by others
        self.relative_x = OneEuro(RELATIVE_SMOOTHING, 0.05)  # forehead point, camera pixels
        self.relative_y = OneEuro(RELATIVE_SMOOTHING, 0.05)
        self.relative_previous = None
        self.log = []              # actions taken: (ms, action, x, y)

    # --- one frame ---------------------------------------------------------------------

    def frame(self, pointer, gesture, now_ms, track=None):
        """track: (x, y) of the forehead point in the mirrored camera image, for relative pointing."""
        if pointer is None or gesture is None:
            self.status = 'no face'
            self.gesture = None
            for action in self.actions.update(None, 0, now_ms, face=False):
                self._do(action, now_ms)
            self.frozen = None
            self.filter_x.reset()
            self.filter_y.reset()
            self.relative_previous = None  # don't jump when the face comes back
            self.fine = False
            return
        relative = self.pointer_model == 'relative'
        point, label, probability = self._ask_hub(pointer, gesture)
        label, probability = refine_face(label, probability, gesture)
        self.gesture = (label, probability) if label is not None else None

        if point is not None and not relative:
            x = min(max(point[0] / 1000, 0.0), 1.0) * (self.width - 1)
            y = min(max(point[1] / 1000, 0.0), 1.0) * (self.height - 1)
            previous = self.absolute
            self.absolute = (self.filter_x.filter(x, now_ms / 1000), self.filter_y.filter(y, now_ms / 1000))
            self._update_cursor(previous, now_ms)

        actions = self.actions.update(label, probability, now_ms)
        hold = self.actions.hold_state(now_ms)
        if relative and track is not None:
            # Movement doesn't count while a face is held (aiming a click) or while scrolling/paused.
            still = hold is not None or self.actions.scrolling or self.actions.paused
            self._relative(track, now_ms, apply=not still)
            point = self.cursor
        if hold is not None and hold[0] in ('smile', 'drop', 'left', 'right', 'pause', 'scroll') and self.frozen is None \
                and self.cursor is not None:
            self.frozen = self._position_before(now_ms - FREEZE_BACK_MS)
        if self.actions.scrolling and not any(a == 'scroll_start' for a in actions):
            self._scroll(pointer)
        for action in actions:
            if action == 'scroll_start':
                self.scroll_pitch = pointer[1]
            self._do(action, now_ms)
        if point is None:
            return

        if self.actions.paused:
            self.status = 'paused'
            self.frozen = None
            self.placed = None  # the real mouse may be used while paused; that's not "hands on"
            return
        if self._hands_on(now_ms):
            self.status = 'hands on mouse'
            for action in self.actions.release_all():
                self._do(action, now_ms)
            if relative:
                self.cursor = tuple(self.mouse.position)  # carry on from where the real mouse left it
            return
        self.status = ('scrolling' if self.actions.scrolling else 'dragging' if self.actions.dragging
                       else 'fine' if self.fine else 'tracking')
        if hold is not None or self.actions.scrolling:
            if self.frozen is not None:
                self._move(self.frozen)
            return
        if relative and self.frozen is not None:
            self.cursor = self.frozen  # after a click, stay where it happened
        self.frozen = None
        self._move(self.cursor)
        self._dwell(self.cursor, now_ms)

    def _relative(self, track, now_ms, apply):
        """Head movement -> cursor movement: smoothed forehead point, frame-to-frame change, speed and
        an acceleration curve (as in Google's Project Gameface)."""
        t = now_ms / 1000
        self.relative_x.min_cutoff = self.relative_y.min_cutoff = RELATIVE_SMOOTHING
        fx, fy = self.relative_x.filter(track[0], t), self.relative_y.filter(track[1], t)
        previous = self.relative_previous
        self.relative_previous = (fx, fy)
        if self.cursor is None:
            self.cursor = tuple(self.mouse.position)  # start where the cursor already is
        if previous is None or not apply:
            return
        dx = self._ballistics(fx - previous[0])
        dy = self._ballistics(fy - previous[1])
        self.cursor = (min(max(self.cursor[0] + dx, 0), self.width - 1),
                       min(max(self.cursor[1] + dy, 0), self.height - 1))
        self.history.append((now_ms, self.cursor[0], self.cursor[1]))
        while self.history and now_ms - self.history[0][0] > 1000:
            self.history.pop(0)

    @staticmethod
    def _ballistics(change):
        if abs(change) < RELATIVE_DEADZONE:
            return 0.0
        velocity = change * RELATIVE_SPEED
        return velocity * ACCEL_MAX / (1 + math.exp(-ACCEL_SLOPE * (abs(velocity) - ACCEL_SHIFT)))

    def _ask_hub(self, pointer, gesture):
        """All requests go out before any reply is awaited: one round trip per frame."""
        started = time.perf_counter()
        numbers = ' '.join(map(str, pointer))
        ids = {}
        if self.pointer_model in ('mlp', 'auto'):
            ids['mlp'] = self.hub.send('PREDICT_POINTER ' + numbers)
        if self.pointer_model in ('ridge', 'auto'):
            ids['ridge'] = self.hub.send('PREDICT gaze ' + numbers)
        gesture_id = self.hub.send('PREDICT gest_blend ' + ' '.join(map(str, gesture)))
        answers, errors = {}, []
        for model, request_id in ids.items():
            try:
                reply = self.hub.wait(request_id)
                answers[model] = (int(reply[0]), int(reply[1])) if model == 'mlp' else (int(reply[1]), int(reply[2]))
                if model == 'ridge':
                    self.ridge_counts = (int(reply[4]), int(reply[5]))  # samples: yours, everyone else's
            except HubError as error:
                errors.append(error.code)
        label, probability = None, 0
        try:
            reply = self.hub.wait(gesture_id)  # gest_blend <label> <p0..p4> <own> <others>
            label = int(reply[1])
            probability = int(reply[2 + label])
        except HubError:
            pass
        self.hub_ms = (time.perf_counter() - started) * 1000
        point = answers.get('mlp') or answers.get('ridge')
        self.pointer_used = 'mlp' if 'mlp' in answers else ('ridge' if 'ridge' in answers else '-')
        if self.pointer_model == 'relative':
            self.pointer_used = 'relative'
        elif point is None:
            code = errors[0] if errors else 'NOT_READY'
            self.status = 'not calibrated' if code == 'NOT_READY' else 'hub error ' + code
        return point, label, probability

    def _update_cursor(self, previous, now_ms):
        """Absolute pointing, or fine mode: slow relative movement once the cursor settles."""
        ax, ay = self.absolute
        if self.cursor is None or previous is None or not FINE_MODE:
            self.cursor = self.absolute
        elif self.fine:
            cx = self.cursor[0] + (ax - previous[0]) * FINE_GAIN
            cy = self.cursor[1] + (ay - previous[1]) * FINE_GAIN
            self.cursor = (min(max(cx, 0), self.width - 1), min(max(cy, 0), self.height - 1))
            if math.hypot(ax - self.cursor[0], ay - self.cursor[1]) > FINE_EXIT_PX:
                self.fine = False  # pointing somewhere else on purpose: follow the head again
                self.cursor = self.absolute
                self.slow_since = None
        else:
            self.cursor = self.absolute
            dt = max(1e-3, self.filter_x.last_s - (self.history[-1][0] / 1000 if self.history else 0))
            speed = math.hypot(ax - previous[0], ay - previous[1]) / dt
            if speed < FINE_ENTER_SPEED:
                self.slow_since = self.slow_since if self.slow_since is not None else now_ms
                if now_ms - self.slow_since >= FINE_ENTER_MS and not self.actions.dragging:
                    self.fine = True
            else:
                self.slow_since = None
        self.history.append((now_ms, self.cursor[0], self.cursor[1]))
        while self.history and now_ms - self.history[0][0] > 1000:
            self.history.pop(0)

    def _scroll(self, pointer):
        change = pointer[1] - self.scroll_pitch  # head pitch: looking up makes it smaller
        if abs(change) <= SCROLL_DEADZONE:
            return
        steps = min(SCROLL_MAX_STEPS, max(1, int(round((abs(change) - SCROLL_DEADZONE) * SCROLL_GAIN))))
        up = change < 0  # looking up makes the pitch number smaller
        if SCROLL_INVERT:
            up = not up
        self.mouse.scroll(0, steps if up else -steps)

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

    def _dwell(self, where, now_ms):
        if DWELL_CLICK_MS <= 0 or where is None:
            return
        x, y = where
        if self.dwell_start is None or math.hypot(x - self.dwell_start[1], y - self.dwell_start[2]) > DWELL_RADIUS_PX:
            self.dwell_start = (now_ms, x, y)
        elif now_ms - self.dwell_start[0] >= DWELL_CLICK_MS:
            self._do('click', now_ms)
            self.dwell_start = (float('inf'), x, y)  # one click per stop; moving away re-arms it

    def _do(self, action, now_ms):
        where = self.frozen or self.cursor
        if action in ('click', 'double_click', 'right_click', 'drag_start', 'drag_end'):
            if where is None or self.status.startswith(('not calibrated', 'hub error', 'starting')):
                if action != 'drag_end':
                    return  # never click somewhere the pointer model didn't put the cursor
            elif action != 'drag_end' or self.status != 'hands on mouse':
                self._move(where)
            button = 'right' if action == 'right_click' else 'left'
            if action in ('click', 'right_click'):
                self.mouse.click(button)
            elif action == 'double_click':
                self.mouse.click(button, 2)
            elif action == 'drag_start':
                self.mouse.press(button)
                self.frozen = None  # the cursor follows the head while the button is down
            else:
                self.mouse.release(button)
        x, y = where if where else (-1, -1)
        self.log.append((now_ms, action, round(x), round(y)))
