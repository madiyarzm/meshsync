"""Hands-free mouse for the whole computer: head pointing + face gestures, models on the hub.

    webcam -> MediaPipe (here) -> 24 numbers -> hub (pointer + gesture models) -> OS cursor

Setup (once, from the repo folder):
    uv venv app/.venv --python 3.12 --python-preference only-managed
    uv pip install --python app/.venv -r app/requirements.txt
Run (from the repo folder):
    app/.venv/bin/python app/handsfree.py --port /dev/cu.usbserial-0001 --new-user --calibrate
    app/.venv/bin/python app/handsfree.py --sim --new-user --calibrate    # no board: simulated hubs
                                                         # (build them first: pio run -e native)
    app/.venv/bin/python app/handsfree.py --port ... --user A3            # returning user
    --dry-run       watch what it would do without moving the real cursor
    --pointer mlp   use the federated MLP (Raft rounds) instead of the exact ridge model; or auto
    --camera NAME   part of a camera's name; --list-cameras shows them ('auto' = the laptop's own)
    --log           save per-frame timing to data/latency_<time>.csv
The page http://localhost:8000/dashboard.html shows the hubs, model versions and controls.

Faces (change them in settings.py):
    smile, hold and relax  -> left click        (the ring fills green; the cursor holds still)
    smile, hold longer     -> grab (drag); the next smile drops
    wink, hold             -> right click
    mouth open, hold       -> scroll: tilt the head up or down
    eyebrows up, hold      -> pause / resume    (talk, eat, think without clicking)
    use the real mouse     -> the app lets go of the cursor for a moment

macOS asks for two permissions for the app that runs this (Terminal, iTerm, VS Code ...):
Camera, and Accessibility (System Settings -> Privacy & Security -> Accessibility) to move the cursor.
Quit: Ctrl+C in the terminal (Cmd+Tab to the terminal first if the cursor is hard to use).
"""

import argparse
import base64
import csv
import hashlib
import http.server
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time

os.environ.setdefault('GLOG_minloglevel', '2')       # MediaPipe: errors only, not its startup chatter
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import core  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, '..')
MODEL_PATH = os.path.join(REPO, 'web', 'vendor', 'face_landmarker.task')
SIM_PROGRAM = os.path.join(REPO, '.pio', 'build', 'native', 'program')
HUB_PROTOCOL = 2       # firmware/face_app.h FACE_PROTOCOL this app speaks
CAMERA_WARMUP_S = 5.0  # a camera may give no frames for a moment after it opens
MIN_STEP_SAMPLES = 8   # a calibration step with fewer frames (face not seen) is repeated
ICON = os.path.join(HERE, 'icon.png')
PREVIEW_SIZE = (240, 180)          # camera preview in the panel and on the calibration screen
PREVIEW_EVERY_MS = 66              # ~15 preview images per second (they cost CPU)
CHECK_DOTS = [(500, 500), (250, 250), (750, 250), (750, 750), (250, 750)]  # accuracy check, hub units
CHECK_SETTLE_MS = 1000
CHECK_MEASURE_MS = 700
HOWTO_MS = 9000                    # the "how to use" screen after calibration
RING_SIZE = 34
RING_OFFSET = 22       # the ring sits below-right of the cursor, so it never covers what you click
PAGE_PORT = 8000       # the web page (web/), served by this app
SOCKET_PORT = 8765     # the page's read-only feed (web/app.js APP_SOCKET_PORT)

COLORS = {
    'tracking': '#2f6fd6', 'fine': '#2f6fd6', 'dragging': '#e07b1a', 'scrolling': '#d0507a',
    'paused': '#8a94a3', 'no face': '#d64545', 'not calibrated': '#d64545', 'hands on mouse': '#8a94a3',
    'calibrating': '#2f6fd6', 'starting': '#8a94a3',
}
HOLD_COLORS = {'left': '#2e9e5b', 'right': '#8a4fd6', 'smile': '#2d7fb8', 'drop': '#e07b1a', 'scroll': '#d0507a',
               'pause': '#d99a1e'}
HOWTO = [  # (role, how, what) for the cheat sheet; roles match core.GestureActions.hold_state()
    ('left', 'Wink left eye', 'left click'),
    ('right', 'Wink right eye', 'right click'),
    ('smile', 'Smile, hold, relax', 'double click (open)'),
    ('drag', 'Smile, hold 1 s', 'grab; next smile drops'),
    ('scroll', 'Mouth open + tilt head', 'scroll'),
    ('pause', 'Eyebrows up, hold 1 s', 'pause / resume'),
]
# Calibration faces: (hub label, what to do, tag). Both winks train the hub's one "wink"; the left
# one also tells which eye-closure score is your left eye.
FACE_STEPS = [
    (0, 'Neutral face, look at the screen', ''),
    (1, 'Raise your eyebrows', ''),
    (2, 'Smile', ''),
    (3, 'Wink your LEFT eye (keep it closed)', 'left'),
    (3, 'Wink your RIGHT eye (keep it closed)', 'right'),
    (4, 'Open your mouth', ''),
]


def now_ms():
    return int(time.monotonic() * 1000)


# ======================================================================================
# Mouse: pynput, or a stand-in that only prints (--dry-run)
# ======================================================================================

class RealMouse:
    def __init__(self):
        from pynput.mouse import Button, Controller
        self.controller = Controller()
        self.buttons = {'left': Button.left, 'right': Button.right}

    @property
    def position(self):
        return self.controller.position

    @position.setter
    def position(self, where):
        self.controller.position = (int(round(where[0])), int(round(where[1])))

    def click(self, button='left', count=1):
        self.controller.click(self.buttons[button], count)

    def press(self, button='left'):
        self.controller.press(self.buttons[button])

    def release(self, button='left'):
        self.controller.release(self.buttons[button])

    def scroll(self, dx, dy):
        self.controller.scroll(dx, dy)


class DryMouse:
    def __init__(self):
        self.position = (0, 0)

    def _say(self, what):
        print(f'[dry run] {what} at {round(self.position[0])},{round(self.position[1])}')

    def click(self, button='left', count=1):
        self._say(f'{button} {"double " if count == 2 else ""}click')

    def press(self, button='left'):
        self._say(f'{button} button down')

    def release(self, button='left'):
        self._say(f'{button} button up')

    def scroll(self, dx, dy):
        self._say(f'scroll {dy:+d}')


class BleMouse:
    """The cursor through the hub's Bluetooth mouse (firmware BLE_MOUSE): nothing installed on
    the computer being controlled. Reports are relative, so this keeps its own idea of where the
    cursor is, starting from the top-left corner (it pushes the cursor there first)."""

    def __init__(self, hub):
        self.hub = hub
        self.buttons = 0
        self._position = (0.0, 0.0)
        self.home()

    def home(self):
        for _ in range(4):
            self.hub.post('MOUSE -2000 -2000 0 0')  # far past the corner: the cursor stops there
        self._position = (0.0, 0.0)

    @property
    def position(self):
        return self._position

    @position.setter
    def position(self, where):
        dx = int(round((where[0] - self._position[0]) * core.BLE_GAIN))
        dy = int(round((where[1] - self._position[1]) * core.BLE_GAIN))
        dx, dy = max(-2000, min(2000, dx)), max(-2000, min(2000, dy))
        if dx or dy:
            self.hub.post(f'MOUSE {dx} {dy} {self.buttons} 0')
            self._position = (self._position[0] + dx / core.BLE_GAIN, self._position[1] + dy / core.BLE_GAIN)

    def _bit(self, button):
        return 1 if button == 'left' else 2

    def click(self, button='left', count=1):
        for _ in range(count):
            self.hub.post(f'MOUSE 0 0 {self.buttons | self._bit(button)} 0')
            self.hub.post(f'MOUSE 0 0 {self.buttons} 0')

    def press(self, button='left'):
        self.buttons |= self._bit(button)
        self.hub.post(f'MOUSE 0 0 {self.buttons} 0')

    def release(self, button='left'):
        self.buttons &= ~self._bit(button)
        self.hub.post(f'MOUSE 0 0 {self.buttons} 0')

    def scroll(self, dx, dy):
        self.hub.post(f'MOUSE 0 0 {self.buttons} {max(-127, min(127, int(dy)))}')


def camera_permission_ok():
    """macOS: ask for camera access if nobody has been asked yet, and wait for the answer.
    Returns False only if access is denied (the caller explains where to turn it on)."""
    if sys.platform != 'darwin':
        return True
    try:
        import AVFoundation as AV
    except Exception:
        return True  # can't tell; opening the camera will show
    status = AV.AVCaptureDevice.authorizationStatusForMediaType_(AV.AVMediaTypeVideo)
    if status == 3:
        return True
    if status in (1, 2):
        return False
    print('macOS is asking for camera access: click "Allow" (camera frames stay on this laptop).')
    answer = threading.Event()
    result = {}

    def done(granted):
        result['granted'] = bool(granted)
        answer.set()
    AV.AVCaptureDevice.requestAccessForMediaType_completionHandler_(AV.AVMediaTypeVideo, done)
    answer.wait(120)
    return result.get('granted', False)


def accessibility_ok(prompt=False):
    """False if macOS will drop our clicks: without the Accessibility permission it still lets
    cursor moves through but silently ignores clicks and scrolling. prompt=True shows macOS's own
    'allow this app to control your computer' dialog."""
    if sys.platform != 'darwin':
        return True
    try:
        import HIServices  # comes with pynput on macOS (pyobjc)
        if prompt:
            return bool(HIServices.AXIsProcessTrustedWithOptions({HIServices.kAXTrustedCheckOptionPrompt: True}))
        return bool(HIServices.AXIsProcessTrusted())
    except Exception:
        return True  # can't tell


def host_app():
    """The app macOS asks permission for: the .app this terminal session runs in (Terminal, iTerm,
    Visual Studio Code...). Found by walking up the parent processes."""
    pid = os.getpid()
    for _ in range(15):
        try:
            out = subprocess.run(['ps', '-o', 'ppid=,comm=', '-p', str(pid)], capture_output=True,
                                 text=True, timeout=2).stdout.strip()
        except Exception:
            break
        if not out:
            break
        parent, _, command = out.partition(' ')
        command = command.strip()
        if '.app/' in command:
            return command.split('.app/')[0].rsplit('/', 1)[-1]
        pid = int(parent)
        if pid <= 1:
            break
    return 'your terminal app'


# ======================================================================================
# Dashboard: serves web/ and streams the hub's lines to the page (read-only)
# ======================================================================================

class Dashboard:
    """http://localhost:8000/?app shows the mesh map, the Raft rounds and this app's status.

    A tiny WebSocket server (RFC 6455, text frames out only) so no extra package is needed.
    Only listens on localhost.
    """

    GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'

    def __init__(self):
        self.clients = []
        self.lock = threading.Lock()
        self.ok = True
        try:
            handler = lambda *a, **k: _QuietHandler(*a, directory=os.path.join(REPO, 'web'), **k)  # noqa: E731
            self.http = http.server.ThreadingHTTPServer(('127.0.0.1', PAGE_PORT), handler)
            threading.Thread(target=self.http.serve_forever, daemon=True).start()
            self.listener = socket.create_server(('127.0.0.1', SOCKET_PORT))
            threading.Thread(target=self._accept, daemon=True).start()
        except OSError as error:
            self.ok = False
            print(f'dashboard off ({error}); is another copy running?')

    def _accept(self):
        while True:
            try:
                connection, _ = self.listener.accept()
            except OSError:
                return
            threading.Thread(target=self._handshake, args=(connection,), daemon=True).start()

    def _handshake(self, connection):
        try:
            request = connection.recv(4096).decode('latin-1')
            key = [line.split(':', 1)[1].strip() for line in request.split('\r\n')
                   if line.lower().startswith('sec-websocket-key:')]
            origin = [line.split(':', 1)[1].strip() for line in request.split('\r\n')
                      if line.lower().startswith('origin:')]
            # Only our own page may connect: any website could otherwise send commands to localhost.
            if not key or (origin and origin[0] not in self.ORIGINS):
                connection.close()
                return
            accept = base64.b64encode(hashlib.sha1((key[0] + self.GUID).encode()).digest()).decode()
            connection.sendall(('HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n'
                                f'Connection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n').encode())
            with self.lock:
                self.clients.append(connection)
            for line in self.hello_lines:
                self._send(connection, line)
            while True:
                text = self._receive(connection)
                if text is None:
                    break
                if self.on_command is not None:
                    self.on_command(text)
        except OSError:
            pass
        self._drop(connection)

    @staticmethod
    def _exactly(connection, count):
        data = b''
        while len(data) < count:
            chunk = connection.recv(count - len(data))
            if not chunk:
                raise OSError('closed')
            data += chunk
        return data

    def _receive(self, connection):
        """One text message from the page (frames from browsers are masked); None when it closes."""
        while True:
            first, second = self._exactly(connection, 2)
            opcode, length = first & 0x0F, second & 0x7F
            if length == 126:
                length = int.from_bytes(self._exactly(connection, 2), 'big')
            elif length == 127:
                length = int.from_bytes(self._exactly(connection, 8), 'big')
            if length > 4096:
                return None  # the page only sends short commands
            mask = self._exactly(connection, 4) if second & 0x80 else b'\0\0\0\0'
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(self._exactly(connection, length)))
            if opcode == 0x8:
                return None
            if opcode == 0x1:
                return payload.decode('utf-8', 'replace')
            # ping/pong/others: ignore

    hello_lines = []
    on_command = None  # called with each text message from the page (from the reading thread)
    ORIGINS = (f'http://localhost:{PAGE_PORT}', f'http://127.0.0.1:{PAGE_PORT}')

    def _send(self, connection, text):
        data = text.encode()
        if len(data) < 126:
            header = bytes([0x81, len(data)])
        elif len(data) < 65536:
            header = bytes([0x81, 126]) + len(data).to_bytes(2, 'big')
        else:
            header = bytes([0x81, 127]) + len(data).to_bytes(8, 'big')
        with self.lock:  # one message at a time per connection
            connection.sendall(header + data)

    @property
    def watching(self):
        return bool(self.clients)

    def _drop(self, connection):
        with self.lock:
            if connection in self.clients:
                self.clients.remove(connection)
        try:
            connection.close()
        except OSError:
            pass

    def send(self, line):
        with self.lock:
            clients = list(self.clients)
        for connection in clients:
            try:
                self._send(connection, line)
            except OSError:
                self._drop(connection)


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache')  # always the current page, never a stale copy
        super().end_headers()

    def do_GET(self):
        if self.path in ('/', '/?app'):  # with the desktop app running, its dashboard is the start page
            self.send_response(302)
            self.send_header('Location', '/dashboard.html')
            self.end_headers()
            return
        super().do_GET()


# ======================================================================================
# Choosing the camera
# ======================================================================================

def list_cameras():
    """[(OpenCV index, name, external)] without opening any camera.

    external = attached over USB (a display's camera, a webcam) or an iPhone. On macOS both an Apple
    display's camera and the laptop's report "built-in", so this uses the model ID: USB cameras
    report "UVC Camera ...". OpenCV numbers cameras sorted by their unique ID; the same sort is used
    here so the two lists line up (checked by name).
    """
    import cv2
    try:
        found = [(d.cam_idx, d.cam_name) for d in cv2.videoio_registry.enumerateDevices(cv2.CAP_AVFOUNDATION
                 if sys.platform == 'darwin' else cv2.CAP_ANY)]
    except Exception:
        found = []
    external = {}
    if sys.platform == 'darwin':
        try:
            import AVFoundation as AV
            devices = list(AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeVideo)) + \
                list(AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeMuxed))
            devices.sort(key=lambda d: str(d.uniqueID()))
            for index, device in enumerate(devices):
                model = str(device.modelID())
                kind = str(device.deviceType())
                external[index] = (str(device.localizedName()), model.startswith('UVC') or 'Continuity' in kind
                                   or 'iPhone' in model)
        except Exception:
            pass
    cameras = []
    for index, name in found:
        av_name, is_external = external.get(index, (name, None))
        if av_name != name or is_external is None:
            is_external = '(' in name or 'iphone' in name.lower()  # "(Display)", "(дисплей)", iPhone
        cameras.append((index, name, is_external))
    return cameras


def choose_camera(wanted):
    """(what to pass to cv2.VideoCapture, a name to print)."""
    if os.path.isfile(str(wanted)):
        return wanted, f'video file {wanted}'
    cameras = list_cameras()
    if str(wanted).isdigit():
        index = int(wanted)
        names = [name for i, name, _ in cameras if i == index]
        return index, f'{index}: {names[0] if names else "(unknown name)"}'
    if wanted == 'auto':
        own = [c for c in cameras if not c[2]]
        pick = own[0] if own else (cameras[0] if cameras else (0, 'camera 0', False))
        return pick[0], f'{pick[0]}: {pick[1]}' + ('' if own else ' (no built-in camera found)')
    matches = [c for c in cameras if str(wanted).lower() in c[1].lower()]
    if not matches:
        raise RuntimeError(f'No camera name contains "{wanted}". Cameras: ' +
                           ', '.join(f'{i}: {n}' for i, n, _ in cameras))
    return matches[0][0], f'{matches[0][0]}: {matches[0][1]}'


# ======================================================================================
# Camera + MediaPipe + hub, on a worker thread
# ======================================================================================

class Worker:
    """Reads the camera, computes the numbers, runs calibration or tracking.

    The UI thread only reads `ui` (a dict, replaced as a whole, so reading it needs no lock).
    """

    def __init__(self, hub, mouse, screen_size, args, calibrate, dashboard, user=0):
        self.hub = hub
        self.user = user
        self.hub_letter = '?'
        self.sticky = {}
        self.sim = bool(getattr(args, 'sim', False))
        self.shared = getattr(args, 'shared', 1000)
        self.feed_at = 0
        self.tracker = core.Tracker(hub, mouse, *screen_size, pointer_model=args.pointer)
        self.camera_index = args.camera
        self.dots = args.dots
        self.calibrate = calibrate      # list of 'pointer' / 'gestures' still to do
        self.dashboard = dashboard
        self.stop = threading.Event()
        self.error = None
        self.ui = {'mode': 'starting', 'status': 'starting'}
        self.frames = 0
        self.timing = []                # per frame: camera wait, MediaPipe, hub, total (ms)
        self.log_rows = [] if args.log else None
        self.raft = None
        self.preview = None             # latest camera image for the UI: (base64 PNG, face found)
        self.track = None               # forehead point in the mirrored camera image (relative pointing)
        self.preview_at = 0
        self.requests = []              # from the panel's buttons: 'pause', 'recalibrate'
        self.accuracy = None            # result of the last accuracy check
        self.clicks_blocked = None      # macOS app name while clicks are being dropped (no Accessibility)
        if dashboard is not None:
            dashboard.on_command = self._on_command

    def run(self):
        try:
            self._open()
            self._run_calibration()
            self._track()
        except Exception as error:  # shown by the UI thread, which then quits
            self.error = error
        finally:
            self.stop.set()
            if getattr(self, 'camera', None) is not None:
                self.camera.release()

    def _run_calibration(self):
        did = bool(self.calibrate)
        while self.calibrate and not self.stop.is_set():
            what = self.calibrate.pop(0)
            if what == 'pointer':
                self._calibrate_pointer()
                self._check_accuracy()
            else:
                self._calibrate_gestures()
        if did and not self.stop.is_set():
            self._show_howto()

    def _open(self):
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.cv2, self.mp = cv2, mp
        source, name = choose_camera(self.camera_index)
        print(f'camera: {name}')
        if not os.path.isfile(str(source)) and not camera_permission_ok():
            raise RuntimeError('Camera access is off for this terminal app. Turn it on in System Settings -> '
                               'Privacy & Security -> Camera, then quit and reopen the terminal.')
        self.camera = cv2.VideoCapture(source)
        if not self.camera.isOpened():
            raise RuntimeError('Camera did not open. On macOS: allow Camera for this terminal app, '
                               'and close other apps using the camera.')
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.camera.set(cv2.CAP_PROP_FPS, 30)
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=2,  # so we can pick the largest face
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True)
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self.last_timestamp = 0

    def next_frame(self):
        """(pointer features, gesture features, frame time ms, timing); features None if no face."""
        before = time.perf_counter()
        ok, image = self.camera.read()
        if not ok and self.frames == 0:
            # Just opened: some cameras give nothing for a moment. Only a video file ends for real.
            deadline = time.monotonic() + (0 if os.path.isfile(str(self.camera_index)) else CAMERA_WARMUP_S)
            while not ok and time.monotonic() < deadline and not self.stop.is_set():
                time.sleep(0.1)
                ok, image = self.camera.read()
        read = time.perf_counter()
        taken = now_ms()
        if not ok:
            if os.path.isfile(str(self.camera_index)):
                raise RuntimeError('The video file ended.')
            raise RuntimeError('The camera gives no frames. Check System Settings -> Privacy & Security -> Camera '
                               'for this terminal app, and close other apps using the camera.')
        rgb = self.cv2.cvtColor(image, self.cv2.COLOR_BGR2RGB)
        timestamp = max(taken, self.last_timestamp + 1)  # MediaPipe needs increasing timestamps
        self.last_timestamp = timestamp
        result = self.landmarker.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb),
                                                  timestamp)
        self.frames += 1
        pointer, gesture = None, None
        self.track = None
        face = core.largest_face(result.face_landmarks)
        if face >= 0 and result.face_blendshapes and result.facial_transformation_matrixes:
            spot = result.face_landmarks[face][core.RELATIVE_LANDMARK]
            height, width = image.shape[:2]
            self.track = ((1 - spot.x) * width, spot.y * height)  # mirrored: head right = cursor right
            scores = {c.category_name: c.score for c in result.face_blendshapes[face]}
            matrix = [list(row) for row in result.facial_transformation_matrixes[face]]
            height, width = image.shape[:2]
            pointer = core.pointer_features(result.face_landmarks[face], width, height, matrix, scores)
            gesture = core.blend_features(scores) if pointer is not None else None
        timing = {'camera_wait_ms': (read - before) * 1000, 'mediapipe_ms': (time.perf_counter() - read) * 1000,
                  'read_done': read}
        if taken - self.preview_at >= PREVIEW_EVERY_MS:
            self.preview_at = taken
            self._make_preview(image, result.face_landmarks[face] if face >= 0 else None, pointer is not None)
            if self.dashboard is not None and self.dashboard.watching and taken - self.feed_at >= 200:
                self.feed_at = taken  # ~5 images a second to the page
                self._app(f'PREVIEW {self.preview[0]}')
        return pointer, gesture, taken, timing

    # --- the page (dashboard) ------------------------------------------------------------

    STICKY = ('READY', 'ACCURACY', 'COUNTS', 'SETTINGS', 'BLOCKED')  # repeated to a page that connects later (or reloads)

    def _app(self, line):
        if line.split(' ', 1)[0] in self.STICKY:
            self.sticky[line.split(' ', 1)[0]] = '0 APP ' + line
            self._update_hello()
        if self.dashboard is not None:
            self.dashboard.send('0 APP ' + line)

    def _update_hello(self):
        Dashboard.hello_lines = [f'0 APP HUB {self.hub_letter} {1 if self.sim else 0} {core.user_name(self.user)}'] + \
            [self.sticky[k] for k in self.STICKY if k in self.sticky]

    def _log(self, text):
        """A plain sentence for the terminal and the page's timeline."""
        print(text)
        self._app('LOG ' + text)

    def _hello(self):
        self._update_hello()
        if self.dashboard is not None:
            self.dashboard.send(Dashboard.hello_lines[0])

    def _on_command(self, text):
        """From the page's buttons (reading thread): only queue known commands; the worker runs them."""
        words = text.strip().split()
        known = {'pause': 1, 'recalibrate': 2, 'gestures': 1, 'newuser': 1, 'delete': 1, 'pointer': 2, 'isolate': 3,
                 'set': 3}
        if words and words[0] in known and len(words) == known[words[0]]:
            self.requests.append(' '.join(words))

    def _make_preview(self, image, points, found):
        """A small mirrored image (like a mirror, so moving left moves left) with the nose marked:
        the cursor follows where the nose points."""
        cv2 = self.cv2
        small = cv2.flip(cv2.resize(image, PREVIEW_SIZE, interpolation=cv2.INTER_AREA), 1)
        w, h = PREVIEW_SIZE
        if points is not None:
            at = lambda i: (int((1 - points[i].x) * w), int(points[i].y * h))  # noqa: E731 (mirrored)
            for i in range(0, 468, 6):
                cv2.circle(small, at(i), 1, (200, 200, 200), -1)
            for i in (core.RIGHT_IRIS, core.LEFT_IRIS):
                cv2.circle(small, at(i), 3, (90, 200, 60), -1, cv2.LINE_AA)
            cv2.circle(small, at(core.NOSE_TIP), 6, (234, 91, 47), -1, cv2.LINE_AA)
            cv2.circle(small, at(core.NOSE_TIP), 6, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(small, 'No face', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 230), 2, cv2.LINE_AA)
        ok, png = cv2.imencode('.png', small, [cv2.IMWRITE_PNG_COMPRESSION, 1])  # fast over small
        if ok:
            self.preview = (base64.b64encode(png.tobytes()).decode('ascii'), found)

    # --- calibration -----------------------------------------------------------------

    def _record(self, session, steps, make_line):
        """steps: (ui dict, value, settle ms, record ms). Settle, then record frames into the hub
        session. A step that got almost no frames with a face (looked away) is repeated."""
        added = 0
        steps = list(steps)
        total = len(steps)
        tries = 0
        while steps and not self.stop.is_set():
            ui, value, settle_ms, record_ms = steps[0]
            step = total - len(steps) + 1
            added_before = added
            start = now_ms()
            while not self.stop.is_set():
                pointer, gesture, taken, _ = self.next_frame()
                self._forward_events()
                elapsed = taken - start
                if elapsed >= settle_ms + record_ms:
                    break
                recording = elapsed >= settle_ms
                progress = (elapsed - settle_ms) / record_ms if recording else elapsed / settle_ms
                self.ui = dict(ui, mode='calibrating', recording=recording, progress=progress,
                               face=pointer is not None, status='calibrating')
                if taken - self.feed_at < 20:  # just sent a preview: send progress with it
                    self._app(f'CAL {ui["kind"]} {step} {total} {round(100 * progress)} {1 if recording else 0}')
                if recording and pointer is not None:
                    self.hub.request(make_line(session, value, pointer, gesture))
                    added += 1
            tries += 1
            if added - added_before >= MIN_STEP_SAMPLES or tries >= 3:
                steps.pop(0)
                tries = 0
        self.hub.request(f'CLOSE {session}')
        return added

    def _calibrate_pointer(self):
        started = time.monotonic()
        self._log(f'{core.user_name(self.user)} is calibrating the pointer with {self.dots} dots')
        session = self.hub.request('SESSION gaze')[0]
        steps = [({'kind': 'dot', 'target': target, 'text': 'Turn your head so your NOSE points at the dot',
                   'sub': 'Look at the dot too. Hold still while it is green.'}, target,
                  core.DOT_SETTLE_MS, core.DOT_RECORD_MS) for target in core.dot_targets(self.dots)]
        added = self._record(session, steps,
                             lambda s, t, p, g: f'ADD {s} {t[0]} {t[1]} ' + ' '.join(map(str, p)))
        seconds = time.monotonic() - started
        own, others = 0, 0
        try:
            reply = self.hub.request('PREDICT gaze ' + ' '.join(['0'] * 12))
            own, others = int(reply[4]), int(reply[5])
        except core.HubError:
            pass
        self._log(f'pointer ready in {seconds:.0f} s: {added} samples at {len(steps)} dots'
                  f'{f", plus {others} shared by other users" if others else ""}')
        self._app(f'READY {seconds:.1f} {len(steps)} {own} {others}')
        try:
            self.hub.request('ROUND')  # the MLP's training rounds start now, not at the next heartbeat
        except core.HubError:
            pass

    def _calibrate_gestures(self):
        session = self.hub.request('SESSION gest_blend')[0]
        steps = [({'kind': 'face', 'text': text, 'label': label}, (label, tag),
                  core.GESTURE_SETTLE_MS, core.GESTURE_RECORD_MS) for label, text, tag in FACE_STEPS]
        left_wink = []  # (score 10, score 11) while winking the left eye

        def line(s, value, p, g):
            if value[1] == 'left':
                left_wink.append((g[10], g[11]))
            return f'ADD {s} {value[0]} ' + ' '.join(map(str, g))
        added = self._record(session, steps, line)
        if left_wink:
            core.WINK_SWAP = sum(b for a, b in left_wink) > sum(a for a, b in left_wink)
            print(f'left eye = face score {"eyeBlinkRight" if core.WINK_SWAP else "eyeBlinkLeft"} for this camera')
        print(f'gesture calibration: {added} samples')

    def _check_accuracy(self):
        """Five new dots: how far is the pointer from where you point? (ridge model, shown, not stored)"""
        width, height = self.tracker.width, self.tracker.height
        errors, personal_errors = [], []
        for target in CHECK_DOTS:
            start = now_ms()
            guesses, personal = [], []
            while not self.stop.is_set():
                pointer, gesture, taken, _ = self.next_frame()
                elapsed = taken - start
                if elapsed >= CHECK_SETTLE_MS + CHECK_MEASURE_MS:
                    break
                guess = None
                if pointer is not None:
                    numbers = ' '.join(map(str, pointer))
                    try:
                        reply = self.hub.request('PREDICT gaze ' + numbers)
                        guess = (min(max(int(reply[1]), 0), 1000), min(max(int(reply[2]), 0), 1000))
                    except core.HubError:
                        pass
                    if elapsed >= CHECK_SETTLE_MS:
                        # The same face with only your own calibration (shared weight 0), for comparison.
                        try:
                            self.hub.request('LAMBDA 0')
                            reply = self.hub.request('PREDICT gaze ' + numbers)
                            personal.append((min(max(int(reply[1]), 0), 1000), min(max(int(reply[2]), 0), 1000)))
                        except core.HubError:
                            pass
                        finally:
                            self.hub.request(f'LAMBDA {self.shared}')
                if guess is not None and elapsed >= CHECK_SETTLE_MS:
                    guesses.append(guess)
                self.ui = {'mode': 'calibrating', 'kind': 'check', 'target': target, 'guess': guess,
                           'text': 'Accuracy check: point your nose at the dot',
                           'sub': 'The cross shows where the cursor would be. Nothing is saved.',
                           'recording': elapsed >= CHECK_SETTLE_MS, 'face': pointer is not None,
                           'progress': min(1.0, elapsed / (CHECK_SETTLE_MS + CHECK_MEASURE_MS)), 'status': 'calibrating'}
            for found, into in ((guesses, errors), (personal, personal_errors)):
                if found:
                    gx = sum(g[0] for g in found) / len(found) / 1000 * width
                    gy = sum(g[1] for g in found) / len(found) / 1000 * height
                    into.append(math.hypot(gx - target[0] / 1000 * width, gy - target[1] / 1000 * height))
        if errors:
            typical = sorted(errors)[len(errors) // 2]
            self.accuracy = (typical, max(errors))
            percent = typical / width * 100
            verdict = ('good: big buttons and links are easy' if percent < 4 else
                       'OK: use fine mode (hold still) for small targets' if percent < 8 else
                       'rough: recalibrate sitting the way you will use it, turning your head more')
            personal_typical = sorted(personal_errors)[len(personal_errors) // 2] if personal_errors else -1
            print(f'accuracy check: typical error {typical:.0f} px ({percent:.1f}% of the screen width), '
                  f'worst {max(errors):.0f} px - {verdict}')
            if personal_typical >= 0:
                self._log(f'accuracy: {typical:.0f} px with shared calibration, {personal_typical:.0f} px with '
                          f'{core.user_name(self.user)}\'s own samples only')
            self._app(f'ACCURACY {typical:.0f} {percent:.1f} {personal_typical:.0f} '
                      f'{personal_typical / width * 100 if personal_typical >= 0 else -1:.1f}')
            self._hold_screen({'kind': 'result', 'text': f'Typical error: {typical:.0f} px ({percent:.1f}% of the screen)',
                               'sub': verdict}, 3500)

    def _show_howto(self):
        self._hold_screen({'kind': 'howto', 'text': 'How to use it'}, HOWTO_MS)

    def _hold_screen(self, ui, duration_ms):
        start = now_ms()
        while not self.stop.is_set() and now_ms() - start < duration_ms:
            pointer, _, _, _ = self.next_frame()
            self.ui = dict(ui, mode='calibrating', face=pointer is not None, status='calibrating',
                           left=(duration_ms - (now_ms() - start)) / 1000)

    def _handle_requests(self):
        while self.requests:
            words = self.requests.pop(0).split()
            command = words[0]
            if command == 'pause':
                actions = self.tracker.actions
                actions.paused = not actions.paused
                for action in (actions.release_all() if actions.paused else []):
                    self.tracker._do(action, now_ms())
                self._log('paused' if actions.paused else 'resumed')
            elif command == 'recalibrate':
                if len(words) > 1 and words[1] in ('3', '5', '9'):
                    self.dots = int(words[1])
                self.calibrate = ['pointer']
                self._run_calibration()
            elif command == 'gestures':
                self.calibrate = ['gestures']
                self._run_calibration()
            elif command == 'newuser':
                self.user = int(self.hub.request('NEW_USER')[0])
                self.hub.request(f'LAMBDA {self.shared}')
                self.sticky.clear()  # the numbers were about the previous person
                self._hello()
                self._log(f'new user {core.user_name(self.user)}: no calibration of their own yet; '
                          'the hubs already have everyone else\'s')
            elif command == 'delete':
                removed, counter = self.hub.request(f'DELETE_USER {self.user}')
                self._log(f'deleted {core.user_name(self.user)}\'s data: {removed} calibration slots here; '
                          'the deletion spreads to every hub, and the pointer network retrains without them')
            elif command == 'pointer' and words[1] in ('relative', 'ridge', 'mlp', 'auto'):
                self.tracker.pointer_model = words[1]
                self.tracker.cursor = None
                self.tracker.relative_previous = None
                self._log({'relative': 'pointer: relative (head movement moves the cursor)',
                           'ridge': 'pointer: absolute, from shared calibration sums (CRDT)',
                           'mlp': 'pointer: absolute, from the network the hubs voted on (Raft)',
                           'auto': 'pointer: absolute, the voted network when ready, else shared sums'}[words[1]])
            elif command == 'set':
                self._set(words[1], words[2])
            elif command == 'isolate' and self.sim:
                letter, on = words[1].upper()[:1], words[2] == '1'
                self.hub.post(f'SIM ISOLATE {letter} {1 if on else 0}')
                self._log(f'simulation: hub {letter} {"cut off from the others" if on else "back in range"}')

    SETTINGS = {  # name on the page -> (settings.py name, lowest, highest)
        'speed': ('RELATIVE_SPEED', 2, 40),
        'smoothing': ('RELATIVE_SMOOTHING', 0.2, 5),
        'hold': ('CLICK_HOLD_MS', 150, 1000),
    }

    def _set(self, name, text):
        try:
            value = float(text)
        except ValueError:
            return
        if name == 'shared':  # weight of other people's calibration, x1000, on the hub
            self.shared = int(max(0, min(2000, value)))
            self.hub.request(f'LAMBDA {self.shared}')
        elif name in self.SETTINGS:
            key, low, high = self.SETTINGS[name]
            value = max(low, min(high, value))
            setattr(core, key, int(value) if key.endswith('_MS') else value)
        else:
            return
        self._send_settings()

    def _send_settings(self):
        self._app(f'SETTINGS {core.RELATIVE_SPEED:g} {core.RELATIVE_SMOOTHING:g} {core.CLICK_HOLD_MS} {self.shared}')

    # --- tracking ----------------------------------------------------------------------

    def _forward_events(self):
        """Hub lines with id 0 (mesh, peers, Raft) go to the page; Raft changes are printed."""
        while True:
            try:
                line = self.hub.events.get_nowait()
            except Exception:
                return
            if self.dashboard is not None:
                self.dashboard.send('0 ' + line)
            fields = line.split()
            if fields[:2] == ['EVENT', 'RAFT'] and len(fields) >= 20:
                summary = (fields[4], fields[9], fields[10], fields[11])  # leader, model round, samples, ready
                if summary != self.raft:
                    self.raft = summary
                    error = int(fields[13])
                    print(f'pointer MLP: leader {fields[4]}, model of round {fields[9]} ({fields[10]} samples)'
                          f'{", error " + format(error / 10, ".1f") + "% of screen here" if error >= 0 else ""}'
                          f'{"" if fields[11] == "1" else " - not ready"}')

    def _track(self):
        last_status, logged, last_feed, last_counts, last_permission = None, 0, 0, 0, 0
        while not self.stop.is_set():
            if not self.hub.connected:
                raise RuntimeError('The hub disconnected (USB cable, or the board restarted).')
            self._handle_requests()
            pointer, gesture, taken, timing = self.next_frame()
            tracker = self.tracker
            tracker.frame(pointer, gesture, taken, self.track)
            total = (time.perf_counter() - timing['read_done']) * 1000
            row = (taken, round(timing['camera_wait_ms'], 2), round(timing['mediapipe_ms'], 2),
                   round(tracker.hub_ms, 2) if pointer is not None else 0, round(total, 2), tracker.status,
                   tracker.pointer_used)
            self.timing.append(row)
            self.timing = self.timing[-600:]
            if self.log_rows is not None:
                self.log_rows.append(row)
            t = now_ms()
            self.ui = {'mode': 'tracking', 'status': tracker.status, 'hold': tracker.actions.hold_state(t),
                       'gesture': tracker.gesture, 'dragging': tracker.actions.dragging}
            self._forward_events()
            if self.dashboard is not None and t - last_feed >= 200:
                last_feed = t
                label, probability = tracker.gesture if tracker.gesture else (-1, 0)
                x, y = tracker.cursor if tracker.cursor else (-1, -1)
                hold = self.ui['hold']
                self._app(f'STATUS {tracker.status.replace(" ", "_")} {label} {probability // 10} '
                          f'{round(x)} {round(y)} {tracker.pointer_used} {round(total)} '
                          f'{hold[0] if hold else "-"} {round(100 * hold[1]) if hold else 0} '
                          f'{1 if tracker.actions.paused else 0} {tracker.pointer_model}')
                if t - last_counts >= 2000:
                    last_counts = t
                    try:
                        counts = [int(v) for v in self.hub.request('COUNTS gest_blend')[1:]]
                        classes = len(core.GESTURES)
                        self._app(f'COUNTS {tracker.ridge_counts[0]} {tracker.ridge_counts[1]} '
                                  f'{sum(counts[:classes])} {sum(counts[classes:])}')
                    except core.HubError:
                        pass
            if tracker.status != last_status:
                print('status:', tracker.status)
                last_status = tracker.status
            for when, action, x, y in tracker.log[logged:]:
                blocked = self.clicks_blocked and action in ('click', 'double_click', 'right_click', 'drag_start')
                print(f'{action.replace("_", " ")} at {x},{y}' +
                      (f'  <- macOS blocks it: allow Accessibility for {self.clicks_blocked}' if blocked else ''))
            logged = len(tracker.log)
            if self.clicks_blocked and t - last_permission >= 3000:
                last_permission = t
                if accessibility_ok():
                    self.clicks_blocked = None
                    self._app('BLOCKED -')
                    self._log('macOS now allows clicks')


# ======================================================================================
# UI: the ring next to the cursor, and the calibration screen (Tk must run on the main thread)
# ======================================================================================

class Ui:
    """The ring next to the cursor, the calibration screen, and a small control panel."""

    def __init__(self, worker, mouse, root):
        import tkinter as tk
        self.tk = tk
        self.worker = worker
        self.mouse = mouse
        self.root = root
        self.images = {}  # PhotoImages must stay referenced while shown
        root.title('meshsync')
        root.overrideredirect(True)
        root.attributes('-topmost', True)
        background = 'white'
        if sys.platform == 'darwin':
            try:
                root.attributes('-transparent', True)
                background = 'systemTransparent'
            except tk.TclError:
                pass
        root.configure(bg=background)
        self.ring = tk.Canvas(root, width=RING_SIZE, height=RING_SIZE, bg=background, highlightthickness=0)
        self.ring.pack()
        root.geometry(f'{RING_SIZE}x{RING_SIZE}+0+0')

        width, height = root.winfo_screenwidth(), root.winfo_screenheight()
        self.size = (width, height)
        self.calibration = tk.Toplevel(root)
        self.calibration.withdraw()
        self.calibration.overrideredirect(True)
        self.calibration.attributes('-topmost', True)
        self.calibration.geometry(f'{width}x{height}+0+0')
        self.screen = tk.Canvas(self.calibration, width=width, height=height, bg='#f4f6f8', highlightthickness=0)
        self.screen.pack()
        self._build_panel()
        root.after(30, self.update)

    # --- control panel -----------------------------------------------------------------

    def _build_panel(self):
        tk = self.tk
        panel = self.panel = tk.Toplevel(self.root)
        panel.title('meshsync')
        panel.attributes('-topmost', True)
        panel.configure(bg='#f4f6f8')
        panel.resizable(False, False)
        panel.protocol('WM_DELETE_WINDOW', self.worker.stop.set)  # closing the panel quits
        panel.geometry(f'+{self.size[0] - PREVIEW_SIZE[0] - 40}+40')
        # A blank image of the right size: without one, Tk sizes a Label in text units (a huge box).
        self.images['blank'] = tk.PhotoImage(width=PREVIEW_SIZE[0], height=PREVIEW_SIZE[1])
        self.preview_label = tk.Label(panel, bg='#15222c', image=self.images['blank'], borderwidth=0)
        self.preview_label.pack(padx=10, pady=(10, 6))
        self.status_label = tk.Label(panel, text='Starting', font=('Helvetica', 15, 'bold'), bg='#f4f6f8',
                                     fg='#15222c', wraplength=PREVIEW_SIZE[0], justify='left', anchor='w')
        self.status_label.pack(fill='x', padx=10)
        self.face_label = tk.Label(panel, text='', font=('Helvetica', 12), bg='#f4f6f8', fg='#5d6c78', anchor='w')
        self.face_label.pack(fill='x', padx=10)
        self.sheet = tk.Canvas(panel, width=PREVIEW_SIZE[0], height=len(HOWTO) * 34 + 4, bg='#f4f6f8',
                               highlightthickness=0)
        self.sheet.pack(padx=10, pady=6)
        row = tk.Frame(panel, bg='#f4f6f8')
        row.pack(fill='x', padx=10, pady=(0, 10))
        tk.Button(row, text='Pause', command=lambda: self.worker.requests.append('pause')).pack(side='left')
        tk.Button(row, text='Recalibrate', command=lambda: self.worker.requests.append('recalibrate')).pack(side='left')
        tk.Button(row, text='Quit', command=self.worker.stop.set).pack(side='right')

    def _status_text(self, status):
        return {
            'tracking': ('Following your head', '#2f6fd6'),
            'fine': ('Fine mode: slow, for small targets', '#2f6fd6'),
            'dragging': ('Dragging: smile again to drop', '#e07b1a'),
            'scrolling': ('Scrolling: tilt your head', '#d0507a'),
            'paused': ('Paused: eyebrows up 1 s to resume', '#8a94a3'),
            'no face': ('No face: look at the camera', '#d64545'),
            'not calibrated': ('Not calibrated: press Recalibrate', '#d64545'),
            'hands on mouse': ('You are using the mouse', '#8a94a3'),
            'starting': ('Starting', '#8a94a3'),
        }.get(status, (status, '#d64545'))

    def draw_panel(self, ui):
        self._show_preview(self.preview_label, 'panel')
        text, color = self._status_text(ui.get('status', 'starting'))
        if self.worker.clicks_blocked:
            text, color = (f'Clicks are blocked by macOS. Allow {self.worker.clicks_blocked} in System Settings > '
                           'Privacy & Security > Accessibility, then quit and reopen it.', '#d64545')
        self.status_label.configure(text=text, fg=color)
        gesture = ui.get('gesture')
        self.face_label.configure(text=f'Face: {core.FACE_NAMES[gesture[0]]} {gesture[1] // 10}%' if gesture else 'Face: -')
        hold = ui.get('hold')
        c = self.sheet
        c.delete('all')
        for i, (role, how, what) in enumerate(HOWTO):
            y = 4 + i * 34
            active = None
            if hold is not None:
                kind, fraction = hold
                if kind == role or (role == 'drag' and kind == 'smile' and fraction * core.DRAG_HOLD_MS >= core.CLICK_HOLD_MS):
                    active = fraction
                if role == 'drag' and kind == 'drop':
                    active = fraction
            if role == 'drag' and ui.get('dragging'):
                active = 1.0
            color = HOLD_COLORS.get(role if role != 'drag' else 'drop', '#2f6fd6')
            c.create_rectangle(0, y, PREVIEW_SIZE[0], y + 30, fill='#ffffff', outline='#dde2e8')
            if active is not None:
                c.create_rectangle(0, y, PREVIEW_SIZE[0] * min(1.0, active), y + 30, fill=color, outline='')
            c.create_text(8, y + 9, text=how, anchor='w', font=('Helvetica', 11, 'bold'), fill='#15222c')
            c.create_text(8, y + 22, text=what, anchor='w', font=('Helvetica', 10), fill='#5d6c78')

    def _show_preview(self, widget_or_canvas, key, canvas_at=None):
        preview = self.worker.preview
        if preview is None:
            return
        data, _ = preview
        if self.images.get(key + '_data') is data:
            return
        image = self.tk.PhotoImage(data=data)
        self.images[key] = image
        self.images[key + '_data'] = data
        if canvas_at is None:
            widget_or_canvas.configure(image=image, width=PREVIEW_SIZE[0], height=PREVIEW_SIZE[1])

    # --- main loop ---------------------------------------------------------------------

    def update(self):
        if self.worker.stop.is_set():
            self.root.quit()
            return
        ui = self.worker.ui
        if ui.get('mode') == 'calibrating':
            self.panel.withdraw()  # it would cover dots in the corner
            self.draw_calibration(ui)
        else:
            self.calibration.withdraw()
            if self.panel.state() == 'withdrawn':
                self.panel.deiconify()
            self.draw_ring(ui)
            self.draw_panel(ui)
        self.root.after(30, self.update)

    def draw_ring(self, ui):
        c, s = self.ring, RING_SIZE
        c.delete('all')
        status = ui.get('status', 'starting')
        color = COLORS.get(status, '#8a94a3')
        c.create_oval(4, 4, s - 4, s - 4, outline=color, width=1 if status == 'fine' else 2)
        hold = ui.get('hold')
        if hold is not None:
            what, fraction = hold
            c.create_arc(4, 4, s - 4, s - 4, start=90, extent=-359.9 * fraction, style='arc',
                         outline=HOLD_COLORS.get(what, color), width=5)
            if what == 'smile':  # tick where the click point is; past it, letting go double-clicks
                angle = 90 - 360 * core.CLICK_HOLD_MS / core.DRAG_HOLD_MS
                r = s / 2 - 4
                cx = s / 2 + r * math.cos(math.radians(angle))
                cy = s / 2 - r * math.sin(math.radians(angle))
                c.create_oval(cx - 2, cy - 2, cx + 2, cy + 2, fill='#1d2733', outline='')
        if status == 'paused':
            c.create_line(13, 11, 13, s - 11, fill=color, width=3)
            c.create_line(s - 13, 11, s - 13, s - 11, fill=color, width=3)
        elif status in ('no face', 'not calibrated') or status.startswith('hub error'):
            c.create_line(11, 11, s - 11, s - 11, fill=color, width=2)
        elif status == 'dragging':
            c.create_oval(s / 2 - 5, s / 2 - 5, s / 2 + 5, s / 2 + 5, fill=color, outline='')
        x, y = self.mouse.position
        self.root.geometry(f'+{int(x) + RING_OFFSET}+{int(y) + RING_OFFSET}')

    # --- calibration screen ------------------------------------------------------------

    def draw_calibration(self, ui):
        self.calibration.deiconify()
        c = self.screen
        width, height = self.size
        c.delete('all')
        kind = ui.get('kind')
        if kind == 'howto':
            self._draw_howto(ui)
            return
        # Dots sit at 10%, 50% and 90% of the screen: text and camera go in the gap between rows.
        title_y = height * 0.18 if kind in ('face', 'result') else height * 0.2
        c.create_text(width / 2, title_y, text=ui.get('text', ''), font=('Helvetica', 28, 'bold'), fill='#1d2733')
        sub = ui.get('sub', '')
        if not ui.get('face'):
            sub = 'No face seen: look at the camera'
        if sub:
            c.create_text(width / 2, title_y + 40, text=sub, font=('Helvetica', 18),
                          fill='#d64545' if not ui.get('face') else '#5b6675')
        progress = max(0.0, min(1.0, ui.get('progress', 0)))
        # Camera preview: big for faces, small and out of the way for dots.
        self._show_preview(None, 'calibration', canvas_at=True)
        image = self.images.get('calibration')
        if image is not None:
            if kind in ('face', 'result'):
                big = image.zoom(2, 2)
                self.images['calibration_big'] = big
                c.create_image(width / 2, height * 0.55, image=big)
            else:
                small = image.subsample(2, 2)  # half size: it must not touch the middle dot
                self.images['calibration_small'] = small
                c.create_image(width / 2, height * 0.2 + 70 + PREVIEW_SIZE[1] / 4, image=small)
        if kind in ('dot', 'check'):
            x = ui['target'][0] / 1000 * (width - 1)
            y = ui['target'][1] / 1000 * (height - 1)
            radius = 18 if ui.get('recording') else 18 + 30 * (1 - progress)  # shrinks onto the spot
            color = '#2e9e5b' if ui.get('recording') else '#2f6fd6'
            c.create_oval(x - radius, y - radius, x + radius, y + radius, outline=color, width=3)
            c.create_oval(x - 5, y - 5, x + 5, y + 5, fill=color, outline='')
            guess = ui.get('guess')
            if kind == 'check' and guess is not None:
                gx, gy = guess[0] / 1000 * (width - 1), guess[1] / 1000 * (height - 1)
                c.create_line(gx - 14, gy, gx + 14, gy, fill='#d0507a', width=3)
                c.create_line(gx, gy - 14, gx, gy + 14, fill='#d0507a', width=3)
        elif kind == 'face':
            label = 'Recording: hold it' if ui.get('recording') else 'Get ready'
            c.create_text(width / 2, height * 0.18 + 80, text=label, font=('Helvetica', 20, 'bold'),
                          fill='#2e9e5b' if ui.get('recording') else '#5b6675')
        if kind != 'result':
            bar = 360
            c.create_rectangle(width / 2 - bar / 2, height - 80, width / 2 + bar / 2, height - 72, outline='',
                               fill='#dde2e8')
            c.create_rectangle(width / 2 - bar / 2, height - 80, width / 2 - bar / 2 + bar * progress, height - 72,
                               outline='', fill='#2e9e5b' if ui.get('recording') else '#2f6fd6')

    def _draw_howto(self, ui):
        c = self.screen
        width, height = self.size
        c.create_text(width / 2, height * 0.14, text='How to use it', font=('Helvetica', 34, 'bold'), fill='#1d2733')
        c.create_text(width / 2, height * 0.14 + 46, text='Turn your head to move the cursor. Faces do the clicking:',
                      font=('Helvetica', 18), fill='#5b6675')
        top = height * 0.14 + 100
        for i, (role, how, what) in enumerate(HOWTO):
            y = top + i * 64
            color = HOLD_COLORS.get(role if role != 'drag' else 'drop', '#2f6fd6')
            c.create_rectangle(width / 2 - 330, y, width / 2 + 330, y + 52, fill='#ffffff', outline='#dde2e8')
            c.create_rectangle(width / 2 - 330, y, width / 2 - 322, y + 52, fill=color, outline='')
            c.create_text(width / 2 - 300, y + 26, text=how, anchor='w', font=('Helvetica', 20, 'bold'), fill='#15222c')
            c.create_text(width / 2 + 300, y + 26, text=what, anchor='e', font=('Helvetica', 18), fill='#5d6c78')
        y = top + len(HOWTO) * 64 + 20
        c.create_text(width / 2, y, text='The ring next to the cursor fills up before anything happens. '
                      'Hold still for fine mode on small targets.', font=('Helvetica', 16), fill='#5b6675')
        c.create_text(width / 2, y + 30, text='The meshsync panel (top right) shows your camera, the face it sees, '
                      'and Pause / Recalibrate.', font=('Helvetica', 16), fill='#5b6675')
        c.create_text(width / 2, height - 70, text=f'Starting in {max(0, int(ui.get("left", 0)) + 1)} s',
                      font=('Helvetica', 18, 'bold'), fill='#2f6fd6')


def set_app_identity(root=None):
    """macOS: call once before Tk starts (name in the menu bar) and once after (Dock icon)."""
    if sys.platform != 'darwin':
        if root is not None and os.path.exists(ICON):
            import tkinter as tk
            root._icon = tk.PhotoImage(file=ICON)
            root.iconphoto(True, root._icon)
        return
    try:
        if root is None:
            from Foundation import NSBundle
            info = NSBundle.mainBundle().infoDictionary()
            info['CFBundleName'] = 'meshsync'
        elif os.path.exists(ICON):
            from AppKit import NSApplication, NSImage
            NSApplication.sharedApplication().setApplicationIconImage_(NSImage.alloc().initWithContentsOfFile_(ICON))
    except Exception:
        pass  # only cosmetic


# ======================================================================================

def connect(args):
    if args.sim:
        if not os.path.exists(SIM_PROGRAM):
            sys.exit('No simulator build. Run: pio run -e native')
        transport = core.SimTransport(SIM_PROGRAM)
    else:
        transport = core.SerialTransport(args.port)
    hub = core.Hub(transport)
    try:
        hello = hub.request('HELLO 1', timeout=3.0)
    except core.HubError:
        # The board may have restarted when the port opened: wait for its BOOT line, then retry.
        time.sleep(2.0)
        hello = hub.request('HELLO 1', timeout=3.0)
    if int(hello[1]) != HUB_PROTOCOL:
        sys.exit(f'Hub {hello[0]} speaks protocol {hello[1]}; this app needs {HUB_PROTOCOL}. '
                 'Reflash the board with the current firmware (all boards: the formats changed).')
    print(f'hub {hello[0]} (protocol {hello[1]}){" simulated" if args.sim else ""}')
    if args.user:
        user = core.parse_user(args.user)
        hub.request(f'USER {user}')
    else:
        user = int(hub.request('NEW_USER')[0])
    print(f'user {core.user_name(user)} (remember it to come back: --user {core.user_name(user)})')
    hub.request(f'LAMBDA {args.shared}')
    Dashboard.hello_lines = [f'0 APP HUB {hello[0]}']
    return hub, user


def missing_calibration(hub, absolute=True):
    """What this hub can't do yet for this user (counting everyone's shared calibration)."""
    missing = []
    try:
        if not absolute:
            raise core.HubError('SKIP')  # relative pointing needs no pointer calibration
        hub.request('PREDICT gaze ' + ' '.join(['0'] * 12))  # any valid numbers: is there a model?
    except core.HubError as error:
        if error.code == 'SKIP':
            pass
        elif error.code != 'NOT_READY':
            raise
        else:
            missing.append('pointer')
    counts = [int(v) for v in hub.request('COUNTS gest_blend')[1:]]
    classes = len(core.GESTURES)
    if any(counts[c] + counts[classes + c] == 0 for c in range(classes)):
        missing.append('gestures')
    return missing


def save_log(rows):
    os.makedirs(os.path.join(REPO, 'data'), exist_ok=True)
    path = os.path.join(REPO, 'data', time.strftime('latency_%Y%m%d_%H%M%S.csv'))
    with open(path, 'w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['time_ms', 'camera_wait_ms', 'mediapipe_ms', 'hub_ms', 'frame_to_cursor_ms', 'status',
                         'pointer_model'])
        writer.writerows(rows)
    return path


def summarize(timing):
    def median(values):
        values = sorted(values)
        return values[len(values) // 2] if values else 0

    def p95(values):
        values = sorted(values)
        return values[int(len(values) * 0.95)] if values else 0
    faces = [row for row in timing if row[3] > 0]
    print(f'timing over {len(timing)} frames ({len(faces)} with a face), median / 95%:')
    print(f'  MediaPipe + features   {median([r[2] for r in timing]):5.1f} / {p95([r[2] for r in timing]):5.1f} ms')
    print(f'  hub round trip         {median([r[3] for r in faces]):5.1f} / {p95([r[3] for r in faces]):5.1f} ms')
    print(f'  frame ready -> cursor  {median([r[4] for r in timing]):5.1f} / {p95([r[4] for r in timing]):5.1f} ms')
    print(f'  (plus the camera itself, not measurable here; waiting for frames: median '
          f'{median([r[1] for r in timing]):.1f} ms)')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = parser.add_mutually_exclusive_group()
    where.add_argument('--port', help='the hub on USB serial, e.g. /dev/cu.usbserial-0001')
    where.add_argument('--sim', action='store_true', help='simulated hubs (no board)')
    who = parser.add_mutually_exclusive_group()
    who.add_argument('--user', help='your user ID, e.g. A3')
    who.add_argument('--new-user', action='store_true', help='get a new user ID from the hub')
    parser.add_argument('--calibrate', nargs='?', const='all', choices=['all', 'pointer', 'gestures'],
                        help='calibrate first (default: only what the hub has no calibration for)')
    parser.add_argument('--dots', type=int, default=core.POINTER_DOTS, choices=[3, 5, 9],
                        help='pointer calibration dots (default %(default)s)')
    parser.add_argument('--pointer', default=core.POINTER_MODEL, choices=['relative', 'ridge', 'mlp', 'auto'],
                        help='relative (head movement moves the cursor; default), or an absolute model: '
                             'ridge (shared sums, CRDT), mlp (voted network, Raft), auto')
    parser.add_argument('--shared', type=int, default=1000,
                        help="weight of other people's calibration x1000 (default 1000; 0 = only yours)")
    parser.add_argument('--camera', default='auto',
                        help="'auto' (the laptop's own camera), a number, part of a camera's name, "
                             "or a video file to replay")
    parser.add_argument('--list-cameras', action='store_true', help='list the cameras and exit')
    parser.add_argument('--dry-run', action='store_true', help="don't move or click the real cursor")
    parser.add_argument('--output', default='os', choices=['os', 'ble'],
                        help="os: move this computer's cursor; ble: the hub is a Bluetooth mouse "
                             '(firmware built with BLE_MOUSE; pair "meshsync mouse X" first)')
    parser.add_argument('--log', action='store_true', help='save per-frame timing to data/latency_<time>.csv')
    parser.add_argument('--no-dashboard', action='store_true', help="don't serve the page on localhost")
    args = parser.parse_args()
    if args.list_cameras:
        source, name = choose_camera('auto')
        for index, camera, external in list_cameras():
            print(f'{index}: {camera}{"   (external)" if external else ""}{"   <- auto" if index == source else ""}')
        return
    if not (args.port or args.sim) or not (args.user or args.new_user):
        parser.error('give --port or --sim, and --user or --new-user')

    import tkinter as tk
    set_app_identity()
    root = tk.Tk(className='meshsync')
    set_app_identity(root)
    screen = (root.winfo_screenwidth(), root.winfo_screenheight())

    hub, user = connect(args)
    absolute = args.pointer != 'relative'
    calibrate = {'all': ['pointer', 'gestures'] if absolute else ['gestures'], 'pointer': ['pointer'],
                 'gestures': ['gestures'], None: missing_calibration(hub, absolute)}[args.calibrate]
    if not absolute and args.calibrate == 'all':
        print('relative pointing needs no pointer calibration: calibrating the five faces only '
              '(use --calibrate pointer for the absolute models)')
    if args.calibrate is None and calibrate:
        print('this hub has no', ' or '.join(calibrate), 'calibration yet: calibrating first')

    if args.dry_run:
        mouse = DryMouse()
    elif args.output == 'ble':
        try:
            paired = hub.request('MOUSE 0 0 0 0')[0] == '1'
        except core.HubError as error:
            sys.exit(f'The hub has no Bluetooth mouse ({error.code}). Flash it with BLE_MOUSE on: pio run -e esp32ble')
        if not paired:
            print('WARNING: no computer is paired with the hub\'s Bluetooth mouse yet. Pair "meshsync mouse '
                  f'{hub.request("HELLO 1")[0]}" in the other computer\'s Bluetooth settings.')
        mouse = BleMouse(hub)
    else:
        mouse = RealMouse()
    dashboard = None if args.no_dashboard else Dashboard()
    if dashboard is not None and dashboard.ok:
        print(f'dashboard: http://localhost:{PAGE_PORT}')

    worker = Worker(hub, mouse, screen, args, calibrate, dashboard, user)
    if not args.dry_run and args.output == 'os' and not accessibility_ok(prompt=True):
        app = host_app()
        worker.clicks_blocked = app
        worker._app(f'BLOCKED {app.replace(" ", "_")}')
        print('\n' + '=' * 78 + f'\nmacOS is blocking clicks: the cursor can move, but clicks and scrolling are dropped.\n'
              f'Allow "{app}" in System Settings > Privacy & Security > Accessibility\n'
              f'(macOS just opened a dialog for it), then quit {app} completely (Cmd+Q) and start again.\n' + '=' * 78)
    worker.hub_letter = Dashboard.hello_lines[0].split()[3]
    worker._hello()
    worker._send_settings()
    thread = threading.Thread(target=worker.run, daemon=True)
    thread.start()
    Ui(worker, mouse, root)
    signal.signal(signal.SIGINT, lambda *_: worker.stop.set())  # Ctrl+C: the UI loop sees it and quits
    root.mainloop()
    worker.stop.set()
    thread.join(timeout=2)
    if getattr(worker.tracker.actions, 'dragging', False):
        try:
            mouse.release('left')  # never leave the button held down
        except Exception:
            pass
    hub.close()
    if worker.timing:
        summarize(worker.timing)
    if worker.log_rows:
        print('timing log:', save_log(worker.log_rows))
    if worker.error:
        sys.exit(f'error: {worker.error}')


if __name__ == '__main__':
    main()
