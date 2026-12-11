"""Hands-free mouse for the whole computer: head pointing + face gestures, models on the hub.

    webcam -> MediaPipe (here) -> 24 numbers -> hub (pointer + gesture models) -> OS cursor

Setup (once):
    uv venv app/.venv --python 3.12
    uv pip install --python app/.venv -r app/requirements.txt
Run:
    app/.venv/bin/python app/handsfree.py --port /dev/cu.usbserial-0001 --new-user --calibrate
    app/.venv/bin/python app/handsfree.py --sim --new-user --calibrate    # no board: simulated hub
                                                         # (build it first: pio run -e native)
    app/.venv/bin/python app/handsfree.py --port ... --user A3            # returning user
Add --dry-run to watch what it would do without moving the real cursor.

Default gestures (change them in core.py, ACTIONS):
    hold a smile         -> left click (the ring fills first; the cursor holds still meanwhile)
    hold brows raised    -> pause / resume (talk, eat, think without clicking)
    use the real mouse   -> the app lets go of the cursor for a moment

macOS asks for two permissions for the app that runs this (Terminal, iTerm, VS Code ...):
Camera, and Accessibility (System Settings -> Privacy & Security -> Accessibility) to move the cursor.
Quit: Ctrl+C in the terminal, or close the ring window (Cmd+Q while it's focused).
"""

import argparse
import os
import signal
import sys
import threading
import time

import core

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, '..', 'web', 'vendor', 'face_landmarker.task')
SIM_PROGRAM = os.path.join(HERE, '..', '.pio', 'build', 'native', 'program')
MIN_STEP_SAMPLES = 8   # a calibration step with fewer frames (face not seen) is repeated
RING_SIZE = 34
RING_OFFSET = 22   # the ring sits below-right of the cursor, so it never covers what you click

COLORS = {
    'tracking': '#2f6fd6', 'paused': '#8a94a3', 'no face': '#d64545', 'not calibrated': '#d64545',
    'hands on mouse': '#8a94a3', 'calibrating': '#2f6fd6', 'starting': '#8a94a3',
}
HOLD_COLORS = {core.SMILE: '#2e9e5b', core.BROWS: '#d99a1e'}


def now_ms():
    return int(time.monotonic() * 1000)


# ======================================================================================
# Mouse: pynput, or a stand-in that only remembers (--dry-run)
# ======================================================================================

class RealMouse:
    def __init__(self):
        from pynput.mouse import Button, Controller
        self.controller = Controller()
        self.button = Button.left

    @property
    def position(self):
        return self.controller.position

    @position.setter
    def position(self, where):
        self.controller.position = (int(round(where[0])), int(round(where[1])))

    def click(self):
        self.controller.click(self.button)


class DryMouse:
    def __init__(self):
        self.position = (0, 0)

    def click(self):
        print(f'[dry run] click at {round(self.position[0])},{round(self.position[1])}')


def accessibility_ok():
    """False if macOS will silently ignore our cursor moves (no Accessibility permission)."""
    if sys.platform != 'darwin':
        return True
    try:
        import HIServices  # comes with pynput on macOS (pyobjc)
        return bool(HIServices.AXIsProcessTrusted())
    except Exception:
        return True  # can't tell; pynput will warn


# ======================================================================================
# Camera + MediaPipe + hub, on a worker thread
# ======================================================================================

class Worker:
    """Reads the camera, computes the numbers, runs calibration or tracking.

    The UI thread only reads `ui` (a dict, replaced as a whole, so reading it needs no lock).
    """

    def __init__(self, hub, mouse, screen_size, camera_index, calibrate):
        self.hub = hub
        self.tracker = core.Tracker(hub, mouse, *screen_size)
        self.camera_index = camera_index
        self.calibrate = calibrate      # list of 'pointer' / 'gestures' still to do
        self.stop = threading.Event()
        self.error = None
        self.ui = {'mode': 'starting', 'status': 'starting'}
        self.frames = 0
        self.frame_ms = []              # camera frame -> cursor moved, for the latency line

    def run(self):
        try:
            self._open()
            while self.calibrate and not self.stop.is_set():
                what = self.calibrate.pop(0)
                if what == 'pointer':
                    self._calibrate_pointer()
                else:
                    self._calibrate_gestures()
            self._track()
        except Exception as error:  # shown by the UI thread, which then quits
            self.error = error
        finally:
            self.stop.set()
            if getattr(self, 'camera', None) is not None:
                self.camera.release()

    def _open(self):
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.cv2, self.mp = cv2, mp
        source = int(self.camera_index) if str(self.camera_index).isdigit() else self.camera_index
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
        """(pointer features, gesture features, frame time ms); features None if no usable face."""
        ok, image = self.camera.read()
        taken = now_ms()
        if not ok:
            raise RuntimeError('Camera stopped giving frames (unplugged, or permission revoked).')
        rgb = self.cv2.cvtColor(image, self.cv2.COLOR_BGR2RGB)
        timestamp = max(taken, self.last_timestamp + 1)  # MediaPipe needs increasing timestamps
        self.last_timestamp = timestamp
        result = self.landmarker.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb),
                                                  timestamp)
        self.frames += 1
        face = core.largest_face(result.face_landmarks)
        if face < 0 or not result.face_blendshapes or not result.facial_transformation_matrixes:
            return None, None, taken
        scores = {c.category_name: c.score for c in result.face_blendshapes[face]}
        matrix = [list(row) for row in result.facial_transformation_matrixes[face]]
        height, width = image.shape[:2]
        pointer = core.pointer_features(result.face_landmarks[face], width, height, matrix, scores)
        if pointer is None:
            return None, None, taken
        return pointer, core.blend_features(scores), taken

    # --- calibration -----------------------------------------------------------------

    def _record(self, session, steps, make_line):
        """steps: (ui dict, value, settle ms, record ms). Settle, then record frames into the hub
        session. A step that got almost no frames with a face (looked away) is repeated."""
        added = 0
        steps = list(steps)
        tries = 0
        while steps and not self.stop.is_set():
            ui, value, settle_ms, record_ms = steps[0]
            added_before = added
            start = now_ms()
            while not self.stop.is_set():
                pointer, gesture, taken = self.next_frame()
                elapsed = taken - start
                if elapsed >= settle_ms + record_ms:
                    break
                recording = elapsed >= settle_ms
                progress = (elapsed - settle_ms) / record_ms if recording else elapsed / settle_ms
                self.ui = dict(ui, mode='calibrating', recording=recording, progress=progress,
                               face=pointer is not None, status='calibrating')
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
        session = self.hub.request('SESSION gaze')[0]
        steps = [({'kind': 'dot', 'target': target, 'text': 'Point your nose at the dot'}, target,
                  core.DOT_SETTLE_MS, core.DOT_RECORD_MS) for target in core.dot_targets()]
        added = self._record(session, steps,
                             lambda s, t, p, g: f'ADD {s} {t[0]} {t[1]} ' + ' '.join(map(str, p)))
        print(f'pointer calibration: {added} samples at {len(steps)} dots')

    def _calibrate_gestures(self):
        session = self.hub.request('SESSION gest_blend')[0]
        texts = ['Neutral face, look at the screen', 'Raise your eyebrows', 'Smile']
        steps = [({'kind': 'face', 'text': texts[label], 'label': label}, label,
                  core.GESTURE_SETTLE_MS, core.GESTURE_RECORD_MS) for label in range(3)]
        added = self._record(session, steps,
                             lambda s, label, p, g: f'ADD {s} {label} ' + ' '.join(map(str, g)))
        print(f'gesture calibration: {added} samples')

    # --- tracking ----------------------------------------------------------------------

    def _track(self):
        last_status, logged = None, 0
        while not self.stop.is_set():
            if not self.hub.connected:
                raise RuntimeError('The hub disconnected (USB cable, or the board restarted).')
            pointer, gesture, taken = self.next_frame()
            tracker = self.tracker
            tracker.frame(pointer, gesture, taken)
            self.frame_ms.append(now_ms() - taken)
            self.frame_ms = self.frame_ms[-300:]
            t = now_ms()
            self.ui = {'mode': 'tracking', 'status': tracker.status, 'cursor': tracker.cursor,
                       'hold': tracker.actions.holding(), 'progress': tracker.actions.progress(t)}
            if tracker.status != last_status:
                print('status:', tracker.status)
                last_status = tracker.status
            for when, action, x, y in tracker.log[logged:]:
                print(f'{action} at {x},{y}')
            logged = len(tracker.log)


# ======================================================================================
# UI: the ring next to the cursor, and the calibration screen (Tk must run on the main thread)
# ======================================================================================

class Ui:
    def __init__(self, worker, mouse, root):
        import tkinter as tk
        self.tk = tk
        self.worker = worker
        self.mouse = mouse
        self.root = root
        root.title('meshsync mouse')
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

        self.calibration = tk.Toplevel(root)
        self.calibration.withdraw()
        self.calibration.overrideredirect(True)
        self.calibration.attributes('-topmost', True)
        width, height = root.winfo_screenwidth(), root.winfo_screenheight()
        self.calibration.geometry(f'{width}x{height}+0+0')
        self.screen = tk.Canvas(self.calibration, width=width, height=height, bg='#f4f6f8', highlightthickness=0)
        self.screen.pack()
        self.size = (width, height)
        root.after(30, self.update)

    def update(self):
        if self.worker.stop.is_set():
            self.root.quit()
            return
        ui = self.worker.ui
        if ui.get('mode') == 'calibrating':
            self.draw_calibration(ui)
        else:
            self.calibration.withdraw()
            self.draw_ring(ui)
        self.root.after(30, self.update)

    def draw_ring(self, ui):
        c, s = self.ring, RING_SIZE
        c.delete('all')
        status = ui.get('status', 'starting')
        color = COLORS.get(status, '#8a94a3')
        c.create_oval(4, 4, s - 4, s - 4, outline=color, width=2)
        hold = ui.get('hold')
        if hold is not None:
            c.create_arc(4, 4, s - 4, s - 4, start=90, extent=-359.9 * ui.get('progress', 0),
                         style='arc', outline=HOLD_COLORS.get(hold, color), width=5)
        if status == 'paused':
            c.create_line(13, 11, 13, s - 11, fill=color, width=3)
            c.create_line(s - 13, 11, s - 13, s - 11, fill=color, width=3)
        elif status in ('no face', 'not calibrated'):
            c.create_line(11, 11, s - 11, s - 11, fill=color, width=2)
        x, y = self.mouse.position
        self.root.geometry(f'+{int(x) + RING_OFFSET}+{int(y) + RING_OFFSET}')

    def draw_calibration(self, ui):
        self.calibration.deiconify()
        c = self.screen
        width, height = self.size
        c.delete('all')
        text = ui.get('text', '')
        if not ui.get('face'):
            text += '   (no face seen: look at the camera)'
        c.create_text(width / 2, height * 0.30 if ui.get('kind') == 'face' else 60, text=text,
                      font=('Helvetica', 28), fill='#1d2733')
        progress = max(0.0, min(1.0, ui.get('progress', 0)))
        if ui.get('kind') == 'dot':
            x = ui['target'][0] / 1000 * (width - 1)
            y = ui['target'][1] / 1000 * (height - 1)
            radius = 18 if ui.get('recording') else 18 + 30 * (1 - progress)  # shrinks onto the spot
            color = '#2e9e5b' if ui.get('recording') else '#2f6fd6'
            c.create_oval(x - radius, y - radius, x + radius, y + radius, outline=color, width=3)
            c.create_oval(x - 5, y - 5, x + 5, y + 5, fill=color, outline='')
        else:
            label = 'Recording' if ui.get('recording') else 'Get ready'
            c.create_text(width / 2, height * 0.30 + 60, text=label, font=('Helvetica', 20), fill='#5b6675')
        bar = 360
        c.create_rectangle(width / 2 - bar / 2, height - 80, width / 2 + bar / 2, height - 72, outline='', fill='#dde2e8')
        if ui.get('recording'):
            c.create_rectangle(width / 2 - bar / 2, height - 80, width / 2 - bar / 2 + bar * progress, height - 72,
                               outline='', fill='#2e9e5b')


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
    print(f'hub {hello[0]} (protocol {hello[1]}){" simulated" if args.sim else ""}')
    if args.user:
        user = core.parse_user(args.user)
        hub.request(f'USER {user}')
    else:
        user = int(hub.request('NEW_USER')[0])
    print(f'user {core.user_name(user)} (remember it to come back: --user {core.user_name(user)})')
    hub.request(f'LAMBDA {args.shared}')
    return hub, user


def missing_calibration(hub):
    """What this hub can't do yet for this user (counting everyone's shared calibration)."""
    missing = []
    try:
        hub.request('PREDICT gaze ' + ' '.join(['0'] * 12))  # any valid numbers: is there a model?
    except core.HubError as error:
        if error.code != 'NOT_READY':
            raise
        missing.append('pointer')
    counts = [int(v) for v in hub.request('COUNTS gest_blend')[1:]]
    if any(counts[c] + counts[3 + c] == 0 for c in range(3)):
        missing.append('gestures')
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument('--port', help='the hub on USB serial, e.g. /dev/cu.usbserial-0001')
    where.add_argument('--sim', action='store_true', help='a simulated hub (no board)')
    who = parser.add_mutually_exclusive_group(required=True)
    who.add_argument('--user', help='your user ID, e.g. A3')
    who.add_argument('--new-user', action='store_true', help='get a new user ID from the hub')
    parser.add_argument('--calibrate', nargs='?', const='all', choices=['all', 'pointer', 'gestures'],
                        help='calibrate first (default: only what the hub has no calibration for)')
    parser.add_argument('--shared', type=int, default=1000,
                        help="weight of other people's calibration x1000 (default 1000; 0 = only yours)")
    parser.add_argument('--camera', default='0', help='camera number, or a video file to replay')
    parser.add_argument('--dry-run', action='store_true', help="don't move or click the real cursor")
    args = parser.parse_args()

    import tkinter as tk
    root = tk.Tk()
    screen = (root.winfo_screenwidth(), root.winfo_screenheight())

    hub, user = connect(args)
    calibrate = {'all': ['pointer', 'gestures'], 'pointer': ['pointer'], 'gestures': ['gestures'],
                 None: missing_calibration(hub)}[args.calibrate]
    if args.calibrate is None and calibrate:
        print('this hub has no', ' or '.join(calibrate), 'calibration yet: calibrating first')

    if args.dry_run:
        mouse = DryMouse()
    else:
        if not accessibility_ok():
            print('WARNING: no Accessibility permission, so the cursor will not move. Allow this terminal app in\n'
                  '  System Settings -> Privacy & Security -> Accessibility, then restart it.')
        mouse = RealMouse()

    worker = Worker(hub, mouse, screen, args.camera, calibrate)
    thread = threading.Thread(target=worker.run, daemon=True)
    thread.start()
    Ui(worker, mouse, root)
    signal.signal(signal.SIGINT, lambda *_: worker.stop.set())  # Ctrl+C: the UI loop sees it and quits
    root.mainloop()
    worker.stop.set()
    thread.join(timeout=2)
    hub.close()
    if worker.frame_ms:
        ordered = sorted(worker.frame_ms)
        print(f'camera frame -> cursor: median {ordered[len(ordered) // 2]} ms, '
              f'95% {ordered[int(len(ordered) * 0.95)]} ms ({len(ordered)} frames)')
    if worker.error:
        sys.exit(f'error: {worker.error}')


if __name__ == '__main__':
    main()
