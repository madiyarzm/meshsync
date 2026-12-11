"""Tests for the hands-free mouse logic (no camera, no screen). Run: python app/test_core.py

The end-to-end tests talk to the simulated hub (pio run -e native builds it), so they run the
same FaceApp code as a board.
"""

import math
import os
import random
import unittest
from types import SimpleNamespace

import core

SIM_PROGRAM = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '.pio', 'build', 'native', 'program')
FRAME_MS = 33
WIDTH, HEIGHT = 1440, 900


class FakeMouse:
    def __init__(self):
        self.position = (0, 0)
        self.clicks = []

    def click(self):
        self.clicks.append(tuple(round(v) for v in self.position))


# --- synthetic faces ------------------------------------------------------------------

def pointer_for(target_x, target_y, rng, noise=6):
    """12 pointer numbers for a head pointing at (x, y) in hub units: mostly yaw and pitch."""
    yaw = (target_x - 500) * 0.6
    pitch = (target_y - 500) * 0.5
    values = [yaw, pitch, 10, yaw * 0.3, pitch * 0.3, 20, -300, 30, -280, 560, yaw * 0.2, -pitch * 0.2]
    return [core.clamp_feature(v + rng.gauss(0, noise)) for v in values]


def gesture_for(label, rng):
    blend = [20, 10, 10, 100, 100, 30, 30, 10, 10, 40, 60, 60]   # neutral
    if label == core.BROWS:
        blend[0:3] = [700, 600, 600]
        blend[3:5] = [0, 0]
    if label == core.SMILE:
        blend[5:9] = [850, 830, 400, 380]
    return [core.clamp_feature(v + rng.gauss(0, 25)) for v in blend]


class OneEuroTest(unittest.TestCase):
    def test_steady_when_still_quick_when_moving(self):
        rng = random.Random(1)
        still = core.OneEuro()
        outputs = [still.filter(500 + rng.gauss(0, 10), i / 30) for i in range(120)]
        jitter_in = 10
        jitter_out = max(outputs[60:]) - min(outputs[60:])
        self.assertLess(jitter_out, jitter_in * 2, 'output should move much less than +-10 px input noise')

        moving = core.OneEuro()
        for i in range(30):
            moving.filter(100, i / 30)
        for i in range(30, 45):   # jump 600 px; half a second later the cursor should be close
            value = moving.filter(700, i / 30)
        self.assertGreater(value, 650)

    def test_first_value_and_repeated_time(self):
        f = core.OneEuro()
        self.assertEqual(f.filter(42, 1.0), 42)
        self.assertEqual(f.filter(80, 1.0), 42)   # same timestamp: no division by zero


class GestureActionsTest(unittest.TestCase):
    def run_frames(self, actions, label, frames, start_ms, probability=950):
        out = []
        t = start_ms
        for _ in range(frames):
            out += actions.update(label, probability, t)
            t += FRAME_MS
        return out, t

    def test_short_smile_does_not_click(self):
        a = core.GestureActions()
        out, t = self.run_frames(a, core.SMILE, 6, 0)       # ~200 ms, like a passing smile
        out2, _ = self.run_frames(a, core.NEUTRAL, 10, t)
        self.assertEqual(out + out2, [])

    def test_held_smile_clicks_once(self):
        a = core.GestureActions()
        out, _ = self.run_frames(a, core.SMILE, 40, 0)      # 1.3 s held
        self.assertEqual(out, ['click'])

    def test_unsure_prediction_does_nothing(self):
        a = core.GestureActions()
        out, _ = self.run_frames(a, core.SMILE, 40, 0, probability=600)
        self.assertEqual(out, [])

    def test_one_bad_frame_does_not_restart_the_hold(self):
        a = core.GestureActions()
        t, out = 0, []
        for i in range(12):   # 400 ms of smile with one neutral frame in the middle
            out += a.update(core.NEUTRAL if i == 5 else core.SMILE, 950, t)
            t += FRAME_MS
        self.assertEqual(out, ['click'])

    def test_cooldown_and_release(self):
        a = core.GestureActions()
        out, t = self.run_frames(a, core.SMILE, 12, 0)
        out2, t = self.run_frames(a, core.NEUTRAL, 6, t)    # 200 ms apart: inside the cooldown
        out3, t = self.run_frames(a, core.SMILE, 12, t)
        self.assertEqual(out + out2 + out3, ['click'])
        out4, t = self.run_frames(a, core.NEUTRAL, 20, t)
        out5, t = self.run_frames(a, core.SMILE, 12, t)
        self.assertEqual(out4 + out5, ['click'])

    def test_pause_blocks_clicks_until_resumed(self):
        a = core.GestureActions()
        out, t = self.run_frames(a, core.BROWS, 40, 0)
        self.assertEqual(out, ['pause'])
        self.assertTrue(a.paused)
        out, t = self.run_frames(a, core.NEUTRAL, 5, t)
        out2, t = self.run_frames(a, core.SMILE, 30, t)
        self.assertEqual(out + out2, [])
        self.assertIsNone(a.holding())                       # no click ring while paused
        out, t = self.run_frames(a, core.BROWS, 40, t)
        self.assertEqual(out, ['resume'])

    def test_no_face_resets(self):
        a = core.GestureActions()
        out, t = self.run_frames(a, core.SMILE, 8, 0)
        out2, t = self.run_frames(a, None, 5, t)
        out3, t = self.run_frames(a, core.SMILE, 8, t)
        self.assertEqual(out + out2 + out3, [])


class FeaturesTest(unittest.TestCase):
    def test_blend_order_and_clamp(self):
        values = core.blend_features({'browInnerUp': 0.5, 'eyeBlinkRight': 3.0})
        self.assertEqual(len(values), 12)
        self.assertEqual(values[0], 500)
        self.assertEqual(values[11], 2000)   # clamped to the hub's limit
        self.assertEqual(values[1], 0)       # missing score = 0

    def test_head_angles(self):
        yaw = 0.2
        matrix = [[math.cos(yaw), 0, math.sin(yaw), 0], [0, 1, 0, 0], [-math.sin(yaw), 0, math.cos(yaw), 0], [0, 0, 0, 1]]
        y, p, r = core.head_angles(matrix)
        self.assertAlmostEqual(y, 0.2, places=6)
        self.assertAlmostEqual(p, 0.0, places=6)
        self.assertAlmostEqual(r, 0.0, places=6)

    def test_pointer_features_symmetric_eyes(self):
        # A flat face: eyes level, both irises shifted 1/10 eye width to the person's left.
        points = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
        def put(i, x, y):
            points[i] = SimpleNamespace(x=x, y=y)
        # image x grows to the person's left (camera image, not mirrored)
        put(core.RIGHT_EYE_OUTER, 0.40, 0.4); put(core.RIGHT_EYE_INNER, 0.46, 0.4)
        put(core.LEFT_EYE_INNER, 0.54, 0.4); put(core.LEFT_EYE_OUTER, 0.60, 0.4)
        put(core.RIGHT_IRIS, 0.436, 0.4); put(core.LEFT_IRIS, 0.576, 0.4)
        identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        f = core.pointer_features(points, 640, 480, identity, {})
        names = dict(zip(core.POINTER_NAMES, f))
        self.assertEqual(names['irisXRight'], names['irisXLeft'])
        self.assertEqual(names['irisXRight'], 200)          # 0.1 eye widths x 2000
        self.assertEqual(names['irisYRight'], 0)
        self.assertEqual(names['yaw'], 0)
        self.assertIsNone(core.pointer_features(points[:468], 640, 480, identity, {}))  # no iris points


class UserIdTest(unittest.TestCase):
    def test_round_trip(self):
        self.assertEqual(core.parse_user('a3'), 1003)
        self.assertEqual(core.parse_user('B12'), 2012)
        self.assertEqual(core.parse_user('7828'), 7828)
        self.assertEqual(core.user_name(1003), 'A3')
        self.assertEqual(core.user_name(9999), '9999')


@unittest.skipUnless(os.path.exists(SIM_PROGRAM), 'build the simulator first: pio run -e native')
class EndToEndTest(unittest.TestCase):
    """Calibrate on the simulated hub, then drive the cursor with synthetic faces."""

    def setUp(self):
        self.hub = core.Hub(core.SimTransport(SIM_PROGRAM))
        self.hub.request('HELLO 1', timeout=3)
        self.hub.request('NEW_USER')
        self.rng = random.Random(7)

    def tearDown(self):
        self.hub.close()

    def calibrate(self, dots=9, per_dot=20):
        session = self.hub.request('SESSION gaze')[0]
        for tx, ty in core.dot_targets(dots):
            for _ in range(per_dot):
                features = pointer_for(tx, ty, self.rng)
                self.hub.request(f'ADD {session} {tx} {ty} ' + ' '.join(map(str, features)))
        self.hub.request(f'CLOSE {session}')
        session = self.hub.request('SESSION gest_blend')[0]
        for label in range(3):
            for _ in range(30):
                self.hub.request(f'ADD {session} {label} ' + ' '.join(map(str, gesture_for(label, self.rng))))
        self.hub.request(f'CLOSE {session}')

    def frames(self, tracker, target, label, count, start_ms, drift=(0, 0)):
        t = start_ms
        for i in range(count):
            x = target[0] + drift[0] * i / max(count - 1, 1)
            y = target[1] + drift[1] * i / max(count - 1, 1)
            tracker.frame(pointer_for(x, y, self.rng), gesture_for(label, self.rng), t)
            t += FRAME_MS
        return t

    def test_not_calibrated_never_clicks(self):
        mouse = FakeMouse()
        tracker = core.Tracker(self.hub, mouse, WIDTH, HEIGHT)
        self.frames(tracker, (500, 500), core.SMILE, 30, 0)
        self.assertEqual(tracker.status, 'not calibrated')
        self.assertEqual(mouse.clicks, [])
        self.assertEqual(mouse.position, (0, 0))

    def test_point_click_pause(self):
        self.calibrate()
        mouse = FakeMouse()
        tracker = core.Tracker(self.hub, mouse, WIDTH, HEIGHT)
        target = (300, 700)
        expected = (0.3 * (WIDTH - 1), 0.7 * (HEIGHT - 1))
        t = self.frames(tracker, target, core.NEUTRAL, 45, 0)
        self.assertEqual(tracker.status, 'tracking')
        error = math.hypot(mouse.position[0] - expected[0], mouse.position[1] - expected[1])
        print(f'\n  cursor after 1.5 s at a target: {error:.1f} px from it')
        self.assertLess(error, 25)

        # Smile held while the head drifts 60 hub units (~86 px): one click, where the cursor was
        # before the smile started, not where the head drifted to.
        t = self.frames(tracker, target, core.SMILE, 30, t, drift=(60, 0))
        self.assertEqual(len(mouse.clicks), 1)
        click_error = math.hypot(mouse.clicks[0][0] - expected[0], mouse.clicks[0][1] - expected[1])
        print(f'  click landed {click_error:.1f} px from the target (head drifted ~86 px while smiling)')
        self.assertLess(click_error, 25)

        # A short smile (~200 ms) does nothing.
        t = self.frames(tracker, target, core.NEUTRAL, 30, t)
        t = self.frames(tracker, target, core.SMILE, 6, t)
        t = self.frames(tracker, target, core.NEUTRAL, 10, t)
        self.assertEqual(len(mouse.clicks), 1)

        # Pause (brows held), then a held smile does nothing and the cursor stays put.
        t = self.frames(tracker, target, core.BROWS, 45, t)
        self.assertEqual(tracker.status, 'paused')
        where = mouse.position
        t = self.frames(tracker, (800, 200), core.SMILE, 30, t)
        self.assertEqual(len(mouse.clicks), 1)
        self.assertEqual(mouse.position, where)
        t = self.frames(tracker, target, core.BROWS, 45, t)
        self.assertEqual(tracker.status, 'tracking')

    def test_hands_on_mouse_wins(self):
        self.calibrate()
        mouse = FakeMouse()
        tracker = core.Tracker(self.hub, mouse, WIDTH, HEIGHT)
        t = self.frames(tracker, (500, 500), core.NEUTRAL, 20, 0)
        mouse.position = (50, 50)          # the person grabbed the trackpad
        t = self.frames(tracker, (500, 500), core.SMILE, 30, t)
        self.assertEqual(tracker.status, 'hands on mouse')
        self.assertEqual(mouse.position, (50, 50))
        self.assertEqual(mouse.clicks, [])
        t = self.frames(tracker, (500, 500), core.NEUTRAL, 30, t + core.HANDS_OFF_MS)
        self.assertEqual(tracker.status, 'tracking')
        self.assertNotEqual(mouse.position, (50, 50))

    def test_new_user_uses_shared_calibration(self):
        """A second person on the same hub, no calibration of their own (shared weight 1)."""
        self.calibrate()
        self.hub.request('NEW_USER')
        mouse = FakeMouse()
        tracker = core.Tracker(self.hub, mouse, WIDTH, HEIGHT)
        self.frames(tracker, (700, 300), core.NEUTRAL, 45, 0)
        self.assertEqual(tracker.status, 'tracking')
        self.hub.request('LAMBDA 0')     # only their own calibration: none
        tracker = core.Tracker(self.hub, FakeMouse(), WIDTH, HEIGHT)
        self.frames(tracker, (700, 300), core.NEUTRAL, 5, 0)
        self.assertEqual(tracker.status, 'not calibrated')

    def test_bad_line_and_timing(self):
        with self.assertRaises(core.HubError) as caught:
            self.hub.request('PREDICT gaze 1 2 3')
        self.assertEqual(caught.exception.code, 'BAD_LINE')
        self.calibrate(dots=3, per_dot=10)
        rng = random.Random(3)
        times = []
        for _ in range(100):
            features = ' '.join(map(str, pointer_for(500, 500, rng)))
            start = time_ms()
            self.hub.request('PREDICT gaze ' + features)
            times.append(time_ms() - start)
        times.sort()
        print(f'\n  simulated hub round trip: median {times[50]:.2f} ms (pipe, not USB)')


def time_ms():
    import time
    return time.perf_counter() * 1000


if __name__ == '__main__':
    unittest.main(verbosity=2)
