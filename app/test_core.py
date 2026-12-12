"""Tests for the hands-free mouse logic (no camera, no screen). Run: python app/test_core.py

The end-to-end tests talk to the simulated hub (pio run -e native builds it), so they run the
same FaceApp code as a board.
"""

import math
import os
import random
import statistics
import time
import unittest
from types import SimpleNamespace

import core
import fitts

SIM_PROGRAM = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '.pio', 'build', 'native', 'program')
FRAME_MS = 33
WIDTH, HEIGHT = 1440, 900


class FakeMouse:
    def __init__(self):
        self.position = (0, 0)
        self.clicks = []     # (button, x, y)
        self.counts = []     # 1 = click, 2 = double click
        self.pressed = []    # ('press'|'release', button, x, y)
        self.scrolled = 0

    def _where(self):
        return tuple(round(v) for v in self.position)

    def click(self, button='left', count=1):
        self.clicks.append((button, *self._where()))
        self.counts.append(count)

    def press(self, button='left'):
        self.pressed.append(('press', button, *self._where()))

    def release(self, button='left'):
        self.pressed.append(('release', button, *self._where()))

    def scroll(self, dx, dy):
        self.scrolled += dy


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
    if label in (core.WINK, core.WINK_LEFT):
        blend[10] = 900                                           # left eye closed
    if label == core.WINK_RIGHT:
        blend[11] = 900                                           # right eye closed
    if label == core.MOUTH:
        blend[9] = 750                                            # jaw open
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
    def run_frames(self, actions, label, frames, start_ms, probability=950, face=True):
        out = []
        t = start_ms
        for _ in range(frames):
            out += actions.update(label, probability, t, face)
            t += FRAME_MS
        return out, t

    def smile_then_relax(self, a, frames, t):
        out, t = self.run_frames(a, core.SMILE, frames, t)
        out2, t = self.run_frames(a, core.NEUTRAL, 8, t)
        return out + out2, t

    def test_short_smile_does_not_click(self):
        out, _ = self.smile_then_relax(core.GestureActions(), 6, 0)  # ~200 ms, like a passing smile
        self.assertEqual(out, [])

    def test_held_then_relaxed_smile_double_clicks_once(self):
        out, _ = self.smile_then_relax(core.GestureActions(), 18, 0)  # ~600 ms
        self.assertEqual(out, ['double_click'])

    def test_long_smile_drags_and_next_smile_drops(self):
        a = core.GestureActions()
        out, t = self.smile_then_relax(a, 40, 0)                       # 1.3 s: grab, no click
        self.assertEqual(out, ['drag_start'])
        self.assertTrue(a.dragging)
        out, t = self.smile_then_relax(a, 14, t)                       # next smile: drop
        self.assertEqual(out, ['drag_end'])
        self.assertFalse(a.dragging)

    def test_unsure_prediction_does_nothing(self):
        a = core.GestureActions()
        out, t = self.run_frames(a, core.SMILE, 30, 0, probability=600)
        out2, _ = self.run_frames(a, core.NEUTRAL, 8, t)
        self.assertEqual(out + out2, [])

    def test_one_bad_frame_does_not_restart_the_hold(self):
        a = core.GestureActions()
        t, out = 0, []
        for i in range(14):  # ~460 ms of smile with one neutral frame in the middle
            out += a.update(core.NEUTRAL if i == 5 else core.SMILE, 950, t)
            t += FRAME_MS
        out2, _ = self.run_frames(a, core.NEUTRAL, 8, t)
        self.assertEqual(out + out2, ['double_click'])

    def test_losing_the_face_never_clicks(self):
        a = core.GestureActions()
        out, t = self.run_frames(a, core.SMILE, 18, 0)
        out2, _ = self.run_frames(a, None, 10, t, face=False)      # looked away mid-smile
        self.assertEqual(out + out2, [])

    def test_two_deliberate_clicks_both_count(self):
        a = core.GestureActions()
        out, t = self.smile_then_relax(a, 14, 0)
        out2, t = self.smile_then_relax(a, 14, t)
        self.assertEqual(out + out2, ['double_click', 'double_click'])

    def test_left_wink_clicks_right_wink_right_clicks(self):
        a = core.GestureActions()
        out, t = self.run_frames(a, core.WINK_LEFT, 12, 0)    # ~400 ms
        out2, t = self.run_frames(a, core.NEUTRAL, 20, t)
        out3, t = self.run_frames(a, core.WINK_RIGHT, 12, t)
        out4, _ = self.run_frames(a, core.NEUTRAL, 5, t)
        self.assertEqual(out + out2 + out3 + out4, ['click', 'right_click'])
        out, _ = self.run_frames(core.GestureActions(), core.WINK_LEFT, 5, 0)  # ~150 ms: a blink's length
        self.assertEqual(out, [])

    def test_face_scores_decide_wink_side_and_mouth(self):
        neutral = [20, 10, 10, 100, 100, 30, 30, 10, 10, 40, 60, 60]
        left = list(neutral); left[10] = 900
        right = list(neutral); right[11] = 900
        blink = list(neutral); blink[10] = blink[11] = 900
        jaw = list(neutral); jaw[9] = 600
        self.assertEqual(core.refine_face(core.WINK, 900, left)[0], core.WINK_LEFT)
        self.assertEqual(core.refine_face(core.NEUTRAL, 900, right)[0], core.WINK_RIGHT)  # hub unsure: scores decide
        self.assertEqual(core.refine_face(core.WINK, 900, blink)[0], core.NEUTRAL)       # both eyes: a blink
        self.assertEqual(core.refine_face(core.NEUTRAL, 600, jaw)[0], core.MOUTH)
        self.assertEqual(core.refine_face(core.SMILE, 950, jaw)[0], core.SMILE)          # a sure hub wins

    def test_mouth_scrolls_while_open(self):
        a = core.GestureActions()
        out, t = self.run_frames(a, core.MOUTH, 30, 0)
        self.assertEqual(out, ['scroll_start'])
        self.assertTrue(a.scrolling)
        out, _ = self.run_frames(a, core.NEUTRAL, 8, t)
        self.assertEqual(out, ['scroll_end'])

    def test_pause_blocks_everything_until_resumed(self):
        a = core.GestureActions()
        out, t = self.run_frames(a, core.BROWS, 40, 0)
        self.assertEqual(out, ['pause'])
        out, t = self.smile_then_relax(a, 18, t)
        out2, t = self.run_frames(a, core.WINK, 25, t)
        self.assertEqual(out + out2, [])
        out, t = self.run_frames(a, core.BROWS, 40, t)
        self.assertEqual(out, ['resume'])

    def test_pause_releases_a_drag(self):
        a = core.GestureActions()
        out, t = self.smile_then_relax(a, 40, 0)
        out, t = self.run_frames(a, core.BROWS, 40, t)
        self.assertEqual(out, ['drag_end', 'pause'])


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


class FittsTest(unittest.TestCase):
    def test_order_crosses_the_ring_and_visits_every_circle(self):
        order = fitts.circle_order(13)
        self.assertEqual(len(order), 14)
        self.assertEqual(sorted(set(order)), list(range(13)))
        self.assertEqual(order[1], 7)

    def test_throughput_from_known_spread(self):
        rng = random.Random(5)
        positions = fitts.ring_positions(700, 450, 500)
        order = fitts.circle_order()
        sigma, movement_ms = 10.0, 800
        rows, previous = [], None
        for block in range(20):  # many blocks: the spread estimate gets close to sigma
            for trial, index in enumerate(order):
                tx, ty = positions[index]
                fx, fy = previous if previous else (tx, ty)
                length = math.hypot(tx - fx, ty - fy) or 1
                along = rng.gauss(0, sigma)
                cx, cy = tx + along * (tx - fx) / length, ty + along * (ty - fy) / length
                rows.append({'label': 'synthetic', 'block': block, 'distance': 500, 'width': 40, 'trial': trial,
                             'movement_ms': movement_ms, 'click_x': cx, 'click_y': cy, 'from_x': fx, 'from_y': fy,
                             'target_x': tx, 'target_y': ty, 'hit': int(abs(along) <= 20)})
                previous = (cx, cy)
            previous = None
        blocks = fitts.analyze_rows(rows)['synthetic']
        we = statistics.mean(b['we'] for b in blocks)
        de = statistics.mean(b['de'] for b in blocks)
        tp = statistics.mean(b['tp'] for b in blocks)
        print(f'\n  Fitts check: We {we:.1f} (expect ~{4.133 * sigma:.1f}), De {de:.0f} (ring chord ~496), '
              f'TP {tp:.2f} bit/s')
        self.assertAlmostEqual(we, 4.133 * sigma, delta=4.133 * sigma * 0.15)
        expected_tp = math.log2(de / we + 1) / 0.8
        self.assertAlmostEqual(tp, expected_tp, delta=0.1)
        self.assertTrue(all(b['mt_ms'] == movement_ms for b in blocks))


class BleMouseTest(unittest.TestCase):
    def test_relative_reports_track_the_position(self):
        import handsfree
        sent = []
        hub = type('FakeHub', (), {'post': lambda self, text: sent.append(text)})()
        mouse = handsfree.BleMouse(hub)
        self.assertEqual(sent[:1], ['MOUSE -2000 -2000 0 0'])  # parked in the corner first
        sent.clear()
        mouse.position = (300, 100)
        mouse.position = (290.4, 100)
        mouse.press('left')
        mouse.position = (500, 400)
        mouse.release('left')
        mouse.click('right')
        mouse.scroll(0, -2)
        self.assertEqual(sent, ['MOUSE 300 100 0 0', 'MOUSE -10 0 0 0', 'MOUSE 0 0 1 0', 'MOUSE 210 300 1 0',
                                'MOUSE 0 0 0 0', 'MOUSE 0 0 2 0', 'MOUSE 0 0 0 0', 'MOUSE 0 0 0 -2'])
        self.assertEqual(mouse.position, (500, 400))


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
        for label in range(len(core.GESTURES)):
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
        tracker = core.Tracker(self.hub, mouse, WIDTH, HEIGHT, pointer_model='ridge')
        self.frames(tracker, (500, 500), core.SMILE, 30, 0)
        self.assertEqual(tracker.status, 'not calibrated')
        self.assertEqual(mouse.clicks, [])
        self.assertEqual(mouse.position, (0, 0))

    def test_point_click_pause(self):
        self.calibrate()
        mouse = FakeMouse()
        tracker = core.Tracker(self.hub, mouse, WIDTH, HEIGHT, pointer_model='ridge')
        target = (300, 700)
        expected = (0.3 * (WIDTH - 1), 0.7 * (HEIGHT - 1))
        t = self.frames(tracker, target, core.NEUTRAL, 45, 0)
        self.assertIn(tracker.status, ('tracking', 'fine'))
        error = math.hypot(mouse.position[0] - expected[0], mouse.position[1] - expected[1])
        print(f'\n  cursor after 1.5 s at a target: {error:.1f} px from it')
        self.assertLess(error, 25)

        # Smile held (and relaxed) while the head drifts 60 hub units (~86 px): one click, where the
        # cursor was before the smile started, not where the head drifted to.
        t = self.frames(tracker, target, core.SMILE, 24, t, drift=(60, 0))
        t = self.frames(tracker, (target[0] + 60, target[1]), core.NEUTRAL, 8, t)
        self.assertEqual(len(mouse.clicks), 1)
        click_error = math.hypot(mouse.clicks[0][1] - expected[0], mouse.clicks[0][2] - expected[1])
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
        t = self.frames(tracker, (800, 200), core.SMILE, 20, t)
        t = self.frames(tracker, (800, 200), core.NEUTRAL, 8, t)
        self.assertEqual(len(mouse.clicks), 1)
        self.assertEqual(mouse.position, where)
        t = self.frames(tracker, target, core.BROWS, 45, t)
        self.assertIn(tracker.status, ('tracking', 'fine'))

    def test_hands_on_mouse_wins(self):
        self.calibrate()
        mouse = FakeMouse()
        tracker = core.Tracker(self.hub, mouse, WIDTH, HEIGHT, pointer_model='ridge')
        t = self.frames(tracker, (500, 500), core.NEUTRAL, 20, 0)
        mouse.position = (50, 50)          # the person grabbed the trackpad
        t = self.frames(tracker, (500, 500), core.SMILE, 30, t)
        self.assertEqual(tracker.status, 'hands on mouse')
        self.assertEqual(mouse.position, (50, 50))
        self.assertEqual(mouse.clicks, [])
        t = self.frames(tracker, (500, 500), core.NEUTRAL, 30, t + core.HANDS_OFF_MS)
        self.assertIn(tracker.status, ('tracking', 'fine'))
        self.assertNotEqual(mouse.position, (50, 50))

    def relative_frames(self, tracker, start, step, label, count, t, jitter=0.0):
        x, y = start
        for _ in range(count):
            x, y = x + step[0], y + step[1]
            track = (x + self.rng.uniform(-jitter, jitter), y + self.rng.uniform(-jitter, jitter))
            tracker.frame(pointer_for(500, 500, self.rng), gesture_for(label, self.rng), t, track)
            t += FRAME_MS
        return (x, y), t

    def test_relative_pointing_needs_no_pointer_calibration(self):
        mouse = FakeMouse()
        mouse.position = (300, 450)
        tracker = core.Tracker(self.hub, mouse, WIDTH, HEIGHT, pointer_model='relative')
        head, t = self.relative_frames(tracker, (320, 240), (0, 0), core.NEUTRAL, 30, 0, jitter=0.1)
        self.assertEqual(tracker.status, 'tracking')
        still = mouse.position
        print(f'\n  relative, holding still with sensor jitter: cursor at {still[0]:.0f},{still[1]:.0f} (started 300,450)')
        self.assertLess(math.hypot(still[0] - 300, still[1] - 450), 10)
        head, t = self.relative_frames(tracker, head, (3, 0), core.NEUTRAL, 10, t)    # head turns right, quickly
        head, t = self.relative_frames(tracker, head, (0, 0), core.NEUTRAL, 10, t)
        fast = mouse.position[0] - still[0]
        print(f'  head moved 30 camera px right quickly: cursor moved {fast:.0f} px')
        self.assertGreater(fast, 150)
        before = mouse.position[0]
        head, t = self.relative_frames(tracker, head, (0.5, 0), core.NEUTRAL, 20, t)  # the same kind of move, slowly
        head, t = self.relative_frames(tracker, head, (0, 0), core.NEUTRAL, 10, t)
        slow = mouse.position[0] - before
        print(f'  head moved 10 camera px slowly: cursor moved {slow:.0f} px '
              f'({slow / 10:.1f} px per camera px, vs {fast / 30:.1f} when fast: slow moves stay precise)')
        self.assertGreater(slow, 0)
        self.assertLess(slow / 10, fast / 30)

    def test_relative_click_lands_where_aimed(self):
        self.calibrate(dots=3, per_dot=5)  # gestures are needed for clicks; pointer calibration isn't
        mouse = FakeMouse()
        mouse.position = (720, 450)
        tracker = core.Tracker(self.hub, mouse, WIDTH, HEIGHT, pointer_model='relative')
        head, t = self.relative_frames(tracker, (320, 240), (0, 0), core.NEUTRAL, 20, 0)
        aimed = mouse.position
        head, t = self.relative_frames(tracker, head, (1.5, 0), core.SMILE, 18, t)  # head drifts while smiling
        head, t = self.relative_frames(tracker, head, (0, 0), core.NEUTRAL, 8, t)
        self.assertEqual(len(mouse.clicks), 1)
        error = math.hypot(mouse.clicks[0][1] - aimed[0], mouse.clicks[0][2] - aimed[1])
        print(f'\n  relative click {error:.0f} px from where the cursor was aimed (head drifted 27 camera px)')
        self.assertLess(error, 15)
        self.assertLess(math.hypot(mouse.position[0] - aimed[0], mouse.position[1] - aimed[1]), 15)  # stays there

    def test_fine_mode_slows_small_movements(self):
        self.calibrate()
        mouse = FakeMouse()
        tracker = core.Tracker(self.hub, mouse, WIDTH, HEIGHT, pointer_model='ridge')
        t = self.frames(tracker, (500, 500), core.NEUTRAL, 45, 0)
        self.assertEqual(tracker.status, 'fine')                    # settled: fine mode
        before = mouse.position
        t = self.frames(tracker, (500, 500), core.NEUTRAL, 30, t, drift=(40, 0))  # ~58 px of head
        moved = mouse.position[0] - before[0]
        print(f'\n  fine mode: head moved ~{0.04 * WIDTH:.0f} px, cursor {moved:.0f} px')
        self.assertLess(moved, 0.04 * WIDTH * 0.6)
        t = self.frames(tracker, (540, 500), core.NEUTRAL, 2, t)
        t = self.frames(tracker, (540, 500), core.NEUTRAL, 20, t, drift=(300, 0))  # a big move
        self.assertGreater(mouse.position[0], 0.75 * WIDTH)          # follows the head again

    def test_drag_right_click_and_scroll(self):
        self.calibrate()
        mouse = FakeMouse()
        tracker = core.Tracker(self.hub, mouse, WIDTH, HEIGHT, pointer_model='ridge')
        t = self.frames(tracker, (200, 200), core.NEUTRAL, 30, 0)
        t = self.frames(tracker, (200, 200), core.SMILE, 40, t)     # long smile: grab
        t = self.frames(tracker, (200, 200), core.NEUTRAL, 8, t)
        self.assertEqual([p[:2] for p in mouse.pressed], [('press', 'left')])
        self.assertEqual(tracker.status, 'dragging')
        t = self.frames(tracker, (200, 200), core.NEUTRAL, 30, t, drift=(500, 300))  # carry it
        t = self.frames(tracker, (700, 500), core.NEUTRAL, 20, t)
        t = self.frames(tracker, (700, 500), core.SMILE, 16, t)     # next smile: drop
        t = self.frames(tracker, (700, 500), core.NEUTRAL, 8, t)
        self.assertEqual([p[:2] for p in mouse.pressed], [('press', 'left'), ('release', 'left')])
        start, end = mouse.pressed[0][2:], mouse.pressed[1][2:]
        print(f'\n  drag from {start} to {end} (targets {round(0.2 * WIDTH)},{round(0.2 * HEIGHT)} '
              f'-> {round(0.7 * WIDTH)},{round(0.5 * HEIGHT)})')
        self.assertGreater(end[0] - start[0], 0.4 * WIDTH)

        t = self.frames(tracker, (700, 500), core.WINK_RIGHT, 25, t)  # right wink: right click
        t = self.frames(tracker, (700, 500), core.NEUTRAL, 8, t)
        self.assertEqual([c[0] for c in mouse.clicks], ['right'])

        # Mouth open, then head up: scrolls up (positive), and the cursor doesn't move meanwhile.
        t = self.frames(tracker, (700, 500), core.MOUTH, 15, t)
        where = mouse.position
        t = self.frames(tracker, (700, 380), core.MOUTH, 20, t)     # looking higher = pitch down
        self.assertGreater(mouse.scrolled, 0)
        self.assertEqual(mouse.position, where)
        t = self.frames(tracker, (700, 500), core.NEUTRAL, 10, t)
        self.assertIn(tracker.status, ('tracking', 'fine'))

    def test_federated_mlp_pointer(self):
        """The same calibration also trains the MLP in Raft rounds; the cursor can follow it."""
        self.calibrate()
        deadline = time.time() + 25
        ready = False
        while time.time() < deadline and not ready:
            try:
                self.hub.request('PREDICT_POINTER ' + ' '.join(map(str, pointer_for(500, 500, self.rng))))
                ready = True
            except core.HubError:
                time.sleep(0.5)
        self.assertTrue(ready, 'the simulated hubs never committed an MLP model')
        raft = self.hub.request('RAFT')
        print(f'\n  MLP ready after rounds; RAFT {" ".join(raft)}')
        mouse = FakeMouse()
        tracker = core.Tracker(self.hub, mouse, WIDTH, HEIGHT, pointer_model='mlp')
        self.frames(tracker, (300, 700), core.NEUTRAL, 45, 0)
        self.assertEqual(tracker.pointer_used, 'mlp')
        error = math.hypot(mouse.position[0] - 0.3 * (WIDTH - 1), mouse.position[1] - 0.7 * (HEIGHT - 1))
        print(f'  MLP cursor {error:.0f} px from the target')
        self.assertLess(error, 150)
        auto = core.Tracker(self.hub, FakeMouse(), WIDTH, HEIGHT, pointer_model='auto')
        self.frames(auto, (300, 700), core.NEUTRAL, 5, 0)
        self.assertEqual(auto.pointer_used, 'mlp')

    def test_new_user_uses_shared_calibration(self):
        """A second person on the same hub, no calibration of their own (shared weight 1)."""
        self.calibrate()
        self.hub.request('NEW_USER')
        mouse = FakeMouse()
        tracker = core.Tracker(self.hub, mouse, WIDTH, HEIGHT, pointer_model='ridge')
        self.frames(tracker, (700, 300), core.NEUTRAL, 45, 0)
        self.assertIn(tracker.status, ('tracking', 'fine'))
        self.hub.request('LAMBDA 0')     # only their own calibration: none
        tracker = core.Tracker(self.hub, FakeMouse(), WIDTH, HEIGHT, pointer_model='ridge')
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
    return time.perf_counter() * 1000


if __name__ == '__main__':
    unittest.main(verbosity=2)
