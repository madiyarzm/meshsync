"""Fitts' law pointing test (ISO 9241-9, multidirectional tapping), for any pointing device.

13 circles sit on a ring; click the highlighted one each time. The highlight jumps across the
ring, so every movement is about one ring-diameter long, in every direction. Four blocks:
two distances x two circle sizes. Use it the same way with the trackpad and with the head mouse.

    app/.venv/bin/python app/fitts.py --label trackpad
    app/.venv/bin/python app/fitts.py --label head_9dots      (with app/handsfree.py running)
    app/.venv/bin/python app/fitts.py --analyze data/fitts_*.csv

Results go to data/fitts_<label>_<time>.csv (one row per click). Esc stops (the blocks done so
far are saved).

What the numbers mean (Soukoreff & MacKenzie 2004, the standard way to compute them):
  - movement time (MT): time from one click to the next
  - effective width We = 4.133 x the spread (standard deviation) of where clicks landed along the
    movement direction: how precise the device really is, whatever the circle size
  - effective distance De = average distance actually moved
  - effective index of difficulty IDe = log2(De / We + 1), in bits
  - throughput TP = IDe / MT, in bits per second: higher is better; trackpads are usually 3-5
  - error rate: clicks outside the circle
"""

import argparse
import csv
import glob
import math
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')

CIRCLES = 13                      # odd, so the "jump across" order visits every circle
DISTANCES = [0.30, 0.55]          # ring diameter as a fraction of the screen height
WIDTHS = [36, 72]                 # circle diameters in screen points
COLUMNS = ['label', 'block', 'distance', 'width', 'trial', 'time_ms', 'movement_ms', 'click_x', 'click_y',
           'from_x', 'from_y', 'target_x', 'target_y', 'hit']


def circle_order(count=CIRCLES):
    """0, 7, 1, 8, 2, ... : each target is across the ring from the last one."""
    step = (count + 1) // 2
    return [(i * step) % count for i in range(count + 1)]  # back to the start: count movements


def ring_positions(center_x, center_y, diameter, count=CIRCLES):
    radius = diameter / 2
    return [(center_x + radius * math.sin(2 * math.pi * i / count),
             center_y - radius * math.cos(2 * math.pi * i / count)) for i in range(count)]


# ======================================================================================
# Analysis (no screen needed, tested in test_core.py)
# ======================================================================================

def analyze_block(rows):
    """rows: one block's clicks (the first click only starts it and is skipped by the caller).
    Returns a dict with MT, We, De, IDe, TP, errors, or None if too few clicks."""
    if len(rows) < 3:
        return None
    along, moved, times, misses = [], [], [], 0
    for row in rows:
        fx, fy = float(row['from_x']), float(row['from_y'])
        tx, ty = float(row['target_x']), float(row['target_y'])
        cx, cy = float(row['click_x']), float(row['click_y'])
        length = math.hypot(tx - fx, ty - fy)
        if length <= 0:
            continue
        ux, uy = (tx - fx) / length, (ty - fy) / length
        overshoot = (cx - tx) * ux + (cy - ty) * uy  # + = past the target, along the movement
        along.append(overshoot)
        moved.append(length + overshoot)
        times.append(float(row['movement_ms']))
        misses += 0 if int(row['hit']) else 1
    if len(along) < 3:
        return None
    effective_width = 4.133 * statistics.stdev(along)
    effective_distance = statistics.mean(moved)
    movement_s = statistics.mean(times) / 1000
    index = math.log2(effective_distance / effective_width + 1) if effective_width > 0 else float('nan')
    return {'n': len(along), 'mt_ms': movement_s * 1000, 'we': effective_width, 'de': effective_distance,
            'ide': index, 'tp': index / movement_s if movement_s > 0 else float('nan'),
            'error_rate': misses / len(along)}


def analyze_rows(rows):
    """Per block, then the mean throughput over blocks (ISO 9241-9's usual summary)."""
    blocks = {}
    for row in rows:
        if int(row['trial']) == 0:
            continue  # the first click starts the block
        blocks.setdefault((row['label'], int(row['block'])), []).append(row)
    results = {}
    for (label, block), block_rows in sorted(blocks.items()):
        result = analyze_block(block_rows)
        if result is not None:
            result.update(distance=float(block_rows[0]['distance']), width=float(block_rows[0]['width']))
            results.setdefault(label, []).append(result)
    return results


def print_report(results):
    print(f'{"device / condition":22} {"blocks":>6} {"clicks":>6} {"MT ms":>7} {"We px":>6} {"IDe":>5} '
          f'{"TP bit/s":>8} {"errors":>7}')
    for label, blocks in results.items():
        clicks = sum(b['n'] for b in blocks)
        errors = sum(b['error_rate'] * b['n'] for b in blocks) / clicks
        print(f'{label:22} {len(blocks):6d} {clicks:6d} {statistics.mean(b["mt_ms"] for b in blocks):7.0f} '
              f'{statistics.mean(b["we"] for b in blocks):6.1f} {statistics.mean(b["ide"] for b in blocks):5.2f} '
              f'{statistics.mean(b["tp"] for b in blocks):8.2f} {errors * 100:6.1f}%')


def load(paths):
    rows = []
    for pattern in paths:
        for path in sorted(glob.glob(pattern)):
            with open(path, newline='') as handle:
                rows.extend(csv.DictReader(handle))
    return rows


# ======================================================================================
# The test window
# ======================================================================================

class TappingTest:
    def __init__(self, root, label, repeats):
        import tkinter as tk
        self.root = root
        self.label = label
        self.width, self.height = root.winfo_screenwidth(), root.winfo_screenheight()
        root.title('Fitts test')
        root.attributes('-fullscreen', True)
        root.configure(bg='#f4f6f8')
        self.canvas = tk.Canvas(root, width=self.width, height=self.height, bg='#f4f6f8', highlightthickness=0)
        self.canvas.pack()
        self.blocks = [(d, w) for _ in range(repeats) for d in DISTANCES for w in WIDTHS]
        self.block = 0
        self.rows = []
        self.canvas.bind('<ButtonPress-1>', self.on_click)
        root.bind('<Escape>', lambda event: self.finish())
        self.start_block()

    def start_block(self):
        distance, width = self.blocks[self.block]
        self.circle_width = width
        self.positions = ring_positions(self.width / 2, self.height / 2, distance * self.height)
        self.order = circle_order()
        self.trial = 0
        self.last_ms = None
        self.from_point = None
        self.draw(f'Block {self.block + 1} of {len(self.blocks)}: click the blue circle to start.')

    def draw(self, text=''):
        c = self.canvas
        c.delete('all')
        target = self.order[self.trial]
        r = self.circle_width / 2
        for i, (x, y) in enumerate(self.positions):
            fill = '#2f6fd6' if i == target else '#dde2e8'
            c.create_oval(x - r, y - r, x + r, y + r, fill=fill, outline='')
        c.create_text(self.width / 2, 40, text=text or f'{self.label}   block {self.block + 1}/{len(self.blocks)}'
                      '   (Esc: stop)', font=('Helvetica', 18), fill='#5b6675')

    def on_click(self, event):
        now = time.monotonic() * 1000
        distance, width = self.blocks[self.block]
        tx, ty = self.positions[self.order[self.trial]]
        hit = math.hypot(event.x - tx, event.y - ty) <= width / 2
        fx, fy = self.from_point if self.from_point else (tx, ty)
        self.rows.append({'label': self.label, 'block': self.block, 'distance': round(distance * self.height),
                          'width': width, 'trial': self.trial, 'time_ms': round(now),
                          'movement_ms': round(now - self.last_ms) if self.last_ms is not None else 0,
                          'click_x': event.x, 'click_y': event.y, 'from_x': round(fx, 1), 'from_y': round(fy, 1),
                          'target_x': round(tx, 1), 'target_y': round(ty, 1), 'hit': 1 if hit else 0})
        self.last_ms = now
        self.from_point = (event.x, event.y)  # the next movement starts where this click landed
        self.trial += 1
        if self.trial < len(self.order):
            self.draw()
            return
        self.block += 1
        if self.block < len(self.blocks):
            self.start_block()
        else:
            self.finish()

    def finish(self):
        self.root.destroy()


def save(rows, label):
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, f'fitts_{label}_{time.strftime("%Y%m%d_%H%M%S")}.csv')
    with open(path, 'w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--label', help='what is being tested, e.g. trackpad, head_9dots, new_user_fed_3dots')
    parser.add_argument('--repeats', type=int, default=2, help='times each of the 4 blocks is run (default 2)')
    parser.add_argument('--analyze', nargs='+', metavar='CSV', help='report on saved results instead')
    args = parser.parse_args()
    if args.analyze:
        rows = load(args.analyze)
        if not rows:
            sys.exit('no rows found')
        print_report(analyze_rows(rows))
        return
    if not args.label:
        parser.error('give --label (or --analyze)')
    import tkinter as tk
    root = tk.Tk()
    test = TappingTest(root, args.label.replace(' ', '_'), args.repeats)
    root.mainloop()
    if test.rows:
        path = save(test.rows, test.label)
        print('saved', path)
        print_report(analyze_rows(test.rows))


if __name__ == '__main__':
    main()
