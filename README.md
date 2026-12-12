# meshsync

A hands-free mouse you control with your face, whose calibration lives on a mesh of ESP32 boards.
Turn your head to move the cursor; wink, smile or open your mouth to click, drag and scroll, in any
app. The boards share what they learn over a direct radio link (ESP-NOW): no server, no internet,
and no video ever leaves the laptop.

[![Demo video: the dashboard while hub C is cut off, plus controlling apps by face](media/demo_dashboard.jpg)](media/meshsync_demo.mp4)

Check out the video in media -> meshsync_demo.mp4

## How it works

- **Laptop:** MediaPipe turns each webcam frame into 24 numbers (12 for gestures, 12 for head
  pose). The cursor follows head movement; only the numbers go to the ESP32 on USB.
- **Hub (ESP32):** recognizes your gesture from calibration totals and answers in about 18 ms.
- **Gesture calibration is a CRDT.** It is stored as running totals (count, sum, sum of squares)
  that add up in any order, so boards merge by gossip and every board ends up with exactly the
  model you'd get from all the data in one place. It keeps working when the mesh is split.
- **The shared pointer network uses Raft.** A small network is trained by federated averaging:
  each board trains on its own samples (they never leave it), the Raft leader averages the weights,
  and a version counts only once a majority stores it. A split minority can't make new versions.
- **Deletion:** "Delete my data" raises a per-user counter that reaches every board, including
  boards that were offline. Totals subtract the person exactly; the network is retrained without them.
- **Faulty radio handled end to end:** CRC32 on every slot, page and Raft packet, retries for
  missing pieces, idempotent merges, and atomic writes to flash.

| Face | Action |
|---|---|
| Wink left eye, hold | left click |
| Wink right eye, hold | right click |
| Smile, hold, relax | double click (hold longer: drag, next smile drops) |
| Mouth open + tilt head | scroll |
| Eyebrows up, hold 1 s | pause / resume |

## Run it

Requires macOS (Windows/Linux where pynput works), Python 3.12, [uv](https://docs.astral.sh/uv/)
and [PlatformIO](https://platformio.org).

```
uv venv app/.venv --python 3.12 --python-preference only-managed
uv pip install --python app/.venv -r app/requirements.txt
pio run -e native                                    # builds the simulator

app/.venv/bin/python app/handsfree.py --sim --new-user --calibrate      # three simulated boards
app/.venv/bin/python app/handsfree.py --port /dev/cu.usbserial-0001 --new-user --calibrate
```

Open **http://localhost:8000** for the dashboard: every board's data and model version, who is
leader, an event log, settings, and (with simulated boards) a switch to cut a board off.
macOS asks for **Camera** and **Accessibility** permission for the terminal app (without
Accessibility, the cursor moves but clicks are dropped). Settings are in `app/settings.py`.

<img src="media/boards.png" width="300" align="right" alt="Three ESP32 hubs labelled A, B and C on a desk in front of the laptop">

**Boards:** ESP32 dev boards (tested: ESP32-D0WD-V3, CP2102). Set `BOARD_LETTER` in
`firmware/config.h` for each, then flash with the Arduino IDE (esp32 core 3.x) or
`pio run -e esp32dev -t upload`. Members of the Raft group are set by `RAFT_MEMBERS` (A, B, C).
Any board in range can be the hub on USB; the others only need power. The photo shows the three
hubs used for this project.

<br clear="right">

## Tests and simulator

```
pio test -e native                        # 37 C++ tests
app/.venv/bin/python app/test_core.py     # 31 app tests (run pio run -e native first)
.pio/build/native/program --seeds 500     # gossip/CRDT: partitions, deletions, 20% loss
.pio/build/native/program --raft 200      # Raft + FedAvg: splits, reboots, deletion
app/.venv/bin/python app/fitts.py --label trackpad   # ISO 9241-9 pointing test
```

## Measured

| What | Result |
|---|---|
| Calibration sync between two real boards | 1.3 s |
| Laptop → board → laptop round trip | 18 ms typical, 41 ms worst |
| Simulator, CRDT: 500 runs with partitions and deletions | 500/500 converged, nothing resurrected or lost |
| Simulator, Raft: 200 runs with a 3/2 split, a reboot and a deletion | 200/200 safe; minority stalled, majority kept training; retrain after deletion 5.7 s avg |
| Pointer error, synthetic data (x1000 of screen) | ridge (CRDT) 39, central network 41, FedAvg network 87 |
| Free RAM on the ESP32 with everything running | 101 KB |

## Repository

```
app/                    desktop app: camera, gestures, cursor, dashboard server, Fitts test
firmware/               ESP32 sketch; face_app.* is the laptop <-> board protocol
firmware/src/meshstate/ library: CRDT slots, gossip sync, Raft + FedAvg (rounds.*), models
sim/                    simulator with a faulty radio, partitions and reboots
web/                    dashboard.html (desktop app), index.html (browser version), playground/
test/                   C++ tests
media/                  demo video
```

## Limits

- Deletions aren't authenticated: any board can delete anyone.
- Raft assumes every member hears every other member directly (one radio hop).
- About 30 people per mesh (64 calibration slots); tested on 3 real boards, larger meshes simulated.
- No secure aggregation: the Raft leader sees each board's weight update.
- Accuracy across many people and Fitts' law throughput aren't measured yet.

## License

MIT. MediaPipe files in `web/vendor/` are Apache-2.0.
