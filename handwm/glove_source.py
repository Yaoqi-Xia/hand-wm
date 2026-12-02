"""BNO085 glove (Raspberry Pi Pico over USB serial) as a ControlSource add-on.

The glove gives the hand's yaw and palm roll; x, y and finger bends still come
from the keyboard or the camera (`apply()` overrides only yaw and roll).

Mounting: sensor board on the back of the hand, chip side up (away from the skin),
the printed Y arrow pointing to the fingertips.
Calibration (C, and automatically on the first sample) fixes the reference pose:
  yaw  = turning the hand about the axis that came out of the back of the hand at
         calibration (palm-down calibration: turning seen from above; hand upright
         facing the camera: turning like a clock hand, the camera mode's convention)
  roll = rotating the hand about the fingers' axis
The calibration pose maps to the virtual hand's home yaw and to `calib_roll`
(-pi/2 = palm down, 0 = vertical "chop").

Two orientation outputs of the BNO085 can be used, switchable at run time:
  game    = gyro + accelerometer: not disturbed by magnets, heading drifts slowly
  compass = also uses the magnetometer: no drift, but magnets / the laptop bend it
"""
from __future__ import annotations

import threading
import time

import numpy as np
import serial
from serial.tools import list_ports

from .control import ControlInput

PICO_VIDS = {0x239A, 0x2E8A}          # CircuitPython (Adafruit) and Raspberry Pi USB vendor ids
FORWARD = np.array([0.0, 1.0, 0.0])   # sensor axis along the fingers (printed Y arrow)
BACK = np.array([0.0, 0.0, 1.0])      # sensor axis out of the back of the hand


def find_port() -> str | None:
    for p in list_ports.comports():
        if p.vid in PICO_VIDS:
            return p.device
    return None


def quat_to_mat(i: float, j: float, k: float, w: float) -> np.ndarray:
    """Rotation matrix (sensor -> world) of a BNO08x quaternion given as (i, j, k, real)."""
    return np.array([
        [1 - 2 * (j * j + k * k), 2 * (i * j - k * w), 2 * (i * k + j * w)],
        [2 * (i * j + k * w), 1 - 2 * (i * i + k * k), 2 * (j * k - i * w)],
        [2 * (i * k - j * w), 2 * (j * k + i * w), 1 - 2 * (i * i + j * j)],
    ])


def hand_axes(q) -> tuple[np.ndarray, np.ndarray]:
    """World directions of the fingers and of the back of the hand."""
    R = quat_to_mat(*q)
    return R @ FORWARD, R @ BACK


def rel_angles(q, ref) -> tuple[float, float] | None:
    """(yaw, roll) in rad relative to the calibration axes `ref` = (fingers, back), or
    None when the fingers point (almost) along the yaw axis, where yaw is undefined.

    yaw: rotation of the fingers about the calibration back-of-hand axis.
    roll: right-hand rotation of the back of the hand about the current fingers' axis
          (palm turning up via the thumb side for a right hand), measured from where
          the back would face with no roll."""
    f0, b0 = ref
    f, b = hand_axes(q)
    fp = f - np.dot(f, b0) * b0
    if np.linalg.norm(fp) < 0.2:            # fingers within ~12 deg of the yaw axis
        return None
    no_roll = b0 - np.dot(b0, f) * f
    no_roll /= np.linalg.norm(no_roll)
    yaw = np.arctan2(np.dot(np.cross(f0, fp), b0), np.dot(f0, fp))
    roll = np.arctan2(np.dot(np.cross(no_roll, b), f), np.dot(no_roll, b))
    return float(yaw), float(roll)


def _wrap(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


class GloveSource:
    name = "glove_bno085"

    def __init__(self, port: str | None = None, home_yaw: float = 0.0,
                 calib_roll: float = -np.pi / 2, roll_limit: float = 1.75,
                 yaw_gain: float = 1.0, roll_gain: float = 1.0, use_compass: bool = False):
        port = port or find_port()
        if port is None:
            raise RuntimeError("Pico not found. Is the glove plugged in? (Try 15_glove_test.bat.)")
        self.port = port
        self.home_yaw, self.calib_roll, self.roll_limit = home_yaw, calib_roll, roll_limit
        self.yaw_gain, self.roll_gain = yaw_gain, roll_gain
        self.use_compass = use_compass
        self.ser = serial.Serial(port, 115200, timeout=0.2)
        # restart the Pico program so the sensor starts fresh and we see its messages
        self.ser.write(b"\x03")
        time.sleep(0.3)
        self.ser.write(b"\x04")

        self._lock = threading.Lock()
        # per mode: calibration axes, unwrapped [yaw, roll] since calibration (no jump
        # when an angle passes +-180 deg, e.g. palm turned from down to fully up) and
        # the last raw angles
        self._ref = {"game": None, "compass": None}
        self._cont = {"game": None, "compass": None}
        self._last = {"game": None, "compass": None}
        self._t = 0.0
        self._recalib = True
        self.flex = None
        self.samples = 0
        self.status = "starting the glove..."
        self.hz = 0.0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # ---------- public ----------
    @property
    def mode(self) -> str:
        return "compass" if self.use_compass else "game"

    def calibrate(self):
        self._recalib = True

    def toggle_compass(self):
        self.use_compass = not self.use_compass

    def angles(self, now: float):
        """(yaw, roll, valid, age) for the virtual hand."""
        with self._lock:
            a, t = self._cont[self.mode], self._t
        if a is None:
            return None
        yaw = self.home_yaw + self.yaw_gain * a[0]
        roll = self.calib_roll + self.roll_gain * a[1]
        roll = float(np.clip(roll, -self.roll_limit, self.roll_limit))
        return yaw, roll, now - t < 0.5, now - t

    def snapshot(self):
        """(t, samples, {"game": (yaw, roll), "compass": (yaw, roll)}, flex) with raw angles
        in rad since calibration (no gain, offset or limit), t = arrival time of the last
        sample, samples = number of samples so far; None before the first calibration."""
        with self._lock:
            if self._cont["game"] is None:
                return None
            return (self._t, self.samples,
                    {m: (float(a[0]), float(a[1])) for m, a in self._cont.items()},
                    self.flex)

    def apply(self, ci: ControlInput, now: float) -> ControlInput:
        """ci with yaw and roll replaced by the glove's (unchanged if the glove has no data)."""
        a = self.angles(now)
        if a is None:
            return ci
        yaw, roll, fresh, age = a
        return ControlInput(ci.timestamp, ci.x, ci.y, yaw, ci.bend,
                            data_age=max(ci.data_age, age), valid=ci.valid and fresh,
                            bends=ci.bends, roll=roll)

    def overlay_text(self, now: float) -> str:
        a = self.angles(now)
        if a is None:
            return f"glove: {self.status}"
        yaw, roll, fresh, _ = a
        return (f"glove ({self.mode}, {self.hz:.0f} Hz): yaw {np.degrees(yaw):+4.0f}  "
                f"roll {np.degrees(roll):+4.0f}{'' if fresh else '  NO DATA'}  C calibrate  M game/compass")

    def close(self):
        self._running = False
        self._thread.join(timeout=2)
        self.ser.close()

    # ---------- worker thread ----------
    def _loop(self):
        count, t_rate = 0, time.monotonic()
        while self._running:
            try:
                line = self.ser.readline().decode(errors="ignore").strip()
            except serial.SerialException as e:
                self.status = f"serial error: {e}"
                time.sleep(0.5)
                continue
            now = time.monotonic()
            if now - t_rate >= 1.0:
                self.hz, count, t_rate = count / (now - t_rate), 0, now
            if line.startswith("#"):
                self.status = line[1:].strip()
                print("glove:", self.status)
                continue
            if not line.startswith("Q,"):
                continue
            v = line.split(",")
            if len(v) not in (10, 15):
                continue
            try:
                g = [float(x) for x in v[2:6]]
                r = [float(x) for x in v[6:10]]
                flex = [int(x) for x in v[10:15]] or None
            except ValueError:
                continue
            count += 1
            with self._lock:
                self._t, self.flex = now, flex
                self.samples += 1
                if self._recalib:
                    for mode, q in (("game", g), ("compass", r)):
                        self._ref[mode] = hand_axes(q)
                        self._cont[mode] = np.zeros(2)
                        self._last[mode] = np.zeros(2)
                    self._recalib = False
                    print("glove: calibrated")
                    continue
                for mode, q in (("game", g), ("compass", r)):
                    a = rel_angles(q, self._ref[mode])
                    if a is None:       # fingers along the yaw axis: keep the last angles
                        continue
                    a = np.array(a)
                    self._cont[mode] += [_wrap(a[0] - self._last[mode][0]),
                                         _wrap(a[1] - self._last[mode][1])]
                    self._last[mode] = a
