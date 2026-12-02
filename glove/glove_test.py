"""Live check of the glove: prints what the Pico sends, as angles.

y / p / r here are the raw yaw / pitch / roll (degrees) of the BNO085 board
itself; which of them becomes the hand's yaw and palm roll is decided later,
once the sensor is strapped to the hand.
  game = gyro + accelerometer (no compass)    cmp = also uses the magnetometer
  flex = raw MCP3008 readings 0..1023: thumb, index, middle, ring, little
Press ESC (or close the window) to stop.
"""
from __future__ import annotations

import math
import sys
import time

import serial
from serial.tools import list_ports

PICO_VIDS = {0x239A, 0x2E8A}  # CircuitPython (Adafruit) and Raspberry Pi USB vendor ids


def find_port() -> str | None:
    for p in list_ports.comports():
        if p.vid in PICO_VIDS:
            return p.device
    return None


def euler_deg(i, j, k, w):
    roll = math.atan2(2 * (w * i + j * k), 1 - 2 * (i * i + j * j))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * j - k * i))))
    yaw = math.atan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k))
    return [math.degrees(a) for a in (yaw, pitch, roll)]


def esc_pressed() -> bool:
    if sys.platform != "win32":
        return False
    import msvcrt
    while msvcrt.kbhit():
        if msvcrt.getch() == b"\x1b":
            return True
    return False


def main(restart=True):
    port = find_port()
    if port is None:
        print("Pico not found. Is the USB cable plugged in? (Run 14_glove_setup_pico.bat first.)")
        print("Serial ports seen:", [f"{p.device} {p.description}" for p in list_ports.comports()])
        return 1
    try:
        ser = serial.Serial(port, 115200, timeout=0.2)
    except serial.SerialException as e:
        print(f"Cannot open {port}: {e}\nClose any other program using the Pico (another glove "
              "window, Thonny, Mu) and try again.")
        return 1
    print(f"Reading the glove on {port}. Turn the sensor slowly and watch the numbers. ESC to stop.")
    if restart:
        # Ctrl+C stops the Pico program, Ctrl+D restarts it, so its start-up
        # messages (and any error) are printed while we are listening.
        print("(restarting the Pico program to show its start-up messages)")
        ser.write(b"\x03")
        time.sleep(0.3)
        ser.write(b"\x04")
    print()
    count, t_rate, rate, last_data, last_print = 0, time.monotonic(), 0.0, time.monotonic(), 0.0
    angles, flex = None, None
    while not esc_pressed():
        line = ser.readline().decode(errors="ignore").strip()
        now = time.monotonic()
        if line.startswith("#"):
            print("\nPico says:", line[1:].strip())
        elif line.startswith("F,"):  # flex only (BNO085 missing)
            flex = [int(x) for x in line.split(",")[2:7]]
        elif line and not line.startswith("Q,"):
            print("\nPico:", line)  # REPL text, tracebacks, ...
        elif line.startswith("Q,"):
            v = line.split(",")
            if len(v) in (10, 15):
                g = [float(x) for x in v[2:6]]
                r = [float(x) for x in v[6:10]]
                angles = euler_deg(*g) + euler_deg(*r)
                flex = [int(x) for x in v[10:15]] or None
                count += 1
                last_data = now
        if now - t_rate >= 1.0:
            rate, count, t_rate = count / (now - t_rate), 0, now
        if now - last_print >= 0.1:
            last_print = now
            flex_txt = (" | flex" + "".join("%5d" % f for f in flex)) if flex else ""
            if now - last_data > 2.0:
                msg = "no data from the BNO085 for %.0f s" % (now - last_data) + flex_txt
            elif angles:
                msg = ("%3.0fHz | game y%7.1f p%6.1f r%7.1f | cmp y%7.1f p%6.1f r%7.1f"
                       % (rate, *angles)) + flex_txt
            else:
                msg = "waiting for data..."
            print("\r" + msg.ljust(110), end="", flush=True)
    ser.close()
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main(restart="--no-restart" not in sys.argv))
