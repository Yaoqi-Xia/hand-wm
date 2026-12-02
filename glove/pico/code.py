# Glove firmware for the Raspberry Pi Pico (CircuitPython).
#
# BNO085 on I2C0: SDA -> GP4, SCL -> GP5, VIN -> 3V3(OUT), GND -> GND.
# MCP3008 on SPI0: CLK <- GP18, DIN <- GP19, DOUT -> GP16, CS <- GP17,
#   VDD/VREF -> 3V3, AGND/DGND -> GND. Flex sensors on CH0..CH4
#   (thumb, index, middle, ring, little), each as a divider: 3V3 - flex - CHn - 47k - GND.
# One text line per sample goes to the PC over the USB serial port:
#   Q,<ms>,<gi>,<gj>,<gk>,<greal>,<ri>,<rj>,<rk>,<rreal>,<f0>,<f1>,<f2>,<f3>,<f4>
#   g* = game rotation vector (gyro + accelerometer, no compass)
#   r* = rotation vector (also uses the magnetometer / compass)
#   f* = raw flex readings 0..1023 (thumb .. little)
# While the BNO085 is missing, flex readings still come once a second as F,<ms>,<f0>..<f4>.
# Lines starting with "#" are status messages for humans.
# The Pico sends raw quaternions only; turning them into yaw / roll is done on
# the PC (glove/glove_test.py), so changing that mapping never needs a reflash.
import time

import board
import busio
import digitalio
from adafruit_bno08x import BNO_REPORT_GAME_ROTATION_VECTOR, BNO_REPORT_ROTATION_VECTOR
from adafruit_bno08x.i2c import BNO08X_I2C

SDA_PIN, SCL_PIN = board.GP4, board.GP5
I2C_HZ = 400_000
INTERVAL_US = 20_000  # ask the sensor for 50 reports per second
ADDRESSES = (0x4A, 0x4B)  # BNO085 address depends on the board's ADR/DI pin
FLEX_CHANNELS = (0, 1, 2, 3, 4)  # MCP3008 inputs: thumb, index, middle, ring, little

led = digitalio.DigitalInOut(board.LED)
led.direction = digitalio.Direction.OUTPUT

spi = busio.SPI(board.GP18, MOSI=board.GP19, MISO=board.GP16)
adc_cs = digitalio.DigitalInOut(board.GP17)
adc_cs.direction = digitalio.Direction.OUTPUT
adc_cs.value = True
_tx = bytearray(3)
_rx = bytearray(3)


def read_flex():
    """Raw MCP3008 readings (0..1023) of the flex channels. Without the chip
    wired these are meaningless (floating input), not an error."""
    while not spi.try_lock():
        pass
    try:
        spi.configure(baudrate=1_000_000, phase=0, polarity=0)
        out = []
        for ch in FLEX_CHANNELS:
            _tx[0] = 0x01                # start bit
            _tx[1] = (0x08 | ch) << 4    # single-ended, channel number
            _tx[2] = 0x00
            adc_cs.value = False
            spi.write_readinto(_tx, _rx)
            adc_cs.value = True
            out.append(((_rx[1] & 0x03) << 8) | _rx[2])
        return out
    finally:
        spi.unlock()


def scan(i2c):
    while not i2c.try_lock():
        pass
    try:
        return i2c.scan()
    finally:
        i2c.unlock()


def line_check():
    """Which I2C line has no pull-up? The sensor board pulls both lines up to its
    3.3V, which beats the Pico's weak internal pull-down; a line that reads low
    is not reaching a powered sensor board."""
    levels = {}
    for name, pin in (("SDA(GP4)", SDA_PIN), ("SCL(GP5)", SCL_PIN)):
        io = digitalio.DigitalInOut(pin)
        io.switch_to_input(pull=digitalio.Pull.DOWN)
        time.sleep(0.001)
        levels[name] = io.value
        io.deinit()
    text = ", ".join("%s=%s" % (k, "high" if v else "LOW") for k, v in levels.items())
    if not any(levels.values()):
        return text + " -> both low: sensor board has no power/GND, or both data wires are on the wrong pins"
    if not all(levels.values()):
        bad = [k for k, v in levels.items() if not v][0]
        return text + " -> only " + bad + " is low: check that one wire"
    return text + " -> both high now (loose contact?)"


def start_sensor():
    """Returns (i2c, bno) or (None, None) after printing what went wrong."""
    try:
        i2c = busio.I2C(SCL_PIN, SDA_PIN, frequency=I2C_HZ)
    except Exception as e:  # e.g. SDA/SCL stuck low: missing pull-ups or swapped wires
        print("# I2C bus error:", e)
        print("# line check:", line_check())
        return None, None
    found = scan(i2c)
    print("# I2C ok, devices seen:", [hex(a) for a in found])
    addr = None  # (CircuitPython's next() takes no default value)
    for a in ADDRESSES:
        if a in found:
            addr = a
            break
    if addr is None:
        print("# BNO085 not found. I2C devices seen:", [hex(a) for a in found],
              "- check VIN/GND/SDA/SCL wiring")
        i2c.deinit()
        return None, None
    print("# starting BNO085 at", hex(addr), "...")
    try:
        bno = BNO08X_I2C(i2c, address=addr)
        bno.enable_feature(BNO_REPORT_GAME_ROTATION_VECTOR, INTERVAL_US)
        bno.enable_feature(BNO_REPORT_ROTATION_VECTOR, INTERVAL_US)
    except Exception as e:
        print("# BNO085 found at", hex(addr), "but did not start:", e)
        i2c.deinit()
        return None, None
    print("# BNO085 ready at", hex(addr))
    return i2c, bno


def fmt(q):
    return ",".join("%.5f" % v for v in q)


print("# glove firmware started")
t0 = time.monotonic()
while True:
    i2c, bno = start_sensor()
    if bno is None:
        print("F,%d,%s" % (int((time.monotonic() - t0) * 1000), ",".join(str(v) for v in read_flex())))
        led.value = not led.value  # slow blink = waiting for the sensor
        time.sleep(1.0)
        continue
    n = 0
    last = None
    last_new = time.monotonic()
    try:
        while True:
            g = bno.game_quaternion
            if g == last:  # no new report yet; don't send duplicates
                if time.monotonic() - last_new > 2.0:
                    raise RuntimeError("no new reports for 2 s")
                time.sleep(0.002)
                continue
            last = g
            last_new = time.monotonic()
            r = bno.quaternion
            ms = int((time.monotonic() - t0) * 1000)
            flex = ",".join(str(v) for v in read_flex())
            print("Q,%d,%s,%s,%s" % (ms, fmt(g), fmt(r), flex))
            n += 1
            if n % 10 == 0:
                led.value = not led.value  # fast blink = data flowing
    except Exception as e:  # sensor reset, loose wire, ...
        print("# sensor error, restarting:", e)
        try:
            i2c.deinit()
        except Exception:
            pass
        time.sleep(0.5)
