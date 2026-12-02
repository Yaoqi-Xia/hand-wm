"""Puts CircuitPython, the BNO085 library and the glove program on the Pico.

Run it with the Pico plugged in by USB (launcher 14_glove_setup_pico.bat):
  * Pico in BOOTSEL mode (drive RPI-RP2 / RP2350): installs CircuitPython first,
    then waits for the CIRCUITPY drive.
  * Pico already running CircuitPython (drive CIRCUITPY): updates the libraries
    and glove/pico/code.py only.
Downloads are cached in glove/cache. If a download fails, put the file there by
hand (any *.uf2, or a bundle *.zip) and run again.
"""
from __future__ import annotations

import ctypes
import json
import re
import shutil
import string
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
PICO_SRC = HERE / "pico"
LIBS = ["adafruit_bno08x", "adafruit_bus_device"]
UF2_BOARDS = {"RPI-RP2": "raspberry_pi_pico", "RP2350": "raspberry_pi_pico2"}


def drives() -> list[Path]:
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetErrorMode(1)  # no "insert a disk" pop-ups
        mask = ctypes.windll.kernel32.GetLogicalDrives()
        return [Path(f"{c}:\\") for i, c in enumerate(string.ascii_uppercase) if mask >> i & 1]
    return [p for p in Path("/media").glob("*/*")]


def find_drive(marker: str) -> Path | None:
    for d in drives():
        try:
            if (d / marker).exists():
                return d
        except OSError:
            pass
    return None


def fetch(url: str, dest: Path) -> Path:
    print(f"  downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "hand-wm-glove-setup"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dest)
    return dest


def github_latest(repo: str) -> dict:
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/releases/latest",
                                 headers={"User-Agent": "hand-wm-glove-setup"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def install_circuitpython(boot: Path) -> Path:
    info = (boot / "INFO_UF2.TXT").read_text(errors="ignore")
    board = next((b for k, b in UF2_BOARDS.items() if k in info), "raspberry_pi_pico")
    print(f"Pico is in BOOTSEL mode (drive {boot}), board: {board}")
    CACHE.mkdir(exist_ok=True)
    uf2 = next(iter(sorted(CACHE.glob(f"*{board}-*.uf2"))), None)
    if uf2 is None:
        try:
            ver = github_latest("adafruit/circuitpython")["tag_name"]
            name = f"adafruit-circuitpython-{board}-en_US-{ver}.uf2"
            uf2 = fetch(f"https://downloads.circuitpython.org/bin/{board}/en_US/{name}", CACHE / name)
        except Exception as e:
            sys.exit(f"\nERROR: could not download CircuitPython ({e}).\n"
                     f"Download the .UF2 by hand from https://circuitpython.org/board/{board}/\n"
                     f"and put it in {CACHE}, then run this again.")
    print(f"  copying {uf2.name} to the Pico (it restarts by itself)...")
    try:
        shutil.copyfile(uf2, boot / uf2.name)
    except OSError:
        pass  # the drive often disappears the moment the copy finishes
    print("  waiting for the CIRCUITPY drive", end="", flush=True)
    for _ in range(90):
        time.sleep(1)
        print(".", end="", flush=True)
        d = find_drive("boot_out.txt")
        if d:
            print()
            time.sleep(2)
            return d
    sys.exit("\nERROR: CIRCUITPY drive did not appear. Unplug and replug the Pico "
             "(without BOOTSEL), then run this again.")


def bundle_libs(cp_major: int) -> Path:
    """Returns a folder that contains the LIBS folders."""
    CACHE.mkdir(exist_ok=True)
    zips = sorted(CACHE.glob(f"adafruit-circuitpython-bundle-{cp_major}.x-mpy-*.zip")) \
        or sorted(CACHE.glob("adafruit-circuitpython-bundle-py-*.zip"))
    if zips:
        z = zips[-1]
    else:
        try:
            assets = github_latest("adafruit/Adafruit_CircuitPython_Bundle")["assets"]
            pick = [a for a in assets if a["name"].startswith(f"adafruit-circuitpython-bundle-{cp_major}.x-mpy-")] \
                or [a for a in assets if a["name"].startswith("adafruit-circuitpython-bundle-py-")]
            z = fetch(pick[0]["browser_download_url"], CACHE / pick[0]["name"])
        except Exception as e:
            print(f"  library bundle download failed ({e}); trying pip instead")
            return pip_libs()
    out = CACHE / z.stem
    if not out.exists():
        with zipfile.ZipFile(z) as zf:
            for m in zf.namelist():
                parts = m.split("/")
                if len(parts) > 2 and parts[1] == "lib" and parts[2].split(".")[0] in LIBS:
                    zf.extract(m, out)
    return next(out.glob("*/lib"))


def pip_libs() -> Path:
    out = CACHE / "pip_libs"
    if not (out / LIBS[0]).exists():
        wheels = CACHE / "wheels"
        subprocess.check_call([sys.executable, "-m", "pip", "download", "--no-deps", "-d", str(wheels),
                               "adafruit-circuitpython-bno08x", "adafruit-circuitpython-busdevice"])
        for w in wheels.glob("*.whl"):
            with zipfile.ZipFile(w) as zf:
                for m in zf.namelist():
                    if m.split("/")[0] in LIBS:
                        zf.extract(m, out)
    return out


def main():
    cp = find_drive("boot_out.txt")
    if cp is None:
        boot = find_drive("INFO_UF2.TXT")
        if boot is None:
            sys.exit("ERROR: no Pico found.\n"
                     "Hold the white BOOTSEL button on the Pico, plug in the USB cable, "
                     "release the button, then run this again.")
        cp = install_circuitpython(boot)
    boot_out = (cp / "boot_out.txt").read_text(errors="ignore")
    m = re.search(r"CircuitPython (\d+)\.", boot_out)
    major = int(m.group(1)) if m else 9
    print(f"CircuitPython {major}.x found on drive {cp}")

    src = bundle_libs(major)
    (cp / "lib").mkdir(exist_ok=True)
    for name in LIBS:
        for item in src.glob(name + "*"):
            dest = cp / "lib" / item.name
            print(f"  copying lib/{item.name}")
            if item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=True)
            else:
                shutil.copyfile(item, dest)
    print("  copying code.py")
    shutil.copyfile(PICO_SRC / "code.py", cp / "code.py")
    print("\nDONE. The Pico restarts the program by itself.")
    print("Its small green LED should blink fast (data) or slowly (sensor not found).")
    print("Next: double-click 15_glove_test.bat")


if __name__ == "__main__":
    main()
