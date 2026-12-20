"""
vf_cam.py - Pre-deposition temperature of the top layer in material extrusion
            (Topdon TC001, fixed camera).

Goal
    Measure the temperature of the top layer just before the next bead is deposited on
    it (the lowest temperature it reaches -> interlayer bonding -> strength).

Setup
    Camera fixed to the printer frame, 155.7 mm from the nozzle, tilted 10 deg down,
    looking at the wide face (10 mm) of an upright ISO 527-2 PEEK dogbone. The Creality
    K2 Plus bed moves DOWN one layer height per layer, so the top layer always sits at
    the same image row, just below the nozzle.

    TC001 gain: high gain covers about -20..150 C, low gain about 150..550 C. PEEK top
    layers are mostly above 150 C -> use low gain, otherwise readings saturate.

Measurement rectangle and top-layer row
    Place a rectangle a few rows tall over the top layer (below the nozzle/heater block).
    For every rectangle row the script averages the temperature over the rectangle
    columns and over time (while printing). The row with the highest average is the top
    layer = the MEASUREMENT ROW; its pixels are the measurement pixels.
    L locks the rectangle and the row (also done automatically after
    AUTO_LOCK_AFTER_LAYERS printed layers). Locked = always the same pixels; mouse and
    keys cannot change them. W saves them -> the same pixels are used in every print.

Pre-deposition temperature (T_pre)
    Every column of the measurement row is tracked on its own. After a bead has passed,
    the column cools down and its running minimum is tracked. When the temperature
    jumps up by more than DEPOSITION_RISE_C, the next bead has arrived: the running
    minimum just before the jump is that column's pre-deposition temperature T_pre.
    Ignored: samples below VALID_MIN_TEMP_C (background, cold toolhead parts in front
    of the part) and frames during z-hops.

Wall only (RECORD_ONLY_WALL = True, default)
    The camera sees the front face of the dogbone; the only bead on that face is the
    wall, and it is the first deposition after a layer change (seam = nearest: the wall
    runs alternately to the left and to the right). Per layer and pixel ONE value is
    recorded: T_pre just before the wall bead arrives. After the layer change all bead
    arrivals are collected; the wall is the shortest burst (at most WALL_SWEEP_S) in
    which the most different pixels get a bead - it sweeps across the whole face,
    infill only touches a few pixels. This also copes with Klipper reporting the new
    layer number up to ~2 s before the nozzle gets there. As soon as the wall has covered
    every visible pixel, nothing more is recorded until the next layer change.
    Per layer the wall is checked: wall_ok, pixels covered, direction (left/right),
    sweep quality, apparent speed, segments (2 = seam on the face), delay after the
    reported layer change.

    Per layer: T_pre_min (lowest pre-deposition temperature = main result),
    T_pre_mean / median / max over the wall pixels, n_events, T_row_min (lowest row
    temperature in the layer period, for comparison), T_peak (highest row temperature)
    and the wall columns. complete = 0 if the layer was not observed from start to end.

Focus check
    The inset (Z) shows the area around the rectangle and the vertical temperature
    profile through it. "edge" = temperature contrast / steepest row-to-row step: how
    many pixels the hot-to-cold edge is spread over. Sharp ~1-2 px, blurred 3+ px.

Printer link (Creality K2 Plus / Fluidd)
    Fluidd is the web front-end; the data comes from Moonraker (Klipper API). The
    script polls Moonraker for print state, file name, layer and Z. Layer source:
    print_stats.info.current_layer if the slicer sends it, otherwise derived from Z.
    OrcaSlicer -> Printer settings -> Machine G-code:
        Machine start G-code : SET_PRINT_STATS_INFO TOTAL_LAYER=[total_layer_count]
        Layer change G-code  : SET_PRINT_STATS_INFO CURRENT_LAYER={layer_num + 1}
    Test the link: python vf_cam.py --check-printer --printer http://<printer-ip>:7125

Usage
    python vf_cam.py [--device N] [--printer http://172.20.10.12:7125] [--record] [--no-auto-record]

    Left-drag      draw the rectangle (full frame, zoom panel or inset); click = move it there
    Right-click    probe point (shown temperature, used for C calibration)
    Arrows         move rectangle 1 px   +/-  width +-2 px   [ ]  height -+1 row
    L              lock / unlock rectangle + measurement row
    Z              zoom inset on/off     , .  inset zoom out/in
    C temp calibration   A colour range   P print summary   W save setup
    R start/stop recording   V/S start/stop video   ESC stop & save   Q abort (no save)

Output: one folder per recording (= per print), always the same file names
    sessions/<date>_<time>_<G-code name>/      (manual recordings: ..._manual)
        layers.csv        one row per finished layer (see above)          <- main result
        depositions.csv   one row per bead arrival: timestamp, layer, x, y, T_pre, T_after,
                          dt_since_prev_s, row_locked              (SAVE_DEPOSITIONS_CSV)
        frames.csv        every frame: timestamp, print_state, print_time_s, current_layer,
                          z_mm, zhop, rect_x, rect_y, rect_w, rect_h, row_y, row_locked, n_valid,
                          row_min, row_mean, row_max, rect_pixels (all rectangle pixels,
                          space separated, row by row)              (SAVE_FRAMES_CSV)
        info.json         setup, rectangle, row, print info (file, start time), column help
        video_<time>.avi  only if V was pressed while recording
        raw_frames.bin    optional full thermal frames (SAVE_RAW_FRAMES_HZ > 0)
    Changing the rectangle while recording does NOT create new files.
"""

import argparse
import csv
import datetime
import json
import math
import os
import re
import shutil
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# =====================================================================================
# Camera (Topdon TC001)
# =====================================================================================
SENSOR_WIDTH_PX = 256
SENSOR_HEIGHT_PX = 192
SENSOR_HFOV_DEG = 56.0
SENSOR_VFOV_DEG = 42.0
FREQUENCY = 25              # frame CSV logging rate [Hz]
DEVICE_ID = 2               # camera index of the TC001 (0 is usually the laptop webcam)
AUTO_FIND_CAMERA = True     # if DEVICE_ID is not a TC001, try the other indices
MAX_DEVICE_INDEX = 6
TC001_FRAME_BYTES = 384 * 256 * 2  # image half + thermal half, YUYV

# =====================================================================================
# Setup geometry
# =====================================================================================
CAMERA_DISTANCE_MM = 170.0  # camera -> nozzle, along the line of sight
CAMERA_TILT_DEG = 14.0      # camera tilted 10 deg from vertical = optical axis 10 deg below horizontal (looks down)
IMAGE_ROTATION_DEG = 90     # rotate the camera image clockwise (0/90/180/270) so "up" in the image = build direction
IMAGE_FLIP_HORIZONTAL = False

# =====================================================================================
# Print / specimen
# =====================================================================================
LAYER_HEIGHT_MM = 0.3
FIRST_LAYER_HEIGHT_MM = None  # None = same as LAYER_HEIGHT_MM
SPECIMEN_HEIGHT_MM = 65.0     # ISO 527-2 dogbone printed upright

# =====================================================================================
# Measurement
# =====================================================================================
RECT = None                   # (x, y, w, h) default before a setup is saved; None = 13 x 5 px in the image centre
VALID_MIN_TEMP_C = 60.0       # samples below this = background / toolhead in front (ignored). PEEK: can be raised to ~100
MIN_VALID_COLUMNS = 3         # fewer valid columns in the row -> no row statistics for that frame
AUTO_LOCK_AFTER_LAYERS = 10   # unlocked: lock rectangle + row automatically after this many printed layers (0 = never)
DEPOSITION_RISE_C = 25.0      # temperature jump above the running minimum that counts as a new bead
DEPOSITION_REFRACTORY_S = 0.3 # after a bead: no new event in that column for this long (a bead heats a pixel within
                              # 1-2 frames; longer values would hide a wall bead shortly after an infill pass)

# Wall measurement: the first deposition after a layer change is the wall, the only bead on the visible
# front face. Per layer and pixel ONE value is recorded: the temperature just before the wall bead arrives.
# After the layer change all bead arrivals are collected; the wall is the burst (WALL_SWEEP_S window) in which
# the most different pixels get a bead (it crosses the whole face, infill only touches a few pixels).
# Once the wall has covered every visible pixel, nothing more is recorded until the next layer change.
RECORD_ONLY_WALL = True       # False = old behaviour (every bead arrival is recorded)
WALL_SWEEP_S = 1.5            # the wall crosses the visible face within this time (seam on the face included)
WALL_GAP_S = 0.25             # a pause longer than this inside the wall = new segment (seam on the face: the
                              # wall covers one part, goes round the back, then covers the rest)
WALL_SEARCH_S = 6.0           # look for the wall at most this long after the layer change
LAYER_CHANGE_DELAY_S = 0.0    # ignore bead arrivals this long after the reported layer change (Klipper reads
                              # G-code ~0-2 s ahead of the motion; normally not needed thanks to WALL_SWEEP_S)
WALL_MIN_COVERAGE = 0.5       # wall_ok: at least this fraction of the visible row pixels got a wall bead
WALL_MIN_SWEEP = 0.7          # wall_ok: |correlation between pixel x and arrival time| (clean sweep across the face)
LAYER_START_GUARD_S = 1.0     # T_row_min: ignored after a layer change
LAYER_END_GUARD_S = 0.5       # T_row_min: ignored before the detected layer change (polling delay)
ZHOP_THRESHOLD_MM = 0.05      # Z above the filtered layer Z by more than this = z-hop (frame ignored)
SAVE_RAW_FRAMES_HZ = 0        # >0: also save full thermal frames at this rate (~100 kB per frame)
SAVE_FRAMES_CSV = True        # frames.csv: every frame incl. all rectangle pixels (raw data, largest file)
SAVE_DEPOSITIONS_CSV = True   # depositions.csv: every detected bead arrival
# layers.csv and info.json are always written

# =====================================================================================
# Temperature
# =====================================================================================
STANDARD_EMISSIVITY = 0.95
EMISSIVITY_MODE = "kelvin"    # "kelvin": T_K / eps^0.25 (physical), "legacy_celsius": T_C / eps^0.25 (as a_11)
REFLECTED_TEMP_C = None       # reflected ambient temperature; None = not compensated
CALIB_OFFSET = 0.0            # applied after emissivity: T = T_eps * CALIB_SCALE + CALIB_OFFSET
CALIB_SCALE = 1.0

# =====================================================================================
# Printer (Klipper / Moonraker, the API behind Fluidd)
# =====================================================================================
MOONRAKER_URL = "http://172.20.10.12:4408"         # e.g. "http://192.168.1.50:7125"; None = no printer link
MOONRAKER_API_KEY = None      # only needed if Moonraker requires authentication
MOONRAKER_POLL_S = 0.25
AUTO_RECORD_ON_PRINT = True   # start recording when a print starts, save when it ends
AUTO_VIDEO_ON_PRINT = False   # same for the video
Z_MEDIAN_SAMPLES = 3          # polls in the Z median filter (suppresses short z-hops)
READ_SLICER_SETTINGS = True   # at print start, read the slicer settings from the G-code file (saved in info.json)
SLICER_TAIL_BYTES = 400_000   # OrcaSlicer / Creality Print write their settings at the end of the G-code
SLICER_KEYS = [               # shown in the terminal and stored separately in info.json (the full list is stored too)
    "wall_loops", "outer_wall_speed", "inner_wall_speed", "sparse_infill_speed", "sparse_infill_pattern",
    "sparse_infill_density", "seam_position", "wall_sequence", "z_hop", "z_hop_types", "retract_lift_above",
    "retraction_length", "layer_height", "initial_layer_print_height", "outer_wall_line_width", "line_width",
    "nozzle_temperature", "nozzle_temperature_initial_layer", "hot_plate_temp", "textured_plate_temp",
    "chamber_temperature", "fan_min_speed", "fan_max_speed", "slow_down_for_layer_cooling", "slow_down_layer_time",
    "slow_down_min_speed", "filament_type", "filament_settings_id", "print_settings_id", "printer_settings_id",
]
LAYER_FROM_Z = False          # True: derive the layer from Z when the slicer sends no layer numbers.
                              # Off: the K2 Plus start sequence (homing, probing, purge) gives fake layers.

# =====================================================================================
# Display
# =====================================================================================
MAIN_SCALE = 3
DISPLAY_MIN_TEMP = 20.0       # fixed colour range of the thermal image (toggle auto with A)
DISPLAY_MAX_TEMP = 420.0      # PEEK: nozzle ~400 C
PLOT_MIN_TEMP = 30
PLOT_MAX_TEMP = 420
HISTORY_SECONDS = 60
ZOOM_PANEL_W = 380            # middle column: rectangle zoom (top) + status panel (bottom)
STATUS_PANEL_H = 507
PLOT_PANEL_W = 470            # right column: per-layer plot (top) + history plot (bottom)
ZOOM_PAD_PX = 4
ZOOM_MAX_SCALE = 24
INSET_SCALES = (4, 6, 8, 12, 16)  # zoom levels of the overlay inset (change with , and .)
INSET_SCALE = 8
INSET_W, INSET_H = 320, 176   # inset image size [display px]
INSET_PROFILE_W = 140         # vertical temperature profile next to the inset

SETUP_FILE = os.path.join(SCRIPT_DIR, "vf_cam_setup.json")
LOAD_SAVED_SETUP = True

FRAME_COLUMNS = [
    "timestamp", "print_state", "print_time_s", "current_layer", "z_mm", "z_live_mm", "zhop", "wall_state",
    "rect_x", "rect_y", "rect_w", "rect_h", "row_y", "row_locked", "n_valid", "row_min", "row_mean", "row_max",
    "rect_pixels",
]
DEPOSITION_COLUMNS = [
    "timestamp", "layer", "x", "y", "T_pre", "T_before", "T_after", "t_since_layer_change_s", "order_in_wall",
    "dt_since_prev_s", "row_locked",
]
WALL_COLUMNS = [
    "wall_ok", "wall_pixels", "wall_valid_pixels", "wall_coverage", "wall_direction", "wall_sweep",
    "wall_speed_mm_s", "wall_segments", "wall_duration_s", "wall_delay_s", "wall_note",
]
LAYER_COLUMNS = [
    "layer", "complete", "t_start", "t_end", "duration_s", "row_y", "row_locked", "n_events", "n_columns",
    "T_pre_min", "T_pre_mean", "T_pre_median", "T_pre_max", "T_row_min", "T_peak",
] + WALL_COLUMNS

FONT = cv2.FONT_HERSHEY_SIMPLEX
TEXT = (220, 220, 220)
C_MIN = (255, 170, 40)    # BGR: blue   - minimum / T_pre min
C_MEAN = (220, 220, 220)  # grey        - mean
C_MAX = (60, 60, 255)     # red         - max / peak
C_END = (0, 200, 255)     # orange      - T_pre mean
C_ROW = (255, 255, 0)     # cyan        - measurement row
C_EVENT = (0, 255, 0)     # green       - bead arrival (T_pre)

# waitKeyEx codes (Windows, Linux/GTK)
KEYS_LEFT = {2424832, 65361}
KEYS_UP = {2490368, 65362}
KEYS_RIGHT = {2555904, 65363}
KEYS_DOWN = {2621440, 65364}


def fmt(value, digits=3):
    return f"{value:.{digits}f}" if value is not None and np.isfinite(value) else ""


def apply_emissivity(temps_c, emissivity):
    """Grey-body correction of camera temperatures (camera assumes eps = 1)."""
    if emissivity >= 0.999:
        return temps_c
    if EMISSIVITY_MODE == "legacy_celsius":
        return temps_c / (emissivity ** 0.25)
    t_k = temps_c + 273.15
    if REFLECTED_TEMP_C is None:
        return t_k / (emissivity ** 0.25) - 273.15
    t_r = REFLECTED_TEMP_C + 273.15
    radiance = (t_k ** 4 - (1.0 - emissivity) * t_r ** 4) / emissivity
    return np.power(np.clip(radiance, 0.0, None), 0.25) - 273.15


def scale_mm_per_px():
    """(horizontal, vertical) mm per pixel on the vertical specimen face at the nozzle."""
    fh = (SENSOR_WIDTH_PX / 2) / math.tan(math.radians(SENSOR_HFOV_DEG / 2))
    fv = (SENSOR_HEIGHT_PX / 2) / math.tan(math.radians(SENSOR_VFOV_DEG / 2))
    if (IMAGE_ROTATION_DEG // 90) % 2 == 1:
        fh, fv = fv, fh
    tilt = math.radians(CAMERA_TILT_DEG)
    # vertical face seen under the tilt is foreshortened by cos(tilt)
    return CAMERA_DISTANCE_MM / fh, CAMERA_DISTANCE_MM / fv / math.cos(tilt)


def _open_capture(index, backend):
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 256)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 384)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc("Y", "U", "Y", "2"))
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
    return cap


def _delivers_tc001_frames(cap, tries=5):
    """True if the capture delivers raw TC001 frames; otherwise also returns what it got."""
    got = "no frames"
    for _ in range(tries):
        ok, frame = cap.read()
        if ok and frame is not None:
            if frame.size == TC001_FRAME_BYTES:
                return True, None
            got = f"{frame.size} bytes per frame, shape {frame.shape}"
    return False, got


def open_tc001(preferred=DEVICE_ID, backend=cv2.CAP_MSMF, auto_find=AUTO_FIND_CAMERA):
    """Open the TC001. Tries `preferred` first, then (optionally) the other indices."""
    order = [preferred]
    if auto_find:
        order += [i for i in range(MAX_DEVICE_INDEX) if i != preferred]
    for index in order:
        cap = _open_capture(index, backend)
        if cap is None:
            print(f"Camera {index}: cannot be opened")
            continue
        ok, got = _delivers_tc001_frames(cap)
        if ok:
            if index != preferred:
                print(f"TC001 found at device {index} (not {preferred}). Set DEVICE_ID = {index} or use --device {index}.")
            else:
                print(f"TC001 opened at device {index}")
            return cap, index
        print(f"Camera {index}: not a TC001 ({got})")
        cap.release()
    raise RuntimeError(
        f"No TC001 found (tried devices {order}). Is it plugged in and not used by another program "
        "(Topdon app, another script)?"
    )


def screen_size():
    try:
        import ctypes

        user32 = ctypes.windll.user32
        return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    except (AttributeError, OSError):
        return 1920, 1080


def nice_step(span, target_ticks=6):
    for step in (1, 2, 5, 10, 20, 25, 50, 100, 200, 500):
        if span / step <= target_ticks:
            return step
    return 1000


# =====================================================================================
# Printer link
# =====================================================================================
def normalise_printer_url(url):
    """'172.20.10.12:7125' -> 'http://172.20.10.12:7125'. Raises ValueError for unusable input."""
    url = url.strip().strip("\"'").rstrip("/")
    if "<" in url or ">" in url:
        raise ValueError(
            f"'{url}' still contains the placeholder. Replace <printer-ip> with the printer's IP address, "
            "e.g. --printer http://172.20.10.12:7125"
        )
    if "://" not in url:
        url = "http://" + url
    if not urllib.parse.urlparse(url).hostname:
        raise ValueError(f"'{url}' is not a valid address. Example: http://172.20.10.12:7125")
    return url


def describe_link_error(exc, url):
    """Plain-language explanation of a failed Moonraker request."""
    parsed = urllib.parse.urlparse(url)
    host, port = parsed.hostname, parsed.port or 80
    reason = getattr(exc, "reason", exc)
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code in (401, 403):
            return f"HTTP {exc.code}: Moonraker refuses this PC -> set MOONRAKER_API_KEY or add the PC to trusted_clients"
        if exc.code == 404:
            return f"HTTP 404: {host}:{port} is a web server but not Moonraker -> try port 7125"
        return f"HTTP {exc.code} from {host}:{port}"
    if isinstance(reason, socket.gaierror):
        return (
            f"cannot find '{host}' (address lookup failed). Use the printer's IP address "
            "(printer screen -> settings -> network, or the address you use to open Fluidd)"
        )
    if isinstance(reason, ConnectionRefusedError):
        return f"{host} answers, but nothing listens on port {port} -> wrong port (Moonraker is usually 7125)"
    if isinstance(reason, (socket.timeout, TimeoutError)) or "timed out" in str(reason):
        return (
            f"no answer from {host}:{port} -> wrong IP, printer off, or PC and printer on different networks "
            "(e.g. eduroam blocks device-to-device traffic)"
        )
    return f"{exc}"


class MoonrakerClient:
    """Polls Moonraker (Klipper API used by Fluidd) for print state, layer and Z height."""

    ACTIVE_STATES = ("printing", "paused")

    def __init__(self, url, api_key=None, poll_s=MOONRAKER_POLL_S, layer_height_mm=LAYER_HEIGHT_MM, first_layer_height_mm=None):
        self.url = normalise_printer_url(url)
        self.api_key = api_key
        self.poll_s = poll_s
        self.layer_height_mm = layer_height_mm
        self.first_layer_height_mm = first_layer_height_mm or layer_height_mm
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._z_window = deque(maxlen=Z_MEDIAN_SAMPLES)
        self._state = {
            "connected": False,
            "error": None,
            "state": None,
            "filename": None,
            "current_layer": None,
            "total_layer": None,
            "layer_source": None,
            "z_mm": None,       # last polled commanded Z (includes z-hops)
            "z_filt_mm": None,  # median filtered Z (layer height)
            "z_live_mm": None,  # physical Z from motion_report (not ahead of the motion)
            "print_start_epoch": None,
            "total_duration": None,
            "print_duration": None,
        }
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self._stop.set()

    def snapshot(self):
        with self._lock:
            return dict(self._state)

    def _query(self):
        req = urllib.request.Request(self.url + "/printer/objects/query?print_stats&gcode_move&motion_report")
        if self.api_key:
            req.add_header("X-Api-Key", self.api_key)
        with urllib.request.urlopen(req, timeout=2) as resp:
            return json.loads(resp.read().decode("utf-8"))["result"]["status"]

    def fetch_slicer_settings(self, filename, tail_bytes=SLICER_TAIL_BYTES):
        """All '; key = value' settings from the end of the G-code file (OrcaSlicer / Creality Print)."""
        url = self.url + "/server/files/gcodes/" + urllib.parse.quote(filename)
        req = urllib.request.Request(url, headers={"Range": f"bytes=-{tail_bytes}"})  # only the end of the file
        if self.api_key:
            req.add_header("X-Api-Key", self.api_key)
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()  # whole file if the server ignores the Range header
        text = data[-tail_bytes:].decode("utf-8", "replace")
        return {m.group(1): m.group(2) for m in re.finditer(r"^;\s*([A-Za-z0-9_]+)\s*=\s*(.*?)\s*$", text, re.M)}

    def _layer_from_z(self, z):
        if z is None or z <= 0:
            return None
        return max(1, int(round((z - self.first_layer_height_mm) / self.layer_height_mm)) + 1)

    def _run(self):
        was_active = False
        while not self._stop.is_set():
            t0 = time.time()
            try:
                status = self._query()
                ps = status.get("print_stats", {}) or {}
                gm = status.get("gcode_move", {}) or {}
                state = ps.get("state")
                active = state in self.ACTIVE_STATES
                info = ps.get("info") or {}

                pos = gm.get("gcode_position")
                z = float(pos[2]) if pos and len(pos) > 2 else None
                if not active:
                    self._z_window.clear()
                elif z is not None:
                    self._z_window.append(z)
                z_filt = float(np.median(self._z_window)) if self._z_window else z
                # physical position right now (gcode_move is ahead of the motion by Klipper's look-ahead)
                live = (status.get("motion_report") or {}).get("live_position")
                z_live = float(live[2]) if live and len(live) > 2 else None

                if info.get("total_layer"):
                    layer, source = info.get("current_layer"), "print_stats"
                elif active and LAYER_FROM_Z:
                    layer, source = self._layer_from_z(z_filt), "z_height"
                elif active:
                    layer, source = None, "none (slicer sends no layer numbers yet)"
                else:
                    layer, source = None, self._state["layer_source"]

                with self._lock:
                    if active and not was_active:
                        # new print (or connected mid-print): back-calculate the start time
                        self._state["print_start_epoch"] = time.time() - float(ps.get("total_duration") or 0.0)
                    self._state.update(
                        connected=True,
                        error=None,
                        state=state,
                        filename=ps.get("filename") or None,
                        current_layer=layer,
                        total_layer=info.get("total_layer"),
                        layer_source=source,
                        z_mm=z,
                        z_filt_mm=z_filt,
                        z_live_mm=z_live,
                        total_duration=ps.get("total_duration"),
                        print_duration=ps.get("print_duration"),
                    )
                was_active = active
            except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError) as exc:
                msg = describe_link_error(exc, self.url)
                with self._lock:
                    if self._state["connected"] or self._state["error"] != msg:
                        print(f"Printer link ({self.url}): {msg}")
                    self._state.update(connected=False, error=msg)
            self._stop.wait(max(0.0, self.poll_s - (time.time() - t0)))


# =====================================================================================
# Per-layer evaluation
# =====================================================================================
class LayerTracker:
    """Collects row statistics and bead-arrival events per layer period."""

    def __init__(self):
        self.layer = None
        self.t_start = None
        self.complete_start = False
        self.frames = []  # (t, row_min, row_max, usable)
        self.events = []  # (T_pre, x)

    def update(self, layer, t, stats, usable, complete_start, events):
        """Feed one frame. Returns the summary of the layer that just finished, or None."""
        finished = None
        if layer != self.layer:
            if self.layer is not None:
                finished = self.summarise(t, complete_end=layer is not None)
            self.layer = layer
            self.t_start = t
            self.complete_start = complete_start
            self.frames = []
            self.events = []
        if self.layer is not None:
            self.frames.append((t, stats[0], stats[2], 1.0 if usable else 0.0))
            self.events.extend((e["T_pre"], e["x"]) for e in events)
        return finished

    def add_events(self, events):
        """Events that belong to the current (still open) layer but were released late (wall mode)."""
        if self.layer is not None:
            self.events.extend((e["T_pre"], e["x"]) for e in events)

    def finish(self, t):
        """Close the current layer without a following layer (print end / recording stop)."""
        if self.layer is None:
            return None
        summary = self.summarise(t, complete_end=False)
        self.layer = None
        self.frames = []
        self.events = []
        return summary

    def running_pre(self):
        """(min, count) of T_pre in the current layer so far."""
        vals = [e[0] for e in self.events if np.isfinite(e[0])]
        return (min(vals) if vals else np.nan), len(vals)

    def summarise(self, t_end, complete_end):
        arr = np.array(self.frames, dtype=float).reshape(-1, 4)
        t = arr[:, 0]
        usable = arr[:, 3] > 0
        main = usable & (t >= self.t_start + LAYER_START_GUARD_S) & (t <= t_end - LAYER_END_GUARD_S)
        pre = np.array([e[0] for e in self.events if np.isfinite(e[0])], dtype=float)

        def safe(fn, v):
            return float(fn(v)) if v.size and np.isfinite(v).any() else np.nan

        return {
            "layer": self.layer,
            "complete": int(self.complete_start and complete_end),
            "t_start": self.t_start,
            "t_end": t_end,
            "duration_s": t_end - self.t_start,
            "n_frames": int(arr.shape[0]),
            "n_events": int(pre.size),
            "n_columns": len({e[1] for e in self.events}),
            "T_pre_min": safe(np.min, pre),
            "T_pre_mean": safe(np.mean, pre),
            "T_pre_median": safe(np.median, pre),
            "T_pre_max": safe(np.max, pre),
            "T_row_min": safe(np.nanmin, arr[main, 1]),
            "T_peak": safe(np.nanmax, arr[usable, 2]),
        }


# =====================================================================================
# Camera logger
# =====================================================================================
class IRCameraLogger:
    """Fixed TC001: top-layer row inside a rectangle, pre-deposition temperature per column."""

    def __init__(
        self,
        output_folder,
        device=DEVICE_ID,
        backend=cv2.CAP_MSMF,
        scale=MAIN_SCALE,
        colormap=cv2.COLORMAP_INFERNO,
        load_saved_setup=LOAD_SAVED_SETUP,
        printer_url=MOONRAKER_URL,
        auto_record=AUTO_RECORD_ON_PRINT,
    ):
        self.output_folder = output_folder  # one sub-folder per recording is created in here
        self.device = device
        self.backend = backend
        self.scale = scale
        self.colormap = colormap
        self.window_name = "TC001 top layer"

        self.rot_k = (IMAGE_ROTATION_DEG // 90) % 4
        if self.rot_k % 2:
            self.frame_w, self.frame_h = SENSOR_HEIGHT_PX, SENSOR_WIDTH_PX
        else:
            self.frame_w, self.frame_h = SENSOR_WIDTH_PX, SENSOR_HEIGHT_PX
        self.full_w = self.frame_w * self.scale
        self.full_h = self.frame_h * self.scale

        # Temperature
        self.emissivity = STANDARD_EMISSIVITY
        self.calib_offset = CALIB_OFFSET
        self.calib_scale = CALIB_SCALE
        self.layer_height_mm = LAYER_HEIGHT_MM
        self.first_layer_height_mm = FIRST_LAYER_HEIGHT_MM or LAYER_HEIGHT_MM

        # Rectangle / measurement row / probe
        self.rect = tuple(int(v) for v in RECT) if RECT else (self.frame_w // 2 - 6, self.frame_h // 2 - 2, 13, 5)
        self.row_index = None  # measurement row inside the rectangle (0 = top row)
        self.locked = False
        self.probe_point = (self.rect[0] + self.rect[2] // 2, self.rect[1] + self.rect[3] // 2)
        if load_saved_setup:
            self._load_setup()
        self.rect = self._normalise_rect(*self.rect)
        if self.row_index is None or not 0 <= self.row_index < self.rect[3]:
            self.row_index = self.rect[3] // 2
        self._reset_row_average()
        self._reset_columns()

        # Printer link
        self.printer = None
        if printer_url:
            self.printer = MoonrakerClient(
                printer_url,
                api_key=MOONRAKER_API_KEY,
                layer_height_mm=self.layer_height_mm,
                first_layer_height_mm=self.first_layer_height_mm,
            )
        self.auto_record = auto_record
        self.print_status = {}
        self.current_layer = None
        self._last_print_state = None
        self._saw_idle = False
        self._auto_recording = False

        # Layer evaluation
        self.tracker = LayerTracker()
        self._arm_wall(0.0, None)
        self.layer_results = []
        self.layer_changes = deque(maxlen=200)  # (t, layer) for the history plot
        self.history = deque(maxlen=int(HISTORY_SECONDS * FREQUENCY * 1.5))  # (t, min, mean, max)
        self.event_history = deque(maxlen=20000)  # (t, T_pre)

        # Recording
        self._lock = threading.Lock()
        self.recording = False
        self.csv_filename = None
        self._rec_dir = None
        self._frames_fh = self._frames_writer = None
        self._layers_fh = self._layers_writer = None
        self._dep_fh = self._dep_writer = None
        self._raw_fh = self._raw_index_fh = self._raw_index_writer = None
        self._rec_rect = None
        self._rec_frames = 0
        self._rec_layers = 0
        self._rec_events = 0
        self._raw_count = 0
        self.last_csv_time = 0
        self._last_raw_time = 0
        self.csv_interval_ms = int(1000 / FREQUENCY)

        self.record_video = False
        self.video_writer = None
        self.video_filename = None
        self.video_fps = 25.0
        self.video_start_time = None

        # Control
        self.stop_flag = False
        self.abort_requested = False
        self.force_abort = False

        # UI state
        self.slicer = {}  # slicer settings of the current print (read from the G-code)
        self.auto_range = False
        self.show_help = False
        self._rec_start_time = None
        self.show_inset = True
        self.inset_scale = INSET_SCALE
        self.latest_edge_width_px = np.nan
        self._drag_start = None
        self._drag_now = None
        self._zoom_crop = None
        self._pending_temp_cal = False
        self._status_msg = ""
        self._status_until = 0.0
        self._window_sized = False
        self.layout = {}
        self.latest_probe_temp = None
        self.latest_stats = (np.nan,) * 3

        self.thread = threading.Thread(target=self._run, daemon=True)

    # ---------------------------------------------------------------------------------
    # Control
    # ---------------------------------------------------------------------------------
    def start(self):
        if self.printer is not None:
            self.printer.start()
        self.thread.start()

    def shutdown(self):
        print("Shutting down IR camera...")
        self.stop_flag = True
        if self.printer is not None:
            self.printer.stop()
        if self.record_video:
            self.stop_video()
        if self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join()

    def start_video(self):
        if not self.record_video:
            ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            if self.recording and self._rec_dir:  # video goes into the recording folder
                self.video_filename = os.path.join(self._rec_dir, f"video_{ts_str}.avi")
            else:
                self.video_filename = os.path.join(self.output_folder, f"video_{ts_str}.avi")
            self.video_writer = None
            self.record_video = True
            self.video_start_time = time.time()
            print(f"Video recording started: {self.video_filename}")

    def stop_video(self):
        if self.record_video:
            self.record_video = False
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None
            self.video_start_time = None
            print("Video saved successfully.")

    # ---------------------------------------------------------------------------------
    # Rectangle / measurement row
    # ---------------------------------------------------------------------------------
    @property
    def row_y(self):
        return self.rect[1] + self.row_index

    def _normalise_rect(self, x, y, w, h):
        w = int(np.clip(w, 1, self.frame_w))
        h = int(np.clip(h, 1, self.frame_h))
        x = int(np.clip(x, 0, self.frame_w - w))
        y = int(np.clip(y, 0, self.frame_h - h))
        return x, y, w, h

    def _reset_columns(self):
        """Restart the per-column bead detection (new row or new rectangle)."""
        w = self.rect[2]
        self._col_min = np.full(w, np.nan)
        self._col_last = np.full(w, np.nan)  # last valid value of each pixel (T_before)
        self._col_last_event = np.full(w, np.nan)
        self._col_refractory = np.zeros(w)
        wall = getattr(self, "_wall", None)
        if wall is not None and wall["done"].size != w:  # rectangle width changed during a layer
            wall["done"] = np.zeros(w, dtype=bool)
            wall["valid_seen"] = np.zeros(w, dtype=bool)

    def _reset_row_average(self):
        self._row_sum = np.zeros(self.rect[3])
        self._row_cnt = 0
        self._row_start_layer = None

    def row_averages(self):
        return self._row_sum / self._row_cnt if self._row_cnt else None

    def _set_rect(self, x, y, w, h):
        if self.locked:
            self._set_status("Rectangle is LOCKED (same pixels every print). Press L to unlock.")
            return
        new_rect = self._normalise_rect(x, y, w, h)
        if new_rect == self.rect:
            return
        old_row_y = self.row_y
        self.rect = new_rect
        # keep the same image row if it is still inside the rectangle
        self.row_index = old_row_y - new_rect[1] if new_rect[1] <= old_row_y < new_rect[1] + new_rect[3] else new_rect[3] // 2
        self._reset_row_average()
        self._reset_columns()
        mm_h, mm_v = scale_mm_per_px()
        self._set_status(
            f"Rectangle ({new_rect[0]}, {new_rect[1]}) {new_rect[2]} x {new_rect[3]} px = "
            f"{new_rect[2] * mm_h:.1f} x {new_rect[3] * mm_v:.1f} mm"
        )
        # no new files: frames.csv stores the rectangle position/size in every row

    def toggle_lock(self):
        if self.locked:
            self.locked = False
            self._reset_row_average()
            self._set_status("UNLOCKED: rectangle editable, top-layer row is searched again.")
        else:
            self.locked = True
            self._set_status(f"LOCKED: rectangle {self.rect}, measurement row y = {self.row_y}. Press W to save.")

    def _update_row_selection(self, row_means, usable):
        """Top-layer row = row with the highest time-averaged temperature (while printing)."""
        if self.locked or not usable or not np.isfinite(row_means).all():
            return
        if self.printer is not None and (not self._printing() or self.current_layer is None):
            return  # only while layers are actually being printed (not heating / start sequence)
        if self._row_cnt == 0:
            self._row_start_layer = self.current_layer
        self._row_sum += row_means
        self._row_cnt += 1
        best = int(np.argmax(self._row_sum / self._row_cnt))
        if best != self.row_index:
            self.row_index = best
            self._reset_columns()

    def row_at_top_edge(self):
        """True if the hottest row is the top row of the rectangle (top layer may be above it)."""
        return self.rect[3] > 1 and self.row_averages() is not None and self.row_index == 0

    def _maybe_auto_lock(self):
        """Lock once the row has been averaged over AUTO_LOCK_AFTER_LAYERS observed layers."""
        if self.locked or AUTO_LOCK_AFTER_LAYERS <= 0 or self.current_layer is None or not self._row_cnt:
            return
        if self.row_at_top_edge():
            return  # the top layer is probably above the rectangle -> do not lock on a wrong row
        if self._row_start_layer is not None and self.current_layer - self._row_start_layer >= AUTO_LOCK_AFTER_LAYERS:
            self.locked = True
            self._set_status(
                f"Auto-LOCKED after {AUTO_LOCK_AFTER_LAYERS} observed layers: measurement row y = {self.row_y}. Press W to save."
            )

    # ---------------------------------------------------------------------------------
    # Setup
    # ---------------------------------------------------------------------------------
    def _setup_dict(self):
        mm_h, mm_v = scale_mm_per_px()
        return {
            "rect": list(self.rect),
            "row_index": self.row_index,
            "row_y": self.row_y,
            "locked": self.locked,
            "row_averages": None if self.row_averages() is None else [round(float(v), 2) for v in self.row_averages()],
            "probe_point": list(self.probe_point),
            "calib_offset": self.calib_offset,
            "calib_scale": self.calib_scale,
            # informative
            "rect_size_mm": [self.rect[2] * mm_h, self.rect[3] * mm_v],
            "mm_per_px_horizontal": mm_h,
            "mm_per_px_vertical": mm_v,
            "px_per_layer": self.layer_height_mm / mm_v,
            "layer_height_mm": self.layer_height_mm,
            "first_layer_height_mm": self.first_layer_height_mm,
            "specimen_height_mm": SPECIMEN_HEIGHT_MM,
            "camera_distance_mm": CAMERA_DISTANCE_MM,
            "camera_tilt_deg": CAMERA_TILT_DEG,
            "image_rotation_deg": IMAGE_ROTATION_DEG,
            "image_flip_horizontal": IMAGE_FLIP_HORIZONTAL,
            "emissivity": self.emissivity,
            "emissivity_mode": EMISSIVITY_MODE,
            "reflected_temp_c": REFLECTED_TEMP_C,
            "valid_min_temp_c": VALID_MIN_TEMP_C,
            "deposition_rise_c": DEPOSITION_RISE_C,
            "deposition_refractory_s": DEPOSITION_REFRACTORY_S,
            "auto_lock_after_layers": AUTO_LOCK_AFTER_LAYERS,
            "layer_start_guard_s": LAYER_START_GUARD_S,
            "layer_end_guard_s": LAYER_END_GUARD_S,
            "zhop_threshold_mm": ZHOP_THRESHOLD_MM,
        }

    def save_setup(self, path=SETUP_FILE):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self._setup_dict(), handle, indent=2)
        print(f"Setup saved: {path} (rect {self.rect}, row y {self.row_y}, {'locked' if self.locked else 'not locked'})")

    def _load_setup(self, path=SETUP_FILE):
        if not os.path.isfile(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError) as exc:
            print(f"Could not read setup file {path}: {exc}")
            return
        self.calib_offset = float(data.get("calib_offset", self.calib_offset))
        self.calib_scale = float(data.get("calib_scale", self.calib_scale))
        if data.get("image_rotation_deg", IMAGE_ROTATION_DEG) != IMAGE_ROTATION_DEG:
            print(
                f"Setup file was saved with image rotation {data.get('image_rotation_deg')} deg, now "
                f"{IMAGE_ROTATION_DEG} deg -> saved rectangle ignored, place it again and press W."
            )
            return
        if "rect" in data:
            self.rect = tuple(int(v) for v in data["rect"])
            self.row_index = data.get("row_index")
            self.locked = bool(data.get("locked", False))
        self.probe_point = tuple(int(v) for v in data.get("probe_point", self.probe_point))
        print(f"Loaded setup from {path} (rect {self.rect}, row {self.row_index}, {'LOCKED' if self.locked else 'not locked'})")

    def specimen_layers(self):
        """Number of layers of the specimen (SPECIMEN_HEIGHT_MM / layer height)."""
        return 1 + int(math.ceil((SPECIMEN_HEIGHT_MM - self.first_layer_height_mm) / self.layer_height_mm - 1e-9))

    def total_layers(self):
        total = self.print_status.get("total_layer")
        return int(total) if total else self.specimen_layers()

    def print_setup_summary(self):
        mm_h, mm_v = scale_mm_per_px()
        x, y, w, h = self.rect
        print("---- Top-layer IR setup ----")
        print(f"Frame              {self.frame_w} x {self.frame_h} px (rotation {IMAGE_ROTATION_DEG} deg)")
        print(f"Geometry           {CAMERA_DISTANCE_MM} mm line of sight to nozzle, tilt {CAMERA_TILT_DEG} deg down")
        print(f"Scale              {mm_h:.3f} mm/px horizontal, {mm_v:.3f} mm/px vertical on the face")
        print(f"Layer              {self.layer_height_mm} mm = {self.layer_height_mm / mm_v:.2f} px, specimen {SPECIMEN_HEIGHT_MM} mm = {self.total_layers()} layers")
        print(f"Rectangle          ({x}, {y}) {w} x {h} px = {w * mm_h:.1f} x {h * mm_v:.1f} mm  {'LOCKED' if self.locked else 'not locked'}")
        print(f"Measurement row    y = {self.row_y} (rectangle row {self.row_index})")
        print(f"Bead detection     rise >= {DEPOSITION_RISE_C} C, samples < {VALID_MIN_TEMP_C} C ignored")
        if self.printer is not None:
            print(f"Printer link       {self.printer.url}  (auto record: {self.auto_record})")
        else:
            print("Printer link       off -> no layer numbers (set MOONRAKER_URL or --printer)")
        print("----------------------------")

    def print_layer_table(self, last=15):
        avg = self.row_averages()
        if avg is not None:
            print("Row averages (rectangle rows, top -> bottom): " + "  ".join(f"{v:.1f}" for v in avg))
        if not self.layer_results:
            print("No finished layers yet.")
            return
        print(f"{'layer':>5} {'ok':>2} {'dur_s':>6} {'events':>6} {'T_pre_min':>9} {'T_pre_mean':>10} {'T_row_min':>9} {'T_peak':>7}")
        for r in self.layer_results[-last:]:
            print(
                f"{r['layer']:>5} {r['complete']:>2} {r['duration_s']:6.1f} {r['n_events']:>6} {r['T_pre_min']:9.1f} "
                f"{r['T_pre_mean']:10.1f} {r['T_row_min']:9.1f} {r['T_peak']:7.1f}"
            )

    # ---------------------------------------------------------------------------------
    # Temperatures
    # ---------------------------------------------------------------------------------
    def decode_frame(self, thermal):
        """Thermal half -> (raw uint16 counts, temperatures [C]) in the rotated image."""
        raw = thermal[..., 0].astype(np.uint16) | (thermal[..., 1].astype(np.uint16) << 8)
        if self.rot_k:
            raw = np.rot90(raw, -self.rot_k)  # clockwise
        if IMAGE_FLIP_HORIZONTAL:
            raw = raw[:, ::-1]
        raw = np.ascontiguousarray(raw)
        temps = apply_emissivity(raw / 64.0 - 273.15, self.emissivity)
        return raw, temps * self.calib_scale + self.calib_offset

    def _row_values(self, pix):
        row = pix[self.row_index]
        valid = np.isfinite(row)
        if VALID_MIN_TEMP_C is not None:
            valid &= row >= VALID_MIN_TEMP_C
        if valid.sum() < min(MIN_VALID_COLUMNS, row.size):
            return row, valid, (np.nan,) * 3
        v = row[valid]
        return row, valid, (float(v.min()), float(v.mean()), float(v.max()))

    def _detect_depositions(self, t, row, valid, usable):
        """Per column: running minimum since the last bead; a jump >= DEPOSITION_RISE_C = new bead."""
        v = np.where(valid & usable, row, np.nan)
        finite = np.isfinite(v)
        in_refractory = t < self._col_refractory
        rise = ~in_refractory & finite & np.isfinite(self._col_min) & (v - self._col_min >= DEPOSITION_RISE_C)

        x0 = self.rect[0]
        events = []
        for c in np.flatnonzero(rise):
            events.append(
                {
                    "t": t,
                    "c": int(c),
                    "x": x0 + int(c),
                    "y": self.row_y,
                    "T_pre": float(self._col_min[c]),      # lowest value since the previous bead
                    "T_before": float(self._col_last[c]),  # value in the last valid frame before the jump
                    "T_after": float(v[c]),
                    "dt_prev": t - self._col_last_event[c],
                }
            )
            self._col_last_event[c] = t
            self._col_refractory[c] = t + DEPOSITION_REFRACTORY_S

        # during/at a bead the minimum follows the signal; afterwards it tracks the cooling
        follow = (in_refractory | rise) & finite
        self._col_min = np.where(follow, v, np.fmin(self._col_min, v))
        self._col_last = np.where(finite, v, self._col_last)
        return events

    # ---------------------------------------------------------------------------------
    # Wall measurement: one value per pixel per layer, from the wall bead
    # ---------------------------------------------------------------------------------
    def _arm_wall(self, now, layer):
        """New layer: collect bead arrivals until the wall has passed the face."""
        w = self.rect[2]
        self._wall = {
            "layer": layer,
            "t_armed": now,
            "closed": layer is None,
            "note": "" if layer is not None else "no layer",
            "cands": [],                              # every bead arrival since the layer change
            "done": np.zeros(w, dtype=bool),          # pixels in the current wall burst (display)
            "valid_seen": np.zeros(w, dtype=bool),    # pixels that showed the part since the layer change
            "summary": None,
        }

    def wall_state(self):
        """'waiting', 'measuring', 'done' or 'off' (for display and frames.csv)."""
        wl = self._wall
        if not RECORD_ONLY_WALL or wl["layer"] is None:
            return "off"
        if wl["closed"]:
            return "done"
        return "measuring" if wl["cands"] else "waiting"

    @staticmethod
    def _densest_burst(cands):
        """The wall = the shortest time window (at most WALL_SWEEP_S) in which the largest number of
        different pixels get a bead. Returns the first bead of each pixel in that window.
        Shortest: infill passes just before or after the wall stay outside. Ties -> the earliest window."""
        if not cands:
            return []
        best_n = 0
        best = (0, 0, np.inf)  # start, end, span
        for j in range(len(cands)):
            seen = set()
            for i in range(j, len(cands)):
                span = cands[i]["t"] - cands[j]["t"]
                if span > WALL_SWEEP_S:
                    break
                seen.add(cands[i]["c"])
                n = len(seen)
                if n > best_n or (n == best_n and span < best[2] - 1e-9):
                    best_n, best = n, (j, i, span)
        seen, burst = set(), []
        for e in cands[best[0] : best[1] + 1]:
            if e["c"] not in seen:
                seen.add(e["c"])
                burst.append(e)
        return burst

    @staticmethod
    def _wall_segments(burst):
        """Split the wall into segments at pauses > WALL_GAP_S (seam on the face). Returns lists of events."""
        ordered = sorted(burst, key=lambda e: e["t"])
        segments, current = [], []
        for e in ordered:
            if current and e["t"] - current[-1]["t"] > WALL_GAP_S:
                segments.append(current)
                current = []
            current.append(e)
        if current:
            segments.append(current)
        return segments

    def wall_provisional(self):
        """(lowest T_pre, pixels) of the wall burst found so far in this layer (display only)."""
        burst = self._wall.get("burst", [])
        vals = [e["T_pre"] for e in burst if np.isfinite(e["T_pre"])]
        return (min(vals) if vals else np.nan), len(burst)

    def _update_wall(self, now, rises, valid):
        """Collect bead arrivals; returns the wall events once the wall is complete (else [])."""
        wl = self._wall
        if wl["closed"]:
            return []
        if wl["done"].size == valid.size:
            wl["valid_seen"] |= valid
        since_change = now - wl["t_armed"]
        added = False
        if since_change >= LAYER_CHANGE_DELAY_S:
            for e in rises:
                if e["c"] < wl["done"].size:
                    e["t_since_change"] = e["t"] - wl["t_armed"]
                    wl["cands"].append(e)
                    added = True

        if added or "burst" not in wl:  # only recalculate when a new bead arrived
            wl["burst"] = self._densest_burst(wl["cands"])
            wl["done"][:] = False
            for e in wl["burst"]:
                wl["done"][e["c"]] = True
        burst = wl["burst"]

        n_visible = int(wl["valid_seen"].sum())
        if burst and len(burst) >= n_visible:
            return self._close_wall(now, "all visible pixels")  # nothing more until the next layer
        if since_change > WALL_SEARCH_S:
            return self._close_wall(now, f"search time {WALL_SEARCH_S:.0f} s ended")
        return []

    def _close_wall(self, now, note):
        """Stop collecting for this layer, describe the wall sweep. Returns the wall events (once)."""
        wl = self._wall
        if wl["summary"] is not None:
            return []
        wl["closed"] = True
        wl["note"] = wl["note"] or note
        burst = self._densest_burst(wl["cands"]) if wl["layer"] is not None else []
        n = len(burst)
        n_valid = int(max(wl["valid_seen"].sum(), n))
        summary = {
            "wall_ok": 0,
            "wall_pixels": n,
            "wall_valid_pixels": n_valid,
            "wall_coverage": n / n_valid if n_valid else np.nan,
            "wall_direction": "",
            "wall_sweep": np.nan,
            "wall_speed_mm_s": np.nan,
            "wall_duration_s": np.nan,
            "wall_delay_s": (min(e["t"] for e in burst) - wl["t_armed"]) if burst else np.nan,
            "wall_segments": 0,
            "wall_note": wl["note"] if burst else (wl["note"] + ", no wall bead found").lstrip(", "),
        }
        k = 0.0
        segments = self._wall_segments(burst)
        summary["wall_segments"] = len(segments)
        if n >= 2:
            summary["wall_duration_s"] = float(np.ptp([e["t"] for e in burst]))
            # direction, sweep quality and speed per segment, weighted by the number of pixels
            corrs, slopes, weights = [], [], []
            for seg in segments:
                xs = np.array([e["x"] for e in seg], dtype=float)
                ts = np.array([e["t"] for e in seg], dtype=float)
                if len(seg) >= 2 and np.ptp(xs) > 0 and np.ptp(ts) > 0:
                    corrs.append(float(np.corrcoef(xs, ts)[0, 1]))  # +1 = to the right, -1 = to the left
                    slopes.append(np.polyfit(xs, ts, 1)[0])          # seconds per pixel (time is the noisy variable)
                    weights.append(len(seg))
            if corrs:
                sweep = float(np.average(corrs, weights=weights))
                k = float(np.average(slopes, weights=weights))
                summary["wall_sweep"] = sweep
                summary["wall_direction"] = "right" if sweep > 0 else "left"
                speeds = [scale_mm_per_px()[0] / abs(s) for s in slopes if s != 0]
                if speeds:
                    summary["wall_speed_mm_s"] = float(np.median(speeds))
        sweep_ok = not np.isfinite(summary["wall_sweep"]) or abs(summary["wall_sweep"]) >= WALL_MIN_SWEEP
        summary["wall_ok"] = int(
            n >= 3 and np.isfinite(summary["wall_coverage"]) and summary["wall_coverage"] >= WALL_MIN_COVERAGE and sweep_ok
        )
        wl["summary"] = summary

        # order along the wall: by arrival time, ties (same frame) in sweep direction
        burst.sort(key=lambda e: (e["t"], e["x"] if k >= 0 else -e["x"]))
        for i, e in enumerate(burst, start=1):
            e["order"] = i
            e["layer"] = wl["layer"]
        return burst

    def _finish_wall(self, now, note):
        """Close the wall of the current layer if still open. Returns (summary, newly released events)."""
        events = self._close_wall(now, note)
        return dict(self._wall["summary"]), events

    # ---------------------------------------------------------------------------------
    # Printer status
    # ---------------------------------------------------------------------------------
    def _printing(self):
        st = self.print_status
        return bool(st.get("connected")) and st.get("state") in MoonrakerClient.ACTIVE_STATES

    def _read_printer(self):
        if self.printer is None:
            return
        self.print_status = self.printer.snapshot()
        if not self.print_status["connected"]:
            return
        layer = self.print_status["current_layer"] if self._printing() else None
        # Klipper reports layer 0 after TOTAL_LAYER is set, i.e. during heating / start G-code
        self.current_layer = layer if layer is not None and layer >= 1 else None
        if not self._printing():
            self._saw_idle = True

    def _is_zhop(self):
        st = self.print_status
        if not st.get("connected") or st.get("z_mm") is None or st.get("z_filt_mm") is None:
            return False
        return st["z_mm"] > st["z_filt_mm"] + ZHOP_THRESHOLD_MM

    def _load_slicer_settings(self, filename):
        """Read the slicer settings of the print in the background (the camera keeps running)."""

        def worker():
            try:
                settings = self.printer.fetch_slicer_settings(filename)
            except (urllib.error.URLError, OSError, ValueError) as exc:
                print(f"Slicer settings not read from {filename}: {describe_link_error(exc, self.printer.url)}")
                return
            if not settings:
                print(f"No slicer settings found in {filename}")
                return
            self.slicer = settings
            self._report_slicer()

        threading.Thread(target=worker, daemon=True).start()

    def slicer_value(self, key):
        """First value of a slicer setting as float (multi-extruder lists '0.4,0.4' -> 0.4), else None."""
        raw = self.slicer.get(key)
        if raw is None:
            return None
        try:
            return float(str(raw).split(",")[0].strip().rstrip("%"))
        except ValueError:
            return None

    def _report_slicer(self):
        s = self.slicer
        walls, speed, zhop = self.slicer_value("wall_loops"), self.slicer_value("outer_wall_speed"), self.slicer_value("z_hop")
        lh = self.slicer_value("layer_height")
        print(
            f"Slicer: {s.get('print_settings_id', '?')} | walls {s.get('wall_loops', '?')} | outer wall "
            f"{s.get('outer_wall_speed', '?')} mm/s | seam {s.get('seam_position', '?')} | z-hop {s.get('z_hop', '?')} "
            f"({s.get('z_hop_types', '?')}) | layer {s.get('layer_height', '?')} mm | nozzle {s.get('nozzle_temperature', '?')} C"
        )
        if walls is not None and walls != 1:
            self._set_status(f"Slicer: {walls:.0f} walls - the measurement assumes 1 wall (first bead = visible wall)", 10)
        if lh is not None and abs(lh - self.layer_height_mm) > 1e-6:
            self._set_status(f"Slicer layer height {lh} mm differs from LAYER_HEIGHT_MM = {self.layer_height_mm} mm", 10)
        if zhop:
            print(f"Note: z-hop {zhop} mm is active (frames during a detected z-hop are ignored).")
        if speed:
            print(f"Expected wall speed {speed:.0f} mm/s - compare with wall_speed_mm_s in layers.csv.")

    def _auto_record_step(self):
        st = self.print_status
        if self.printer is None or not st.get("connected"):
            return
        state = st["state"]
        active = state in MoonrakerClient.ACTIVE_STATES
        was_active = self._last_print_state in MoonrakerClient.ACTIVE_STATES
        if active and not was_active:
            self.layer_results = []  # new print
            self.slicer = {}
            if READ_SLICER_SETTINGS and st.get("filename"):
                self._load_slicer_settings(st["filename"])
            if not self.locked:
                self._reset_row_average()
            self._reset_columns()
            if self.auto_record and not self.recording:
                self._set_status(f"Print started ({st['filename']}) -> recording")
                self.start_recording()
                if AUTO_VIDEO_ON_PRINT:
                    self.start_video()
                self._auto_recording = True
        elif not active and was_active and self.auto_record and self._auto_recording:
            self._set_status(f"Print {state} -> recording saved")
            self.stop_recording()
            if AUTO_VIDEO_ON_PRINT:
                self.stop_video()
            self._auto_recording = False
        self._last_print_state = state

    def _print_meta(self):
        st = self.print_status or {}
        start = st.get("print_start_epoch")
        return {
            "moonraker_url": None if self.printer is None else self.printer.url,
            "filename": st.get("filename"),
            "state": st.get("state"),
            "print_start_epoch": start,
            "print_start_local": None if start is None else datetime.datetime.fromtimestamp(start).isoformat(timespec="seconds"),
            "total_layer": st.get("total_layer"),
            "layer_source": st.get("layer_source"),
        }

    def _on_layer_finished(self, summary):
        for key in WALL_COLUMNS:  # wall columns are empty when RECORD_ONLY_WALL is off
            summary.setdefault(key, "")
        summary["row_y"] = self.row_y
        summary["row_locked"] = int(self.locked)
        self.layer_results.append(summary)
        r = summary
        wall = ""
        if RECORD_ONLY_WALL:
            wall = (
                f"  wall {'OK ' if r['wall_ok'] else 'BAD'} {r['wall_pixels']}/{r['wall_valid_pixels']} px "
                f"{r['wall_direction'] or '-'} {fmt(r['wall_speed_mm_s'], 0) or '-'} mm/s  ({r['wall_note']})"
            )
        print(
            f"Layer {r['layer']:>4}: T_pre min {r['T_pre_min']:6.1f} C  mean {r['T_pre_mean']:6.1f} C  "
            f"({r['n_events']} beads)  ({r['duration_s']:.1f} s){wall}"
        )
        with self._lock:
            if self.recording and self._layers_writer is not None:
                self._layers_writer.writerow(
                    [fmt(r[k]) if isinstance(r[k], float) else r[k] for k in LAYER_COLUMNS]
                )
                self._layers_fh.flush()
                self._rec_layers += 1

    def _on_events(self, events):
        current = "" if self.current_layer is None else self.current_layer
        for e in events:
            self.event_history.append((e["t"], e["T_pre"]))
        with self._lock:
            if not (self.recording and self._dep_writer is not None and events):
                return
            for e in events:
                self._dep_writer.writerow(
                    [
                        int(round(e["t"] * 1000)), e.get("layer", current), e["x"], e["y"],
                        fmt(e["T_pre"]), fmt(e["T_before"]), fmt(e["T_after"]),
                        fmt(e.get("t_since_change")), e.get("order", ""), fmt(e["dt_prev"]), int(self.locked),
                    ]
                )
                self._rec_events += 1

    # ---------------------------------------------------------------------------------
    # Recording (files are written while recording -> nothing lost on a crash)
    # ---------------------------------------------------------------------------------
    def _recording_name(self):
        """Folder name: <date>_<time>_<G-code file name> (or _manual)."""
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        gcode = self.print_status.get("filename") if self._printing() else None
        label = os.path.splitext(os.path.basename(gcode))[0] if gcode else "manual"
        label = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in label)[:40]
        return f"{ts}_{label}"

    def start_recording(self):
        with self._lock:
            if self.recording:
                return
            folder = os.path.join(self.output_folder, self._recording_name())
            candidate, n = folder, 2
            while os.path.exists(candidate):
                candidate = f"{folder}_{n}"
                n += 1
            folder = candidate
            os.makedirs(folder)
            self._rec_dir = folder
            self._rec_rect = self.rect

            if SAVE_FRAMES_CSV:
                self._frames_fh = open(os.path.join(folder, "frames.csv"), "w", newline="", encoding="utf-8")
                self._frames_writer = csv.writer(self._frames_fh)
                self._frames_writer.writerow(FRAME_COLUMNS)
            self._layers_fh = open(os.path.join(folder, "layers.csv"), "w", newline="", encoding="utf-8")
            self._layers_writer = csv.writer(self._layers_fh)
            self._layers_writer.writerow(LAYER_COLUMNS)
            if SAVE_DEPOSITIONS_CSV:
                self._dep_fh = open(os.path.join(folder, "depositions.csv"), "w", newline="", encoding="utf-8")
                self._dep_writer = csv.writer(self._dep_fh)
                self._dep_writer.writerow(DEPOSITION_COLUMNS)
            if SAVE_RAW_FRAMES_HZ > 0:
                self._raw_fh = open(os.path.join(folder, "raw_frames.bin"), "wb")
                self._raw_index_fh = open(os.path.join(folder, "raw_frames_index.csv"), "w", newline="", encoding="utf-8")
                self._raw_index_writer = csv.writer(self._raw_index_fh)
                self._raw_index_writer.writerow(["frame", "timestamp", "current_layer", "z_mm"])

            self._rec_frames = self._rec_layers = self._rec_events = self._raw_count = 0
            self.last_csv_time = self._last_raw_time = 0
            self._write_info_json()
            self.recording = True
            self._rec_start_time = time.time()
            self.csv_filename = os.path.join(folder, "frames.csv")
        print(f"Recording started: {folder}")

    def stop_recording(self):
        if self.recording and self.tracker.layer is not None:
            # write the unfinished layer (complete = 0)
            now = time.time()
            wall = None
            if RECORD_ONLY_WALL:
                wall, wall_events = self._finish_wall(now, "recording stopped")
                self.tracker.add_events(wall_events)
                self._on_events(wall_events)
            summary = self.tracker.finish(now)
            if summary is not None:
                if wall is not None:
                    summary.update(wall)
                self._on_layer_finished(summary)
        with self._lock:
            if not self.recording:
                return
            self.recording = False
            for fh in (self._frames_fh, self._layers_fh, self._dep_fh, self._raw_fh, self._raw_index_fh):
                if fh is not None:
                    fh.close()
            self._frames_fh = self._frames_writer = None
            self._layers_fh = self._layers_writer = None
            self._dep_fh = self._dep_writer = None
            self._raw_fh = self._raw_index_fh = self._raw_index_writer = None

            if self.force_abort:
                shutil.rmtree(self._rec_dir, ignore_errors=True)
                print(f"Abort active, recording deleted: {self._rec_dir}")
                return
            self._write_info_json()
        print(
            f"Recording saved: {self._rec_dir}  ({self._rec_frames} frames, "
            f"{self._rec_events} bead events, {self._rec_layers} layers)"
        )

    def _write_info_json(self):
        x, y, w, h = self._rec_rect
        meta = {
            "files": {
                "layers.csv": "one row per layer: pre-deposition temperature (main result)",
                "depositions.csv": "one row per detected bead arrival" if SAVE_DEPOSITIONS_CSV else "disabled",
                "frames.csv": "one row per camera frame (raw data)" if SAVE_FRAMES_CSV else "disabled",
                "info.json": "this file",
            },
            "setup": self._setup_dict(),
            "rect_at_record_start": {"x": x, "y": y, "w": w, "h": h},
            "print": self._print_meta(),
            "slicer_settings": {k: self.slicer[k] for k in SLICER_KEYS if k in self.slicer},
            "slicer_settings_all": self.slicer,
            "frames_written": self._rec_frames,
            "deposition_events_written": self._rec_events,
            "layers_written": self._rec_layers,
            "frame_columns": {
                "timestamp": "epoch time [ms] (PC clock)",
                "print_state": "Moonraker print_stats.state",
                "print_time_s": "seconds since print start (incl. pauses)",
                "current_layer": "layer from printer (print_stats or Z height)",
                "z_mm": "last polled commanded Z [mm], unfiltered",
                "z_live_mm": "physical Z from motion_report (gcode Z runs ahead of the motion)",
                "zhop": "1 = z-hop detected (frame ignored)",
                "wall_state": "waiting = layer changed, wall not seen yet; measuring = wall bead passing; "
                "done = wall recorded, nothing more until the next layer; off = no layer / wall mode off",
                "rect_x, rect_y, rect_w, rect_h": "rectangle in this frame (top-left pixel, size)",
                "row_y, row_locked": "image row used as top layer, 1 = locked",
                "n_valid": f"row pixels >= {VALID_MIN_TEMP_C} C",
                "row_min/mean/max": "statistics over the valid pixels of the measurement row",
                "rect_pixels": "all rectangle pixel temperatures [C], space separated, row by row "
                "(rect_h rows of rect_w values, top row first). "
                "Python: np.array(s.split(), float).reshape(rect_h, rect_w)",
            },
            "deposition_columns": {
                "timestamp": "epoch time [ms] when the bead arrived",
                "layer": "layer being deposited (T_pre = temperature of the layer below)",
                "x, y": "image pixel",
                "T_pre": "lowest temperature of this pixel since the previous bead = pre-deposition temperature",
                "T_after": "temperature in the frame the jump was detected",
                "dt_since_prev_s": "time since the previous bead at this pixel",
                "T_before": "temperature of this pixel in the last valid frame before the jump",
                "t_since_layer_change_s": "time between the reported layer change and this bead",
                "order_in_wall": "1 = first pixel reached by the wall in this layer, 2 = second, ...",
                "note": "with RECORD_ONLY_WALL only the first bead per pixel after each layer change "
                "(the wall on the front face) is recorded",
            },
            "wall_columns (layers.csv)": {
                "wall_ok": "1 = clean sweep across the face (coverage >= WALL_MIN_COVERAGE and |wall_sweep| >= WALL_MIN_SWEEP)",
                "wall_pixels / wall_valid_pixels": "pixels with a wall bead / pixels of the part seen in the row",
                "wall_direction": "direction of the wall across the image: right or left (alternates with seam = nearest)",
                "wall_sweep": "rank correlation pixel x vs arrival time (+1 right, -1 left, ~0 no sweep)",
                "wall_speed_mm_s": "apparent speed of the wall across the face",
                "wall_delay_s": "time from the reported layer change to the first wall pixel",
                "wall_segments": "1 = one sweep across the face; 2 = seam on the face (wall split in two parts)",
            },
        }
        if SAVE_RAW_FRAMES_HZ > 0:
            meta["files"]["raw_frames.bin"] = "full thermal frames (index in raw_frames_index.csv)"
            meta["raw_frames"] = {
                "dtype": "uint16 little endian",
                "shape_per_frame": [self.frame_h, self.frame_w],
                "frames": self._raw_count,
                "temperature": "T[C] = raw / 64 - 273.15 (camera value, before emissivity and calibration)",
                "rate_hz": SAVE_RAW_FRAMES_HZ,
            }
        with open(os.path.join(self._rec_dir, "info.json"), "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)

    def _log_frame(self, now_ms, pix, stats, n_valid, zhop, raw):
        st = self.print_status
        state = st.get("state") or ""
        start = st.get("print_start_epoch")
        active = state in MoonrakerClient.ACTIVE_STATES
        print_time = fmt(now_ms / 1000.0 - start) if active and start is not None else ""
        layer = "" if self.current_layer is None else self.current_layer
        z = fmt(st.get("z_mm")) if st.get("connected") else ""
        z_live = fmt(st.get("z_live_mm")) if st.get("connected") else ""
        wall_state = self.wall_state()
        rx, ry, rw, rh = self.rect

        with self._lock:
            if not self.recording:
                return
            if self._frames_writer is not None and now_ms - self.last_csv_time >= self.csv_interval_ms:
                row = [now_ms, state, print_time, layer, z, z_live, int(zhop), wall_state,
                       rx, ry, rw, rh, self.row_y, int(self.locked), n_valid]
                row += [fmt(s) for s in stats] + [" ".join(fmt(t, 2) for t in pix.ravel())]
                self._frames_writer.writerow(row)
                self._rec_frames += 1
                self.last_csv_time = now_ms
                if self._rec_frames % FREQUENCY == 0:
                    self._frames_fh.flush()
                    if self._dep_fh is not None:
                        self._dep_fh.flush()

            if self._raw_fh is not None and now_ms - self._last_raw_time >= 1000.0 / SAVE_RAW_FRAMES_HZ:
                self._raw_fh.write(raw.astype("<u2").tobytes())
                self._raw_index_writer.writerow([self._raw_count, now_ms, layer, z])
                self._raw_count += 1
                self._last_raw_time = now_ms

    def _ensure_video_writer(self, frame_size):
        if self.force_abort or not self.record_video:
            return False
        if self.video_filename is None:
            self.start_video()
        if self.video_writer is None:
            os.makedirs(os.path.dirname(self.video_filename), exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            self.video_writer = cv2.VideoWriter(self.video_filename, fourcc, self.video_fps, frame_size)
            if not self.video_writer.isOpened():
                self.video_writer.release()
                self.video_writer = None
                self.record_video = False
                raise RuntimeError(f"Unable to open video writer for {self.video_filename}")
        return True

    # ---------------------------------------------------------------------------------
    # Drawing
    # ---------------------------------------------------------------------------------
    def _set_status(self, msg, seconds=6.0):
        self._status_msg = msg
        self._status_until = time.time() + seconds
        print(msg)

    @staticmethod
    def _hms(seconds):
        seconds = max(0, int(seconds))
        hours, rest = divmod(seconds, 3600)
        minutes, secs = divmod(rest, 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    @staticmethod
    def _text(img, text, org, scale=0.5, color=TEXT, thick=1):
        cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)

    @staticmethod
    def _fit(text, max_px, scale=0.5, thick=1):
        """Shorten text with '..' so it fits max_px."""
        if cv2.getTextSize(text, FONT, scale, thick)[0][0] <= max_px:
            return text
        while text and cv2.getTextSize(text + "..", FONT, scale, thick)[0][0] > max_px:
            text = text[:-1]
        return text + ".."

    def _render_thermal(self, temps):
        if self.auto_range:
            lo, hi = np.percentile(temps, [1, 99])
            hi = max(hi, lo + 1.0)
        else:
            lo, hi = DISPLAY_MIN_TEMP, DISPLAY_MAX_TEMP
        gray = np.clip((temps - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        return cv2.applyColorMap(gray, self.colormap), (float(lo), float(hi))

    def _drag_rect(self):
        if self._drag_start is None or self._drag_now is None:
            return None
        (ax, ay), (bx, by) = self._drag_start, self._drag_now
        return int(min(ax, bx)), int(min(ay, by)), int(max(ax, bx)), int(max(ay, by))

    def _draw_rect_and_row(self, img, x0, y0, z, thick=1):
        """Rectangle (green) and measurement row (cyan) in a view with origin (x0, y0) and scale z."""
        rx, ry, rw, rh = self.rect
        cv2.rectangle(img, ((rx - x0) * z, (ry - y0) * z), ((rx + rw - x0) * z - 1, (ry + rh - y0) * z - 1), (0, 255, 0), thick)
        cv2.rectangle(img, ((rx - x0) * z, (self.row_y - y0) * z), ((rx + rw - x0) * z - 1, (self.row_y + 1 - y0) * z - 1), C_ROW, thick)

    # --- recording banner -------------------------------------------------------------
    def _draw_banner(self, width, height):
        banner = np.zeros((height, width, 3), dtype=np.uint8)
        now = time.time()
        cy = height // 2
        if self.recording:
            banner[:] = (0, 0, 175)  # red
            if int(now * 2) % 2 == 0:  # blinking dot
                cv2.circle(banner, (26, cy), 11, (255, 255, 255), -1)
            else:
                cv2.circle(banner, (26, cy), 11, (255, 255, 255), 2)
            duration = self._hms(now - self._rec_start_time) if self._rec_start_time else "--:--:--"
            name = os.path.basename(self._rec_dir) if self._rec_dir else ""
            text = f"RECORDING  {duration}     frames {self._rec_frames}     beads {self._rec_events}     layers {self._rec_layers}     {name}"
            self._text(banner, self._fit(text, width - 230, 0.68, 2), (50, cy + 8), 0.68, (255, 255, 255), 2)
        elif self._printing():
            banner[:] = (0, 150, 255)  # orange warning
            self._text(banner, "NOT RECORDING  -  a print is running!  Press R to record", (20, cy + 8), 0.68, (0, 0, 0), 2)
        else:
            banner[:] = (55, 55, 55)
            if self.printer is not None and self.auto_record:
                text = "Not recording  -  starts automatically when the print starts   (R = start now)"
            else:
                text = "Not recording  -  press R to start"
            self._text(banner, text, (20, cy + 8), 0.62, (230, 230, 230), 1)

        if self.record_video:
            video_time = self._hms(now - self.video_start_time) if self.video_start_time else ""
            cv2.rectangle(banner, (width - 200, 6), (width - 8, height - 7), (255, 255, 255), 1)
            self._text(banner, f"VIDEO {video_time}", (width - 190, cy + 7), 0.6, (255, 255, 255), 1)
        return banner

    # --- thermal image (graphics only) ------------------------------------------------
    def _draw_inset(self, color_img, temps):
        """Zoomed overlay around the rectangle + vertical temperature profile (focus aid)."""
        z = self.inset_scale
        H, W = temps.shape
        rw, rh = min(W, INSET_W // z), min(H, INSET_H // z)
        bx, by, bw, bh = self.rect
        x0 = int(np.clip(round(bx + bw / 2 - rw / 2), 0, W - rw))
        y0 = int(np.clip(round(by + bh / 2 - rh / 2), 0, H - rh))

        img = cv2.resize(color_img[y0 : y0 + rh, x0 : x0 + rw], (rw * z, rh * z), interpolation=cv2.INTER_NEAREST)
        if z >= 8:
            for gx in range(0, img.shape[1], z):
                cv2.line(img, (gx, 0), (gx, img.shape[0]), (60, 60, 60), 1)
            for gy in range(0, img.shape[0], z):
                cv2.line(img, (0, gy), (img.shape[1], gy), (60, 60, 60), 1)
        self._draw_rect_and_row(img, x0, y0, z, thick=2)
        px, py = self.probe_point
        if x0 <= px < x0 + rw and y0 <= py < y0 + rh:
            cv2.drawMarker(img, ((px - x0) * z + z // 2, (py - y0) * z + z // 2), (255, 255, 0), cv2.MARKER_TILTED_CROSS, max(8, z), 1)

        # Vertical profile: median over the rectangle columns, one value per image row
        prof = np.median(temps[y0 : y0 + rh, bx : bx + bw], axis=1)
        prof_img = np.zeros((rh * z, INSET_PROFILE_W, 3), dtype=np.uint8)
        p_lo, p_hi = float(prof.min()), float(prof.max())
        span = max(p_hi - p_lo, 1.0)
        m = 8

        def to_x(t):
            return int(round(m + (t - p_lo) / span * (INSET_PROFILE_W - 2 * m)))

        cv2.rectangle(prof_img, (0, (by - y0) * z), (INSET_PROFILE_W - 1, (by + bh - y0) * z - 1), (0, 50, 0), -1)
        cv2.rectangle(prof_img, (0, (self.row_y - y0) * z), (INSET_PROFILE_W - 1, (self.row_y + 1 - y0) * z - 1), (90, 90, 0), -1)
        pts = np.array([(to_x(t), r * z + z // 2) for r, t in enumerate(prof)], dtype=np.int32)
        cv2.polylines(prof_img, [pts], False, (255, 255, 255), 1, cv2.LINE_AA)
        for p in pts:
            cv2.circle(prof_img, tuple(int(v) for v in p), 2, (255, 255, 255), -1)
        self._text(prof_img, f"{p_lo:.0f}", (3, rh * z - 5), 0.42)
        self._text(prof_img, f"{p_hi:.0f} C", (INSET_PROFILE_W - 50, rh * z - 5), 0.42)

        # Edge width = contrast / steepest step [px]: smaller = sharper image (focus aid)
        steps = np.abs(np.diff(prof))
        edge = (p_hi - p_lo) / steps.max() if steps.size and steps.max() > 0 and p_hi - p_lo > 10 else np.nan
        self.latest_edge_width_px = edge

        header_h = 26
        inset = np.zeros((header_h + rh * z, rw * z + INSET_PROFILE_W, 3), dtype=np.uint8)
        inset[header_h:, : rw * z] = img
        inset[header_h:, rw * z :] = prof_img
        _, mm_v = scale_mm_per_px()
        edge_txt = f"focus edge {edge:.1f} px" if np.isfinite(edge) else "focus edge -"
        self._text(inset, f"zoom x{z}    {edge_txt}", (8, 18), 0.5, (0, 255, 255))
        cv2.line(inset, (rw * z, header_h), (rw * z, inset.shape[0]), (0, 255, 255), 1)
        cv2.rectangle(inset, (0, 0), (inset.shape[1] - 1, inset.shape[0] - 1), (0, 255, 255), 1)
        return inset

    def _draw_help(self, img):
        sections = [
            ("MOUSE", [("Left-drag", "draw rectangle"), ("Left-click", "move rectangle here"), ("Right-click", "probe point")]),
            ("RECTANGLE", [("Arrows", "move 1 px"), ("+  /  -", "width +2 / -2 px"), ("]  /  [", "height +1 / -1 row"),
                           ("L", "lock / unlock (same pixels)"), ("W", "save setup for next prints")]),
            ("RECORDING", [("R", "start / stop recording"), ("V  /  S", "start / stop video"),
                           ("ESC", "quit and save"), ("Q", "abort, recording DELETED")]),
            ("VIEW", [("Z", "zoom inset on / off"), (",  /  .", "inset zoom out / in"), ("A", "colour range auto / fixed"),
                      ("P", "summary in terminal"), ("C", "temperature calibration"), ("H", "close this help")]),
        ]
        n_lines = sum(len(items) + 1 for _, items in sections)
        h_needed = 30 + n_lines * 24
        x0, y0 = 20, max(10, (img.shape[0] - h_needed) // 2)
        overlay = img.copy()
        cv2.rectangle(overlay, (x0, y0), (img.shape[1] - 20, y0 + h_needed), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.88, img, 0.12, 0, img)
        cv2.rectangle(img, (x0, y0), (img.shape[1] - 20, y0 + h_needed), (0, 215, 255), 1)
        y = y0 + 30
        for title, items in sections:
            self._text(img, title, (x0 + 14, y), 0.55, (0, 215, 255), 1)
            y += 24
            for key, desc in items:
                self._text(img, key, (x0 + 28, y), 0.52, (255, 255, 255), 1)
                self._text(img, desc, (x0 + 160, y), 0.52, TEXT, 1)
                y += 24

    def _draw_full_view(self, color_img, temps):
        s = self.scale
        disp = cv2.resize(color_img, (self.full_w, self.full_h), interpolation=cv2.INTER_NEAREST)

        self._draw_rect_and_row(disp, 0, 0, s)
        drag = self._drag_rect()
        if drag is not None:
            cv2.rectangle(disp, (drag[0] * s, drag[1] * s), ((drag[2] + 1) * s - 1, (drag[3] + 1) * s - 1), (255, 0, 255), 1)
        px, py = self.probe_point
        cv2.drawMarker(disp, (int((px + 0.5) * s), int((py + 0.5) * s)), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 12, 1)

        if self.show_inset:
            x, y, w, h = self.rect
            inset = self._draw_inset(color_img, temps)
            ih, iw = inset.shape[:2]
            ix = disp.shape[1] - iw - 10
            # just below the rectangle, or above it if there is no room
            top_limit, bottom_limit = 10, disp.shape[0] - ih - 10
            below = (y + h) * s + 24
            iy = below if below <= bottom_limit else y * s - 24 - ih
            iy = int(np.clip(iy, top_limit, max(top_limit, bottom_limit)))
            disp[iy : iy + ih, ix : ix + iw] = inset

        if self.show_help:
            self._draw_help(disp)
        if self.recording:
            cv2.rectangle(disp, (0, 0), (disp.shape[1] - 1, disp.shape[0] - 1), (0, 0, 220), 5)
        return disp

    # --- status panel -----------------------------------------------------------------
    def _draw_status_panel(self, width, height, stats, n_valid, zhop, color_range):
        panel = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.rectangle(panel, (0, 0), (width - 1, height - 1), (70, 70, 70), 1)
        mm_h, mm_v = scale_mm_per_px()
        x, y, w, h = self.rect
        rmin, rmean, rmax = stats
        avg = self.row_averages()
        pre_min, pre_n = self.tracker.running_pre()
        last = self.layer_results[-1] if self.layer_results else None
        max_px = width - 26
        pos = [24]

        def head(text):
            pos[0] += 4
            self._text(panel, text, (10, pos[0]), 0.52, (0, 215, 255), 1)
            cv2.line(panel, (10, pos[0] + 5), (width - 10, pos[0] + 5), (60, 60, 60), 1)
            pos[0] += 25

        def line(text, color=TEXT):
            self._text(panel, self._fit(text, max_px, 0.5), (16, pos[0]), 0.5, color, 1)
            pos[0] += 22

        head("MEASUREMENT")
        line(f"Rect ({x},{y}) {w}x{h} px = {w * mm_h:.1f}x{h * mm_v:.1f} mm")
        if self.locked:
            line("LOCKED - same pixels every print", (0, 255, 0))
        elif self.row_at_top_edge():
            line("Hottest row = TOP edge: move rectangle UP", (0, 0, 255))
        else:
            line("not locked - row is being searched", (0, 200, 255))
        avg_txt = f"avg {avg[self.row_index]:.0f} C" if avg is not None else "avg -"
        line(f"Row  y {self.row_y} ({self.row_index + 1} of {h})   {avg_txt}", C_ROW)
        if avg is not None:
            values = "  ".join(f"[{v:.0f}]" if r == self.row_index else f"{v:.0f}" for r, v in enumerate(avg))
            line(f"Row averages  {values}")
        else:
            line("Row averages  - (collected while printing)", (150, 150, 150))
        line(f"Valid pixels {n_valid}/{w}" + ("   Z-HOP" if zhop else ""))

        head("ROW NOW [C]")
        line(f"min {fmt(rmin, 1) or '-'}   mean {fmt(rmean, 1) or '-'}   max {fmt(rmax, 1) or '-'}")

        head("BEFORE DEPOSITION [C]" + ("  -  wall only" if RECORD_ONLY_WALL else ""))
        if RECORD_ONLY_WALL:
            wl = self._wall
            state = self.wall_state()
            n_done, n_seen = int(wl["done"].sum()), int(max(wl["valid_seen"].sum(), wl["done"].sum()))
            texts = {
                "off": ("no layer number -> wall not measured", (150, 150, 150)),
                "waiting": (f"waiting for wall  ({time.time() - wl['t_armed']:.1f} s)", (0, 200, 255)),
                "measuring": (f"wall passing  {n_done}/{n_seen} px", (0, 255, 0)),
                "done": (f"wall recorded {n_done}/{n_seen} px - idle", TEXT),
            }
            text, color = texts[state]
            line(text, color)
            if state == "measuring":  # values are written when the wall is complete
                pre_min, pre_n = self.wall_provisional()
        line(f"This layer  {fmt(pre_min, 1) or '-'}   ({pre_n} px)", C_MIN)
        if last:
            wall_txt = ""
            if RECORD_ONLY_WALL and last.get("wall_pixels", "") != "":
                wall_txt = f"  {'ok' if last['wall_ok'] else 'CHECK'} {last['wall_direction'] or ''}"
            line(f"Last L{last['layer']}  min {fmt(last['T_pre_min'], 1) or '-'}  mean {fmt(last['T_pre_mean'], 1) or '-'}{wall_txt}", C_END)
        else:
            line("Last layer  -", C_END)

        head("PRINTER")
        st = self.print_status
        if self.printer is None:
            line("no link (use --printer)", (150, 150, 150))
        elif not st.get("connected"):
            line("not reachable", (0, 0, 255))
            line(st.get("error") or "", (150, 150, 150))
        else:
            text = f"{st.get('state')}"
            if self._printing():
                text += f"   L{self.current_layer if self.current_layer is not None else '-'}/{self.total_layers()}"
                if st.get("z_mm") is not None:
                    text += f"   z {st['z_mm']:.2f}"
            line(text, (0, 255, 0) if self._printing() else TEXT)
            line(st.get("filename") or "", (180, 180, 180))
            if self.slicer:
                walls = self.slicer.get("wall_loops", "?")
                speed = self.slicer.get("outer_wall_speed", "?")
                zhop = self.slicer.get("z_hop", "?")
                color = TEXT if walls == "1" else (0, 0, 255)
                line(f"{walls} wall @ {speed} mm/s   z-hop {zhop}", color)

        head("CAMERA")
        probe = self.latest_probe_temp
        line(f"Probe {self.probe_point}   {fmt(probe, 1) or '-'} C", (255, 255, 0))
        line(f"Colours {color_range[0]:.0f}-{color_range[1]:.0f} C {'auto' if self.auto_range else 'fixed'}   eps {self.emissivity:.2f}")
        line(f"{mm_h:.2f}x{mm_v:.2f} mm/px   offset {self.calib_offset:+.1f} C")
        return panel

    # --- zoom panel -------------------------------------------------------------------
    def _draw_zoom_view(self, color_img, valid, panel_w, panel_h):
        H, W = color_img.shape[:2]
        bx, by, bw, bh = self.rect
        label_w = 46  # room for the row averages on the right
        if self._drag_start is None or self._zoom_crop is None:
            bx0, bx1 = bx - ZOOM_PAD_PX, bx + bw - 1 + ZOOM_PAD_PX
            by0, by1 = by - ZOOM_PAD_PX, by + bh - 1 + ZOOM_PAD_PX
            z = int(max(1, min(ZOOM_MAX_SCALE, (panel_w - label_w) // (bx1 - bx0 + 1), (panel_h - 30) // (by1 - by0 + 1))))
            cw, ch = min(W, (panel_w - label_w) // z), min(H, (panel_h - 30) // z)
            x0 = int(np.clip(round((bx0 + bx1) / 2 - cw / 2), 0, W - cw))
            y0 = int(np.clip(round((by0 + by1) / 2 - ch / 2), 0, H - ch))
            self._zoom_crop = (x0, y0, cw, ch, z)  # frozen while dragging
        x0, y0, cw, ch, z = self._zoom_crop

        crop = color_img[y0 : y0 + ch, x0 : x0 + cw]
        zoomed = cv2.resize(crop, (cw * z, ch * z), interpolation=cv2.INTER_NEAREST)
        if z >= 6:
            for gx in range(0, zoomed.shape[1], z):
                cv2.line(zoomed, (gx, 0), (gx, zoomed.shape[0]), (60, 60, 60), 1)
            for gy in range(0, zoomed.shape[0], z):
                cv2.line(zoomed, (0, gy), (zoomed.shape[1], gy), (60, 60, 60), 1)

        self._draw_rect_and_row(zoomed, x0, y0, z, thick=2)
        # measurement-row pixels below VALID_MIN_TEMP_C (background / toolhead) marked red
        # pixels that already got their wall bead in this layer marked green (above the row)
        done = self._wall["done"] if RECORD_ONLY_WALL and self._wall["done"].size == bw else np.zeros(bw, dtype=bool)
        for c in range(bw):
            zx = (bx + c - x0) * z
            if not valid[c]:
                zy = (self.row_y + 1 - y0) * z
                cv2.line(zoomed, (zx + 1, zy + 2), (zx + z - 2, zy + 2), (0, 0, 255), 2)
            if done[c]:  # filled green block above the pixel = wall value recorded for this layer
                zy = (self.row_y - y0) * z
                cv2.rectangle(zoomed, (zx + 2, zy - max(5, z // 2)), (zx + z - 3, zy - 3), C_EVENT, -1)

        drag = self._drag_rect()
        if drag is not None:
            cv2.rectangle(zoomed, ((drag[0] - x0) * z, (drag[1] - y0) * z), ((drag[2] + 1 - x0) * z - 1, (drag[3] + 1 - y0) * z - 1), (255, 0, 255), 1)
        px, py = self.probe_point
        if x0 <= px < x0 + cw and y0 <= py < y0 + ch:
            cv2.drawMarker(zoomed, ((px - x0) * z + z // 2, (py - y0) * z + z // 2), (255, 255, 0), cv2.MARKER_TILTED_CROSS, max(8, z), 2)

        panel = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
        off_x = (panel_w - label_w - zoomed.shape[1]) // 2
        off_y = 30 + (panel_h - 30 - zoomed.shape[0]) // 2
        panel[off_y : off_y + zoomed.shape[0], off_x : off_x + zoomed.shape[1]] = zoomed
        cv2.rectangle(panel, (off_x, off_y), (off_x + zoomed.shape[1] - 1, off_y + zoomed.shape[0] - 1), (0, 255, 255), 1)

        # time-averaged temperature per rectangle row (highest = top layer), right of the image
        avg = self.row_averages()
        lx = off_x + zoomed.shape[1] + 6
        if avg is not None and z >= 13:  # otherwise the numbers overlap (they are also in the status panel)
            for r in range(bh):
                ty = off_y + (by + r - y0) * z + z // 2 + 5
                color = C_ROW if r == self.row_index else TEXT
                self._text(panel, f"{avg[r]:.0f}", (lx, ty), 0.45, color, 1)
        state = "LOCKED" if self.locked else "searching top row"
        self._text(panel, f"x{z}   row averages [C] ->   {state}", (6, 20), 0.45, (0, 255, 0) if self.locked else (0, 200, 255))
        self.layout["zoom_inner"] = (off_x, off_y, zoomed.shape[1], zoomed.shape[0], z, x0, y0)
        return panel

    # --- plots ------------------------------------------------------------------------
    def _draw_layer_plot(self, width, height):
        plot = np.zeros((height, width, 3), dtype=np.uint8)
        x0, x1 = 50, width - 16
        y_top, y_bot = 64, height - 40
        tmin, tmax = float(PLOT_MIN_TEMP), float(PLOT_MAX_TEMP)
        n_layers = max(self.specimen_layers(), 2)  # x-axis = layer 1 .. last layer of the specimen

        def to_x(layer):
            layer = min(max(layer, 1), n_layers)
            return int(round(x0 + (layer - 1) / (n_layers - 1) * (x1 - x0)))

        def to_y(t):
            return int(round(y_bot - (min(max(t, tmin), tmax) - tmin) / (tmax - tmin) * (y_bot - y_top)))

        cv2.rectangle(plot, (0, 0), (width - 1, height - 1), (70, 70, 70), 1)
        for i in range(5):
            t = tmin + i * (tmax - tmin) / 4
            y = to_y(t)
            cv2.line(plot, (x0, y), (x1, y), (45, 45, 45), 1)
            self._text(plot, f"{t:.0f}", (8, y + 5), 0.45)
        step = nice_step(n_layers, 5)
        ticks = [1] + [t for t in range(step, n_layers, step) if n_layers - t >= 0.4 * step] + [n_layers]
        for layer in ticks:
            x = to_x(layer)
            cv2.line(plot, (x, y_top), (x, y_bot), (45, 45, 45), 1)
            self._text(plot, str(layer), (x - 10, y_bot + 18), 0.45)
        cv2.line(plot, (x0, y_bot), (x1, y_bot), (180, 180, 180), 1)
        cv2.line(plot, (x0, y_bot), (x0, y_top), (180, 180, 180), 1)

        for key, color in (("T_pre_mean", C_END), ("T_pre_min", C_MIN)):
            pts = [(to_x(r["layer"]), to_y(r[key])) for r in self.layer_results if np.isfinite(r[key])]
            if len(pts) >= 2:
                cv2.polylines(plot, [np.array(pts, dtype=np.int32)], False, color, 1, cv2.LINE_AA)
            for p in pts:
                cv2.circle(plot, p, 2, color, -1)

        if self.current_layer is not None:
            pre_min, _ = self.tracker.running_pre()
            x = to_x(self.current_layer)
            cv2.line(plot, (x, y_top), (x, y_bot), (0, 120, 0), 1)
            if np.isfinite(pre_min):
                cv2.circle(plot, (x, to_y(pre_min)), 5, C_MIN, 1)

        self._text(plot, "Before deposition, per layer [C]", (10, 24), 0.58, (255, 255, 255), 1)
        self._text(plot, "min", (14, 48), 0.5, C_MIN, 1)
        self._text(plot, "mean", (64, 48), 0.5, C_END, 1)
        self._text(plot, "x: layer", (width - 90, 48), 0.45, TEXT, 1)
        if self.printer is None:
            self._text(plot, "no printer link -> no layers", (x0 + 10, y_top + 24), 0.5, (0, 0, 255), 1)
        return plot

    def _draw_history_plot(self, width, height):
        plot = np.zeros((height, width, 3), dtype=np.uint8)
        x0, x1 = 50, width - 16
        y_top, y_bot = 64, height - 40
        tmin, tmax = float(PLOT_MIN_TEMP), float(PLOT_MAX_TEMP)
        window = float(HISTORY_SECONDS)
        now = time.time()

        def to_x(t):
            return x0 + (t - (now - window)) / window * (x1 - x0)

        def to_y(v):
            return y_bot - (np.clip(v, tmin, tmax) - tmin) / (tmax - tmin) * (y_bot - y_top)

        cv2.rectangle(plot, (0, 0), (width - 1, height - 1), (70, 70, 70), 1)
        for i in range(5):
            x = int(round(x0 + i * (x1 - x0) / 4))
            cv2.line(plot, (x, y_top), (x, y_bot), (45, 45, 45), 1)
            self._text(plot, f"-{window * (4 - i) / 4:.0f}s", (x - 18, y_bot + 18), 0.45)
        for i in range(5):
            t = tmin + i * (tmax - tmin) / 4
            y = int(round(y_bot - i * (y_bot - y_top) / 4))
            cv2.line(plot, (x0, y), (x1, y), (45, 45, 45), 1)
            self._text(plot, f"{t:.0f}", (8, y + 5), 0.45)

        for t_change, layer in self.layer_changes:
            x = int(round(to_x(t_change)))
            if x0 <= x <= x1:
                cv2.line(plot, (x, y_top), (x, y_bot), (0, 120, 0), 1)

        if len(self.history) >= 2:
            arr = np.array(self.history, dtype=float)
            xs = to_x(arr[:, 0])
            keep = xs >= x0
            for j, color in ((3, C_MAX), (2, C_MEAN), (1, C_MIN)):
                v = arr[:, j]
                ok = keep & np.isfinite(v)
                if ok.sum() < 2:
                    continue
                pts = np.stack([xs[ok], to_y(v[ok])], axis=1).round().astype(np.int32)
                cv2.polylines(plot, [pts], False, color, 1, cv2.LINE_AA)

        for t_ev, t_pre in self.event_history:
            x = to_x(t_ev)
            if x0 <= x <= x1 and np.isfinite(t_pre):
                cv2.circle(plot, (int(round(x)), int(round(to_y(t_pre)))), 3, C_EVENT, -1)

        self._text(plot, f"Measurement row, last {HISTORY_SECONDS} s [C]", (10, 24), 0.58, (255, 255, 255), 1)
        lx = 14
        for label, color in (("max", C_MAX), ("mean", C_MEAN), ("min", C_MIN), ("bead (T_pre)", C_EVENT), ("layer change", (0, 160, 0))):
            self._text(plot, label, (lx, 48), 0.45, color, 1)
            lx += cv2.getTextSize(label, FONT, 0.45, 1)[0][0] + 16
        return plot

    # --- layout -----------------------------------------------------------------------
    def render(self, temps, valid, stats, zhop):
        """Build the whole window image."""
        pad, gap, banner_h, label_h, footer_h = 14, 10, 44, 28, 34
        color_img, color_range = self._render_thermal(temps)
        full = self._draw_full_view(color_img, temps)
        fh, fw = full.shape[:2]

        zoom_h = max(150, fh - STATUS_PANEL_H - gap)
        zoom = self._draw_zoom_view(color_img, valid, ZOOM_PANEL_W, zoom_h)
        status = self._draw_status_panel(ZOOM_PANEL_W, fh - zoom_h - gap, stats, int(valid.sum()), zhop, color_range)
        half = (fh - gap) // 2
        layer_plot = self._draw_layer_plot(PLOT_PANEL_W, half)
        history_plot = self._draw_history_plot(PLOT_PANEL_W, fh - half - gap)

        width = pad * 4 + fw + ZOOM_PANEL_W + PLOT_PANEL_W
        height = banner_h + label_h + fh + footer_h + 8
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        canvas[:banner_h] = self._draw_banner(width, banner_h)

        x1 = pad
        x2 = x1 + fw + pad
        x3 = x2 + ZOOM_PANEL_W + pad
        y0 = banner_h + label_h
        canvas[y0 : y0 + fh, x1 : x1 + fw] = full
        canvas[y0 : y0 + zoom_h, x2 : x2 + ZOOM_PANEL_W] = zoom
        canvas[y0 + zoom_h + gap : y0 + fh, x2 : x2 + ZOOM_PANEL_W] = status
        canvas[y0 : y0 + half, x3 : x3 + PLOT_PANEL_W] = layer_plot
        canvas[y0 + half + gap : y0 + fh, x3 : x3 + PLOT_PANEL_W] = history_plot

        ly = banner_h + 20
        self._text(canvas, "Thermal image", (x1, ly), 0.6, (255, 255, 255), 1)
        self._text(canvas, "Rectangle (zoom)", (x2, ly), 0.6, (255, 255, 255), 1)
        self._text(canvas, "Results", (x3, ly), 0.6, (255, 255, 255), 1)

        fy = y0 + fh + 24
        if time.time() < self._status_until:
            self._text(canvas, self._fit(self._status_msg, width - 2 * pad, 0.55), (pad, fy), 0.55, (0, 255, 255), 1)
        else:
            self._text(canvas, "H = all controls     L = lock     R = record     W = save setup     ESC = quit", (pad, fy), 0.55, TEXT, 1)

        self.layout["full"] = (x1, y0, fw, fh)
        self.layout["zoom"] = (x2, y0)
        return canvas

    # ---------------------------------------------------------------------------------
    # Input
    # ---------------------------------------------------------------------------------
    def _canvas_to_sensor(self, mx, my):
        """Canvas coordinates -> (float) sensor coordinates, or None."""
        if "full" in self.layout:
            fx, fy, fw, fh = self.layout["full"]
            if fx <= mx < fx + fw and fy <= my < fy + fh:
                return (mx - fx) / self.scale, (my - fy) / self.scale
        if "zoom" in self.layout and "zoom_inner" in self.layout:
            zx, zy = self.layout["zoom"]
            ox, oy, zw, zh, z, cx0, cy0 = self.layout["zoom_inner"]
            lx, ly = mx - zx - ox, my - zy - oy
            if 0 <= lx < zw and 0 <= ly < zh:
                return cx0 + lx / z, cy0 + ly / z
        return None

    def _on_mouse(self, event, mx, my, flags, param):
        pos = self._canvas_to_sensor(mx, my)
        if event == cv2.EVENT_RBUTTONDOWN and pos is not None:
            self.probe_point = (int(pos[0]), int(pos[1]))
        elif event == cv2.EVENT_LBUTTONDOWN and pos is not None:
            if self.locked:
                self._set_status("Rectangle is LOCKED (same pixels every print). Press L to unlock.")
                return
            self._drag_start = self._drag_now = pos
        elif event == cv2.EVENT_MOUSEMOVE and self._drag_start is not None and pos is not None:
            self._drag_now = pos
        elif event == cv2.EVENT_LBUTTONUP and self._drag_start is not None:
            if pos is not None:
                self._drag_now = pos
            x0, y0, x1, y1 = self._drag_rect()
            self._drag_start = self._drag_now = None
            if x1 == x0 and y1 == y0:  # click -> move rectangle centre here
                _, _, w, h = self.rect
                self._set_rect(x0 - w // 2, y0 - h // 2, w, h)
            else:
                self._set_rect(x0, y0, x1 - x0 + 1, y1 - y0 + 1)

    def _finish_temperature_calibration(self):
        self._pending_temp_cal = False
        if self.latest_probe_temp is None or not np.isfinite(self.latest_probe_temp):
            self._set_status("Probe point has no valid temperature.")
            return
        try:
            ref = float(input(f"Reference temperature at probe {self.probe_point} [C]: "))
        except ValueError:
            self._set_status("Temperature calibration cancelled.")
            return
        uncalibrated = (self.latest_probe_temp - self.calib_offset) / self.calib_scale
        self.calib_offset = ref - uncalibrated * self.calib_scale
        self._set_status(f"Calibration offset = {self.calib_offset:+.2f} C. Press W to save.")

    def _handle_key(self, key):
        if key == -1:
            return
        x, y, w, h = self.rect
        if key in KEYS_LEFT:
            self._set_rect(x - 1, y, w, h)
            return
        if key in KEYS_RIGHT:
            self._set_rect(x + 1, y, w, h)
            return
        if key in KEYS_UP:
            self._set_rect(x, y - 1, w, h)
            return
        if key in KEYS_DOWN:
            self._set_rect(x, y + 1, w, h)
            return
        if key > 255:
            return

        ch = chr(key).lower()
        if ch in ("+", "="):
            self._set_rect(x - 1, y, w + 2, h)
        elif ch in ("-", "_"):
            if w > 2:
                self._set_rect(x + 1, y, w - 2, h)
        elif ch == "]":
            self._set_rect(x, y, w, h + 1)
        elif ch == "[":
            self._set_rect(x, y, w, h - 1)
        elif ch == "l":
            self.toggle_lock()
        elif ch == "h":
            self.show_help = not self.show_help
        elif ch == "c":
            self._pending_temp_cal = True
        elif ch == "a":
            self.auto_range = not self.auto_range
        elif ch == "z":
            self.show_inset = not self.show_inset
        elif ch in (",", "."):
            i = INSET_SCALES.index(self.inset_scale) if self.inset_scale in INSET_SCALES else 0
            i = max(0, min(len(INSET_SCALES) - 1, i + (1 if ch == "." else -1)))
            self.inset_scale = INSET_SCALES[i]
        elif ch == "p":
            self.print_setup_summary()
            self.print_layer_table()
        elif ch == "w":
            self.save_setup()
            self._set_status(f"Setup saved to {os.path.basename(SETUP_FILE)}")
        elif ch == "r":
            if self.recording:
                self.stop_recording()
            else:
                self.start_recording()
            self._auto_recording = False  # manual control overrides auto stop
        elif ch == "v" and not self.record_video:
            self.start_video()
        elif ch == "s" and self.record_video:
            self.stop_video()
        elif ch == "q":
            print("Emergency stop requested (Q).")
            self.abort_requested = True
            self.stop_flag = True
        elif key == 27:
            self.stop_flag = True

    # ---------------------------------------------------------------------------------
    # Main loop
    # ---------------------------------------------------------------------------------
    def process_frame(self, raw, temps, now):
        """Everything except display: printer status, row selection, bead detection, logging."""
        self._read_printer()
        zhop = self._is_zhop()
        usable = not zhop

        rx, ry, rw, rh = self.rect
        pix = temps[ry : ry + rh, rx : rx + rw]
        self._update_row_selection(pix.mean(axis=1), usable)
        row, valid, stats = self._row_values(pix)
        rises = self._detect_depositions(now, row, valid, usable)  # every bead arrival (also updates the minima)
        self.latest_stats = stats

        prev_layer = self.tracker.layer
        wall_prev, prev_events = None, []
        if self.current_layer != prev_layer:
            # layer change: finish the wall of the previous layer, start looking for the wall of the new one
            if prev_layer is not None and RECORD_ONLY_WALL:
                wall_prev, prev_events = self._finish_wall(now, "layer ended")
                self.tracker.add_events(prev_events)  # still belong to the previous layer
            self._arm_wall(now, self.current_layer)
        events = self._update_wall(now, rises, valid) if RECORD_ONLY_WALL else rises

        complete_start = prev_layer is not None or self._saw_idle
        finished = self.tracker.update(self.current_layer, now, stats, usable and np.isfinite(stats[0]), complete_start, events)
        if self.current_layer is not None and self.current_layer != prev_layer:
            self.layer_changes.append((now, self.current_layer))
        self._on_events(prev_events + events)
        if finished is not None:
            if wall_prev is not None:
                finished.update(wall_prev)
            self._on_layer_finished(finished)

        self._maybe_auto_lock()
        self._auto_record_step()
        self.history.append((now, *stats))
        if self.recording:
            self._log_frame(int(round(now * 1000)), pix, stats, int(valid.sum()), zhop, raw)
        return valid, stats, zhop

    def _run(self):
        try:
            cap, self.device = open_tc001(self.device, self.backend)
        except RuntimeError as exc:
            print(f"ERROR: {exc}")
            self.stop_flag = True
            return

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self._on_mouse)
        self.print_setup_summary()

        bad_frames = 0
        try:
            while not self.stop_flag:
                ret, frame = cap.read()
                if not ret or frame is None:
                    bad_frames += 1
                    if bad_frames % 100 == 0:
                        print(f"WARNING: no frames from device {self.device} ({bad_frames} failed reads)")
                    continue
                buf = frame.ravel()
                if buf.size != TC001_FRAME_BYTES:
                    bad_frames += 1
                    if bad_frames % 100 == 1:
                        print(f"WARNING: unexpected frame size {buf.size} bytes (TC001: {TC001_FRAME_BYTES})")
                    continue
                bad_frames = 0

                _, thermal_half = np.array_split(buf.reshape(384, 256, 2), 2)
                raw, temps = self.decode_frame(thermal_half)
                now = time.time()
                valid, stats, zhop = self.process_frame(raw, temps, now)

                px = int(np.clip(self.probe_point[0], 0, self.frame_w - 1))
                py = int(np.clip(self.probe_point[1], 0, self.frame_h - 1))
                self.probe_point = (px, py)
                self.latest_probe_temp = float(temps[py, px])

                combined = self.render(temps, valid, stats, zhop)

                if not self._window_sized:
                    # fit the window on the screen (mouse coordinates are scaled back by OpenCV)
                    sw, sh = screen_size()
                    f = min(1.0, 0.95 * sw / combined.shape[1], 0.88 * sh / combined.shape[0])
                    cv2.resizeWindow(self.window_name, int(combined.shape[1] * f), int(combined.shape[0] * f))
                    self._window_sized = True
                cv2.imshow(self.window_name, combined)

                self._handle_key(cv2.waitKeyEx(1))
                if self._pending_temp_cal:
                    self._finish_temperature_calibration()

                if self.record_video and self._ensure_video_writer((combined.shape[1], combined.shape[0])):
                    self.video_writer.write(combined)
        finally:
            cap.release()
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None
            cv2.destroyAllWindows()


# =====================================================================================
# Standalone use
# =====================================================================================
def check_printer(url, seconds=10):
    """Print what the script receives from Moonraker, to verify the link and the layer info."""
    if not url:
        print("No printer URL. Use --printer http://<printer-ip>:7125 or set MOONRAKER_URL.")
        return
    client = MoonrakerClient(url, api_key=MOONRAKER_API_KEY)
    client.start()
    print(f"Querying {client.url}/printer/objects/query?print_stats&gcode_move for {seconds} s ...")
    for _ in range(seconds):
        time.sleep(1.0)
        st = client.snapshot()
        if not st["connected"]:
            print(f"  not connected: {st['error'] or 'waiting for response'}")
            continue
        print(
            f"  state={st['state']}  file={st['filename']}  layer={st['current_layer']}/{st['total_layer']} "
            f"(source: {st['layer_source']})  z={st['z_mm']}"
        )
    client.stop()
    st = client.snapshot()
    if st["connected"] and st["state"] in MoonrakerClient.ACTIVE_STATES:
        if st["layer_source"] == "print_stats":
            print("OK: the slicer sends layer numbers (SET_PRINT_STATS_INFO).")
        else:
            print("Connected, but no layer numbers from the slicer -> layers are derived from Z. Add the OrcaSlicer G-code.")


def main():
    parser = argparse.ArgumentParser(description="Top-layer pre-deposition temperature (TC001, fixed camera).")
    parser.add_argument("--device", type=int, default=DEVICE_ID, help=f"camera index (default {DEVICE_ID}; auto-search if not a TC001)")
    parser.add_argument("--out", default=os.path.join(SCRIPT_DIR, "sessions"), help="one sub-folder per recording is created here")
    parser.add_argument("--record", action="store_true", help="start recording immediately")
    parser.add_argument("--printer", default=MOONRAKER_URL, help="Moonraker URL, e.g. http://172.20.10.12:7125")
    parser.add_argument("--no-auto-record", action="store_true", help="do not start/stop recording with the print")
    parser.add_argument("--check-printer", action="store_true", help="only test the printer link for 10 s (no camera)")
    args = parser.parse_args()

    if args.printer:
        try:
            args.printer = normalise_printer_url(args.printer)
        except ValueError as exc:
            print(f"ERROR: {exc}")
            return

    if args.check_printer:
        check_printer(args.printer)
        return

    # nothing is created here; each recording makes its own folder in args.out
    print(f"Recordings are saved in: {os.path.abspath(args.out)}")

    logger = IRCameraLogger(
        args.out,
        device=args.device,
        printer_url=args.printer,
        auto_record=AUTO_RECORD_ON_PRINT and not args.no_auto_record,
    )
    logger.start()
    if args.record:
        logger.start_recording()

    try:
        while logger.thread.is_alive():
            time.sleep(0.2)
    except KeyboardInterrupt:
        logger.stop_flag = True

    if logger.abort_requested:
        logger.force_abort = True
    logger.stop_recording()
    logger.shutdown()


if __name__ == "__main__":
    main()
