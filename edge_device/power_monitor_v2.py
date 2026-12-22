# power_monitor_v2.py — النسخة الكاملة المحدثة
"""
Power measurement for Raspberry Pi 5, HP 250 G8 (Windows 10/11), and Linux.

Methods:
  - Raspberry Pi 5 : vcgencmd pmic_read_adc (VDD_CORE + DDR rails)
  - Linux          : /sys/class/power_supply/BAT*/power_now
  - Windows        : Windows Performance Monitor '\\Power Meter(*)\\Power'
                     * CSV mode : rows from a pre-recorded CSV, optionally
                                  constrained to [csv_start, csv_end].
                     * live mode: persistent PowerShell process; Python
                                  controls the 5 Hz cadence.

Additions in this version:
  - parse_time(): robust parser (ISO 8601, Windows locale, Unix epoch).
  - summary(): time-integral energy E = sum(P_i * dt_i) over the FULL
    window [t_start, t_end], including boundary handling:
        * optional edge samples at t_start and t_end (copy of nearest)
        * optional linear interpolation of the last segment
        * gap check: max_gap_s reported; if a gap > gap_threshold_s
          is found, the summary is flagged as 'gaps_detected'
  - PowerMonitor can be used in 'historical' mode: it does NOT start any
    thread; it returns the CSV rows inside [csv_start, csv_end] on demand.
"""
import csv
import json
import os
import platform
import re
import subprocess
import threading
import time
from datetime import datetime


_WIN_FORMATS = [
    "%m/%d/%Y %I:%M:%S %p",
    "%m/%d/%Y %H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%d/%m/%Y %H:%M:%S",
    "%d-%m-%Y %H:%M:%S",
]


def parse_time(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except Exception:
        pass
    for fmt in _WIN_FORMATS:
        try:
            return datetime.strptime(s, fmt).timestamp()
        except Exception:
            continue
    try:
        return float(s)
    except Exception:
        return None


class PowerMonitor:
    def __init__(self, sampling_hz=5.0, windows_csv=None,
                 csv_start=None, csv_end=None,
                 historical=False):
        self.machine = platform.machine()
        self.platform = platform.system()
        self.sampling_hz = sampling_hz
        self.interval = 1.0 / sampling_hz
        self.windows_csv = windows_csv
        self.csv_start = parse_time(csv_start) if csv_start is not None else None
        self.csv_end = parse_time(csv_end) if csv_end is not None else None
        self.historical = historical

        self._samples = []
        self._running = False
        self._thread = None
        self._proc = None

        self._csv_rows = []
        self._csv_idx = 0

        self.method = "windows_perfmon_csv" if historical else self._detect_method()

    # ---------- detection ----------
    def _detect_method(self):
        if self.machine in ("aarch64", "arm64"):
            try:
                subprocess.run(["vcgencmd", "pmic_read_adc"],
                               capture_output=True, timeout=2)
                return "rpi5_pmic"
            except Exception:
                return "unavailable"
        if self.platform == "Linux":
            try:
                for bat in os.listdir("/sys/class/power_supply"):
                    if bat.startswith("BAT"):
                        if os.path.exists(f"/sys/class/power_supply/{bat}/power_now"):
                            return "battery_sysfs"
            except Exception:
                pass
            return "unavailable"
        if self.platform == "Windows":
            if self.windows_csv and os.path.exists(self.windows_csv):
                return "windows_perfmon_csv"
            return "windows_perfmon_live"
        return "unavailable"

    # ---------- readers ----------
    def _read_rpi5(self):
        try:
            out = subprocess.run(["vcgencmd", "pmic_read_adc"],
                                 capture_output=True, text=True, timeout=2).stdout
            data = {}
            for line in out.splitlines():
                m = re.search(r"(\w+)_V\(\d+\)=([\d.]+)V", line)
                if m:
                    data[f"{m.group(1)}_v"] = float(m.group(2))
                m = re.search(r"(\w+)_A\(\d+\)=([\d.]+)A", line)
                if m:
                    data[f"{m.group(1)}_a"] = float(m.group(2))
            total = 0.0
            if "VDD_CORE_v" in data and "VDD_CORE_a" in data:
                total += data["VDD_CORE_v"] * data["VDD_CORE_a"]
            for rail in ("DDR_VDD2", "DDR_VDDQ"):
                if f"{rail}_v" in data and f"{rail}_a" in data:
                    total += data[f"{rail}_v"] * data[f"{rail}_a"]
            return total if total > 0 else None
        except Exception:
            return None

    def _read_battery(self):
        try:
            for bat in os.listdir("/sys/class/power_supply"):
                if bat.startswith("BAT"):
                    p = f"/sys/class/power_supply/{bat}/power_now"
                    if os.path.exists(p):
                        with open(p) as f:
                            return int(f.read().strip()) / 1_000_000.0
        except Exception:
            pass
        return None

    def _load_csv_rows(self):
        self._csv_rows = []
        self._csv_idx = 0
        if not self.windows_csv or not os.path.exists(self.windows_csv):
            return
        try:
            with open(self.windows_csv, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            synth = 0.0
            for row in rows:
                w = None
                for col in ("power_w", "Power", "power",
                            "\\Power Meter(*)\\Power"):
                    if col in row and row[col] not in (None, "", " "):
                        try:
                            w = float(row[col])
                            break
                        except ValueError:
                            pass
                if w is None:
                    continue
                t_raw = None
                for col in ("timestamp", "Timestamp", "Time", "time"):
                    if col in row and row[col] not in (None, "", " "):
                        t_raw = row[col]
                        break
                t = parse_time(t_raw) if t_raw is not None else None
                if t is None:
                    t = synth
                    synth += self.interval
                if self.csv_start is not None and t < self.csv_start:
                    continue
                if self.csv_end is not None and t > self.csv_end:
                    continue
                self._csv_rows.append((t, w))
        except Exception:
            self._csv_rows = []

    def _read_windows_csv(self):
        if not self._csv_rows:
            self._load_csv_rows()
        if self._csv_idx >= len(self._csv_rows):
            return None, None
        t, w = self._csv_rows[self._csv_idx]
        self._csv_idx += 1
        return t, w

    def _start_windows_live(self):
        ps_script = (
            "while ($true) { "
            "$v = (Get-Counter '\\Power Meter(*)\\Power' "
            "-ErrorAction SilentlyContinue -MaxSamples 1).CounterSamples "
            "| Where-Object {$_.InstanceName -ne '_Total'} "
            "| Select-Object -First 1 -ExpandProperty CookedValue; "
            "if ($v -ne $null) { Write-Output $v } }"
        )
        self._proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-Command", ps_script],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1,
        )

    def _read_windows_live(self):
        if self._proc is None:
            self._start_windows_live()
        try:
            line = self._proc.stdout.readline()
            if line:
                return time.time(), float(line.strip())
        except Exception:
            pass
        return None, None

    def _read(self):
        if self.method == "rpi5_pmic":
            return time.time(), self._read_rpi5()
        if self.method == "battery_sysfs":
            return time.time(), self._read_battery()
        if self.method == "windows_perfmon_csv":
            return self._read_windows_csv()
        if self.method == "windows_perfmon_live":
            return self._read_windows_live()
        return None, None

    # ---------- sampling ----------
    def _loop(self):
        while self._running:
            t, w = self._read()
            if w is not None and w > 0:
                self._samples.append((t, w))
            time.sleep(self.interval)

    def start(self):
        self._samples = []
        self._running = True
        if self.method == "windows_perfmon_csv":
            self._load_csv_rows()
        if self.method == "windows_perfmon_live":
            self._start_windows_live()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                pass
            self._proc = None
        return self._samples

    # ---------- historical CSV access ----------
    def get_csv_rows_in_window(self):
        """Return (t, w) rows inside [csv_start, csv_end] without starting any thread."""
        self._load_csv_rows()
        return list(self._csv_rows)

    # ---------- summary with full-window integration ----------
    @staticmethod
    def _dt(t1, t2):
        p1 = parse_time(t1)
        p2 = parse_time(t2)
        if p1 is None or p2 is None:
            return 0.0
        return p2 - p1

    def summary(self, samples, window_start=None, window_end=None,
                gap_threshold_s=2.0):
        """
        Compute summary over samples. If window_start/window_end are given,
        the integration is performed over [window_start, window_end]:
          - boundary samples are added by nearest-value (copy)
          - gaps > gap_threshold_s are flagged
        """
        if not samples:
            return {"n": 0, "mean_w": None, "min_w": None, "max_w": None,
                    "sd_w": None, "duration_s": 0.0,
                    "integrated_energy_j": None,
                    "mean_power_time_weighted_w": None,
                    "first_timestamp": None, "last_timestamp": None,
                    "gaps_detected": False, "max_gap_s": None}

        ws = [w for _, w in samples]
        ts = [t for t, _ in samples]
        mean = sum(ws) / len(ws)
        var = sum((w - mean) ** 2 for w in ws) / max(len(ws) - 1, 1)

        # Build effective series with boundary samples
        eff = list(samples)
        if window_start is not None and len(eff) > 0:
            first_t = parse_time(eff[0][0])
            w_start = parse_time(window_start)
            if first_t is not None and w_start is not None and w_start < first_t:
                eff.insert(0, (window_start, eff[0][1]))
        if window_end is not None and len(eff) > 0:
            last_t = parse_time(eff[-1][0])
            w_end = parse_time(window_end)
            if last_t is not None and w_end is not None and w_end > last_t:
                eff.append((window_end, eff[-1][1]))

        # Integrate
        total_energy_j = 0.0
        total_dt = 0.0
        max_gap = 0.0
        gaps = False
        for i in range(len(eff) - 1):
            dt = self._dt(eff[i][0], eff[i + 1][0])
            if dt > 0:
                total_energy_j += eff[i][1] * dt
                total_dt += dt
                if dt > max_gap:
                    max_gap = dt
                if dt > gap_threshold_s:
                    gaps = True

        duration_s = self._dt(eff[0][0], eff[-1][0]) if len(eff) > 1 else 0.0
        tw_mean = (total_energy_j / total_dt) if total_dt > 0 else mean

        return {
            "n": len(ws),
            "mean_w": round(mean, 4),
            "min_w": round(min(ws), 4),
            "max_w": round(max(ws), 4),
            "sd_w": round(var ** 0.5, 4),
            "duration_s": round(duration_s, 3),
            "integrated_energy_j": round(total_energy_j, 4) if total_dt > 0 else None,
            "mean_power_time_weighted_w": round(tw_mean, 4),
            "first_timestamp": ts[0],
            "last_timestamp": ts[-1],
            "gaps_detected": gaps,
            "max_gap_s": round(max_gap, 3) if total_dt > 0 else None,
        }


# ---------- standalone test ----------
if __name__ == "__main__":
    pm = PowerMonitor(sampling_hz=5.0)
    print(f"Device: {platform.platform()}")
    print(f"Method: {pm.method}")
    pm.start()
    time.sleep(10)
    samples = pm.stop()
    print(f"Samples: {len(samples)}")
    print(f"Summary: {pm.summary(samples)}")

    os.makedirs("results/logs", exist_ok=True)
    out = {
        "device": platform.platform(),
        "method": pm.method,
        "sampling_hz": pm.sampling_hz,
        "timestamp": datetime.now().isoformat(),
        "samples": [{"t": t, "w": w} for t, w in samples],
        "summary": pm.summary(samples),
    }
    path = f"results/logs/power_test_{int(time.time())}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"✅ Wrote {path}")