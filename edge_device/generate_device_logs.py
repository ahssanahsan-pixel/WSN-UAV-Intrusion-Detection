# generate_device_logs.py — النسخة الكاملة المحدثة
"""
Generate raw per-run logs for the edge-device experiments.

Two modes:
  - mode=new         : run the model now and record power in parallel.
                       (Live on Pi 5/Linux/Windows; or per-run CSV.)
  - mode=historical  : do NOT run the model. Use a saved CSV and the
                       saved run windows (one per repetition) to compute
                       power statistics only.

Per-repetition CSV windows:
  CSV_WINDOWS must be a JSON string like:
    [{"start":"2026-12-18T21:27:11","end":"2026-12-18T21:27:19"},
     {"start":"2026-12-18T21:27:21","end":"2026-12-18T21:27:29"}, ...]
  (5 entries = 5 repetitions). If absent, a single WINDOWS_CSV per run
  is used (or live mode).

Other fixes:
  - n_repetitions_total and n_repetitions_valid are reported separately.
  - Mean ± SD is only emitted if all repetitions are valid.
  - Model source and SHA-256 are recorded.
  - Power window is [t_start_wall, t_end_wall] (new mode) or
    [win.start, win.end] (historical mode) per repetition.
"""
import hashlib
import json
import os
import statistics
import time
from datetime import datetime

import numpy as np

from config import N_SAMPLES, WARMUP_SAMPLES, REPETITIONS, POWER_SAMPLE_INTERVAL
from data_loader import load_dataset
from models import build_model, TORCH_AVAILABLE
from power_monitor_v2 import PowerMonitor, parse_time

MODELS = [
    "Random Forest", "XGBoost", "Decision Tree", "Transformer",
    "CNN1D", "MLP", "Linear SVM", "Logistic Regression",
]

POWER_HZ = 1.0 / POWER_SAMPLE_INTERVAL


# ---------- helpers ----------
def sha256_file(path):
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_or_train(model_name, X, y, input_dim, n_classes, ds):
    safe = model_name.replace(" ", "_")
    pkl_path = f"models_saved/{safe}_{ds}.pkl"
    pt_path = f"models_saved/{safe}_{ds}.pt"
    if os.path.exists(pkl_path):
        import joblib
        return (joblib.load(pkl_path), False, "models_saved",
                pkl_path, sha256_file(pkl_path))
    if os.path.exists(pt_path):
        import torch
        model = build_model(model_name, input_dim, n_classes)
        model.load_state_dict(torch.load(pt_path))
        model.eval()
        return (model, True, "models_saved",
                pt_path, sha256_file(pt_path))
    model = build_model(model_name, input_dim, n_classes)
    if model is None:
        return None, False, "unavailable", None, None
    is_torch = TORCH_AVAILABLE and hasattr(model, "parameters")
    if is_torch:
        import torch
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        crit = torch.nn.CrossEntropyLoss()
        X_t = torch.tensor(X[: int(0.8 * len(X))])
        y_t = torch.tensor(y[: int(0.8 * len(y))])
        model.train()
        bs = 64
        for _ in range(5):
            perm = torch.randperm(len(X_t))
            for i in range(0, len(X_t), bs):
                idx = perm[i : i + bs]
                opt.zero_grad()
                loss = crit(model(X_t[idx]), y_t[idx])
                loss.backward()
                opt.step()
        model.eval()
    else:
        model.fit(X[: int(0.8 * len(X))], y[: int(0.8 * len(y))])
    os.makedirs("models_saved", exist_ok=True)
    if is_torch:
        import torch
        torch.save(model.state_dict(), pt_path)
        path = pt_path
    else:
        import joblib
        joblib.dump(model, pkl_path)
        path = pkl_path
    return model, is_torch, "trained_from_scratch", path, sha256_file(path)


# ---------- single model/dataset ----------
def run_one(model_name, X, y, input_dim, n_classes, ds,
            mode="new", windows_csv=None, csv_windows=None):
    """
    mode:
      - "new"       : run the model now and record power.
      - "historical": do NOT run the model; use CSV windows.
    csv_windows: list of dicts [{"start":..., "end":...}, ...] length REPETITIONS.
    """
    (model, is_torch, model_source, model_path,
     model_sha) = load_or_train(model_name, X, y, input_dim, n_classes, ds)
    if model is None:
        return {"error": f"{model_name} requires PyTorch"}

    runs = []
    power_method = "unavailable"

    # warmup only in new mode
    if mode == "new":
        for i in range(min(WARMUP_SAMPLES, len(X))):
            x = X[i : i + 1]
            if is_torch:
                import torch
                with torch.no_grad():
                    model(torch.tensor(x))
            else:
                model.predict(x)

    for rep in range(REPETITIONS):
        if mode == "historical":
            # Use CSV windows; do NOT run the model.
            if not csv_windows or rep >= len(csv_windows):
                continue
            win = csv_windows[rep]
            ws = win.get("start")
            we = win.get("end")
            pm = PowerMonitor(windows_csv=windows_csv,
                              csv_start=ws, csv_end=we,
                              historical=True)
            power_method = pm.method
            rows = pm.get_csv_rows_in_window()
            filtered = rows
            window_start = ws
            window_end = we
            total_time_s = None
            mean_latency_ms = None
            sd_latency_ms = None
            p95_latency_ms = None
            throughput_sps = None
        else:
            # NEW mode: start power monitor, then run model
            pm = PowerMonitor(sampling_hz=POWER_HZ,
                              windows_csv=windows_csv)
            power_method = pm.method
            pm.start()
            time.sleep(0.5)

            latencies = []
            t_start = time.perf_counter()
            t_start_wall = time.time()
            for i in range(N_SAMPLES):
                x = X[i % len(X) : i % len(X) + 1]
                t0 = time.perf_counter()
                if is_torch:
                    import torch
                    with torch.no_grad():
                        model(torch.tensor(x))
                else:
                    model.predict(x)
                latencies.append((time.perf_counter() - t0) * 1000.0)
            t_end = time.perf_counter()
            t_end_wall = time.time()

            samples = pm.stop()
            arr = np.array(latencies)
            total_time_s = t_end - t_start
            filtered = [(t, w) for t, w in samples
                        if t_start_wall <= t <= t_end_wall]
            window_start = t_start_wall
            window_end = t_end_wall
            mean_latency_ms = round(float(arr.mean()), 3)
            sd_latency_ms = round(float(arr.std()), 3)
            p95_latency_ms = round(float(np.percentile(arr, 95)), 3)
            throughput_sps = round(N_SAMPLES / total_time_s, 1)

        # integrate
        summary = pm.summary(filtered,
                             window_start=window_start,
                             window_end=window_end)

        energy_j = None
        energy_mj = None
        if summary["mean_w"] and total_time_s:
            energy_j = summary["mean_w"] * total_time_s
            energy_mj = energy_j / N_SAMPLES * 1000.0
        integrated_j = summary.get("integrated_energy_j")
        integrated_mj = (integrated_j / N_SAMPLES * 1000.0
                         if (integrated_j is not None and N_SAMPLES) else None)

        valid = summary["n"] > 0 and not summary.get("gaps_detected", False)
        runs.append({
            "repetition": rep,
            "valid": valid,
            "mode": mode,
            "n_samples": N_SAMPLES,
            "total_time_s": total_time_s,
            "window_start": window_start,
            "window_end": window_end,
            "mean_latency_ms": mean_latency_ms,
            "sd_latency_ms": sd_latency_ms,
            "p95_latency_ms": p95_latency_ms,
            "throughput_sps": throughput_sps,
            "power_summary": summary,
            "total_energy_j": round(energy_j, 3) if energy_j is not None else None,
            "energy_per_sample_mj": round(energy_mj, 3) if energy_mj is not None else None,
            "integrated_energy_j": integrated_j,
            "integrated_energy_per_sample_mj": (
                round(integrated_mj, 3) if integrated_mj is not None else None
            ),
            "power_samples": [{"t": t, "w": w} for t, w in filtered],
            "n_power_samples_in_window": len(filtered),
        })

    valid_runs = [r for r in runs if r.get("valid")]
    n_valid = len(valid_runs)
    n_total = REPETITIONS

    def median(key, rows):
        vals = [r[key] for r in rows if r.get(key) is not None]
        if not vals:
            return None
        vals.sort()
        return vals[len(vals) // 2]

    def mean_sd(key, rows):
        vals = [r[key] for r in rows if r.get(key) is not None]
        if len(vals) != len(rows) or len(vals) == 0:
            return None, None
        m = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return round(m, 3), round(sd, 3)

    mean_e, sd_e = mean_sd("energy_per_sample_mj", valid_runs)
    mean_int, sd_int = mean_sd("integrated_energy_per_sample_mj", valid_runs)

    return {
        "model": model_name,
        "model_source": model_source,
        "model_path": model_path,
        "model_sha256": model_sha,
        "mode": mode,
        "n_repetitions_total": n_total,
        "n_repetitions_valid": n_valid,
        "n_samples_per_repetition": N_SAMPLES,
        "power_method": power_method,
        "windows_csv": windows_csv,
        "runs": runs,
        "median_mean_latency_ms": median("mean_latency_ms", runs),
        "median_throughput_sps": median("throughput_sps", runs),
        "median_energy_per_sample_mj": median("energy_per_sample_mj", runs),
        "median_integrated_energy_per_sample_mj":
            median("integrated_energy_per_sample_mj", runs),
        "mean_energy_per_sample_mj": mean_e,
        "sd_energy_per_sample_mj": sd_e,
        "mean_integrated_energy_per_sample_mj": mean_int,
        "sd_integrated_energy_per_sample_mj": sd_int,
    }


# ---------- main ----------
def main():
    os.makedirs("results/logs", exist_ok=True)
    device = os.environ.get("DEVICE_NAME", "unknown")
    mode = os.environ.get("MODE", "new")
    windows_csv = os.environ.get("WINDOWS_CSV")
    csv_windows_env = os.environ.get("CSV_WINDOWS")
    csv_windows = json.loads(csv_windows_env) if csv_windows_env else None

    print(f"Device: {device} | mode: {mode}")
    print(f"N_SAMPLES={N_SAMPLES}, REPETITIONS={REPETITIONS}, POWER_HZ={POWER_HZ}")
    if windows_csv:
        print(f"WINDOWS_CSV={windows_csv}")
    if csv_windows:
        print(f"CSV_WINDOWS: {len(csv_windows)} windows")

    for ds in ["WSN-DS", "UAVIDS-2025"]:
        print(f"\n{'='*60}\nDataset: {ds}\n{'='*60}")
        X, y, classes = load_dataset(ds)
        n_classes = len(classes)
        for model_name in MODELS:
            print(f"  [{device}] {ds} / {model_name} ({mode}) ...")
            try:
                log = run_one(model_name, X, y, X.shape[1], n_classes, ds,
                              mode=mode, windows_csv=windows_csv,
                              csv_windows=csv_windows)
                log["device"] = device
                log["dataset"] = ds
                log["timestamp"] = datetime.now().isoformat()
                safe = model_name.replace(" ", "_")
                path = f"results/logs/run_{device}_{ds}_{safe}.json"
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(log, f, indent=2, ensure_ascii=False)
                print(f"    ✅ {path}  (valid {log['n_repetitions_valid']}/"
                      f"{log['n_repetitions_total']})")
            except Exception as e:
                print(f"    ❌ {e}")


if __name__ == "__main__":
    main()