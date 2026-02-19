# Script Batch: Esecuzione massiva ASWA (ESM/DYNA ASC)
# Output: results/tables/aswa_optimized_results.xlsx

import numpy as np
import pandas as pd
from pathlib import Path
import sys
import re
import time

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from aswa import adaptive_asymmetric_cut
except ImportError:
    print("[ERR] Modulo 'aswa.py' non trovato."); sys.exit(1)

DATA_DIR = Path("02_data_original/Original")
OUT_FILE = Path("results/tables/aswa_optimized_results.xlsx")
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

TOLERANCES = [1.0]
PERIODS = np.logspace(np.log10(0.01), np.log10(1.1), 40)
DAMPING = 0.05
MAX_FILES = 2000


def load_asc_esm_ndata(p: Path):
    """
    Loader per ASC ESM/DYNA:
    - dt da SAMPLING_INTERVAL_S
    - numero campioni da NDATA
    - acc = ultimi NDATA float del file (evita numeri dell'header)
    """
    try:
        txt = p.read_text(encoding="latin-1", errors="ignore")

        m_dt = re.search(r"SAMPLING_INTERVAL_S:\s*([0-9eE\.\+\-]+)", txt)
        dt = float(m_dt.group(1)) if m_dt else 0.005
        if (dt <= 0.0) or (dt > 0.2):
            dt = 0.005

        m_n = re.search(r"NDATA:\s*(\d+)", txt)
        ndata = int(m_n.group(1)) if m_n else None

        nums = []
        for tok in txt.split():
            try:
                nums.append(float(tok))
            except ValueError:
                continue

        if not nums:
            return dt, np.asarray([], dtype=np.float64)

        nums = np.asarray(nums, dtype=np.float64)

        if (ndata is not None) and (ndata > 0) and (ndata <= nums.size):
            acc = nums[-ndata:]
        else:
            # Fallback: se NDATA manca, evita l'header prendendo un blocco finale “ragionevole”
            acc = nums[-200000:] if nums.size > 200000 else nums

        return dt, acc

    except Exception:
        return 0.005, np.asarray([], dtype=np.float64)


def compute_skewness(acc, dt):
    n = acc.size
    if n == 0:
        return 0.0
    t = np.arange(n, dtype=np.float64) * dt
    w = acc**2
    E = float(np.sum(w))
    if E <= 0.0:
        return 0.0
    mu = float(np.sum(t * w) / E)
    var = float(np.sum((t - mu)**2 * w) / E)
    if var <= 0.0:
        return 0.0
    sigma = np.sqrt(var)
    m3 = float(np.sum(((t - mu)**3 * w) / E))
    return float(m3 / (sigma**3))


def main():
    files = sorted(DATA_DIR.glob("**/*.ASC"))
    if not files:
        print(f"[ERR] Nessun .ASC trovato in: {DATA_DIR}")
        return

    print("--- ASWA BATCH RUN (NDATA loader) ---")
    print(f"SRC: {DATA_DIR}")
    print(f"Files: {len(files)} | Tol: {TOLERANCES}%")

    out_rows = []
    t0 = time.time()

    for k, f in enumerate(files[:MAX_FILES]):
        try:
            dt, acc = load_asc_esm_ndata(f)

            # almeno 1 secondo + un minimo hard (evita casi degeneri)
            min_samples = int(max(200, round(1.0 / dt)))
            if acc.size < min_samples:
                continue

            row = {
                "ID": f.stem,
                "FileName": f.name,
                "dt": float(dt),
                "Dur_tot": float(acc.size * dt),
                "Skewness": float(compute_skewness(acc, dt)),
            }

            for tol in TOLERANCES:
                _, info = adaptive_asymmetric_cut(acc, dt, PERIODS, DAMPING, tolerance=tol)
                lbl = f"ASWA_tol{tol:g}"
                row.update({
                    f"{lbl}_dur": float(info["dur_cut"]),
                    f"{lbl}_errW": float(info["err"]),
                    f"{lbl}_save%": float(info["savings"]),
                    f"{lbl}_t_min": float(info["t_min"]),
                    f"{lbl}_t_max": float(info["t_max"]),
                    f"{lbl}_status": "OK" if info["err"] <= tol + 1e-6 else "FAIL",
                })

            out_rows.append(row)

            if (k + 1) % 10 == 0:
                elapsed = time.time() - t0
                rate = (k + 1) / elapsed if elapsed > 0 else 0.0
                sav = row.get(f"ASWA_tol{TOLERANCES[0]:g}_save%", 0.0)
                print(f"[{k+1}/{len(files)}] {f.name[:25]:25s} Sav:{sav:5.1f}% ({rate:.2f} file/s)", flush=True)

        except Exception as e:
            print(f"[ERR] {f.name}: {e}")

    if out_rows:
        pd.DataFrame(out_rows).to_excel(OUT_FILE, index=False)
        print(f"\nSalvataggio completato: {OUT_FILE}")
    else:
        print("Nessun record elaborato.")


if __name__ == "__main__":
    main()
