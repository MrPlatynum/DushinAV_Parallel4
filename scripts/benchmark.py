#!/usr/bin/env python3
"""
Все эксперименты ЛР4; сырые результаты — report/raw/*.json, графики и таблицы строит analyze.py.

python scripts/benchmark.py                 # все эксперименты
python scripts/benchmark.py strong weak     # только выбранные
"""

import os

# Иначе numpy.dot сам использовал бы несколько ядер и исказил сравнение по числу процессов.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "report" / "raw"

# Наборы из задания (N, M) уменьшены по M в SCALE раз: в исходном виде A и B занимают по 32 ГБ.
# На кластере: LAB4_SCALE=1 LAB4_PROCS=1,2,4,8,16,32,64 (см. slurm/run_cluster.sh).
SCALE = int(os.environ.get("LAB4_SCALE", "40"))
SETS = {
    "A": (200, 20_000_000 // SCALE),
    "B": (500, 8_000_000 // SCALE),
    "C": (1000, 2_000_000 // SCALE),
    "S": (
        500,
        2000,
    ),  # малый набор (8 МБ, помещается в кэш L3): итерация короткая, видны обмены
}
# 6 — физические ядра ноутбука, 12 — логические, 16 — больше, чем есть
PROCS = [int(v) for v in os.environ.get("LAB4_PROCS", "1,2,4,6,8,12,16").split(",")]
ITERS = (
    5  # меньше, чем нужно до сходимости: у всех версий одинаковая вычислительная работа
)
REPEATS = {"A": 5, "B": 5, "C": 5, "S": 50}
WEAK_N, WEAK_M_PER_PROCESS = 500, 25_000  # 100 МБ матрицы на процесс
WEAK_PROCS = [p for p in PROCS if p & (p - 1) == 0]
COMM_SIZES = [200, 500, 1000, 10_000, 100_000]
BANDWIDTH_PROCS = sorted(set(PROCS) | {3})
SCATTER_PROCS = [p for p in WEAK_PROCS if p > 1]


def run_worker(p, *args):
    mpiexec = os.environ.get("MPIEXEC") or shutil.which("mpiexec")
    if mpiexec is None:
        sys.exit(
            "mpiexec не найден: добавьте MPI в PATH или задайте переменную MPIEXEC"
        )
    worker = str(ROOT / "scripts" / "worker.py")
    cmd = [mpiexec, "-n", str(p), sys.executable, worker, *map(str, args)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def strong():
    rows = []
    for name, (N, M) in SETS.items():
        for p in PROCS:
            r = run_worker(p, "kernels", M, N, ITERS, REPEATS[name])
            r["set"] = name
            rows.append(r)
            print(
                f"strong {name} ({M}x{N}) p={p}: "
                + ", ".join(
                    f"{k} {1e3 * r[k]['iteration']:.2f} ms/it"
                    for k in ("cg_full", "cg_fused", "cg_simple")
                ),
                flush=True,
            )
    return rows


def weak():
    rows = []
    for p in WEAK_PROCS:
        r = run_worker(p, "kernels", p * WEAK_M_PER_PROCESS, WEAK_N, ITERS, 5)
        rows.append(r)
        print(
            f"weak p={p} M={r['M']}: cg_simple {1e3 * r['cg_simple']['iteration']:.2f} ms/it",
            flush=True,
        )
    return rows


def comm():
    rows = []
    for p in PROCS[1:]:
        rows.append(run_worker(p, "comm", 200, *COMM_SIZES))
        print(f"comm p={p} done", flush=True)
    return rows


def bandwidth():
    rows = []
    for p in BANDWIDTH_PROCS:
        r = run_worker(p, "bandwidth", 128, 10)
        rows.append(r)
        print(f"bandwidth p={p}: {r['gb_per_s']:.1f} GB/s", flush=True)
    return rows


def scatter():
    N, M = SETS["C"]
    rows = []
    for p in SCATTER_PROCS:
        r = run_worker(p, "scatter", M, N, 3)
        rows.append(r)
        print(f"scatter p={p}: {r['time']:.3f} s", flush=True)
    return rows


EXPERIMENTS = {
    "strong": strong,
    "weak": weak,
    "comm": comm,
    "bandwidth": bandwidth,
    "scatter": scatter,
}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or EXPERIMENTS:
        rows = EXPERIMENTS[name]()
        with open(RAW / f"{name}.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
    print(f"Saved to {RAW}")


if __name__ == "__main__":
    main()
