#!/usr/bin/env python3
"""
Замеры при P процессах (запускается из benchmark.py), результат — одна строка JSON:
  mpiexec -n P python scripts/worker.py kernels M N ITERS REPEATS
  mpiexec -n P python scripts/worker.py comm REPEATS N1 N2 ...
  mpiexec -n P python scripts/worker.py bandwidth MB_PER_PROCESS REPEATS
  mpiexec -n P python scripts/worker.py scatter M N REPEATS
"""

import json
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kernels import (  # noqa: E402
    CG_VERSIONS,
    CommTimer,
    auxiliary_arrays_determination,
    gather_vector,
    local_system,
    mat_vec,
    transposed_mat_vec,
)

COMM = MPI.COMM_WORLD


def worst(*values):
    """Максимум каждого значения по процессам (результат только на процессе 0)."""
    local = np.array(values, dtype=np.float64)
    out = np.empty_like(local)
    COMM.Reduce(local, out, op=MPI.MAX, root=0)
    return out


def timed(func, repeats, warmup=1):
    """func() -> (result, comm_time). Медиана по повторам: полное время и время обменов."""
    totals, comms = [], []
    for it in range(warmup + repeats):
        COMM.Barrier()
        t0 = MPI.Wtime()
        result, comm_time = func()
        w = worst(MPI.Wtime() - t0, comm_time)
        if it >= warmup:
            totals.append(w[0])
            comms.append(w[1])
    if COMM.Get_rank() != 0:
        return None, result
    return {"total": float(np.median(totals)), "comm": float(np.median(comms))}, result


def kernels(M, N, iters, repeats):
    COMM.Barrier()
    t0 = MPI.Wtime()
    A_part, b_part = local_system(COMM, M, N)
    gen = worst(MPI.Wtime() - t0)
    rcounts, _ = auxiliary_arrays_determination(M, COMM.Get_size())
    x = np.cos(np.arange(N))
    x_part = np.ones(rcounts[COMM.Get_rank()])
    row = {"M": M, "N": N}

    def run(kernel):
        timer = CommTimer()
        return kernel(timer), timer.total

    stats, _ = timed(lambda: run(lambda t: mat_vec(COMM, A_part, x, M, t)), repeats)
    row["mat_vec"] = stats
    stats, _ = timed(
        lambda: run(lambda t: transposed_mat_vec(COMM, A_part, x_part, t)), repeats
    )
    row["transposed_mat_vec"] = stats

    solutions = {}
    for name, cg in CG_VERSIONS.items():
        stats, (xs, its) = timed(
            lambda cg=cg: run(lambda t: cg(COMM, A_part, b_part, N, iters, t)), repeats
        )
        x_full = xs if name == "cg_simple" else gather_vector(COMM, xs, N)
        if COMM.Get_rank() == 0:
            stats["iterations"] = its
            stats["iteration"] = stats["total"] / its
            row[name] = stats
            solutions[name] = x_full
    if COMM.Get_rank() == 0:
        row["generation"] = float(gen[0])
        ref = solutions["cg_full"]
        row["versions_diff"] = max(
            float(np.linalg.norm(v - ref) / np.linalg.norm(ref))
            for v in solutions.values()
        )
    return row


def comm_ops(repeats, sizes):
    """Время отдельных коллективных операций при длине вектора N (как в методе сопряжённых градиентов)."""
    numprocs = COMM.Get_size()
    row = {}
    for N in sizes:
        rcounts, displs = auxiliary_arrays_determination(N, numprocs)
        part = np.ones(rcounts[COMM.Get_rank()])
        full = np.ones(N)
        out_full = np.empty(N)
        full32 = full.astype(np.float32)
        out32 = np.empty(N, dtype=np.float32)
        one, three = np.ones(1), np.ones(3)
        ops = {
            "Allreduce_1": lambda: COMM.Allreduce(one, np.empty(1)),
            "Allreduce_3": lambda: COMM.Allreduce(three, np.empty(3)),
            "Allgatherv_N": lambda: COMM.Allgatherv(
                [part, MPI.DOUBLE], [out_full, rcounts, displs, MPI.DOUBLE]
            ),
            "Reduce_scatter_N": lambda: COMM.Reduce_scatter(
                [full, N, MPI.DOUBLE],
                [np.empty(rcounts[COMM.Get_rank()]), MPI.DOUBLE],
                recvcounts=rcounts,
                op=MPI.SUM,
            ),
            "Allreduce_N": lambda: COMM.Allreduce(full, out_full),
            "Allreduce_N_float32": lambda: COMM.Allreduce(full32, out32),
            "Reduce_N": lambda: COMM.Reduce(full, out_full, root=0),
        }
        row[str(N)] = {}
        for name, op in ops.items():
            times = []
            for it in range(5 + repeats):
                COMM.Barrier()
                t0 = MPI.Wtime()
                op()
                w = worst(MPI.Wtime() - t0)
                if it >= 5:
                    times.append(w[0] if COMM.Get_rank() == 0 else 0.0)
            if COMM.Get_rank() == 0:
                row[str(N)][name] = float(np.median(times))
    return row


def bandwidth(mb, repeats):
    """Суммарная скорость чтения памяти, когда все P процессов одновременно читают свои массивы."""
    a = np.ones(mb * 1024 * 1024 // 8)
    a.dot(a)
    times = []
    for _ in range(repeats):
        COMM.Barrier()
        t0 = MPI.Wtime()
        a.dot(a)
        w = worst(MPI.Wtime() - t0)
        times.append(w[0] if COMM.Get_rank() == 0 else 0.0)
    if COMM.Get_rank() != 0:
        return None
    t = float(np.median(times))
    return {
        "mb_per_process": mb,
        "time": t,
        "gb_per_s": COMM.Get_size() * a.nbytes / t / 1e9,
    }


def scatter(M, N, repeats):
    """Рассылка матрицы с процесса 0 (как в ЛР1–ЛР3, если данные лежат на одном процессе)."""
    rank = COMM.Get_rank()
    rcounts, displs = auxiliary_arrays_determination(M, COMM.Get_size())
    A = np.random.default_rng(0).standard_normal((M, N)) if rank == 0 else None
    part = np.empty((rcounts[rank], N))
    times = []
    for it in range(1 + repeats):
        COMM.Barrier()
        t0 = MPI.Wtime()
        sendbuf = [A, rcounts * N, displs * N, MPI.DOUBLE] if rank == 0 else None
        COMM.Scatterv(sendbuf, [part, MPI.DOUBLE], root=0)
        w = worst(MPI.Wtime() - t0)
        if it >= 1:
            times.append(w[0] if rank == 0 else 0.0)
    return {"M": M, "N": N, "time": float(np.median(times))} if rank == 0 else None


def main():
    mode, args = sys.argv[1], [int(v) for v in sys.argv[2:]]
    if mode == "kernels":
        row = kernels(*args)
    elif mode == "comm":
        row = comm_ops(args[0], args[1:])
    elif mode == "bandwidth":
        row = bandwidth(*args)
    else:
        row = scatter(*args)
    if COMM.Get_rank() == 0:
        print(json.dumps({"mode": mode, "p": COMM.Get_size(), **row}))


if __name__ == "__main__":
    main()
