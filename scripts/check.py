#!/usr/bin/env python3
"""Проверка ядер на небольшой системе: mpiexec -n P python scripts/check.py [M N]"""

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


def main():
    M, N = (int(v) for v in sys.argv[1:3]) if len(sys.argv) > 2 else (3000, 200)
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    rcounts, displs = auxiliary_arrays_determination(M, comm.Get_size())
    A_part, b_part = local_system(comm, M, N)

    A = np.empty((M, N)) if rank == 0 else None
    b = np.empty(M) if rank == 0 else None
    comm.Gatherv(
        [A_part, MPI.DOUBLE],
        [A, rcounts * N, displs * N, MPI.DOUBLE] if rank == 0 else None,
        root=0,
    )
    comm.Gatherv(
        [b_part, MPI.DOUBLE], [b, rcounts, displs, MPI.DOUBLE] if rank == 0 else None
    )

    x = np.cos(np.arange(N))
    ax = mat_vec(comm, A_part, x, M, CommTimer())
    atb = transposed_mat_vec(comm, A_part, b_part, CommTimer())

    solutions = {}
    for name, cg in CG_VERSIONS.items():
        xs, iters = cg(comm, A_part, b_part, N, N, CommTimer())
        solutions[name] = (
            xs if name == "cg_simple" else gather_vector(comm, xs, N),
            iters,
        )

    if rank == 0:
        x_ref = np.linalg.lstsq(A, b, rcond=None)[0]
        ok = np.allclose(ax, A @ x, rtol=1e-12, atol=1e-10)
        ok &= np.allclose(atb, A.T @ b, rtol=1e-12, atol=1e-10)
        line = f"p={comm.Get_size()} M={M} N={N}: A x {'OK' if ok else 'FAIL'}"
        for name, (xs, iters) in solutions.items():
            diff = np.linalg.norm(xs - x_ref) / np.linalg.norm(x_ref)
            ok &= diff < 1e-8
            line += f", {name} {iters} it. diff {diff:.1e}"
        print(line + ("" if ok else "  MISMATCH"))


if __name__ == "__main__":
    main()
