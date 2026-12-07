"""
Вычислительные ядра из ЛР1–ЛР3 на уже распределённых данных и учёт времени обменов.

Матрица A разбита по строкам. Каждый процесс генерирует свою полосу сам: так, как советует лекция,
и иначе процессу 0 пришлось бы хранить и рассылать гигабайты.
"""

import numpy as np
from mpi4py import MPI

# Невязка ниже уровня ошибок округления: дальше x не меняется, а p += r / (r, r) переполнится.
RR_FLOOR = np.finfo(np.float64).eps ** 2


def auxiliary_arrays_determination(M, numprocs):
    if M < 0 or numprocs < 1:
        raise ValueError("нужно M >= 0 и numprocs >= 1")
    ave, res = divmod(M, numprocs)
    rcounts = np.empty(numprocs, dtype=np.int32)
    displs = np.empty(numprocs, dtype=np.int32)
    displs[0] = 0
    for k in range(numprocs):
        rcounts[k] = ave + 1 if k < res else ave
        if k > 0:
            displs[k] = displs[k - 1] + rcounts[k - 1]
    return rcounts, displs


class CommTimer:
    """Вызывает операцию MPI и накапливает время, проведённое в обменах."""

    def __init__(self):
        self.total = 0.0

    def __call__(self, operation, *args, **kwargs):
        t0 = MPI.Wtime()
        operation(*args, **kwargs)
        self.total += MPI.Wtime() - t0


def x_true(N):
    return np.sin(2 * np.pi * np.arange(N) / N)


def local_system(comm, M, N, seed=42, noise=0.01):
    """Своя полоса A_part (rcounts_M[rank] x N) и b_part = A_part x_true + шум."""
    rank = comm.Get_rank()
    rcounts, _ = auxiliary_arrays_determination(M, comm.Get_size())
    rng = np.random.default_rng([seed, rank])
    A_part = rng.standard_normal((rcounts[rank], N))
    b_exact = A_part @ x_true(N)
    b_part = b_exact + noise * np.sqrt(N) * rng.standard_normal(rcounts[rank])
    return A_part, b_part


def parallel_dot(comm, u_part, v_part, timer):
    local = np.array([np.dot(u_part, v_part)])
    total = np.empty(1)
    timer(comm.Allreduce, [local, MPI.DOUBLE], [total, MPI.DOUBLE], op=MPI.SUM)
    return total[0]


def mat_vec(comm, A_part, x, M, timer):
    """ЛР1: b = A x, x целиком у всех, части b собираются на процессе 0 через Gatherv."""
    rcounts, displs = auxiliary_arrays_determination(M, comm.Get_size())
    b_part = A_part @ x
    b = np.empty(M) if comm.Get_rank() == 0 else None
    recvbuf = [b, rcounts, displs, MPI.DOUBLE] if b is not None else None
    timer(comm.Gatherv, [b_part, MPI.DOUBLE], recvbuf, root=0)
    return b


def transposed_mat_vec(comm, A_part, x_part, timer):
    """ЛР2: b = A^T x, x разбит как строки A, вклады суммируются через Reduce."""
    N = A_part.shape[1]
    b_temp = A_part.T @ x_part
    b = np.empty(N) if comm.Get_rank() == 0 else None
    recvbuf = [b, N, MPI.DOUBLE] if b is not None else None
    timer(comm.Reduce, [b_temp, N, MPI.DOUBLE], recvbuf, op=MPI.SUM, root=0)
    return b


def cg_full(comm, A_part, b_part, N, maxiter, timer):
    """ЛР3, программа 3-1: векторы по частям; за итерацию Allgatherv, Reduce_scatter, 2 Allreduce."""
    rcounts_N, displs_N = auxiliary_arrays_determination(N, comm.Get_size())
    N_part = int(rcounts_N[comm.Get_rank()])
    x_part = np.zeros(N_part)
    x = np.empty(N)
    p = np.empty(N)
    r_part = np.empty(N_part)
    q_part = np.empty(N_part)
    p_part = np.zeros(N_part)

    pq = rr0 = 0.0
    s = 1
    while s <= maxiter:
        if s == 1:
            timer(
                comm.Allgatherv,
                [x_part, N_part, MPI.DOUBLE],
                [x, rcounts_N, displs_N, MPI.DOUBLE],
            )
            r_temp = A_part.T @ (A_part @ x - b_part)
            timer(
                comm.Reduce_scatter,
                [r_temp, N, MPI.DOUBLE],
                [r_part, N_part, MPI.DOUBLE],
                recvcounts=rcounts_N,
                op=MPI.SUM,
            )
        else:
            r_part -= q_part / pq
        rr = parallel_dot(comm, r_part, r_part, timer)
        if s == 1:
            rr0 = rr
        if rr <= RR_FLOOR * rr0:
            break
        p_part += r_part / rr
        timer(
            comm.Allgatherv,
            [p_part, N_part, MPI.DOUBLE],
            [p, rcounts_N, displs_N, MPI.DOUBLE],
        )
        q_temp = A_part.T @ (A_part @ p)
        timer(
            comm.Reduce_scatter,
            [q_temp, N, MPI.DOUBLE],
            [q_part, N_part, MPI.DOUBLE],
            recvcounts=rcounts_N,
            op=MPI.SUM,
        )
        pq = parallel_dot(comm, p_part, q_part, timer)
        x_part -= p_part / pq
        s += 1
    return x_part, s - 1


def cg_fused(comm, A_part, b_part, N, maxiter, timer):
    """
    Полная версия с одним Allreduce на итерацию вместо двух (схема Хронопулоса — Гира).

    Это тот же метод в форме p = r + beta p_old, x -= alpha p (формулы лекции, умноженные на (r, r)).
    Вместо p собирается r и считается w = A^T A r, а q = w + beta q_old. Тогда
    (p, q) = (r, w) + 2 beta (r, q_old) + beta^2 (p_old, q_old), и все нужные скалярные произведения
    (r, r), (r, w), (r, q_old) известны сразу после w — они собираются одним Allreduce из трёх чисел.
    """
    rcounts_N, displs_N = auxiliary_arrays_determination(N, comm.Get_size())
    N_part = int(rcounts_N[comm.Get_rank()])
    x_part = np.zeros(N_part)
    full = np.empty(N)
    r_part = np.empty(N_part)
    w_part = np.empty(N_part)
    p_part = np.zeros(N_part)
    q_part = np.zeros(N_part)
    local3 = np.empty(3)
    total3 = np.empty(3)

    def gather_times_ata(v_part, out_part):
        timer(
            comm.Allgatherv,
            [v_part, N_part, MPI.DOUBLE],
            [full, rcounts_N, displs_N, MPI.DOUBLE],
        )
        temp = A_part.T @ (A_part @ full)
        timer(
            comm.Reduce_scatter,
            [temp, N, MPI.DOUBLE],
            [out_part, N_part, MPI.DOUBLE],
            recvcounts=rcounts_N,
            op=MPI.SUM,
        )

    timer(
        comm.Allgatherv,
        [x_part, N_part, MPI.DOUBLE],
        [full, rcounts_N, displs_N, MPI.DOUBLE],
    )
    r_temp = A_part.T @ (A_part @ full - b_part)
    timer(
        comm.Reduce_scatter,
        [r_temp, N, MPI.DOUBLE],
        [r_part, N_part, MPI.DOUBLE],
        recvcounts=rcounts_N,
        op=MPI.SUM,
    )

    rr_old = pq_old = rr0 = 0.0
    s = 1
    while s <= maxiter:
        gather_times_ata(r_part, w_part)
        local3[:] = (
            np.dot(r_part, r_part),
            np.dot(r_part, w_part),
            np.dot(r_part, q_part),
        )
        timer(comm.Allreduce, [local3, MPI.DOUBLE], [total3, MPI.DOUBLE], op=MPI.SUM)
        rr, rw, rq_old = total3
        if s == 1:
            rr0 = rr
        if rr <= RR_FLOOR * rr0:
            break
        beta = rr / rr_old if s > 1 else 0.0
        p_part *= beta
        p_part += r_part
        q_part *= beta
        q_part += w_part
        pq = rw + 2 * beta * rq_old + beta**2 * pq_old
        alpha = rr / pq
        x_part -= alpha * p_part
        r_part -= alpha * q_part
        rr_old, pq_old = rr, pq
        s += 1
    return x_part, s - 1


def cg_simple(comm, A_part, b_part, N, maxiter, timer):
    """ЛР3, программа 3-2: векторы целиком у всех; за итерацию один Allreduce вектора длины N."""
    x = np.zeros(N)
    r = np.empty(N)
    q = np.empty(N)
    p = np.zeros(N)

    pq = rr0 = 0.0
    s = 1
    while s <= maxiter:
        if s == 1:
            r_temp = A_part.T @ (A_part @ x - b_part)
            timer(
                comm.Allreduce, [r_temp, N, MPI.DOUBLE], [r, N, MPI.DOUBLE], op=MPI.SUM
            )
        else:
            r -= q / pq
        rr = np.dot(r, r)
        if s == 1:
            rr0 = rr
        if rr <= RR_FLOOR * rr0:
            break
        p += r / rr
        q_temp = A_part.T @ (A_part @ p)
        timer(comm.Allreduce, [q_temp, N, MPI.DOUBLE], [q, N, MPI.DOUBLE], op=MPI.SUM)
        pq = np.dot(p, q)
        x -= p / pq
        s += 1
    return x, s - 1


def gather_vector(comm, x_part, N):
    """Собирает распределённый по rcounts_N вектор на процессе 0."""
    rcounts_N, displs_N = auxiliary_arrays_determination(N, comm.Get_size())
    x = np.empty(N) if comm.Get_rank() == 0 else None
    recvbuf = [x, rcounts_N, displs_N, MPI.DOUBLE] if x is not None else None
    comm.Gatherv([x_part, MPI.DOUBLE], recvbuf, root=0)
    return x


CG_VERSIONS = {"cg_full": cg_full, "cg_fused": cg_fused, "cg_simple": cg_simple}
