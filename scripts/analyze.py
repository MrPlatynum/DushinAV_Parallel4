#!/usr/bin/env python3
"""Графики и таблицы ЛР4 из report/raw/*.json: python scripts/analyze.py"""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
RAW = REPORT / "raw"
KERNELS = (
    ("mat_vec", "ЛР1: A x"),
    ("transposed_mat_vec", "ЛР2: A^T x"),
    ("cg_full", "ЛР3: МСГ полная (3-1)"),
    ("cg_fused", "МСГ полная, 1 Allreduce"),
    ("cg_simple", "ЛР3: МСГ упрощённая (3-2)"),
)
CG = KERNELS[2:]
PHYSICAL_CORES = 6


def load(name):
    with open(RAW / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


def kernel_time(row, key):
    """Время одного вызова: для МСГ — одной итерации."""
    return row[key]["iteration"] if key.startswith("cg") else row[key]["total"]


def by_set(rows):
    sets = {}
    for r in rows:
        sets.setdefault(r["set"], []).append(r)
    return sets


def amdahl_fraction(ps, speedups):
    """МНК для 1/S = f + (1 - f)/p по точкам p <= числа физических ядер."""
    x = np.array([1 - 1 / p for p, s in zip(ps, speedups) if 1 < p <= PHYSICAL_CORES])
    y = np.array(
        [1 / s - 1 / p for p, s in zip(ps, speedups) if 1 < p <= PHYSICAL_CORES]
    )
    return float(np.clip(np.dot(x, y) / np.dot(x, x), 0.0, 1.0))


def plot_strong(sets):
    fig, axes = plt.subplots(len(sets), 3, figsize=(16, 4.2 * len(sets)), squeeze=False)
    for row_axes, (name, rows) in zip(axes, sets.items()):
        ps = [r["p"] for r in rows]
        M, N = rows[0]["M"], rows[0]["N"]
        for key, label in KERNELS:
            t = np.array([kernel_time(r, key) for r in rows])
            row_axes[0].plot(ps, 1e3 * t, marker="o", label=label)
            row_axes[1].plot(ps, t[0] / t, marker="o", label=label)
            row_axes[2].plot(ps, t[0] / t / ps, marker="o", label=label)
        row_axes[0].set_yscale("log")
        row_axes[0].set_ylabel("мс (МСГ — на итерацию)")
        row_axes[1].plot(ps, ps, ":", color="gray", label="идеальное S = p")
        row_axes[2].axhline(1.0, color="gray", linestyle=":")
        titles = ("время", "ускорение S(p)", "эффективность E(p)")
        for ax, title in zip(row_axes, titles):
            ax.set_title(f"Набор {name} ({M} x {N}): {title}")
            ax.set_xticks(ps)
            ax.set_xlabel("число процессов p")
            ax.axvline(PHYSICAL_CORES, color="red", linewidth=0.6, alpha=0.5)
            ax.axvline(12, color="red", linewidth=0.6, alpha=0.5, linestyle="--")
            ax.grid(True, alpha=0.3)
        row_axes[1].set_ylim(0, 4)
        row_axes[2].set_ylim(0, 1.2)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(REPORT / "strong.png", dpi=110)
    plt.close(fig)


def plot_versions(sets):
    fig, axes = plt.subplots(2, len(sets), figsize=(4.5 * len(sets), 8), squeeze=False)
    for col, (name, rows) in enumerate(sets.items()):
        ps = [r["p"] for r in rows]
        for key, label in CG:
            t = np.array([r[key]["iteration"] for r in rows])
            axes[0][col].plot(ps, t[0] / t / ps, marker="o", label=label)
            share = [100 * r[key]["comm"] / r[key]["total"] for r in rows]
            axes[1][col].plot(ps, share, marker="o", label=label)
        axes[0][col].set_title(f"Набор {name}: эффективность МСГ")
        axes[0][col].set_ylim(0, 1.2)
        axes[1][col].set_title(f"Набор {name}: доля времени в обменах, %")
        axes[1][col].set_ylim(0, 100)
        for ax in axes[:, col]:
            ax.set_xticks(ps)
            ax.set_xlabel("число процессов p")
            ax.grid(True, alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORT / "versions.png", dpi=110)
    plt.close(fig)


def plot_hardware(bw, sets):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ps = [r["p"] for r in bw]
    gb = np.array([r["gb_per_s"] for r in bw])
    axes[0].plot(ps, gb, "o-", label="измерено: все процессы читают свои массивы")
    axes[0].plot(
        ps,
        gb[0] * np.array(ps),
        ":",
        color="gray",
        label="если бы каждый процесс читал как один",
    )
    axes[0].set_ylim(0, gb.max() * 1.4)
    axes[0].set_title("Суммарная скорость чтения памяти")
    axes[0].set_ylabel("ГБ/с")
    axes[1].plot(
        ps, gb / gb[0], "k--", lw=2, label="рост скорости памяти BW(p) / BW(1)"
    )
    for name in ("A", "B", "C"):
        rows = sets[name]
        t = np.array([r["cg_simple"]["iteration"] for r in rows])
        axes[1].plot(
            [r["p"] for r in rows], t[0] / t, marker="o", label=f"МСГ, набор {name}"
        )
    axes[1].set_title("Ускорение МСГ и рост скорости памяти")
    for ax in axes:
        ax.set_xlabel("число процессов p")
        ax.set_xticks(ps)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORT / "hardware.png", dpi=110)
    plt.close(fig)


def plot_weak(weak, bw):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ps = [r["p"] for r in weak]
    for key, label in KERNELS:
        t = np.array([kernel_time(r, key) for r in weak])
        axes[0].plot(ps, 1e3 * t, marker="o", label=label)
        axes[1].plot(ps, t[0] / t, marker="o", label=label)
    bw_map = {r["p"]: r["gb_per_s"] for r in bw}
    pred = [bw_map[p] / (p * bw_map[1]) for p in ps if p in bw_map]
    axes[1].plot(
        [p for p in ps if p in bw_map],
        pred,
        "k--",
        lw=2,
        label="предел по памяти BW(p) / (p BW(1))",
    )
    axes[1].axhline(1.0, color="gray", linestyle=":")
    axes[0].set_title("Слабая масштабируемость: время (100 МБ матрицы на процесс)")
    axes[0].set_ylabel("мс (МСГ — на итерацию)")
    axes[1].set_title("Слабая эффективность E_w(p) = T(1) / T(p)")
    axes[1].set_ylim(0, 1.2)
    for ax in axes:
        ax.set_xlabel("число процессов p")
        ax.set_xticks(ps)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(REPORT / "weak.png", dpi=110)
    plt.close(fig)


def plot_comm(comm):
    ops = list(comm[0][next(k for k in comm[0] if k.isdigit())])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    row8 = next(r for r in comm if r["p"] == 8)
    sizes = sorted(int(k) for k in row8 if k.isdigit())
    for op in ops:
        axes[0].loglog(
            sizes, [1e6 * row8[str(n)][op] for n in sizes], marker="o", label=op
        )
        ps = [r["p"] for r in comm]
        axes[1].plot(ps, [1e6 * r["500"][op] for r in comm], marker="o", label=op)
    axes[0].set_title("Время операции при p = 8 в зависимости от N")
    axes[0].set_xlabel("длина вектора N")
    axes[1].set_title("Время операции при N = 500 в зависимости от p")
    axes[1].set_xlabel("число процессов p")
    for ax in axes:
        ax.set_ylabel("мкс")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(REPORT / "comm.png", dpi=110)
    plt.close(fig)


def plot_amdahl(sets, fractions):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, rows in sets.items():
        ps = np.array([r["p"] for r in rows])
        t = np.array([r["cg_simple"]["iteration"] for r in rows])
        s = t[0] / t
        f = fractions[(name, "cg_simple")]
        line = axes[0].plot(ps, s, "o", label=f"набор {name}, f = {f:.2f}")[0]
        grid = np.linspace(1, ps.max(), 100)
        axes[0].plot(grid, 1 / (f + (1 - f) / grid), "--", color=line.get_color())
        kf = [(1 / si - 1 / pi) / (1 - 1 / pi) for si, pi in zip(s[1:], ps[1:])]
        axes[1].plot(ps[1:], kf, "o-", color=line.get_color(), label=f"набор {name}")
    axes[0].set_title("Упрощённый МСГ: измеренное ускорение и закон Амдала")
    axes[1].set_title("Метрика Карпа — Флэтта e(p) (доля последовательной части)")
    for ax in axes:
        ax.set_xlabel("число процессов p")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORT / "amdahl.png", dpi=110)
    plt.close(fig)


def write_csv(name, header, rows):
    with open(REPORT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    strong, weak = load("strong"), load("weak")
    comm, bw, scatter = load("comm"), load("bandwidth"), load("scatter")
    sets = by_set(strong)

    lines, fractions, amdahl_rows = [], {}, []
    for name, rows in sets.items():
        ps = [r["p"] for r in rows]
        for key, _ in KERNELS:
            t = np.array([kernel_time(r, key) for r in rows])
            s = t[0] / t
            f = amdahl_fraction(ps, s)
            fractions[(name, key)] = f
            best = ps[int(np.argmin(t))]
            amdahl_rows.append(
                [name, key, f, 1 / f if f > 0 else float("inf"), best, s.max()]
            )
            for r, ti, si in zip(rows, t, s):
                lines.append(
                    [
                        name,
                        r["M"],
                        r["N"],
                        r["p"],
                        key,
                        ti,
                        r[key]["comm"] / r[key]["total"],
                        si,
                        si / r["p"],
                    ]
                )
    write_csv(
        "strong.csv",
        ["set", "M", "N", "p", "kernel", "time", "comm_share", "S", "E"],
        lines,
    )
    write_csv(
        "amdahl.csv",
        ["set", "kernel", "serial_fraction", "S_max", "best_p", "S_best"],
        amdahl_rows,
    )
    write_csv(
        "weak.csv",
        ["p", "M", "N", "kernel", "time", "E_weak"],
        [
            [
                r["p"],
                r["M"],
                r["N"],
                key,
                kernel_time(r, key),
                kernel_time(weak[0], key) / kernel_time(r, key),
            ]
            for r in weak
            for key, _ in KERNELS
        ],
    )
    write_csv(
        "comm.csv",
        ["p", "N", "operation", "time"],
        [
            [r["p"], n, op, t]
            for r in comm
            for n, ops in r.items()
            if n.isdigit()
            for op, t in ops.items()
        ],
    )
    write_csv("bandwidth.csv", ["p", "gb_per_s"], [[r["p"], r["gb_per_s"]] for r in bw])
    write_csv(
        "scatter.csv",
        ["p", "M", "N", "time"],
        [[r["p"], r["M"], r["N"], r["time"]] for r in scatter],
    )

    plot_strong(sets)
    plot_versions(sets)
    plot_hardware(bw, sets)
    plot_weak(weak, bw)
    plot_comm(comm)
    plot_amdahl(
        {k: v for k, v in sets.items() if k != "S"} | {"S": sets["S"]}, fractions
    )
    print(f"Saved to {REPORT}")


if __name__ == "__main__":
    main()
