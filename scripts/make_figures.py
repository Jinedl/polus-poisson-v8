import json
import math
import os
import struct
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, FuncFormatter

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
COLORS = [BLUE, ORANGE, AQUA]
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seqblue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
CODE_NAMES = {"omp": "OpenMP", "mpi": "MPI", "hybrid": "MPI+OpenMP"}
SMALL_CELLS = 10000

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True,
})


def load_results(path):
    with open(path) as f:
        res = json.load(f)
    return {(r["code"], r["M"], r["N"], r["procs"], r["threads"]): r for r in res}


def fmt_time(t):
    if t < 0.1:
        return f"{t:.5f}"
    return f"{t:.4f}" if t < 10 else f"{t:.3f}"


def speedup(R, rec):
    base = R.get(("seq", rec["M"], rec["N"], 1, 1))
    if base is None:
        return None
    return base["tmin"] / rec["tmin"]


def fmt_speedup(s):
    return "-" if s is None else f"{s:.2f}"


def big_grids(R):
    grids = sorted({(r["M"], r["N"]) for r in R.values() if r["M"] * r["N"] > SMALL_CELLS}, key=lambda g: g[0] * g[1])
    return list(zip(grids, COLORS))


def grid_label(g):
    return f"{g[0]}×{g[1]}"


def figure_solution(sol_path, out_dir):
    if not os.path.exists(sol_path):
        print(f"skip solution figure: {sol_path} not found")
        return
    with open(sol_path, "rb") as f:
        M, N = struct.unpack("ii", f.read(8))
        W = np.fromfile(f, dtype=np.float64).reshape(M + 1, N + 1)
    x = np.linspace(-1, 1, M + 1)
    y = np.linspace(-1, 1, N + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    tol = 1e-9
    in_d = ~((X > -tol) & (Y > -tol))
    show = in_d | ((np.abs(X) < tol) & (Y > -tol) & (Y < 1 + tol)) | ((np.abs(Y) < tol) & (X > -tol) & (X < 1 + tol))
    Z = np.where(show, W, np.nan)
    vmin, vmax = np.nanmin(Z), np.nanmax(Z)

    fig = plt.figure(figsize=(11.2, 4.9))
    ax = fig.add_subplot(1, 2, 1)
    pc = ax.pcolormesh(x, y, np.ma.masked_invalid(Z).T, cmap=SEQ_BLUE, vmin=vmin, vmax=vmax, shading="gouraud")
    levels = np.linspace(vmin, vmax, 9)
    ax.contour(x, y, np.ma.masked_invalid(Z).T, levels=levels, colors=SURFACE, linewidths=0.6, alpha=0.8)
    ax.set_aspect("equal")
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Приближённое решение w(x,y) в области D (сетка {M}×{N})", fontsize=10.5, loc="left", color=INK)
    ax.grid(False)
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=MUTED, lw=0.8, ls=(0, (3, 2))))
    ax.text(0.5, 0.5, "вырезано\n(фиктивная\nобласть)", ha="center", va="center", color=MUTED, fontsize=9)
    cb = fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.5)

    ax3 = fig.add_subplot(1, 2, 2, projection="3d")
    ax3.set_facecolor(SURFACE)
    ax3.plot_surface(X, Y, Z, cmap=SEQ_BLUE, vmin=vmin, vmax=vmax, rstride=2, cstride=2, linewidth=0.15,
                     edgecolor=(1, 1, 1, 0.35), antialiased=True)
    ax3.view_init(elev=28, azim=-58)
    ax3.set_xlabel("x", labelpad=2)
    ax3.set_ylabel("y", labelpad=2)
    ax3.set_zlabel("w")
    ax3.set_xticks([-1, 0, 1])
    ax3.set_yticks([-1, 0, 1])
    ax3.set_zticks([-1, -0.5, 0, 0.5])
    ax3.tick_params(labelsize=8, pad=0)
    ax3.set_title("Поверхность решения", fontsize=10.5, loc="left", color=INK)
    for a in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        a.pane.set_facecolor(SURFACE)
        a.pane.set_edgecolor(GRID)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_solution.png"), dpi=170)
    plt.close(fig)
    print(f"solution range on D: [{vmin:.4f}, {vmax:.4f}]")


def panel_series(R, code, grids):
    series = []
    for g, col in grids:
        recs = [r for r in R.values() if r["code"] == code and (r["M"], r["N"]) == g]
        if code == "hybrid":
            for P in sorted({r["procs"] for r in recs}):
                pts = sorted((r["threads"], speedup(R, r)) for r in recs if r["procs"] == P)
                pts = [(x, y) for x, y in pts if y is not None]
                if pts:
                    series.append((f"{grid_label(g)}, {P} проц.", col, pts))
        else:
            key = "threads" if code == "omp" else "procs"
            pts = sorted((r[key], speedup(R, r)) for r in recs)
            pts = [(x, y) for x, y in pts if y is not None]
            if pts:
                series.append((grid_label(g), col, pts))
    return series


def figure_speedup(R, out_dir):
    grids = big_grids(R)
    panels = []
    for code in ("omp", "mpi", "hybrid"):
        series = panel_series(R, code, grids)
        if series:
            panels.append((code, series))
    if not panels:
        print("skip speedup figure: no data for large grids or no sequential baseline")
        return
    values = [y for _, series in panels for _, _, pts in series for _, y in pts]
    xs_all = [x for _, series in panels for _, _, pts in series for x, _ in pts]
    smax, smin = max(values), min(values)
    use_log = smax > 4.0
    fig, axes = plt.subplots(1, len(panels), figsize=(4.1 * len(panels) + 0.2, 4.2), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (code, series) in zip(axes, panels):
        xs = sorted({x for _, _, pts in series for x, _ in pts})
        xmax = max(xs) * 1.15
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(xs))
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
        ax.set_xlim(min(xs) * 0.85, xmax)
        if use_log:
            ytop = 2 ** math.ceil(math.log2(smax * 1.3))
            ybot = 0.25 if smin < 0.5 else 0.5
            ax.set_yscale("log", base=2)
            ticks = [2.0 ** k for k in range(int(math.log2(ybot)), int(math.log2(ytop)) + 1)]
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_minor_locator(FixedLocator([]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_ylim(ybot, ytop)
            legend_loc = "lower right"
        else:
            ax.set_ylim(0, 4.0)
            legend_loc = "upper right"
        if code != "hybrid":
            xe = min(ax.get_ylim()[1], xmax)
            ax.plot([ax.get_xlim()[0], xe], [ax.get_xlim()[0], xe], color=MUTED, lw=1.0, ls=(0, (4, 3)))
            ax.annotate("линейное ускорение", xy=(xe, xe), xytext=(-6, 6), textcoords="offset points",
                        ha="right", va="bottom", color=MUTED, fontsize=8.5)
        ax.axhline(1, color=AXIS, lw=0.8)
        for label, col, pts in series:
            ax.plot(*zip(*pts), color=col, lw=2, marker="o", ms=6, mfc=SURFACE, mew=2, label=label)
        title = CODE_NAMES[code]
        ax.set_title(title, fontsize=10.5, loc="left", color=INK)
        ax.set_xlabel({"omp": "число нитей", "mpi": "число процессов", "hybrid": "нитей в процессе T"}[code])
        ax.legend(frameon=False, loc=legend_loc, fontsize=9, labelcolor=INK2)
    axes[0].set_ylabel("ускорение  S = T_посл / T_p")
    fig.suptitle("Ускорение относительно последовательной программы", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(out_dir, "fig_speedup.png"), dpi=170)
    plt.close(fig)


def figure_speedup80(R, out_dir):
    recs = [r for r in R.values() if (r["M"], r["N"]) == (80, 80) and r["code"] != "seq"]
    if not recs or ("seq", 80, 80, 1, 1) not in R:
        print("skip 80x80 figure: no data or no sequential baseline")
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x0 = 0
    ticks, labels = [], []
    for code, col in zip(("omp", "mpi", "hybrid"), COLORS):
        items = sorted((r for r in recs if r["code"] == code), key=lambda r: (r["procs"], r["threads"]))
        for i, r in enumerate(items):
            s = speedup(R, r)
            ax.bar(x0, s, width=0.7, color=col, label=CODE_NAMES[code] if i == 0 else None)
            ax.text(x0, s * 1.02, f"{s:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK2, zorder=5,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.0))
            ticks.append(x0)
            labels.append({"omp": f"T={r['threads']}", "mpi": f"P={r['procs']}",
                           "hybrid": f"P={r['procs']},T={r['threads']}"}[code])
            x0 += 1
        if items:
            x0 += 0.8
    ax.axhline(1.0, color=MUTED, lw=1.0, ls=(0, (4, 3)))
    ax.set_ylim(0, max(speedup(R, r) for r in recs) * 1.15)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("ускорение  S = T_посл / T_p")
    ax.set_title("Сетка 80×80: ускорение относительно последовательной программы", fontsize=10.5, loc="left", color=INK)
    ax.legend(frameon=False, loc="upper right", fontsize=9, labelcolor=INK2)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_speedup80.png"), dpi=170)
    plt.close(fig)


def md_table(title, header, rows):
    lines = [f"**{title}**", "", "| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def write_tables(R, out_dir):
    grids_big = {g for g, _ in big_grids(R)}

    def big(code):
        recs = [r for r in R.values() if r["code"] == code and (r["M"], r["N"]) in grids_big]
        return sorted(recs, key=lambda r: (r["M"] * r["N"], r["procs"], r["threads"]))

    seq_rows = [[grid_label((r["M"], r["N"])), r["iters"], fmt_time(r["tmin"])]
                for r in sorted((r for r in R.values() if r["code"] == "seq"), key=lambda r: r["M"] * r["N"])]
    t1 = [[r["threads"], grid_label((r["M"], r["N"])), r["iters"], fmt_time(r["tmin"]), fmt_speedup(speedup(R, r))]
          for r in big("omp")]
    t2 = [[r["procs"], grid_label((r["M"], r["N"])), r["iters"], fmt_time(r["tmin"]), fmt_speedup(speedup(R, r))]
          for r in big("mpi")]
    t3 = [[r["procs"], r["threads"], grid_label((r["M"], r["N"])), r["iters"], fmt_time(r["tmin"]),
           fmt_speedup(speedup(R, r))] for r in big("hybrid")]
    t80 = []
    for code in ("omp", "mpi", "hybrid"):
        for r in sorted((r for r in R.values() if r["code"] == code and (r["M"], r["N"]) == (80, 80)),
                        key=lambda r: (r["procs"], r["threads"])):
            t80.append([CODE_NAMES[code], r["procs"], r["threads"], r["iters"], fmt_time(r["tmin"]),
                        fmt_speedup(speedup(R, r))])

    md = [
        md_table("Последовательная программа", ["Сетка M×N", "Итераций", "Время, с"], seq_rows),
        md_table("Таблица 1 (OpenMP)", ["Нитей", "Сетка M×N", "Итераций", "Время, с", "Ускорение"], t1),
        md_table("Таблица 2 (MPI)", ["Процессов", "Сетка M×N", "Итераций", "Время, с", "Ускорение"], t2),
        md_table("Таблица 3 (MPI+OpenMP)",
                 ["Процессов", "Нитей", "Сетка M×N", "Итераций", "Время, с", "Ускорение"], t3),
        md_table("Сетка 80×80", ["Версия", "Процессов", "Нитей", "Итераций", "Время, с", "Ускорение"], t80),
    ]
    with open(os.path.join(out_dir, "tables.md"), "w") as f:
        f.write("\n".join(md))
    with open(os.path.join(out_dir, "tables.json"), "w") as f:
        json.dump({"seq": seq_rows, "t1": t1, "t2": t2, "t3": t3, "t80": t80}, f, ensure_ascii=False, indent=1)
    print("\n".join(md))


def main():
    results = sys.argv[1] if len(sys.argv) > 1 else os.path.join("out", "results.json")
    solution = sys.argv[2] if len(sys.argv) > 2 else os.path.join("out", "seq_80.bin")
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "out"
    os.makedirs(out_dir, exist_ok=True)
    R = load_results(results)
    figure_solution(solution, out_dir)
    figure_speedup(R, out_dir)
    figure_speedup80(R, out_dir)
    write_tables(R, out_dir)


if __name__ == "__main__":
    main()
