"""analyze.py - turns logs/*.log into the figures, tables and numbers of the report.

Nothing in the report is typed by hand: every measured value is computed here as
the median of the runs in a log file and written to report/generated/numbers.tex
as a LaTeX macro. Usage (from the repository root): python3 scripts/analyze.py
"""
import collections, os, re, statistics as st
import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

OUT = "report/generated"
os.makedirs(OUT, exist_ok=True)
macros = {}

# ---------------------------------------------------------------- reading logs
def load(name):
    path = f"logs/{name}.log"
    if not os.path.exists(path): return []
    rows = []
    for line in open(path, encoding="utf-8"):
        if line.startswith("#") or "time=" not in line: continue
        r = dict(re.findall(r"(\w+)=(\S+)", line))
        r["time"] = float(r["time"])
        rows.append(r)
    return rows

def medians(rows, *keys):
    """{key values: median time}, keys converted to int where possible"""
    g = collections.OrderedDict()
    for r in rows:
        k = tuple(int(r[x]) if r[x].isdigit() else r[x] for x in keys)
        g.setdefault(k[0] if len(k) == 1 else k, []).append(r["time"])
    return {k: st.median(v) for k, v in g.items()}

def pick(rows, **want): return [r for r in rows if all(r.get(k) == str(v) for k, v in want.items())]
def cells(r): return int(r["N"]) * int(r["M"])
def macro(name, value, fmt="{:.2f}"): macros[name] = fmt.format(value)

# ---------------------------------------------------------------- plot style
BLUE, ORANGE, AQUA, INK, GRAY, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": GRAY, "ytick.color": GRAY, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 6, "figure.constrained_layout.use": True, "axes.titlesize": 9})

def line(ax, xs, ys, color, label, marker="o", **kw):
    ax.plot(xs, ys, color=color, marker=marker, label=label, markeredgecolor="white", markeredgewidth=1, **kw)
def ref(ax, xs, ys, label): ax.plot(xs, ys, color=GRAY, lw=1.3, ls=(0, (6, 4)), label=label)
def log2x(ax, xs):
    ax.set_xscale("log", base=2); ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in xs]); ax.minorticks_off()
def top_legend(ax): ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)   # above the plot
def save(fig, name): fig.savefig(f"{OUT}/{name}.pdf"); plt.close(fig)

# ================================================================ Part A
threads_rows = load("openmp_threads")
seq_t = st.median(r["time"] for r in pick(threads_rows, version="seq"))
sweep_cells = cells(threads_rows[0])
tc = seq_t / sweep_cells
diag = medians(pick(threads_rows, version="omp_diag"), "threads")
tiled = medians(pick(threads_rows, version="omp_tiled"), "threads")

# ceiling: k independent copies; the slowest copy of each run counts
by_run = collections.defaultdict(list)
for r in load("cpu_ceiling"): by_run[(int(r["copies"]), r["run"])].append(r["time"])
slowest = collections.defaultdict(list)
for (k, _), ts in by_run.items(): slowest[k].append(max(ts))
slowest = {k: st.median(v) for k, v in sorted(slowest.items())}
ceiling = {k: k * slowest[1] / slowest[k] for k in slowest}
COPY_CELLS = 20000 * 20000

fig, ax = plt.subplots(figsize=(4.6, 3.1))
ts = list(tiled)
ref(ax, [1, 7], [1, 7], "ideal")
line(ax, list(ceiling), list(ceiling.values()), AQUA, "independent copies (CPU ceiling)", "^")
line(ax, ts, [seq_t / tiled[t] for t in ts], BLUE, "tiled, T = 512")
line(ax, ts, [seq_t / diag[t] for t in ts], ORANGE, "anti-diagonal", "s")
ax.set_xlabel("OpenMP threads"); ax.set_ylabel("speedup over sequential"); ax.set_xticks(ts); ax.set_ylim(0, 7)
top_legend(ax)
save(fig, "openmp_speedup")

tile = medians(load("openmp_tilesize"), "T")
fig, ax = plt.subplots(figsize=(3.3, 2.5))
line(ax, list(tile), [sweep_cells / t / 1e9 for t in tile.values()], BLUE, None)
log2x(ax, list(tile)); ax.tick_params(axis="x", rotation=60)
ax.set_xlabel("tile size T"); ax.set_ylabel("GCUPS (14 threads)"); ax.set_ylim(0)
save(fig, "openmp_tilesize")

macro("SeqTime", seq_t); macro("SeqGcups", sweep_cells / seq_t / 1e9); macro("TcNs", tc * 1e9, "{:.3f}")
for name, d in (("Diag", diag), ("Tiled", tiled)):
    bt = min(d, key=d.get)
    macro(f"{name}BestThreads", bt, "{}"); macro(f"{name}BestSpeedup", seq_t / d[bt]); macro(f"{name}OneThread", seq_t / d[1])
    for t, w in ((14, "Fourteen"), (20, "Twenty"), (8, "Eight")): macro(f"{name}Speedup{w}", seq_t / d[t])
macro("CeilFourteen", ceiling[14]); macro("CeilEight", ceiling[8]); macro("CeilTwenty", ceiling[20])
bt = min(tile, key=tile.get); macro("BestTile", bt, "{}")
macro("TileGcupsBest", sweep_cells / tile[bt] / 1e9); macro("TileGcupsSixteen", sweep_cells / tile[16] / 1e9)
macro("TileGcupsHuge", sweep_cells / tile[8192] / 1e9)

# best possible speedup of a barrier wavefront on 14 equal cores: a tile-diagonal
# with n tiles needs ceil(n / 14) steps
def ramp_bound(T, cores=14):
    k = -(-S_SWEEP // T)
    steps = 2 * sum(-(-n // cores) for n in range(1, k)) + -(-k // cores)
    return k * k / steps
S_SWEEP = int(round(sweep_cells ** 0.5))
macro("RampBest", ramp_bound(512), "{:.1f}"); macro("RampHuge", ramp_bound(8192), "{:.1f}")
macros["DiagBarriers"] = f"{2 * S_SWEEP - 1:,}"; macros["TiledBarriers"] = str(2 * -(-S_SWEEP // 512) - 1)

# ================================================================ Part B
pp = medians(load("pingpong"), "n")
n = np.array(list(pp), float); t = np.array(list(pp.values()))
def fit(mask):   # least squares on the RELATIVE error, otherwise 16 MB decides everything
    x, y = n[mask], t[mask]
    A = np.stack([1 / y, x / y], axis=1)
    (a, b), *_ = np.linalg.lstsq(A, np.ones_like(y), rcond=None)
    return a, b
a_all, b_all = fit(n > 0)
alpha, beta = fit(n <= 2048)             # eager protocol: the messages of the pipeline
a_rdv, b_rdv = fit(n >= 4096)            # rendezvous protocol
macro("AlphaAll", a_all * 1e6, "{:.3f}"); macro("BetaAll", b_all * 1e9, "{:.4f}"); macro("BwAll", 1e-9 / b_all, "{:.1f}")
macro("Alpha", alpha * 1e6, "{:.3f}"); macro("Beta", beta * 1e9, "{:.4f}"); macro("BwEager", 1e-9 / beta, "{:.1f}")
macro("AlphaRdv", a_rdv * 1e6, "{:.2f}"); macro("BetaRdv", b_rdv * 1e9, "{:.4f}"); macro("BwRdv", 1e-9 / b_rdv, "{:.1f}")

fig, ax = plt.subplots(figsize=(4.6, 3.0))
ax.plot(n, t * 1e6, "o", color=BLUE, label="measured (median of 5)", markeredgecolor="white")
ax.plot(n, (a_all + b_all * n) * 1e6, color=ORANGE, label=r"one fit $\alpha+\beta n$, all sizes")
lo, hi = n <= 2048, n >= 4096
ax.plot(n[lo], (alpha + beta * n[lo]) * 1e6, color=AQUA, label="separate fits below / above 4 KB")
ax.plot(n[hi], (a_rdv + b_rdv * n[hi]) * 1e6, color=AQUA)
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xticks([1, 2**4, 2**8, 2**12, 2**16, 2**20, 2**24]); ax.set_xticklabels(["1 B", "16 B", "256 B", "4 KB", "64 KB", "1 MB", "16 MB"])
ax.set_xlabel("message size n"); ax.set_ylabel(r"one-way time [$\mu$s]"); ax.legend(fontsize=8)
save(fig, "pingpong")

P, S = 8, int(round(sweep_cells ** 0.5))
def model(Bh, P, tc, N=S, M=S):
    stage = Bh * (M / P) * tc + alpha + 4 * (Bh + 1) * beta
    return (np.ceil(N / Bh) + P - 1) * stage
def optimum(P, tc, N=S, M=S): return (N * (alpha + 4 * beta) / ((P - 1) * (M / P * tc + 4 * beta))) ** 0.5
tcP = slowest[P] / COPY_CELLS            # t_c while P cores are busy, slowest core
bh = medians(pick(load("mpi_blockheight"), P=P), "Bh")
B = np.array(list(bh), float); meas = np.array(list(bh.values()))

fig, ax = plt.subplots(figsize=(4.8, 3.1))
line(ax, B, meas, BLUE, "measured (median of 5)")
line(ax, B, model(B, P, tcP), ORANGE, r"model, $t_c$ with 8 busy cores", "s")
line(ax, B, model(B, P, tc), AQUA, r"model, $t_c$ from sequential run", "^")
log2x(ax, [int(b) for b in B]); ax.tick_params(axis="x", rotation=60); ax.set_ylim(0)
ax.set_xlabel(r"block height $B_h$ (P = 8)"); ax.set_ylabel("time [s]"); ax.legend(fontsize=8)
save(fig, "mpi_blockheight")
macro("BhStar", optimum(P, tc), "{:.0f}"); macro("BhStarBusy", optimum(P, tcP), "{:.0f}")
macro("BhMeasBest", int(B[meas.argmin()]), "{}"); macro("BhMeasTime", meas.min(), "{:.3f}")
macro("ModelSeqAtStar", float(model(16.0, P, tc)), "{:.3f}"); macro("ModelBusyAtStar", float(model(16.0, P, tcP)), "{:.3f}")
macro("MeasAtSixteen", bh[16], "{:.3f}"); macro("MeasAtBig", bh[8192], "{:.3f}"); macro("ModelBusyAtBig", float(model(8192.0, P, tcP)), "{:.3f}")
macro("TcBusyNs", tcP * 1e9, "{:.3f}"); macro("TcRatio", tcP / tc)
err = np.abs(model(B, P, tcP) / meas - 1); macro("ModelErrMax", 100 * err.max(), "{:.0f}"); macro("ModelErrMed", 100 * np.median(err), "{:.0f}")
with open(f"{OUT}/blockheight_table.tex", "w") as f:
    for b, m in zip(B, meas):
        f.write(f"{int(b)} & {m:.3f} & {float(model(b, P, tc)):.3f} & {float(model(b, P, tcP)):.3f} \\\\\n")

strong = medians(load("mpi_strong"), "P"); weak = medians(load("mpi_weak"), "P"); Ps = list(strong)
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.8))
ref(ax, [1, 7], [1, 7], "ideal")
line(ax, list(ceiling), list(ceiling.values()), AQUA, "CPU ceiling", "^")
line(ax, Ps, [seq_t / strong[p] for p in Ps], BLUE, "MPI")
ax.set_xticks(Ps); ax.set_xlim(0, 15); ax.set_ylim(0, 7); ax.set_xlabel("ranks P"); ax.set_ylabel("speedup over sequential")
ax.set_title("strong scaling, N = M = 50,000")
ref(ax2, [1, 14], [1, 1], "ideal")
line(ax2, list(ceiling)[:-1], [ceiling[k] / k for k in list(ceiling)[:-1]], AQUA, "CPU ceiling", "^")
line(ax2, Ps, [weak[1] / weak[p] for p in Ps], BLUE, "MPI")
ax2.set_xticks(Ps); ax2.set_ylim(0, 1.1); ax2.set_xlabel("ranks P"); ax2.set_ylabel("weak efficiency T(1) / T(P)")
ax2.set_title("weak scaling, 5·10⁸ cells per rank"); ax2.legend(fontsize=8, loc="lower left")
save(fig, "mpi_scaling")
with open(f"{OUT}/scaling_table.tex", "w") as f:
    for p in Ps:
        s = seq_t / strong[p]
        f.write(f"{p} & {strong[p]:.3f} & {s:.2f} & {100*s/p:.0f}\\% & {weak[p]:.3f} & {100*weak[1]/weak[p]:.0f}\\% & {100*ceiling[p]/p:.0f}\\% \\\\\n")
# compute_block with narrow blocks is a little slower than the baseline loop
tcF = tcP * strong[1] / seq_t
macro("TcBlockRatio", strong[1] / seq_t); macro("ModelFullAtStar", float(model(16.0, P, tcF)), "{:.3f}")
macro("ModelFullErr", 100 * (1 - float(model(16.0, P, tcF)) / bh[16]), "{:.0f}")
macro("MpiStrongFourteen", seq_t / strong[14]); macro("MpiStrongEight", seq_t / strong[8])
macro("MpiWeakFourteen", 100 * weak[1] / weak[14], "{:.0f}"); macro("CeilEffFourteen", 100 * ceiling[14] / 14, "{:.0f}")

# ================================================================ Part D2
hy = medians(load("hybrid"), "version", "P", "threads")
pure = hy[("mpi", 12, 1)]
splits = [(1, 12), (2, 6), (3, 4), (4, 3), (6, 2)]
with open(f"{OUT}/hybrid_table.tex", "w") as f:
    f.write(f"12 x 1 (pure MPI) & {pure:.3f} & 1.00 & -- & -- & -- \\\\\n")
    for p, th in splits:
        x, y = hy[("hybrid", p, th)], hy[("hybrid_pipe", p, th)]
        f.write(f"{p} x {th} & {x:.3f} & {pure/x:.2f} & {y:.3f} & {pure/y:.2f} & {100*(x/y-1):.0f}\\% \\\\\n")
bs = min(splits, key=lambda s: hy[("hybrid", *s)])
ps = min(splits, key=lambda s: hy[("hybrid_pipe", *s)])
macro("HybridBarrier", hy[("hybrid", *bs)], "{:.3f}"); macro("HybridPipe", hy[("hybrid_pipe", *ps)], "{:.3f}")
macro("HybridPure", pure, "{:.3f}"); macros["HybridPipeSplit"] = f"{ps[0]} x {ps[1]}"
gains = [100 * (hy[("hybrid", *s)] / hy[("hybrid_pipe", *s)] - 1) for s in splits]
macro("HybridGainMin", min(gains), "{:.0f}"); macro("HybridGainMax", max(gains), "{:.0f}")
macro("HybridPipeRel", 100 * pure / hy[("hybrid_pipe", *ps)], "{:.0f}")
macro("HybridBarrierRel", 100 * pure / hy[("hybrid", *bs)], "{:.0f}")
fig, ax = plt.subplots(figsize=(5.2, 3.0))
x = np.arange(len(splits))
def gcups(v): return sweep_cells / v / 1e9
ax.bar(x - 0.19, [gcups(hy[("hybrid", *s)]) for s in splits], 0.34, color=ORANGE, label="barrier per tile-diagonal")
ax.bar(x + 0.19, [gcups(hy[("hybrid_pipe", *s)]) for s in splits], 0.34, color=BLUE, label="no barrier (tile-row pipeline)")
ax.axhline(gcups(pure), color=GRAY, lw=1.3, ls=(0, (6, 4)), label=f"pure MPI, 12 ranks: {gcups(pure):.2f}")
ax.set_xticks(x); ax.set_xticklabels([f"{p} x {t}" for p, t in splits]); ax.grid(axis="x", visible=False)
ax.set_ylim(0, 5); ax.set_ylabel("GCUPS (12 cores)"); ax.set_xlabel("ranks x threads per rank")
top_legend(ax)
save(fig, "hybrid")

# ================================================================ Part C
cuda = load("cuda_tilesize"); naive = load("cuda_naive")
macros["HaveCuda"] = "1" if cuda else "0"
gpu_rows = []
if cuda:
    size = cells(cuda[0])
    tl = medians(pick(cuda, version="cuda_tiled"), "T"); op = medians(pick(cuda, version="cuda_opt"), "T", "W")
    nv = medians(naive, "N"); nmax = max(nv)
    bt, bo = min(tl, key=tl.get), min(op, key=op.get)
    gpu_rows = [("CUDA naive", "1 GPU", nv[nmax]), (f"CUDA tiled, T = {bt}", "1 GPU", tl[bt]),
                (f"CUDA optimized, {bo[0]} x {bo[1]}", "1 GPU", op[bo])]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.9), width_ratios=[1, 1.5])
    vals = [size / r[2] / 1e9 for r in gpu_rows]
    ax.bar(["naive", "tiled", "optimized"], vals, color=[AQUA, ORANGE, BLUE], width=0.5)
    for i, v in enumerate(vals): ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("GCUPS"); ax.grid(axis="x", visible=False); ax.set_title("best configuration")
    line(ax2, list(tl), [size / v / 1e9 for v in tl.values()], ORANGE, "tiled, T x T", "s")
    sq = {k[0]: v for k, v in op.items() if k[0] == k[1]}
    line(ax2, list(sq), [size / v / 1e9 for v in sq.values()], AQUA, "optimized, T x T", "^")
    wide = {T: min(v for k, v in op.items() if k[0] == T and k[1] > T) for T in (64, 128, 256, 512)}
    line(ax2, list(wide), [size / v / 1e9 for v in wide.values()], BLUE, "optimized, T x best W")
    log2x(ax2, list(tl)); ax2.set_ylim(0); ax2.set_xlabel("tile height T = threads per block"); ax2.set_title("tile size"); ax2.legend(fontsize=8)
    save(fig, "cuda")
    macro("NaiveTime", nv[nmax]); macro("NaiveGcups", vals[0], "{:.1f}"); macro("CudaTiledGcups", vals[1], "{:.1f}"); macro("CudaOptGcups", vals[2], "{:.1f}")
    macro("CudaTiledT", bt, "{}"); macro("CudaOptT", bo[0], "{}"); macro("CudaOptW", bo[1], "{}")
    Ws = [64, 128, 256, 512, 1024, 2048]
    with open(f"{OUT}/cuda_table.tex", "w") as f:           # GCUPS for every T x W
        for T in (64, 128, 256, 512):
            row = [f"{size / op[(T, W)] / 1e9:.1f}" if (T, W) in op else "--" for W in Ws]
            f.write(f"{T} & " + " & ".join(row) + r" \\" + "\n")
    macro("CudaOptSquare", size / op[(bt, bt)] / 1e9, "{:.1f}"); macro("CudaRegGain", tl[bt] / op[(bt, bt)])
    best_sq = min(v for k, v in op.items() if k[0] == k[1])
    macro("CudaWideGain", best_sq / op[bo]); macro("CudaTotalGain", nv[nmax] / op[bo], "{:.1f}")
    macro("CudaTiledTime", tl[bt], "{:.3f}"); macro("CudaOptTime", op[bo], "{:.3f}")
    macro("CudaOptEff", 100 * bo[1] / (sum(bo) - 1), "{:.0f}")
    n1 = int(round(size ** 0.5)); NT, MT = -(-n1 // bo[0]), -(-n1 // bo[1])
    macros["CudaOptMaxTiles"] = str(min(NT, MT)); macros["CudaOptLaunches"] = str(NT + MT - 1)
    macros["CudaTiledLaunches"] = str(2 * -(-n1 // bt) - 1)
    macros["NaiveLaunches"] = f"{2 * n1 - 1:,}"
    with open(f"{OUT}/naive_table.tex", "w") as f:          # time per launch hardly depends on the length
        for m, v in sorted(nv.items()):
            f.write(f"{m:,} & {2*m-1:,} & {v:.3f} & {v/(2*m-1)*1e6:.2f} & {m*m/v/1e9:.1f} \\\\\n")
    macro("NaivePerLaunch", nv[nmax] / (2 * nmax - 1) * 1e6, "{:.1f}")
    macro("NaivePerLaunchSmall", nv[min(nv)] / (2 * min(nv) - 1) * 1e6, "{:.1f}")
    for v, name in (("tiled", "NcuTiled"), ("opt", "NcuOpt")):
        log = open(f"logs/ncu_{v}.log", encoding="utf-8").read()
        def metric(label): return re.search(re.escape(label) + r"\s+(?:%|warp|cycle|Gbyte/s|inst/cycle)?\s+([\d.,]+)\s*\n", log).group(1)
        macros[name + "Occ"] = metric("Achieved Occupancy"); macros[name + "NoElig"] = metric("No Eligible")
        macros[name + "Dram"] = metric("DRAM Throughput"); macros[name + "Busy"] = metric("SM Busy")
        macros[name + "Waves"] = re.search(r"only ([\d.]+) full", log).group(1)
        macros[name + "Grid"] = re.search(r"\((\d+), 1, 1\)x", log).group(1)
    macros["NcuTiledBarrier"] = re.search(r"about ([\d.]+)% of the total average", log_tiled := open("logs/ncu_tiled.log", encoding="utf-8").read()).group(1)
    m = re.search(r"passed: (\d+)  failed: (\d+)", open("logs/cuda_tests.log").read())
    macros["CudaTestsPassed"], macros["CudaTestsFailed"] = m.groups()

# ================================================================ summary table
summ = load("summary")
if summ:
    size = cells(summ[0]); med = medians(summ, "version"); base = med["seq"]
    mem = {v: max(int(r["peak_kB"]) for r in summ if r["version"] == v) for v in med}
    names = {"seq": ("Sequential", "1 core"), "omp_diag": ("OpenMP anti-diagonal", "14 threads"), "omp_tiled": ("OpenMP tiled, T = 512", "14 threads"),
             "mpi": ("MPI pipeline, $B_h$ = 16", "14 ranks"), "hybrid": ("MPI + OpenMP, barriers", "2 x 7 threads"),
             "hybrid_pipe": ("MPI + OpenMP, no barriers", "2 x 7 threads")}
    with open(f"{OUT}/summary_table.tex", "w") as f:
        for v, (name, hw) in names.items():
            f.write(f"{name} & {hw} & {med[v]:.3f} & {size/med[v]/1e9:.2f} & {base/med[v]:.2f} & {mem[v]/1024:.1f} \\\\\n")
            macro("Sum" + {"seq": "Seq", "omp_diag": "Diag", "omp_tiled": "Tiled", "mpi": "Mpi", "hybrid": "Hybrid", "hybrid_pipe": "HybridPipe"}[v], base / med[v])
        for name, hw, v in gpu_rows:
            macro("Sum" + {"n": "Naive", "t": "CudaTiled", "o": "CudaOpt"}[name[5]], base / v, "{:.0f}")
            f.write(f"{name} & {hw} & {v:.3f} & {size/v/1e9:.2f} & {base/v:.2f} & -- \\\\\n")
    r = summ[0]
    m = re.search(r"passed: (\d+)  failed: (\d+)", open("logs/cpu_tests.log").read())
    macros["TestsPassed"], macros["TestsFailed"] = m.groups()
    macros["ResultLine"] = f"best={r['best']} i={r['i']} j={r['j']} checksum={r['checksum']}"
    assert len({(x["best"], x["i"], x["j"], x["checksum"]) for x in summ + pick(cuda, N=r["N"])}) == 1, "versions disagree!"

with open(f"{OUT}/numbers.tex", "w") as f:
    for k, v in macros.items(): f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
for k, v in macros.items(): print(f"{k:22s} {v}")
