#!/usr/bin/env python3
"""analyze.py — Tablas y gráficas de H1 (línea base) y H2 (speedup/eficiencia).

Lee results/raw/*.csv (escritos por bin/matmul_bench) y genera:
  results/h1_summary.md, results/h2_summary.md   (tablas en Markdown)
  docs/figs/*.png                                 (gráficas)

Métricas (p = número de hilos, T1 = tiempo de la V1 secuencial equivalente):
  Speedup       S(p) = T1 / Tp
  Eficiencia    E(p) = S(p) / p
  Karp-Flatt    e(p) = (1/S - 1/p) / (1 - 1/p)          (fracción serial experimental)
  Amdahl        S_A(p) = 1 / (f + (1 - f)/p),  f = T_serial / (T_serial + T1)
  Gustafson     S_G(p) = p - f_p (p - 1),      f_p = T_serial / (T_serial + Tp)  (medida en p)

V3 / entrega final (si existe results/h3/, generado en Colab por scripts/run_h3.sh):
  results/h3_summary.md, docs/figs/h3_*.png y roofline_gpu.png
Roofline de CPU (si existe results/cpu_peak.txt): docs/figs/roofline_cpu.png

Uso:  python3 scripts/analyze.py          (requiere pandas y matplotlib)
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
FIGS = ROOT / "docs" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

# ---------- estilo (paleta categórica validada, orden fijo por entidad) ----------
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLOR = {"naive": "#2a78d6", "ikj": "#eb6834", "blocked": "#1baf7a"}
NAME = {"naive": "Ingenua i-j-k", "ikj": "Ingenua i-k-j", "blocked": "Por bloques"}
SEQ_OF = {"omp_naive": "naive", "omp_ikj": "ikj", "omp_blocked": "blocked"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 6, "figure.dpi": 110,
})


def physical_cores() -> int:
    hw = ROOT / "results" / "hardware.txt"
    if hw.exists():
        m = re.search(r"## nproc\s*\n\s*(\d+)", hw.read_text())
        if m:
            return int(m.group(1))
    return os.cpu_count() or 1


def load(name: str, base: Path = RAW) -> pd.DataFrame | None:
    path = base / name
    if not path.exists():
        print(f"  (no existe {path.name}, se omite)")
        return None
    return pd.read_csv(path)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["algo", "N", "bs", "threads"], as_index=False).agg(
        t_mean=("time_s", "mean"), t_std=("time_s", "std"), reps=("time_s", "size"),
        gflops=("gflops", "mean"), gflops_std=("gflops", "std"),
        t_setup=("t_setup_s", "mean"), err=("rel_err", "max"))
    return g.fillna({"t_std": 0.0, "gflops_std": 0.0})


def fmt_t(m: float, s: float) -> str:
    return f"{m:.4f} ± {s:.4f}" if m < 10 else f"{m:.2f} ± {s:.2f}"


def plain_log_y(ax) -> None:
    """Eje y logarítmico con marcas legibles (0.5, 1, 2, 5, ...) en vez de 10^k."""
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    ticks = [t for t in (0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000,
                         10000, 20000, 50000) if lo <= t <= hi]
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGS / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  figura docs/figs/{name}")


# =============================== H1 ===============================
def h1() -> list[str]:
    md = ["# Resultados H1 — línea base secuencial (V1)\n",
          f"Generado por `scripts/analyze.py`. Cada valor es promedio ± desviación estándar "
          f"de las repeticiones indicadas. Hardware: ver `results/hardware.txt`.\n"]

    seq = load("h1_seq.csv")
    if seq is not None:
        a = aggregate(seq)
        base = a[a.algo == "naive"].set_index("N").t_mean
        md += ["\n## Tiempo y rendimiento por versión\n",
               "| N | Versión | reps | Tiempo (s) | GFLOP/s | Aceleración vs ingenua | Error rel. |",
               "|---:|---|---:|---:|---:|---:|---:|"]
        for n in sorted(a.N.unique()):
            for algo in ["naive", "ikj", "blocked"]:
                r = a[(a.N == n) & (a.algo == algo)]
                if r.empty:
                    continue
                r = r.iloc[0]
                acc = f"{base[n] / r.t_mean:.1f}×" if n in base.index else "—"
                md.append(f"| {n} | {NAME[algo]} | {r.reps} | {fmt_t(r.t_mean, r.t_std)} | "
                          f"{r.gflops:.2f} | {acc} | {r.err:.1e} |")

        fig, ax = plt.subplots(figsize=(6.4, 4))
        for algo in ["naive", "ikj", "blocked"]:
            r = a[a.algo == algo].sort_values("N")
            ax.errorbar(r.N, r.gflops, yerr=r.gflops_std, color=COLOR[algo], marker="o",
                        capsize=3, label=NAME[algo])
            ax.annotate(f"{r.gflops.iloc[-1]:.3g}", (r.N.iloc[-1], r.gflops.iloc[-1]),
                        textcoords="offset points", xytext=(6, 0), va="center",
                        color=INK2, fontsize=9)
        plain_log_y(ax)
        ax.set_xlabel("Tamaño N (matrices N×N)")
        ax.set_ylabel("GFLOP/s (escala log)")
        ax.set_title("V1 secuencial: rendimiento según el orden de acceso a memoria")
        ax.set_xticks(sorted(a.N.unique()))
        ax.legend(loc="center right")
        save(fig, "h1_gflops_vs_n.png")

    bsd = load("h1_bs.csv")
    if bsd is not None:
        a = aggregate(bsd)
        md += ["\n## Barrido del tamaño de bloque (versión por bloques)\n",
               "| N | bs | Tiempo (s) | GFLOP/s |", "|---:|---:|---:|---:|"]
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        shades = {0: "#1baf7a", 1: "#0d6b4a"}
        for idx, n in enumerate(sorted(a.N.unique())):
            r = a[a.N == n].sort_values("bs")
            best = r.loc[r.gflops.idxmax()]
            for _, x in r.iterrows():
                mark = " **(mejor)**" if x.bs == best.bs else ""
                md.append(f"| {n} | {x.bs}{mark} | {fmt_t(x.t_mean, x.t_std)} | {x.gflops:.2f} |")
            ax.errorbar(r.bs, r.gflops, yerr=r.gflops_std, marker="o", capsize=3,
                        color=shades[idx % 2], label=f"N = {n}")
            ax.annotate(f"máx. bs={int(best.bs)}", (best.bs, best.gflops),
                        textcoords="offset points", xytext=(0, 8), ha="center",
                        color=INK2, fontsize=9)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(a.bs.unique()))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Tamaño de bloque bs")
        ax.set_ylabel("GFLOP/s")
        ax.set_title("Por bloques: efecto del tamaño de bloque")
        ax.legend()
        save(fig, "h1_block_size.png")

    al = load("h1_alias.csv")
    if al is not None:
        a = aggregate(al)
        md += ["\n## Potencias de 2: N = 1000, 1024, 1048\n",
               "| Versión | N | Tiempo (s) | GFLOP/s |", "|---|---:|---:|---:|"]
        ns = sorted(a.N.unique())
        algos = ["naive", "ikj", "blocked"]
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        width = 0.26
        for j, algo in enumerate(algos):
            vals = []
            for n in ns:
                r = a[(a.N == n) & (a.algo == algo)].iloc[0]
                vals.append(r.gflops)
                md.append(f"| {NAME[algo]} | {n} | {fmt_t(r.t_mean, r.t_std)} | {r.gflops:.2f} |")
            x = np.arange(len(ns)) + (j - 1) * (width + 0.02)
            ax.bar(x, vals, width, color=COLOR[algo], label=NAME[algo], edgecolor=SURFACE,
                   linewidth=1)
            for xi, v in zip(x, vals):
                ax.text(xi, v * 1.08, f"{v:.1f}", ha="center", fontsize=8, color=INK2)
        ax.set_yscale("log")
        ax.set_ylim(top=ax.get_ylim()[1] * 2.5)
        plain_log_y(ax)
        ax.set_xticks(np.arange(len(ns)), [f"N = {n}" for n in ns])
        ax.set_ylabel("GFLOP/s (escala log)")
        ax.set_title("N = 1024 (potencia de 2) castiga a la ingenua i-j-k")
        ax.legend(loc="upper left", ncols=3)
        save(fig, "h1_alias.png")

    return md


# =============================== H2 ===============================
def strong_table(df: pd.DataFrame, cores: int) -> pd.DataFrame:
    a = aggregate(df)
    rows = []
    for par, seq in SEQ_OF.items():
        for n in sorted(a[a.algo == par].N.unique()):
            s = a[(a.algo == seq) & (a.N == n)]
            if s.empty:
                continue
            s = s.iloc[0]
            t1, s1, tser = s.t_mean, s.t_std, s.t_setup
            f = tser / (tser + t1)
            for _, r in a[(a.algo == par) & (a.N == n)].sort_values("threads").iterrows():
                p = int(r.threads)
                S = t1 / r.t_mean
                dS = S * np.hypot(s1 / t1, r.t_std / r.t_mean)
                kf = (1 / S - 1 / p) / (1 - 1 / p) if p > 1 else np.nan
                s_prog = (tser + t1) / (r.t_setup + r.t_mean)
                amd = 1 / (f + (1 - f) / p)
                rows.append(dict(seq=seq, N=n, p=p, T1=t1, T1_std=s1, Tp=r.t_mean,
                                 Tp_std=r.t_std, gflops=r.gflops, S=S, S_std=dS, E=S / p,
                                 KF=kf, f=f, S_prog=s_prog, S_amdahl=amd,
                                 oversub=p > cores, err=r.err))
    return pd.DataFrame(rows)


def h2(cores: int) -> list[str]:
    md = ["# Resultados H2 — V2 OpenMP: speedup y eficiencia\n",
          f"Generado por `scripts/analyze.py`. Núcleos lógicos detectados: **{cores}**. "
          "Filas marcadas con † usan más hilos que núcleos (sobresuscripción) y no se usan "
          "para Karp-Flatt.\n",
          "T1 = tiempo de la V1 secuencial equivalente (misma versión sin OpenMP). "
          "S = T1/Tp, E = S/p, e = Karp-Flatt. S_prog = speedup del programa completo "
          "(incluye reserva e inicialización, que son seriales). S_Amdahl = predicción de "
          "Amdahl con f = T_serial/(T_serial+T1).\n"]

    st = load("h2_strong.csv")
    if st is not None:
        t = strong_table(st, cores)
        md += ["\n## Escalamiento fuerte\n",
               "| Versión | N | p | Tp (s) | GFLOP/s | S | E | e (Karp-Flatt) | S_prog | S_Amdahl | f |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for _, r in t.iterrows():
            dag = " †" if r.oversub else ""
            kf = "—" if np.isnan(r.KF) or r.oversub else f"{r.KF:+.3f}"
            amd = "—" if r.oversub else f"{r.S_amdahl:.2f}"
            md.append(f"| {NAME[r.seq]} | {r.N} | {r.p}{dag} | {fmt_t(r.Tp, r.Tp_std)} | "
                      f"{r.gflops:.2f} | {r.S:.2f} ± {r.S_std:.2f} | {r.E:.2f} | {kf} | "
                      f"{r.S_prog:.2f} | {amd} | {r.f:.4f} |")

        ns = sorted(t.N.unique())
        for metric, fname, ylabel, title in [
            ("S", "h2_speedup.png", "Speedup S = T1 / Tp", "V2 OpenMP: speedup frente a V1"),
            ("E", "h2_efficiency.png", "Eficiencia E = S / p", "V2 OpenMP: eficiencia"),
        ]:
            fig, axes = plt.subplots(1, len(ns), figsize=(3.4 * len(ns), 3.6), sharey=True,
                                     squeeze=False)
            for ax, n in zip(axes[0], ns):
                sub = t[t.N == n]
                ps = sorted(sub.p.unique())
                ideal = np.array(ps, float) if metric == "S" else np.ones(len(ps))
                ax.plot(ps, ideal, ls="--", lw=1.2, color=INK2, label="Ideal")
                if cores < max(ps):
                    ax.axvspan(cores + 0.5, max(ps) + 0.5, color=GRID, alpha=0.5, lw=0)
                for seq in ["naive", "ikj", "blocked"]:
                    r = sub[sub.seq == seq].sort_values("p")
                    if r.empty:
                        continue
                    y = r[metric]
                    yerr = r.S_std if metric == "S" else r.S_std / r.p
                    ax.errorbar(r.p, y, yerr=yerr, marker="o", capsize=3, color=COLOR[seq],
                                label=NAME[seq])
                ax.set_title(f"N = {n}")
                ax.set_xticks(ps)
                ax.set_xlabel("Hilos p")
            axes[0][0].set_ylabel(ylabel)
            handles, labels = axes[0][0].get_legend_handles_labels()
            for ax in axes[0][1:]:
                h, l = ax.get_legend_handles_labels()
                for hh, ll in zip(h, l):
                    if ll not in labels:
                        handles.append(hh); labels.append(ll)
            fig.legend(handles, labels, loc="upper center", ncols=len(labels),
                       bbox_to_anchor=(0.5, 1.02))
            fig.suptitle(title + ("  (zona gris: más hilos que núcleos)"
                                  if cores < t.p.max() else ""), y=1.08, fontsize=11)
            save(fig, fname)

        kf = t[(t.p > 1) & (~t.oversub)]
        if kf.p.nunique() >= 2:
            fig, ax = plt.subplots(figsize=(6.4, 3.6))
            for seq in ["naive", "ikj", "blocked"]:
                r = kf[(kf.seq == seq) & (kf.N == kf.N.max())].sort_values("p")
                if not r.empty:
                    ax.plot(r.p, r.KF, marker="o", color=COLOR[seq], label=NAME[seq])
            ax.axhline(0, color=INK2, lw=1)
            ax.set_xlabel("Hilos p")
            ax.set_ylabel("e (fracción serial experimental)")
            ax.set_title(f"Karp-Flatt, N = {kf.N.max()}")
            ax.legend()
            save(fig, "h2_karp_flatt.png")

    wk = load("h2_weak.csv")
    if wk is not None:
        a = aggregate(wk)
        par = a[a.algo == "omp_blocked"].sort_values("threads")
        seq = a[a.algo == "blocked"].set_index("N")
        t_ref = par.iloc[0].t_mean            # p = 1 sobre N1
        md += ["\n## Escalamiento débil (Gustafson-Barsis), versión por bloques\n",
               "N(p) ≈ N1·p^(1/3) (redondeado a múltiplo de bs) para que el trabajo por hilo "
               "sea casi constante. S_escalado = T_V1(N(p)) / T_V2(N(p), p). "
               "E_débil = [T_V2(N1,1) / T_V2(N(p),p)] × [N(p)³ / (p·N1³)] (corrige el "
               "redondeo de N). S_Gustafson = p − f_p(p − 1), con f_p la fracción serial "
               "medida en la corrida con p hilos.\n",
               "| p | N(p) | T_V1 (s) | T_V2 (s) | S_escalado | E_débil | S_Gustafson | f_p |",
               "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        rows = []
        n1 = par.iloc[0].N
        for _, r in par.iterrows():
            p, n = int(r.threads), int(r.N)
            ts = seq.loc[n].t_mean
            work_ratio = (n / n1) ** 3 / p
            e_weak = t_ref / r.t_mean * work_ratio
            fp = r.t_setup / (r.t_setup + r.t_mean)
            sg = p - fp * (p - 1)
            rows.append((p, n, ts, r, ts / r.t_mean, e_weak, sg, fp))
            dag = " †" if p > cores else ""
            sg_txt = "—" if p > cores else f"{sg:.2f}"
            md.append(f"| {p}{dag} | {n} | {fmt_t(ts, seq.loc[n].t_std)} | "
                      f"{fmt_t(r.t_mean, r.t_std)} | {ts / r.t_mean:.2f} | {e_weak:.2f} | "
                      f"{sg_txt} | {fp:.4f} |")
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        ps = [x[0] for x in rows]
        ax.plot(ps, ps, ls="--", lw=1.2, color=INK2, label="Ideal")
        gp = [x for x in rows if x[0] <= cores]   # la ley supone p procesadores reales
        ax.plot([x[0] for x in gp], [x[6] for x in gp], ls=":", lw=1.6, color="#6250d6",
                label="Gustafson S = p − f(p−1)")
        ax.plot(ps, [x[4] for x in rows], marker="o", color=COLOR["blocked"],
                label="Medido (por bloques)")
        if cores < max(ps):
            ax.axvspan(cores + 0.5, max(ps) + 0.5, color=GRID, alpha=0.5, lw=0)
        ax.set_xticks(ps)
        ax.set_xlabel("Hilos p   (N crece como N1·p^(1/3))")
        ax.set_ylabel("Speedup escalado")
        ax.set_title(f"Escalamiento débil, N1 = {n1}")
        ax.legend()
        save(fig, "h2_weak.png")

    al = load("h2_alias.csv")
    if al is not None:
        t = strong_table(al, cores)
        md += ["\n## Potencias de 2 con hilos (ingenua i-j-k)\n",
               "| N | p | Tp (s) | S | E |", "|---:|---:|---:|---:|---:|"]
        for _, r in t.iterrows():
            dag = " †" if r.oversub else ""
            md.append(f"| {r.N} | {r.p}{dag} | {fmt_t(r.Tp, r.Tp_std)} | {r.S:.2f} | {r.E:.2f} |")
    return md


# ====================== inicialización paralela (Amdahl) ======================
def h2_init(cores: int) -> list[str]:
    d = load("h2_init.csv")
    if d is None or "init" not in d.columns:
        return []
    a = d.groupby(["algo", "N", "threads", "init"], as_index=False).agg(
        t=("time_s", "mean"), t_std=("time_s", "std"), setup=("t_setup_s", "mean"))
    md = ["\n## Inicialización serial vs paralela (`--init par`)\n",
          "T1 = V1 por bloques con inicialización serial. f = T_setup/(T_setup + T1) "
          "usando el T_setup de cada modo. S_prog = (T_setup,V1 + T1)/(T_setup,modo + Tp).\n",
          "| N | p | Inicialización | T_setup (s) | Tp (s) | f | Límite 1/f | S_prog medido | S_Amdahl |",
          "|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for n in sorted(a.N.unique()):
        s1 = a[(a.algo == "blocked") & (a.N == n)]
        if s1.empty:
            continue
        s1 = s1.iloc[0]
        for init in ["serial", "par"]:
            r = a[(a.algo == "omp_blocked") & (a.N == n) & (a.init == init)]
            if r.empty:
                continue
            r = r.iloc[0]
            p = int(r.threads)
            f = r.setup / (r.setup + s1.t)
            s_prog = (s1.setup + s1.t) / (r.setup + r.t)
            amd = 1 / (f + (1 - f) / p)
            md.append(f"| {n} | {p} | {init} | {r.setup:.4f} | {fmt_t(r.t, r.t_std)} | {f:.4f} | "
                      f"{1 / f:.1f} | {s_prog:.2f} | {amd:.2f} |")
    return md


# ================================ roofline ================================
# Intensidad aritmética (FLOP por byte traído de memoria principal) con un modelo
# simple de tráfico, sin caché, para N grande. FP32 = 4 bytes.
#   - ingenuas CPU: cada fila de C vuelve a leer B completa  -> 4·N³ bytes  -> I = 0.5
#   - por bloques bs: cada par de bloques (ii, jj) lee un panel de A y uno de B
#       -> 8·N³/bs bytes -> I = bs/4
#   - GPU ingenuo (bloques 32×8): A se reutiliza en un warp, B entre filas del bloque
#       -> I = BX·BY / (2·(BX+BY)) = 3.2
#   - GPU tiled T: I = T/4 ;  GPU_REG (mosaico de C 64×64): I = 64/4 = 16
#   - cuBLAS: mosaicos de ~128×128 (estimado, la implementación es cerrada): I ≈ 32
AI_CPU = {"naive": 0.5, "ikj": 0.5, "blocked": 32.0, "omp_blocked": 32.0}
AI_GPU = {"gpu_naive": 3.2, "gpu_tiled16": 4.0, "gpu_tiled32": 8.0, "gpu_reg": 16.0, "cublas": 32.0}
GPU_COLOR = {"gpu_naive": "#2a78d6", "gpu_tiled16": "#6250d6", "gpu_tiled32": "#b03fb5",
             "gpu_reg": "#eb6834", "cublas": "#1baf7a"}
GPU_NAME = {"gpu_naive": "CUDA ingenuo", "gpu_tiled16": "CUDA tiling 16×16",
            "gpu_tiled32": "CUDA tiling 32×32", "gpu_reg": "CUDA tiling + registros",
            "cublas": "cuBLAS (Sgemm)"}


def read_kv(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                try:
                    out[k.strip()] = float(v)
                except ValueError:
                    out[k.strip()] = v.strip()
    return out


def draw_roofline(ax, peak: float, bw: float, label: str, ls="-", color=INK2):
    x = np.logspace(-1.5, 2.5, 200)
    ax.plot(x, np.minimum(peak, x * bw), ls=ls, color=color, lw=1.6, label=label)
    ridge = peak / bw
    return ridge


def roofline_cpu(cores: int) -> list[str]:
    kv = read_kv(ROOT / "results" / "cpu_peak.txt")
    st = load("h2_strong.csv")
    seq = load("h1_seq.csv")
    if not kv or st is None or seq is None:
        return []
    peak, bw = kv["peak_fp32_gflops"], kv["bw_triad_gbs"]
    peak1, bw1 = kv["peak_fp32_gflops_1thread"], kv["bw_triad_gbs_1thread"]
    l3, l31 = kv.get("bw_l3_gbs"), kv.get("bw_l3_gbs_1thread")
    a_seq, a_st = aggregate(seq), aggregate(st)
    pts = []
    for algo in ["naive", "ikj", "blocked"]:
        r = a_seq[a_seq.algo == algo]
        r = r[r.N == r.N.max()].iloc[0]
        pts.append((f"V1 {NAME[algo]} (N={r.N})", AI_CPU[algo], r.gflops, COLOR[algo], "o", 1))
    r = a_st[(a_st.algo == "omp_blocked") & (a_st.threads <= cores)]
    r = r[r.N == r.N.max()].sort_values("threads").iloc[-1]
    pts.append((f"V2 Por bloques, {int(r.threads)} hilos (N={r.N})", AI_CPU["omp_blocked"],
                r.gflops, "#0d6b4a", "s", int(r.threads)))

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ridge = draw_roofline(ax, peak, bw, f"Techo con {int(kv['cpu_threads'])} núcleos")
    draw_roofline(ax, peak1, bw1, "Techo con 1 núcleo", ls="--")
    if l31:
        draw_roofline(ax, peak1, l31, "Techo de caché L3, 1 núcleo", ls=":", color="#6250d6")
    for lab, ai, g, c, m, _ in pts:
        ax.plot([ai], [g], marker=m, ms=8, color=c, ls="none", label=lab,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Intensidad aritmética (FLOP/byte, modelo de tráfico a DRAM)")
    ax.set_ylabel("GFLOP/s")
    ax.set_title("Roofline de la CPU (techos medidos con bin/cpu_peak)")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "roofline_cpu.png")

    md = ["\n## Roofline de la CPU\n",
          f"Techos medidos (`results/cpu_peak.txt`): pico FP32 = **{peak:.0f} GFLOP/s** "
          f"({peak1:.0f} con 1 núcleo), ancho de banda STREAM triad = **{bw:.1f} GB/s** "
          f"({bw1:.1f} con 1 núcleo). Punto de quiebre (ridge) = {ridge:.1f} FLOP/byte.\n",
          (f"Ancho de banda de la caché L3 (triad con 3 MiB por hilo): **{l3:.0f} GB/s** "
           f"({l31:.0f} con 1 núcleo).\n" if l3 else ""),
          "| Versión | I (FLOP/B) | GFLOP/s medido | Techo DRAM en esa I | Techo L3 en esa I | "
          "% del techo DRAM | % del techo L3 | Limitado por |",
          "|---|---:|---:|---:|---:|---:|---:|---|"]
    for lab, ai, g, _, _, p in pts:
        pk, b, c3 = (peak1, bw1, l31) if p == 1 else (peak, bw, l3)
        roof = min(pk, ai * b)
        roof3 = min(pk, ai * c3) if c3 else np.nan
        lim = "cómputo" if ai * b >= pk else ("caché L3" if c3 and g > roof else "memoria")
        r3 = "—" if np.isnan(roof3) else f"{roof3:.0f}"
        p3 = "—" if np.isnan(roof3) else f"{100 * g / roof3:.0f} %"
        md.append(f"| {lab} | {ai:g} | {g:.1f} | {roof:.0f} | {r3} | {100 * g / roof:.0f} % | {p3} | {lim} |")
    return md


# =============================== H3 (GPU) ===============================
H3 = ROOT / "results" / "h3"


def h3() -> list[str]:
    g = load("h3_gpu.csv", H3)
    c = load("h3_cpu.csv", H3)
    if g is None:
        return ["# Resultados V3 — GPU\n",
                "Todavía no hay datos: corre `scripts/run_h3.sh` en Colab (notebook "
                "`v3_gpu/colab_v3.ipynb`) y vuelve a ejecutar `scripts/analyze.py`.\n"]
    dev = str(g.device.iloc[0])
    G = g.groupby(["algo", "N"], as_index=False).agg(
        tk=("t_kernel_s", "mean"), tk_std=("t_kernel_s", "std"), th=("t_h2d_s", "mean"),
        td=("t_d2h_s", "mean"), gk=("gflops_kernel", "mean"), gk_std=("gflops_kernel", "std"),
        gtot=("gflops_total", "mean"), err=("rel_err", "max"), ref=("ref", "first"),
        setup=("t_setup_s", "mean"), reps=("rep", "size")).fillna(0.0)
    C = aggregate(c) if c is not None else None
    hw = (H3 / "hardware.txt").read_text() if (H3 / "hardware.txt").exists() else ""
    cpu_model = re.search(r"Model name:\s*(.+)", hw)
    ncpu = re.search(r"## nproc\s*\n\s*(\d+)", hw)
    md = ["# Resultados V3 — GPU contra V1 y V2 (misma máquina)\n",
          f"GPU: **{dev}**. CPU: {cpu_model.group(1).strip() if cpu_model else '?'} "
          f"({ncpu.group(1) if ncpu else '?'} núcleos lógicos). Ver `results/h3/hardware.txt`.\n",
          "t_kernel = solo la multiplicación (eventos CUDA); 'total' suma las copias CPU↔GPU. "
          "% cuBLAS = GFLOP/s del kernel / GFLOP/s de cuBLAS con el mismo N.\n",
          "\n## Tiempo y rendimiento de cada variante GPU\n",
          "| N | Variante | reps | t_kernel (s) | GFLOP/s kernel | GFLOP/s con copias | % de cuBLAS | Error vs referencia |",
          "|---:|---|---:|---:|---:|---:|---:|---|"]
    order = list(GPU_NAME)
    for n in sorted(G.N.unique()):
        cb = G[(G.algo == "cublas") & (G.N == n)]
        cbg = cb.gk.iloc[0] if not cb.empty else np.nan
        for algo in order:
            r = G[(G.algo == algo) & (G.N == n)]
            if r.empty:
                continue
            r = r.iloc[0]
            md.append(f"| {n} | {GPU_NAME[algo]} | {r.reps} | {r.tk:.5f} ± {r.tk_std:.5f} | "
                      f"{r.gk:.0f} | {r.gtot:.0f} | {100 * r.gk / cbg:.0f} % | {r.err:.1e} ({r.ref}) |")

    # --- speedup frente a la CPU de la misma máquina ---
    if C is not None:
        md += ["\n## Speedup de la GPU frente a la CPU de la misma máquina\n",
               "Speedup = T_CPU / t_kernel (y entre paréntesis, contando las copias CPU↔GPU).\n",
               "| N | T V1 ingenua | T V1 bloques | T V2 bloques | cuBLAS vs V1 bloques | cuBLAS vs V2 | "
               "CUDA+registros vs V1 bloques | cuBLAS vs V1 ingenua |",
               "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for n in sorted(set(G.N) & set(C.N)):
            def ct(algo):
                r = C[(C.algo == algo) & (C.N == n)]
                return (r.t_mean.iloc[0], r.t_std.iloc[0]) if not r.empty else (np.nan, np.nan)
            tn, tb, to = ct("naive"), ct("blocked"), ct("omp_blocked")
            cb = G[(G.algo == "cublas") & (G.N == n)].iloc[0]
            rg = G[(G.algo == "gpu_reg") & (G.N == n)]
            tot = cb.th + cb.tk + cb.td
            sp = lambda t, k=cb.tk, tt=tot: "—" if np.isnan(t) else f"{t / k:.0f}× ({t / tt:.0f}×)"
            reg = "—" if rg.empty else f"{tb[0] / rg.tk.iloc[0]:.0f}×"
            ft = lambda x: "—" if np.isnan(x[0]) else fmt_t(*x)
            md.append(f"| {n} | {ft(tn)} | {ft(tb)} | {ft(to)} | {sp(tb[0])} | {sp(to[0])} | {reg} | "
                      f"{sp(tn[0])} |")

    # --- Amdahl en GPU: las copias son la parte que no se acelera ---
    md += ["\n## Amdahl en la GPU: copias CPU↔GPU\n",
           "Fracción no acelerada f = (t_h2d + t_d2h) / (t_h2d + t_kernel + t_d2h). "
           "Límite: aunque el kernel tardara 0, el tiempo no bajaría de t_h2d + t_d2h.\n",
           "| N | Variante | t_h2d (s) | t_kernel (s) | t_d2h (s) | f (copias) |",
           "|---:|---|---:|---:|---:|---:|"]
    for n in sorted(G.N.unique()):
        for algo in ["gpu_naive", "cublas"]:
            r = G[(G.algo == algo) & (G.N == n)]
            if r.empty:
                continue
            r = r.iloc[0]
            f = (r.th + r.td) / (r.th + r.tk + r.td)
            md.append(f"| {n} | {GPU_NAME[algo]} | {r.th:.5f} | {r.tk:.5f} | {r.td:.5f} | {f:.2f} |")

    # --- figuras ---
    fig, ax = plt.subplots(figsize=(7, 4.3))
    for algo in order:
        r = G[G.algo == algo].sort_values("N")
        if r.empty:
            continue
        ax.errorbar(r.N, r.gk, yerr=r.gk_std, marker="o", capsize=3, color=GPU_COLOR[algo],
                    label=GPU_NAME[algo])
        ax.annotate(f"{r.gk.iloc[-1]:.0f}", (r.N.iloc[-1], r.gk.iloc[-1]), textcoords="offset points",
                    xytext=(6, 0), va="center", fontsize=8, color=INK2)
    if C is not None:
        for algo, lab, ls in [("blocked", "CPU V1 por bloques", "--"),
                              ("omp_blocked", "CPU V2 por bloques (todos los núcleos)", ":")]:
            r = C[C.algo == algo].sort_values("N")
            if not r.empty:
                ax.plot(r.N, r.gflops, ls=ls, color=INK2, marker=".", label=lab)
    ax.set_xscale("log", base=2)
    ns = sorted(G.N.unique())
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_yscale("log")
    plain_log_y(ax)
    ax.set_xlabel("Tamaño N")
    ax.set_ylabel("GFLOP/s (escala log, solo cómputo)")
    ax.set_title(f"V3 en {dev}: cada optimización acerca a cuBLAS")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.12, 0.5))
    save(fig, "h3_gflops.png")

    nmax = max(ns)
    nsmall = min([n for n in ns if n >= 1024] or [nmax])
    panels = [nsmall, nmax] if nsmall != nmax else [nmax]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.6), squeeze=False)
    for ax, nn in zip(axes[0], panels):
        labels, h2d, ker, d2h = [], [], [], []
        for algo in order:
            r = G[(G.algo == algo) & (G.N == nn)]
            if r.empty:
                continue
            r = r.iloc[0]
            labels.append(GPU_NAME[algo]); h2d.append(r.th * 1e3); ker.append(r.tk * 1e3)
            d2h.append(r.td * 1e3)
        y = np.arange(len(labels))
        ax.barh(y, h2d, color="#9ec5f0", label="Copia CPU→GPU (A, B)", edgecolor=SURFACE)
        ax.barh(y, ker, left=h2d, color="#1baf7a", label="Kernel", edgecolor=SURFACE)
        ax.barh(y, d2h, left=np.add(h2d, ker), color="#f2b48f", label="Copia GPU→CPU (C)",
                edgecolor=SURFACE)
        for yi, (a_, b_, c_) in enumerate(zip(h2d, ker, d2h)):
            tot = a_ + b_ + c_
            ax.text(tot, yi, f" copias {100 * (a_ + c_) / tot:.0f} %", va="center", fontsize=8,
                    color=INK2)
        ax.set_yticks(y, labels if ax is axes[0][0] else [""] * len(labels))
        ax.invert_yaxis()
        ax.set_xlabel("Tiempo (ms)")
        ax.set_title(f"N = {nn}")
        ax.set_xlim(right=ax.get_xlim()[1] * 1.25)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncols=3, bbox_to_anchor=(0.5, 1.06), fontsize=8)
    fig.suptitle("¿Dónde se va el tiempo en la GPU?", y=1.12, fontsize=11)
    save(fig, "h3_breakdown.png")

    # --- roofline GPU ---
    kv = read_kv(H3 / "gpu_info.txt")
    if kv.get("peak_fp32_gflops"):
        peak, bw = kv["peak_fp32_gflops"], kv["bw_d2d_measured_gbs"]
        fig, ax = plt.subplots(figsize=(6.6, 4.2))
        ridge = draw_roofline(ax, peak, bw, f"Techo {dev}")
        rows = []
        for algo in order:
            r = G[(G.algo == algo) & (G.N == nmax)]
            if r.empty:
                continue
            gk = r.gk.iloc[0]
            ax.plot([AI_GPU[algo]], [gk], marker="o", ms=8, ls="none", color=GPU_COLOR[algo],
                    label=GPU_NAME[algo], markeredgecolor=SURFACE, markeredgewidth=1.5)
            roof = min(peak, AI_GPU[algo] * bw)
            rows.append(f"| {GPU_NAME[algo]} | {AI_GPU[algo]:g} | {gk:.0f} | {roof:.0f} | "
                        f"{100 * gk / roof:.0f} % | {'memoria' if AI_GPU[algo] * bw < peak else 'cómputo'} |")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Intensidad aritmética (FLOP/byte, modelo de tráfico a DRAM)")
        ax.set_ylabel("GFLOP/s")
        ax.set_title(f"Roofline de la GPU, N = {nmax}")
        ax.legend(fontsize=8, loc="lower right")
        save(fig, "roofline_gpu.png")
        md += ["\n## Roofline de la GPU\n",
               f"Pico FP32 teórico = **{peak:.0f} GFLOP/s**; ancho de banda medido (copia "
               f"dentro de la GPU) = **{bw:.0f} GB/s** (teórico {kv.get('bw_theoretical_gbs', 0):.0f}). "
               f"Ridge = {ridge:.1f} FLOP/byte. Copias CPU↔GPU (pinned): "
               f"{kv.get('bw_h2d_pinned_gbs', 0):.1f} GB/s de ida y {kv.get('bw_d2h_pinned_gbs', 0):.1f} de regreso.\n",
               "| Variante | I (FLOP/B) | GFLOP/s | Techo en esa I | % del techo | Limitado por |",
               "|---|---:|---:|---:|---:|---|"] + rows
    return md


def main() -> None:
    cores = physical_cores()
    print("H1:")
    (ROOT / "results" / "h1_summary.md").write_text("\n".join(h1()) + "\n")
    print("H2:")
    (ROOT / "results" / "h2_summary.md").write_text(
        "\n".join(h2(cores) + h2_init(cores) + roofline_cpu(cores)) + "\n")
    print("H3:")
    (ROOT / "results" / "h3_summary.md").write_text("\n".join(h3()) + "\n")
    print("Tablas en results/h1_summary.md, h2_summary.md y h3_summary.md")


if __name__ == "__main__":
    main()
