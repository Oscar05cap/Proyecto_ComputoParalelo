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


def load(name: str) -> pd.DataFrame | None:
    path = RAW / name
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
    ticks = [t for t in (0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200) if lo <= t <= hi]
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
            ax.annotate(f"{r.gflops.iloc[-1]:.1f}", (r.N.iloc[-1], r.gflops.iloc[-1]),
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


def main() -> None:
    cores = physical_cores()
    print("H1:")
    (ROOT / "results" / "h1_summary.md").write_text("\n".join(h1()) + "\n")
    print("H2:")
    (ROOT / "results" / "h2_summary.md").write_text("\n".join(h2(cores)) + "\n")
    print("Tablas en results/h1_summary.md y results/h2_summary.md")


if __name__ == "__main__":
    main()
