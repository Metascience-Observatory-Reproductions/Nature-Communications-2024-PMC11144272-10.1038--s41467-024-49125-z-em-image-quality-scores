"""Consistency checks on the published Source Data files that need no generator.
Reads source_data/*.csv (the files from the paper's Source Data zip). NumPy only."""
import csv

import numpy as np


def load(name):
    with open("source_data/" + name, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return rows


def col(rows, c):
    return np.array([float(r[c]) if r[c] != "" else np.nan for r in rows])


def ranks(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind="mergesort")] = np.arange(len(x))
    return r


def spearman(x, y):
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def groups(rows, key, size=None):
    if key is None:
        return [(f"block {k + 1}", list(range(k * size, (k + 1) * size)))
                for k in range(len(rows) // size)]
    out = {}
    for i, r in enumerate(rows):
        out.setdefault(r[key], []).append(i)
    return list(out.items())


s15, s20, s23 = load("supp15.csv"), load("supp20.csv"), load("supp23.csv")
f1c, f2c = load("figure1c.csv"), load("figure2c.csv")
SETS = [("supp15.csv", s15, "Method", ["RES", "fsim", "LPIPS"]),
        ("supp20.csv", s20, None, ["FSIM", "Uncertainty"]),
        ("supp23.csv", s23, "Method", ["LPIPS", "FSIM", "Resolution"])]

print("1. Group sizes, means and SDs (the violin plots of Supplementary Figs. 15c, 20b-c and 23c)")
for name, rows, key, cols in SETS:
    for g, idx in groups(rows, key, 1000):
        stats = ", ".join(f"{c} {np.mean(col(rows, c)[idx]):.4f} (SD {np.std(col(rows, c)[idx], ddof=1):.4f})"
                          for c in cols)
        print(f"   {name} {g}: n = {len(idx)}; {stats}")

print("2. The Interpolation rows of supp15.csv and supp23.csv")
a = np.c_[col(s15, "RES"), col(s15, "fsim"), col(s15, "LPIPS")][:1000]
b = np.c_[col(s23, "Resolution"), col(s23, "FSIM"), col(s23, "LPIPS")][:1000]
print(f"   identical cells (RES/Resolution, fsim/FSIM, LPIPS): {int((a == b).sum())} of {a.size}")
c15 = np.c_[col(s15, "RES"), col(s15, "fsim"), col(s15, "LPIPS")][2000:]
c23 = np.c_[col(s23, "Resolution"), col(s23, "FSIM"), col(s23, "LPIPS")][2000:]
print(f"   identical cells in the two vEMDiffuse groups (vEMDiffuse-i vs vEMDiffuse-a): {int((c15 == c23).sum())} of {c15.size}")

print("3. Rank correlation between metrics within each group (row i of every column)")
for name, rows, key, cols in SETS:
    for g, idx in groups(rows, key, 1000):
        pairs = [(cols[i], cols[j]) for i in range(len(cols)) for j in range(i + 1, len(cols))]
        txt = ", ".join(f"{p}~{q} {spearman(col(rows, p)[idx], col(rows, q)[idx]):+.3f}" for p, q in pairs)
        print(f"   {name} {g}: {txt}")
print("   For comparison, the Fig. 1c and Fig. 2c source data (not reproduced by any generator):")
for name, rows in [("figure1c.csv", f1c), ("figure2c.csv", f2c)]:
    for g, idx in groups(rows, "Model"):
        print(f"   {name} {g}: LPIPS~FSIM {spearman(col(rows, 'LPIPS')[idx], col(rows, 'FSIM')[idx]):+.3f}, "
              f"LPIPS~Resolution Ratio {spearman(col(rows, 'LPIPS')[idx], col(rows, 'Resolution Ratio')[idx]):+.3f}")

print("4. Row i of different files and figures moves together")
pairs = [("supp15.csv fsim, Interpolation", col(s15, "fsim")[:1000],
          "supp20.csv FSIM, block 1", col(s20, "FSIM")[:1000]),
         ("supp15.csv LPIPS, SRUNet", col(s15, "LPIPS")[1000:2000],
          "supp20.csv Uncertainty, block 2", col(s20, "Uncertainty")[1000:2000]),
         ("supp23.csv FSIM, vEMDiffuse", col(s23, "FSIM")[2000:3000],
          "supp20.csv FSIM, block 3", col(s20, "FSIM")[2000:3000])]
for n1, x, n2, y in pairs:
    print(f"   {n1} vs {n2}: rank correlation {spearman(x, y):+.3f}")

print("5. Values held at a ceiling")
fs5 = col(s20, "FSIM")[4000:]
un5 = col(s20, "Uncertainty")[4000:]
print(f"   supp20.csv block 5: FSIM max {fs5.max()}, cells equal to 0.98: {int((fs5 == 0.98).sum())}; "
      f"Uncertainty max {un5.max()}, cells equal to 0.185: {int((un5 == 0.185).sum())}")

print("6. Uncertainty against the paper's threshold of 0.12 (supp20.csv; caption order 48, 56, 64, 72, 96 nm)")
for g, idx in groups(s20, None, 1000):
    u = col(s20, "Uncertainty")[idx]
    print(f"   {g}: mean {u.mean():.4f}, median {np.median(u):.4f}, cells above 0.12: {int((u > 0.12).sum())} of {len(u)}")

print("7. Group sizes of the source data that do not reproduce (captions: Fig. 1c n = 960)")
for name, rows in [("figure1c.csv", f1c), ("figure2c.csv", f2c)]:
    print(f"   {name}: " + ", ".join(f"{g} {len(idx)}" for g, idx in groups(rows, "Model")))
