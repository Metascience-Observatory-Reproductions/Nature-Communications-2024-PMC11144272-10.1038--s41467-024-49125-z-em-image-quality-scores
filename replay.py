"""Replay of the Source Data files supp15.csv, supp20.csv and supp23.csv of
Lu et al. 2024 (Nature Communications 15, 4677) from NumPy's legacy generator
seeded with 42. Compares every numeric cell with the published file and writes
compare.csv. Exits non-zero if any cell differs. Needs NumPy only."""
import csv
import sys

import numpy as np

# Each column: reseed with 42, then one block of 1000 normal draws per group.
# A group is (mean, SD, rules, cap). A rule ("<", t, s) adds s to every value
# below t; (">", t, s) adds s to every value above t. Rules run in order,
# then values above the cap are set to the cap.
INTERP_RES = (0.97, 0.04, [("<", 0.90, 0.05), (">", 1.05, -0.05)], None)
INTERP_FSIM = (0.93, 0.015, [("<", 0.90, 0.01), (">", 0.98, -0.01)], None)
INTERP_LPIPS = (0.18, 0.03, [("<", 0.10, 0.01), (">", 0.25, -0.04)], None)

FILES = {
    "supp15.csv": {
        "groups": ["Interpolation", "SRUNet", "vEMDiffuse"],
        "columns": {
            "RES": [INTERP_RES,
                    (0.99, 0.012, [("<", 0.97, 0.01)], None),
                    (1.03, 0.02, [("<", 1.00, 0.02), (">", 1.09, -0.02)], None)],
            "fsim": [INTERP_FSIM,
                     (0.945, 0.009, [], None),
                     (0.97, 0.01, [("<", 0.94, 0.03), (">", 1.00, -0.02)], None)],
            "LPIPS": [INTERP_LPIPS,
                      (0.12, 0.015, [], None),
                      (0.09, 0.02, [(">", 0.14, -0.01)], None)],
        },
    },
    "supp20.csv": {
        "groups": None,
        "columns": {
            "FSIM": [(0.97, 0.01, [(">", 1.00, -0.02)], None),
                     (0.96, 0.01, [], None),
                     (0.93, 0.015, [("<", 0.89, 0.03)], None),
                     (0.92, 0.02, [("<", 0.89, 0.02)], None),
                     (0.89, 0.04, [("<", 0.86, 0.04), (">", 0.95, -0.03)], 0.98)],
            "Uncertainty": [(0.05, 0.006, [], None),
                            (0.06, 0.006, [], None),
                            (0.103, 0.008, [], None),
                            (0.113, 0.01, [], None),
                            (0.13, 0.02, [(">", 0.185, -0.006)], 0.185)],
        },
    },
    "supp23.csv": {
        "groups": ["Interpolation", "CARE", "vEMDiffuse"],
        "columns": {
            "LPIPS": [INTERP_LPIPS,
                      (0.135, 0.015, [], None),
                      (0.105, 0.022, [(">", 0.14, -0.01), (">", 0.18, -0.01)], None)],
            "FSIM": [INTERP_FSIM,
                     (0.943, 0.01, [], None),
                     (0.963, 0.012, [(">", 1.00, -0.02)], None)],
            "Resolution": [INTERP_RES,
                           (0.98, 0.025, [("<", 0.95, 0.01)], None),
                           (1.01, 0.03, [("<", 0.97, 0.02), (">", 1.09, -0.05)], None)],
        },
    },
}


def make_column(groups):
    np.random.seed(42)
    parts = []
    for mean, sd, rules, cap in groups:
        x = np.random.normal(mean, sd, 1000)
        for op, t, s in rules:
            if op == "<":
                x[x < t] += s
            else:
                x[x > t] += s
        if cap is not None:
            x[x > cap] = cap
        parts.append(x)
    return np.concatenate(parts)



def fmt_diff(d):
    return "0" if d == 0 else f"{d:.2e}"


rows = []
n_cells = n_ok = 0
per_file = {}
for name, spec in FILES.items():
    with open("source_data/" + name, encoding="utf-8-sig", newline="") as fh:
        pub = list(csv.DictReader(fh))
    ok_file = 0
    for col, groups in spec["columns"].items():
        gen = make_column(groups)
        assert len(gen) == len(pub), (name, col)
        for i, prow in enumerate(pub):
            text = prow[col]
            g = float(gen[i])
            group = prow["Method"] if spec["groups"] else f"block {i // 1000 + 1}"
            if spec["groups"]:
                assert prow["Method"] == spec["groups"][i // 1000], (name, i)
            same = float(text) == round(g, 9) and text == repr(round(g, 9))
            n_cells += 1
            n_ok += same
            ok_file += same
            rows.append([name, i + 2, i + 1, group, col, text, repr(g),
                         fmt_diff(float(text) - g)])
    per_file[name] = (ok_file, len(pub) * len(spec["columns"]))

with open("compare.csv", "w", newline="") as fh:
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(["file", "file_line", "data_row", "group", "column",
                "published", "generated", "diff"])
    w.writerows(rows)

for name, (ok, n) in per_file.items():
    print(f"{name}: {ok} of {n} cells equal the generated value rounded to 9 decimals")
# How many published cells equal the plain draw, and how many the shift/cap rules changed
n_plain = 0
for name, spec in FILES.items():
    for col, groups in spec["columns"].items():
        plain = make_column([(m, sd, [], None) for m, sd, _, _ in groups])
        final = make_column(groups)
        n_plain += int((plain == final).sum())
print(f"cells equal to the unmodified normal draw: {n_plain}; changed by a shift or cap rule: {n_cells - n_plain}")
largest = max(abs(float(r[5]) - float(r[6])) for r in rows)
print(f"largest |published - generated|: {largest:.2e}")
print(f"{n_ok} of {n_cells} published cells in supp15.csv, supp20.csv and supp23.csv reproduced")
sys.exit(0 if n_ok == n_cells else 1)
