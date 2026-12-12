import csv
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


for name, spec in FILES.items():
    cols = {c: make_column(g) for c, g in spec["columns"].items()}
    header = list(cols)
    if spec["groups"]:
        header.append("Method")
    with open("generated_" + name, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for i in range(len(next(iter(cols.values())))):
            row = [repr(round(float(cols[c][i]), 9)) for c in cols]
            if spec["groups"]:
                row.append(spec["groups"][i // 1000])
            w.writerow(row)
    print("wrote generated_" + name)
