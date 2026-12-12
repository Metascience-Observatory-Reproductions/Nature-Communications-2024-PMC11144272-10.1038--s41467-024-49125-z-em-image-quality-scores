# Reproducing data in "Diffusion-based deep learning method for augmenting ultrastructural imaging and volume electron microscopy" with a random number generator

**Summary**

- All 28,000 numeric cells of three Source Data files, `supp15.csv`, `supp20.csv` and `supp23.csv`, equal NumPy's legacy normal generator after `np.random.seed(42)`, rounded to the 9 decimals printed. The files back the violin plots of Supplementary Figs. 15c, 20b-c and 23c.
- Each column is the seed-42 stream restarted, one block of 1,000 draws per group, scaled to a round mean and SD (for example FSIM `0.93 + 0.015 z`). In 883 cells a value beyond a round cut-off was moved back by a round amount (for example `+0.01` below 0.90), and four cells are capped at 0.98 or 0.185.
- The paper presents these values as image-quality scores (resolution ratio, FSIM, LPIPS, uncertainty) of vEMDiffuse and the comparison methods on test volumes (n = 1000), and draws its comparisons from them. We found no statement that they were simulated.
- Every metric in a row is the same draw rescaled, so LPIPS (lower is better) and FSIM (higher is better) have rank correlation +0.998 to +1.000 within every group; in the Fig. 1c and 2c Source Data, which no generator reproduces, it is -0.615 to -0.910.

## Paper

Chixiang Lu, Kai Chen, Heng Qiu, Xiaojun Chen, Gu Chen, Xiaojuan Qi, Haibo Jiang. "Diffusion-based deep learning method for augmenting ultrastructural imaging and volume electron microscopy." *Nature Communications* 15, 4677 (2024). [doi:10.1038/s41467-024-49125-z](https://doi.org/10.1038/s41467-024-49125-z) · [Europe PMC](https://europepmc.org/article/PMC/PMC11144272)

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

The Source Data file (`41467_2024_49125_MOESM21_ESM.zip`) holds ten CSV files; `source_data/` has all ten as published. Three are reproduced:

| file | columns | rows | what the Supplementary Information caption says it shows |
|---|---|---|---|
| `supp15.csv` | RES, fsim, LPIPS, Method (Interpolation, SRUNet, vEMDiffuse) | 3 x 1,000 | Supplementary Fig. 15c: "The violin plots of three metrics (LPIPS, FSIM, and resolution ratio) show the quantitative performance assessment of vEMDiffuse-i [...] compared with ITK-cubic interpolation and 3D-SRU-Net (n=1000)" (mouse kidney) |
| `supp20.csv` | FSIM, Uncertainty (no group label) | 5 x 1,000 | Supplementary Fig. 20b-c: "The violin plots of FSIM metrics of five generated volumes (n=1000)", "The violin plots of uncertainty values of five generated volumes (n=1000)" (mouse liver, 48 to 96 nm axial resolution) |
| `supp23.csv` | LPIPS, FSIM, Resolution, Method (Interpolation, CARE, vEMDiffuse) | 3 x 1,000 | Supplementary Fig. 23c: the same metrics for vEMDiffuse-a "compared with ITK-cubic interpolation and CARE (n=1000)" (mouse kidney) |

Captions are quoted from the Supplementary Information PDF (`41467_2024_49125_MOESM1_ESM.pdf`). The Results rely on these panels:

- "Quantitative evaluation using resolution ratio, LPIPS, and FSIM metrics further elaborated that vEMDiffuse-i held an improved performance over 3D-SRU-Net and ITK-cubic interpolation, both in terms of image resolution and fidelity (Supplementary Fig. 15c)."
- "vEMDiffuse-i successfully generated fine structures of organelles with axial resolution up to 64 nm" with "uncertainty values below the uncertainty threshold (Supplementary Fig. 20b)"; at 96 nm, "increased uncertainty values above the uncertainty threshold (Supplementary Fig. 20b), and decreased FSIM metrics (Supplementary Fig. 20c)".
- "The quantitative evaluation using resolution ratio, LPIPS, and FSIM again elaborated the superior capabilities in generating isotropic volumes of vEMDiffuse-a (Supplementary Fig. 23c)."

The Results give the threshold: "identified an uncertainty value threshold, 0.12". The only simulation described for these experiments concerns the inputs (Methods, "vEMDiffuse-i inference dataset preparation"): "We manually removed some layers to simulate the anisotropic volumes." The Methods add: "All the plots were generated using Matplotlib and Seaborn libraries in Python."

## Finding

This Python program writes all three files (`generated_supp15.csv`, `generated_supp20.csv`, `generated_supp23.csv`). Apart from the published files' byte-order mark, Windows line endings and missing final newline, the output is identical to them, text for text.

```python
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
```

- **Distributions.** Every group is `np.random.normal(mean, sd, 1000)` with a round mean and SD. The means rank the methods as the paper describes: in `supp15.csv` fsim 0.93, 0.945, 0.97 (Interpolation, 3D-SRU-Net, vEMDiffuse), LPIPS 0.18, 0.12, 0.09. In `supp20.csv` FSIM falls (0.97 to 0.89) and uncertainty rises (0.05 to 0.13) over the five blocks.
- **Stream positions.** Each column restarts the seed-42 stream; group k (counting from 0) takes draws 1000k to 1000k + 999. Row i of every column of every file therefore comes from the same draw.
- **Shifts and caps.** 27,117 cells are the plain draw; 883 were changed by a rule of the form *add s to every value below (or above) t*, with round t and s. Two cells of the last FSIM block are capped at 0.98 and two of the last uncertainty block at 0.185. One `supp23.csv` LPIPS value needs a second rule (above 0.18, a further -0.01), fixed by that single cell.
- **What the paper says.** We found no statement in the article or the Supplementary Information captions that these scores were simulated, generated or illustrative.

The screen's kit ("Generator details" below) breaks these columns into 120 fragments with 20,653 cells, because it stops at every shifted cell (it found only 17 cells of the last FSIM block of `supp20.csv`, where 279 are shifted); the program above covers all 28,000. `python replay.py` regenerates every cell, compares it with `source_data/`, writes `compare.csv` and prints:

```
28000 of 28000 published cells in supp15.csv, supp20.csv and supp23.csv reproduced
```

## Published vs generated values

The first two rows and the last row of every group, built by `make_tables.py` from `compare.csv` ("generated" rounded to 9 decimals as printed; `compare.csv` holds all 28,000 cells with the unrounded value and the difference, at most 5.00e-10).

**supp15.csv**

<table>
<tr><th rowspan=2>row</th><th rowspan=2>group</th><th colspan=2>RES</th><th colspan=2>fsim</th><th colspan=2>LPIPS</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>1</td><td>Interpolation</td><td>0.989868566</td><td>0.989868566</td><td>0.937450712</td><td>0.937450712</td><td>0.194901425</td><td>0.194901425</td></tr>
<tr><td>2</td><td>Interpolation</td><td>0.964469428</td><td>0.964469428</td><td>0.927926035</td><td>0.927926035</td><td>0.175852071</td><td>0.175852071</td></tr>
<tr><td>1000</td><td>Interpolation</td><td>0.992903311</td><td>0.992903311</td><td>0.938588742</td><td>0.938588742</td><td>0.197177483</td><td>0.197177483</td></tr>
<tr><td>1001</td><td>SRUNet</td><td>1.006792265</td><td>1.006792265</td><td>0.957594199</td><td>0.957594199</td><td>0.140990332</td><td>0.140990332</td></tr>
<tr><td>1002</td><td>SRUNet</td><td>1.001095604</td><td>1.001095604</td><td>0.953321703</td><td>0.953321703</td><td>0.133869505</td><td>0.133869505</td></tr>
<tr><td>2000</td><td>SRUNet</td><td>0.981061168</td><td>0.981061168</td><td>0.938295876</td><td>0.938295876</td><td>0.10882646</td><td>0.10882646</td></tr>
<tr><td>2001</td><td>vEMDiffuse</td><td>1.016496435</td><td>1.016496435</td><td>0.963248217</td><td>0.963248217</td><td>0.076496435</td><td>0.076496435</td></tr>
<tr><td>2002</td><td>vEMDiffuse</td><td>1.027109627</td><td>1.027109627</td><td>0.968554813</td><td>0.968554813</td><td>0.087109627</td><td>0.087109627</td></tr>
<tr><td>3000</td><td>vEMDiffuse</td><td>1.026894819</td><td>1.026894819</td><td>0.96844741</td><td>0.96844741</td><td>0.086894819</td><td>0.086894819</td></tr>
</table>

**supp20.csv**

<table>
<tr><th rowspan=2>row</th><th rowspan=2>group</th><th colspan=2>FSIM</th><th colspan=2>Uncertainty</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>1</td><td>block 1</td><td>0.974967142</td><td>0.974967142</td><td>0.052980285</td><td>0.052980285</td></tr>
<tr><td>2</td><td>block 1</td><td>0.968617357</td><td>0.968617357</td><td>0.049170414</td><td>0.049170414</td></tr>
<tr><td>1000</td><td>block 1</td><td>0.975725828</td><td>0.975725828</td><td>0.053435497</td><td>0.053435497</td></tr>
<tr><td>1001</td><td>block 2</td><td>0.973993554</td><td>0.973993554</td><td>0.068396133</td><td>0.068396133</td></tr>
<tr><td>1002</td><td>block 2</td><td>0.969246337</td><td>0.969246337</td><td>0.065547802</td><td>0.065547802</td></tr>
<tr><td>2000</td><td>block 2</td><td>0.952550974</td><td>0.952550974</td><td>0.055530584</td><td>0.055530584</td></tr>
<tr><td>2001</td><td>block 3</td><td>0.919872326</td><td>0.919872326</td><td>0.097598574</td><td>0.097598574</td></tr>
<tr><td>2002</td><td>block 3</td><td>0.92783222</td><td>0.92783222</td><td>0.101843851</td><td>0.101843851</td></tr>
<tr><td>3000</td><td>block 3</td><td>0.927671114</td><td>0.927671114</td><td>0.101757928</td><td>0.101757928</td></tr>
<tr><td>3001</td><td>block 4</td><td>0.901843849</td><td>0.901843849</td><td>0.093921924</td><td>0.093921924</td></tr>
<tr><td>3002</td><td>block 4</td><td>0.9027923</td><td>0.9027923</td><td>0.10439615</td><td>0.10439615</td></tr>
<tr><td>4000</td><td>block 4</td><td>0.927212958</td><td>0.927212958</td><td>0.116606479</td><td>0.116606479</td></tr>
<tr><td>4001</td><td>block 5</td><td>0.895460256</td><td>0.895460256</td><td>0.112730128</td><td>0.112730128</td></tr>
<tr><td>4002</td><td>block 5</td><td>0.88875186</td><td>0.88875186</td><td>0.12937593</td><td>0.12937593</td></tr>
<tr><td>5000</td><td>block 5</td><td>0.896077376</td><td>0.896077376</td><td>0.113038688</td><td>0.113038688</td></tr>
</table>

**supp23.csv**

<table>
<tr><th rowspan=2>row</th><th rowspan=2>group</th><th colspan=2>LPIPS</th><th colspan=2>FSIM</th><th colspan=2>Resolution</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>1</td><td>Interpolation</td><td>0.194901425</td><td>0.194901425</td><td>0.937450712</td><td>0.937450712</td><td>0.989868566</td><td>0.989868566</td></tr>
<tr><td>2</td><td>Interpolation</td><td>0.175852071</td><td>0.175852071</td><td>0.927926035</td><td>0.927926035</td><td>0.964469428</td><td>0.964469428</td></tr>
<tr><td>1000</td><td>Interpolation</td><td>0.197177483</td><td>0.197177483</td><td>0.938588742</td><td>0.938588742</td><td>0.992903311</td><td>0.992903311</td></tr>
<tr><td>1001</td><td>CARE</td><td>0.155990332</td><td>0.155990332</td><td>0.956993554</td><td>0.956993554</td><td>1.014983886</td><td>1.014983886</td></tr>
<tr><td>1002</td><td>CARE</td><td>0.148869505</td><td>0.148869505</td><td>0.952246337</td><td>0.952246337</td><td>1.003115842</td><td>1.003115842</td></tr>
<tr><td>2000</td><td>CARE</td><td>0.12382646</td><td>0.12382646</td><td>0.935550974</td><td>0.935550974</td><td>0.961377434</td><td>0.961377434</td></tr>
<tr><td>2001</td><td>vEMDiffuse</td><td>0.090146078</td><td>0.090146078</td><td>0.954897861</td><td>0.954897861</td><td>0.989744652</td><td>0.989744652</td></tr>
<tr><td>2002</td><td>vEMDiffuse</td><td>0.101820589</td><td>0.101820589</td><td>0.961265776</td><td>0.961265776</td><td>1.00566444</td><td>1.00566444</td></tr>
<tr><td>3000</td><td>vEMDiffuse</td><td>0.101584301</td><td>0.101584301</td><td>0.961136891</td><td>0.961136891</td><td>1.005342229</td><td>1.005342229</td></tr>
</table>

## Supporting observations

From `python checks.py`:

1. **Group sizes** are 1,000 rows, matching "n=1000" in the captions. Group means lie near the round means (largest gap 0.006, last FSIM block of `supp20.csv`); the shifts pull SDs below the round SDs (RES, Interpolation: 0.0344 against 0.04).
2. **Shared Interpolation group.** 3,000 of 3,000 Interpolation cells are identical in `supp15.csv` (vEMDiffuse-i experiment) and `supp23.csv` (vEMDiffuse-a experiment); the two vEMDiffuse groups share none (0 of 3,000).
3. **Metrics move together.** Within every group, LPIPS and FSIM have rank correlation +0.998 to +1.000, FSIM and resolution ratio +0.988 to +0.999, and in `supp20.csv` FSIM and uncertainty +0.901 to +1.000 (the highest-FSIM images have the highest uncertainty). In the Fig. 1c and 2c Source Data, LPIPS and FSIM correlate at -0.615 to -0.910.
4. **Files and figures move together.** Row i of `supp15.csv` fsim (Interpolation, kidney) and row i of `supp20.csv` FSIM block 1 (liver, 48 nm) have rank correlation +1.000; `supp15.csv` LPIPS (SRUNet) and `supp20.csv` Uncertainty block 2 +1.000.
5. **Ceilings.** The last FSIM block of `supp20.csv` peaks at exactly 0.98 (2 cells) and the last uncertainty block at exactly 0.185 (2 cells).
6. **Threshold.** Uncertainty means per block are 0.0501, 0.0604, 0.1030, 0.1128 and 0.1290; cells above 0.12: 0, 0, 12, 240 and 683 of 1,000. In caption order (48 to 96 nm) the medians are below 0.12 up to the fourth block and above it in the fifth, as the text describes for 64 and 96 nm.

## The other Source Data files

`figure1c.csv` (Fig. 1c, 4 x 960 rows; the caption says "n = 960"), `figure2c.csv` (Fig. 2c, 4 x 765), `supp3.csv` (Supplementary Fig. 3, 6 x 960) and `supp4.csv` (PSNR, 11 x 960) are not reproduced. `rngdetect screen` found nothing in any of them, whole columns (`screen/*.screen.txt`) or one method and metric at a time (53 columns, `screen/by_group/`). The line-profile and Fourier-ring files (`figure1b_1.csv`, `figure1b_2.csv`, `figure2d.csv`) were not screened.

## Not explained

- No cell of the three files is left unexplained. The cut-offs are not fully determined: each is the roundest number separating shifted from unshifted cells, and any value in a small interval gives the same files.
- `supp20.csv` has no column naming its five groups. The assignment to 48, 56, 64, 72 and 96 nm follows the caption's order and is not stated in the file.
- Why the scores equal generated values cannot be told from the files.

## Open checks

- Whether the violin plots printed in Supplementary Figs. 15c, 20b-c and 23c are drawn from these files (the Supplementary Information figures are raster images; we did not compare shapes).
- Whether the published code repository (`https://github.com/Luchixiang/EMDiffuse`) or the Zenodo record named in Data availability contains per-image scores for the vEM experiments. We did not download them.
- Whether an earlier version (a preprint) of the paper carries the same Source Data. We did not search for one.
- The Peer Review File (`41467_2024_49125_MOESM2_ESM.pdf`) was not read.

## Status

- Found with `rngdetect` version 0.3.0 (PMC Open Access supplementary-spreadsheet screen, 2026-12-12).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Opus 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | , column 'fsim' | `np.random.seed(42)`, then `np.random.normal(0.945, 0.009, 2000)` | — | 1000–1999 | 1000 of 1000 |
| F1B2 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.12, 0.015, 2000)` | — | 1000–1999 | 1000 of 1000 |
| F1B3 | , column 'fsim' | `np.random.seed(42)`, then `np.random.normal(0.97, 0.01, 2895)` | — | 2306–2894 | 589 of 589 |
| F1B4 | , column 'fsim' | `np.random.seed(42)`, then `np.random.normal(0.97, 0.01, 2305)` | — | 2025–2304 | 280 of 280 |
| F1B5 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.09, 0.02, 2305)` | — | 2036–2304 | 269 of 269 |
| F1B6 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.09, 0.02, 2801)` | — | 2575–2800 | 226 of 226 |
| F1B7 | , column 'fsim' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 933)` | — | 709–932 | 224 of 224 |
| F1B8 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.18, 0.03, 478)` | — | 263–477 | 215 of 215 |
| F1B9 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.09, 0.02, 2506)` | — | 2306–2505 | 200 of 200 |
| F1B10 | , column 'fsim' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 382)` | — | 237–381 | 144 of 144 |
| F1B11 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.18, 0.03, 614)` | — | 479–613 | 135 of 135 |
| F1B12 | , column 'fsim' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 209)` | — | 75–208 | 134 of 134 |
| F1B13 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.18, 0.03, 1000)` | — | 881–999 | 119 of 119 |
| F1B14 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.18, 0.03, 113)` | — | 0–112 | 113 of 113 |
| F1B15 | , column 'fsim' | `np.random.seed(42)`, then `np.random.normal(0.97, 0.01, 3000)` | — | 2896–2999 | 104 of 104 |
| F1B16 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.09, 0.02, 3000)` | — | 2896–2999 | 104 of 104 |
| F1B17 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.18, 0.03, 755)` | — | 655–754 | 100 of 100 |
| F1B18 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.09, 0.02, 2895)` | — | 2802–2894 | 93 of 93 |
| F1B19 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.18, 0.03, 847)` | — | 763–846 | 84 of 84 |
| F1B20 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.18, 0.03, 262)` | — | 180–261 | 81 of 81 |
| F1B21 | , column 'RES' | `np.random.seed(42)`, then `np.random.normal(0.99, 0.012, 1252)` | — | 1177–1251 | 75 of 75 |
| F1B22 | , column 'fsim' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 74)` | — | 0–73 | 74 of 74 |
| F1B23 | , column 'fsim' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 544)` | — | 472–543 | 72 of 72 |
| F1B24 | , column 'fsim' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 646)` | — | 576–645 | 70 of 70 |
| F1B25 | , column 'RES' | `np.random.seed(42)`, then `np.random.normal(0.99, 0.012, 1425)` | — | 1356–1424 | 69 of 69 |
| F1B26 | , column 'RES' | `np.random.seed(42)`, then `np.random.normal(0.99, 0.012, 1662)` | — | 1595–1661 | 67 of 67 |
| F1B27 | , column 'RES' | `np.random.seed(42)`, then `np.random.normal(1.03, 0.02, 2675)` | — | 2608–2674 | 67 of 67 |
| F1B28 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.18, 0.03, 179)` | — | 114–178 | 65 of 65 |
| F1B29 | , column 'RES' | `np.random.seed(42)`, then `np.random.normal(0.97, 0.04, 822)` | — | 763–821 | 59 of 59 |
| F1B30 | , column 'RES' | `np.random.seed(42)`, then `np.random.normal(0.97, 0.04, 179)` | — | 126–178 | 53 of 53 |
| F1B31 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.09, 0.02, 2574)` | — | 2522–2573 | 52 of 52 |
| F1B32 | , column 'RES' | `np.random.seed(42)`, then `np.random.normal(0.97, 0.04, 374)` | — | 324–373 | 50 of 50 |
| F1B33 | , column 'RES' | `np.random.seed(42)`, then `np.random.normal(0.99, 0.012, 1151)` | — | 1102–1150 | 49 of 49 |
| F1B34 | , column 'RES' | `np.random.seed(42)`, then `np.random.normal(0.99, 0.012, 1712)` | — | 1663–1711 | 49 of 49 |
| F1B35 | , column 'RES' | `np.random.seed(42)`, then `np.random.normal(1.03, 0.02, 2489)` | — | 2440–2488 | 49 of 49 |
| F1B36 | , column 'fsim' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 431)` | — | 383–430 | 48 of 48 |
| F1B37 | , column 'RES' | `np.random.seed(42)`, then `np.random.normal(0.97, 0.04, 525)` | — | 479–524 | 46 of 46 |
| F1B38 | , column 'fsim' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 977)` | — | 934–976 | 43 of 43 |
| F1B39 | , column 'RES' | `np.random.seed(42)`, then `np.random.normal(0.97, 0.04, 975)` | — | 934–974 | 41 of 41 |
| F1B40 | , column 'RES' | `np.random.seed(42)`, then `np.random.normal(1.03, 0.02, 2595)` | — | 2557–2594 | 38 of 38 |
| F2B1 | , column 'Uncertainty' | `np.random.seed(42)`, then `np.random.normal(0.05, 0.006, 1000)` | — | 0–999 | 1000 of 1000 |
| F2B2 | , column 'Uncertainty' | `np.random.seed(42)`, then `np.random.normal(0.06, 0.006, 2000)` | — | 1000–1999 | 1000 of 1000 |
| F2B3 | , column 'Uncertainty' | `np.random.seed(42)`, then `np.random.normal(0.103, 0.008, 3000)` | — | 2000–2999 | 1000 of 1000 |
| F2B4 | , column 'Uncertainty' | `np.random.seed(42)`, then `np.random.normal(0.113, 0.01, 4000)` | — | 3000–3999 | 1000 of 1000 |
| F2B5 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.96, 0.01, 2000)` | — | 1000–1999 | 1000 of 1000 |
| F2B6 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 2884)` | — | 2025–2883 | 859 of 859 |
| F2B7 | , column 'Uncertainty' | `np.random.seed(42)`, then `np.random.normal(0.13, 0.02, 4784)` | — | 4048–4783 | 736 of 736 |
| F2B8 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.97, 0.01, 1000)` | — | 479–999 | 521 of 521 |
| F2B9 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.97, 0.01, 478)` | — | 210–477 | 268 of 268 |
| F2B10 | , column 'Uncertainty' | `np.random.seed(42)`, then `np.random.normal(0.13, 0.02, 5000)` | — | 4785–4999 | 213 of 213 |
| F2B11 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.97, 0.01, 209)` | — | 0–208 | 209 of 209 |
| F2B12 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 2947)` | — | 2885–2946 | 62 of 62 |
| F2B13 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3878)` | — | 3816–3877 | 62 of 62 |
| F2B14 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3622)` | — | 3563–3621 | 59 of 59 |
| F2B15 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3713)` | — | 3658–3712 | 55 of 55 |
| F2B16 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 3000)` | — | 2948–2999 | 52 of 52 |
| F2B17 | , column 'Uncertainty' | `np.random.seed(42)`, then `np.random.normal(0.13, 0.02, 4047)` | — | 4000–4046 | 47 of 47 |
| F2B18 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3282)` | — | 3250–3281 | 32 of 32 |
| F2B19 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3322)` | — | 3292–3321 | 30 of 30 |
| F2B20 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3454)` | — | 3425–3453 | 29 of 29 |
| F2B21 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3923)` | — | 3894–3922 | 29 of 29 |
| F2B22 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3194)` | — | 3166–3193 | 28 of 28 |
| F2B23 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3657)` | — | 3629–3656 | 28 of 28 |
| F2B24 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3357)` | — | 3332–3356 | 25 of 25 |
| F2B25 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 2024)` | — | 2000–2023 | 24 of 24 |
| F2B26 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3513)` | — | 3490–3512 | 23 of 23 |
| F2B27 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3967)` | — | 3944–3966 | 23 of 23 |
| F2B28 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3477)` | — | 3455–3476 | 22 of 22 |
| F2B29 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3551)` | — | 3529–3550 | 22 of 22 |
| F2B30 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3801)` | — | 3779–3800 | 22 of 22 |
| F2B31 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3943)` | — | 3924–3942 | 19 of 19 |
| F2B32 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3064)` | — | 3046–3063 | 18 of 18 |
| F2B33 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3109)` | — | 3091–3108 | 18 of 18 |
| F2B34 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3216)` | — | 3198–3215 | 18 of 18 |
| F2B35 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3424)` | — | 3406–3423 | 18 of 18 |
| F2B36 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3774)` | — | 3756–3773 | 18 of 18 |
| F2B37 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3082)` | — | 3065–3081 | 17 of 17 |
| F2B38 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3985)` | — | 3968–3984 | 17 of 17 |
| F2B39 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.89, 0.04, 4163)` | — | 4146–4162 | 17 of 17 |
| F2B40 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.92, 0.02, 3126)` | — | 3110–3125 | 16 of 16 |
| F3B1 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.135, 0.015, 2000)` | — | 1000–1999 | 1000 of 1000 |
| F3B2 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.943, 0.01, 2000)` | — | 1000–1999 | 1000 of 1000 |
| F3B3 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.963, 0.012, 2895)` | — | 2306–2894 | 589 of 589 |
| F3B4 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.963, 0.012, 2305)` | — | 2000–2304 | 305 of 305 |
| F3B5 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 933)` | — | 709–932 | 224 of 224 |
| F3B6 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.18, 0.03, 478)` | — | 263–477 | 215 of 215 |
| F3B7 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 382)` | — | 237–381 | 144 of 144 |
| F3B8 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.18, 0.03, 614)` | — | 479–613 | 135 of 135 |
| F3B9 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 209)` | — | 75–208 | 134 of 134 |
| F3B10 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.18, 0.03, 1000)` | — | 881–999 | 119 of 119 |
| F3B11 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.18, 0.03, 113)` | — | 0–112 | 113 of 113 |
| F3B12 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.963, 0.012, 3000)` | — | 2896–2999 | 104 of 104 |
| F3B13 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.18, 0.03, 755)` | — | 655–754 | 100 of 100 |
| F3B14 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.18, 0.03, 847)` | — | 763–846 | 84 of 84 |
| F3B15 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.18, 0.03, 262)` | — | 180–261 | 81 of 81 |
| F3B16 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.105, 0.022, 2404)` | — | 2324–2403 | 80 of 80 |
| F3B17 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 74)` | — | 0–73 | 74 of 74 |
| F3B18 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 544)` | — | 472–543 | 72 of 72 |
| F3B19 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 646)` | — | 576–645 | 70 of 70 |
| F3B20 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.105, 0.022, 2105)` | — | 2036–2104 | 69 of 69 |
| F3B21 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.18, 0.03, 179)` | — | 114–178 | 65 of 65 |
| F3B22 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.105, 0.022, 2702)` | — | 2641–2701 | 61 of 61 |
| F3B23 | , column 'Resolution' | `np.random.seed(42)`, then `np.random.normal(0.97, 0.04, 822)` | — | 763–821 | 59 of 59 |
| F3B24 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.105, 0.022, 2895)` | — | 2839–2894 | 56 of 56 |
| F3B25 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.105, 0.022, 2634)` | — | 2580–2633 | 54 of 54 |
| F3B26 | , column 'Resolution' | `np.random.seed(42)`, then `np.random.normal(0.97, 0.04, 179)` | — | 126–178 | 53 of 53 |
| F3B27 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.105, 0.022, 2801)` | — | 2751–2800 | 50 of 50 |
| F3B28 | , column 'Resolution' | `np.random.seed(42)`, then `np.random.normal(0.97, 0.04, 374)` | — | 324–373 | 50 of 50 |
| F3B29 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 431)` | — | 383–430 | 48 of 48 |
| F3B30 | , column 'Resolution' | `np.random.seed(42)`, then `np.random.normal(0.97, 0.04, 525)` | — | 479–524 | 46 of 46 |
| F3B31 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.105, 0.022, 2290)` | — | 2245–2289 | 45 of 45 |
| F3B32 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 977)` | — | 934–976 | 43 of 43 |
| F3B33 | , column 'Resolution' | `np.random.seed(42)`, then `np.random.normal(0.97, 0.04, 975)` | — | 934–974 | 41 of 41 |
| F3B34 | , column 'Resolution' | `np.random.seed(42)`, then `np.random.normal(0.98, 0.025, 1662)` | — | 1622–1661 | 40 of 40 |
| F3B35 | , column 'LPIPS' | `np.random.seed(42)`, then `np.random.normal(0.105, 0.022, 2955)` | — | 2916–2954 | 39 of 39 |
| F3B36 | , column 'Resolution' | `np.random.seed(42)`, then `np.random.normal(1.01, 0.03, 2647)` | — | 2608–2646 | 39 of 39 |
| F3B37 | , column 'Resolution' | `np.random.seed(42)`, then `np.random.normal(0.97, 0.04, 323)` | — | 286–322 | 37 of 37 |
| F3B38 | , column 'Resolution' | `np.random.seed(42)`, then `np.random.normal(0.97, 0.04, 420)` | — | 383–419 | 37 of 37 |
| F3B39 | , column 'FSIM' | `np.random.seed(42)`, then `np.random.normal(0.93, 0.015, 708)` | — | 672–707 | 36 of 36 |
| F3B40 | , column 'Resolution' | `np.random.seed(42)`, then `np.random.normal(0.97, 0.04, 708)` | — | 672–707 | 36 of 36 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `source_data/` | the ten CSV files of the article's Source Data zip, as published (CC BY 4.0) |
| `generate.py` | the generating program shown above; writes `generated_supp15.csv`, `generated_supp20.csv`, `generated_supp23.csv` |
| `replay.py` | regenerates every cell of the three files, compares, writes `compare.csv`, exits non-zero on any mismatch |
| `compare.csv` | one row per cell: file, line, row, group, column, published, generated (unrounded), diff |
| `checks.py` | group statistics, shared rows, rank correlations, ceilings, threshold counts |
| `make_tables.py` | builds the published-vs-generated tables above from `compare.csv` |
| `screen/` | `rngdetect screen` output for the four Source Data files that do not reproduce, and the inputs screened |
| `requirements.txt` | `numpy` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python generate.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Acknowledgements). "This work was supported by the Research Grants Council of Hong Kong (17102722, 17202422, 27209621) and the Australian Research Council (LP190100433). The work was conducted in the JC STEM Lab of Molecular Imaging, funded by The Hong Kong Jockey Club Charities Trust."
