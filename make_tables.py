"""Prints the README's published-vs-generated tables (HTML) from compare.csv.
Run python replay.py first. Shows the first two rows and the last row of every
group of each file; compare.csv has all 28,000 cells."""
import csv
from collections import OrderedDict

cells = OrderedDict()
cols = OrderedDict()
with open("compare.csv", newline="") as fh:
    for r in csv.DictReader(fh):
        key = (r["file"], int(r["data_row"]))
        cells.setdefault(key, {"group": r["group"]})[r["column"]] = (r["published"], r["generated"])
        cols.setdefault(r["file"], [])
        if r["column"] not in cols[r["file"]]:
            cols[r["file"]].append(r["column"])

for name, columns in cols.items():
    rows = sorted(k[1] for k in cells if k[0] == name)
    show = []
    for start in range(1, len(rows) + 1, 1000):
        show += [start, start + 1, start + 999]
    head1 = "<th rowspan=2>row</th><th rowspan=2>group</th>" + "".join(
        f"<th colspan=2>{c}</th>" for c in columns)
    head2 = "".join("<th>published</th><th>generated</th>" for _ in columns)
    print(f"**{name}**\n")
    print("<table>")
    print(f"<tr>{head1}</tr>")
    print(f"<tr>{head2}</tr>")
    for i in show:
        c = cells[(name, i)]
        tds = "".join(f"<td>{c[col][0]}</td><td>{round(float(c[col][1]), 9)!r}</td>" for col in columns)
        print(f"<tr><td>{i}</td><td>{c['group']}</td>{tds}</tr>")
    print("</table>\n")
