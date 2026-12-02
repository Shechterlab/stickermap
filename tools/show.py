#!/usr/bin/env python3
"""Print selected columns of a TSV as an aligned table: show.py FILE [col,col,...] [N rows]"""
import csv
import sys

rows = list(csv.DictReader(open(sys.argv[1]), delimiter="\t"))
cols = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] else list(rows[0]) if rows else []
rows = rows[:int(sys.argv[3])] if len(sys.argv) > 3 else rows
width = {c: max(len(c), *(len(r[c]) for r in rows)) if rows else len(c) for c in cols}
for r in [dict(zip(cols, cols))] + rows:
    print("  ".join(r[c].ljust(width[c]) for c in cols))
