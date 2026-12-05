"""Draft auto-figures from a screen's output tables.

Reads the TSVs stages 1-3 and the benchmark write and emits inline SVG, both as
standalone ``.svg`` files and wrapped in one self-contained ``report.html`` (no
JavaScript, no server, no third-party fonts). Nothing here recomputes a score;
it only draws what ``score``/``bench-score`` already wrote, so a figure never
says more than the table behind it.

Colour follows the repository data-viz guidance: a validated colour-blind-safe
categorical set, one-hue sequential ramp for magnitude (interface score), and a
blue<->red diverging pair for a PTM-dependent change (delta_mod), each defined as
a CSS variable so light and dark themes swap in one place.
"""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path

from .common import run_dir, workdir

# --- palette (dataviz reference instance; light / dark pairs) ----------------
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # 100..700
DIV_LOSS, DIV_GAIN, DIV_MID = "#257de0", "#ec4647", "#efefef"  # blue <-> red, gray midpoint


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader((ln for ln in fh if not ln.startswith("#")), delimiter="\t"))


def _f(row: dict, key: str, default=0.0) -> float:
    try:
        return float(row.get(key, "") or default)
    except ValueError:
        return default


def esc(s) -> str:
    return html.escape(str(s))


def _seq_color(frac: float) -> str:
    """Pick a sequential step for a 0-1 magnitude (clamped)."""
    frac = max(0.0, min(1.0, frac))
    return SEQ[round(frac * (len(SEQ) - 1))]


# --- small SVG builders (strings; no dependency) -----------------------------
def _svg(w: int, h: int, body: str, title: str) -> str:
    # natural width with max-width:100% so narrow figures don't upscale (which
    # would balloon their text); wide ones shrink to fit a phone.
    return (f'<svg viewBox="0 0 {w} {h}" width="{w}" style="max-width:100%;height:auto" '
            f'role="img" aria-label="{esc(title)}" '
            f'font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif" font-size="12">'
            f'<title>{esc(title)}</title>{body}</svg>')


def _txt(x, y, s, anchor="start", fill="var(--text-primary)", size=12, weight="normal") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{fill}" '
            f'font-size="{size}" font-weight="{weight}">{esc(s)}</text>')


def _rect(x, y, w, h, fill, rx=2, attrs="", tip="") -> str:
    head = (f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(0, w):.1f}" height="{max(0, h):.1f}" '
            f'rx="{rx}" fill="{fill}" {attrs}')
    return f'{head}><title>{esc(tip)}</title></rect>' if tip else f'{head}/>'


def _tip(label: str) -> str:
    return f"<title>{esc(label)}</title>"


# ---------------------------------------------------------------- figure: funnel
def fig_funnel(cfg: dict) -> str | None:
    stages = []
    for s in (1, 2, 3):
        rows = _read(run_dir(cfg, f"stage{s}") / "scores.tsv")
        if not rows:
            continue
        hits = sum(r.get("hit") == "True" for r in rows)
        stages.append((f"stage {s}", len(rows), hits))
    if not stages:
        return None
    W, rowh, pad, left = 680, 34, 16, 90
    maxn = max(n for _, n, _ in stages) or 1
    barw = W - left - 120
    body, y = [], pad + 8
    body.append(_txt(left, y - 14, "jobs scored (faint) and hits (solid)", fill="var(--text-secondary)"))
    for name, n, hits in stages:
        bw = barw * n / maxn
        hw = barw * hits / maxn
        body.append(_txt(left - 10, y + rowh * 0.4 + 4, name, anchor="end", weight="600"))
        body.append(_rect(left, y, bw, rowh * 0.8, "var(--track)", tip=f"{n} jobs scored"))
        body.append(_rect(left, y, hw, rowh * 0.8, SEQ[3], tip=f"{hits} hits"))
        body.append(_txt(left + bw + 8, y + rowh * 0.4 + 4, f"{hits} / {n}", fill="var(--text-secondary)"))
        y += rowh
    return _svg(W, y + pad, "".join(body), "Screen funnel: hits per stage")


# ------------------------------------------------------- figure: interaction map
def fig_interactions(cfg: dict) -> str | None:
    rows = _read(run_dir(cfg, "stage1") / "scores.tsv")
    if not rows:
        return None
    metric = cfg["stage1"]["metric"]
    thr = float(cfg["stage1"]["threshold"])
    names = sorted({r["a"] for r in rows} | {r["b"] for r in rows})
    best: dict[tuple, float] = {}
    for r in rows:
        k = tuple(sorted((r["a"], r["b"])))
        best[k] = max(best.get(k, 0.0), _f(r, metric))
    if len(names) > 16:  # keep a draft legible
        keep = sorted(names, key=lambda n: -max((best.get(tuple(sorted((n, m))), 0) for m in names), default=0))[:16]
        names = sorted(keep)
    cell, left, top = 30, 150, 150
    W = left + cell * len(names) + 30
    H = top + cell * len(names) + 30
    body = [_txt(left, top - 118, f"Best {metric} per pair (stage 1); ring = hit (>= {thr:g})",
                 fill="var(--text-secondary)")]
    for i, n in enumerate(names):  # column labels (rotated) and row labels
        x = left + cell * i + cell / 2
        body.append(f'<text x="{x:.1f}" y="{top - 8}" transform="rotate(-45 {x:.1f} {top - 8})" '
                    f'font-size="11" fill="var(--text-primary)">{esc(n)}</text>')
        body.append(_txt(left - 8, top + cell * i + cell * 0.62, n, anchor="end", size=11))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i == j:
                continue
            v = best.get(tuple(sorted((a, b))), 0.0)
            x, y = left + cell * j, top + cell * i
            ring = f'stroke="var(--text-primary)" stroke-width="2"' if v >= thr and thr > 0 else ""
            body.append(_rect(x + 1, y + 1, cell - 2, cell - 2, _seq_color(v), rx=3,
                              attrs=ring, tip=f"{a} x {b}: {metric} {v:.3f}"))
    return _svg(W, H, "".join(body), "Interaction map (stage 1)")


# ------------------------------------------------------------- figure: stickermap
def fig_sticker(cfg: dict, entity: str, ents: dict) -> str | None:
    rows = [r for r in _read(run_dir(cfg, "stage2") / "scores.tsv")
            if r["a"] == entity and r.get("kind") == "tile"]
    ent = ents.get(entity)
    if not rows or not ent:
        return None
    metric = cfg["stage2"]["metric"]
    thr = float(cfg["stage2"]["threshold"])
    L = len(ent["sequence"])
    partners = sorted({r["b"] for r in rows})
    left, top, lane, W = 120, 96, 30, 820
    plot = W - left - 30
    xs = lambda p: left + plot * (p - 1) / max(1, L - 1)  # residue -> x  # noqa: E731
    H = top + lane * len(partners) + 70
    body = [_txt(left, 28, f"{entity}: where each partner binds along the sequence",
                 weight="700", size=14),
            _txt(left, 46, f"tile colour = {metric} (darker = stronger); outline = hit (>= {thr:g}); "
                 "pins = PTM sites", fill="var(--text-secondary)")]
    # backbone: domains (solid) and IDRs (light), with a residue axis
    axis_y = top - 18
    body.append(_rect(left, axis_y, plot, 6, "var(--track)", rx=3))
    for s, e in ent.get("idrs", []):
        body.append(_rect(xs(s), axis_y, xs(e) - xs(s), 6, "var(--idr)", rx=3, tip=f"IDR {s}-{e}"))
    for d in ent.get("domains", []):
        body.append(_rect(xs(d["start"]), axis_y - 3, xs(d["end"]) - xs(d["start"]), 12,
                          "var(--text-secondary)", rx=3, tip=f"domain {d['start']}-{d['end']}"))
    for p in ent.get("ptms", []):  # PTM pins above the axis
        x = xs(p["pos"])
        label = f"{p['ccd']} @ {p['pos']}"
        body.append(f'<line x1="{x:.1f}" y1="{axis_y - 10}" x2="{x:.1f}" y2="{axis_y - 2}" '
                    f'stroke="{DIV_GAIN}" stroke-width="2"/>')
        body.append(f'<circle cx="{x:.1f}" cy="{axis_y - 12}" r="3" fill="{DIV_GAIN}">'
                    f'{_tip(label)}</circle>')
    # one lane per partner, tiles positioned by residue and coloured by score
    vmax = max((_f(r, metric) for r in rows), default=0.0) or 1.0
    for i, part in enumerate(partners):
        y = top + lane * i
        body.append(_txt(left - 10, y + lane * 0.6, part, anchor="end", size=11, weight="600"))
        for r in rows:
            if r["b"] != part or r.get("state") == "mod":
                continue
            s, e = int(r["tile_start"]), int(r["tile_end"])
            v = _f(r, metric)
            x0, x1 = xs(s), xs(e)
            out = f'stroke="var(--text-primary)" stroke-width="1.5"' if v >= thr and thr > 0 else ""
            body.append(_rect(x0, y + 4, x1 - x0, lane - 10, _seq_color(v / vmax), rx=3,
                              attrs=out, tip=f"{entity} {s}-{e} x {part}: {metric} {v:.3f}"))
    # residue ticks
    for p in range(0, L + 1, max(20, (L // 6 // 20) * 20 or 20)):
        if p == 0:
            p = 1
        body.append(_txt(xs(p), H - 40, str(p), anchor="middle", size=10, fill="var(--text-secondary)"))
    return _svg(W, H, "".join(body), f"Sticker map: {entity}")


# ------------------------------------------------------------- figure: PTM switch
def fig_switch(cfg: dict, ents: dict) -> str | None:
    """A dumbbell per modified tile: unmodified score (hollow) -> modified score
    (filled), the gap is delta_mod. Reads correctly even when the two coincide."""
    rows = _read(run_dir(cfg, "stage2") / "scores.tsv")
    metric = cfg["stage2"]["metric"]
    by = {(r["a"], r["tile_start"], r["tile_end"], r["b"], r.get("state")): r for r in rows}
    items = []
    for r in rows:
        if r.get("state") != "mod" or (r.get("delta_mod") or "") in ("", None):
            continue
        twin = by.get((r["a"], r["tile_start"], r["tile_end"], r["b"], "unmod"))
        if not twin:
            continue
        items.append((f'{r["a"]} {r["tile_start"]}-{r["tile_end"]} x {r["b"]}',
                      _f(twin, metric), _f(r, metric), _f(r, "delta_mod")))
    if not items:
        return None
    items.sort(key=lambda t: t[3])
    left, top, rowh, W = 300, 92, 26, 720
    plot = W - left - 70
    vmax = max([v for _, u, v, _ in items] + [v for _, u, v, _ in items] + [0.3]) or 1.0
    xs = lambda v: left + plot * max(0.0, min(1.0, v / vmax))  # noqa: E731
    H = top + rowh * len(items) + 44
    body = [_txt(24, 28, f"PTM-dependent change: unmodified -> modified {metric}", weight="700", size=14),
            _txt(24, 46, "hollow = unmodified, filled = modified; gap = delta_mod "
                 "(red strengthens, blue weakens). Each is a hypothesis to test.",
                 fill="var(--text-secondary)"),
            _rect(left, top - 14, plot, 1, "var(--track)", rx=0)]
    for p in (0.0, 0.5, 1.0):  # axis ticks in metric units
        body.append(_txt(xs(vmax * p), top - 18, f"{vmax * p:.2f}", anchor="middle", size=9,
                         fill="var(--text-secondary)"))
    for i, (label, u, v, d) in enumerate(items):
        y = top + rowh * i + rowh * 0.5
        col = DIV_GAIN if d > 0 else (DIV_LOSS if d < 0 else "var(--text-secondary)")
        body.append(_txt(left - 12, y + 4, label, anchor="end", size=10))
        body.append(f'<line x1="{xs(u):.1f}" y1="{y:.1f}" x2="{xs(v):.1f}" y2="{y:.1f}" '
                    f'stroke="{col}" stroke-width="2"/>')
        body.append(f'<circle cx="{xs(u):.1f}" cy="{y:.1f}" r="5" fill="var(--surface-1)" '
                    f'stroke="var(--text-secondary)" stroke-width="2"><title>unmodified {metric} {u:.3f}</title></circle>')
        body.append(f'<circle cx="{xs(v):.1f}" cy="{y:.1f}" r="5" fill="{col}">'
                    f'<title>modified {metric} {v:.3f} (delta_mod {d:+.3f})</title></circle>')
        body.append(_txt(xs(max(u, v)) + 10, y + 4, f"{d:+.3f}", size=10, fill="var(--text-secondary)"))
    return _svg(W, H, "".join(body), "PTM-dependent change (dumbbell)")


# ------------------------------------------------------------ figure: benchmark
def _curve(points, left, top, w, h, color, xkey, ykey) -> str:
    pts = " ".join(f"{left + w * p[xkey]:.1f},{top + h - h * p[ykey]:.1f}" for p in points)
    return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>'


def fig_benchmark(cfg: dict) -> str | None:
    curves = _read(run_dir(cfg, "benchmark") / "curves.tsv")
    summary = _read(run_dir(cfg, "benchmark") / "summary.tsv")
    if not curves:
        return None
    metrics = sorted({r["metric"] for r in curves})
    cmap = {m: CAT[i % len(CAT)] for i, m in enumerate(metrics)}
    pw, ph, gap, left, top = 230, 230, 70, 56, 70
    legend_w = left + 170 * len(metrics)
    W, H = max(left + pw * 2 + gap + 40, legend_w + 20), top + ph + 90
    body = [_txt(24, 28, "Benchmark: how well each metric separates positives from decoys",
                 weight="700", size=14)]

    def panel(x0, title, xlab, xk, yk):
        b = [_txt(x0, top - 14, title, weight="600"),
             _rect(x0, top, pw, ph, "var(--surface-2)", rx=4),
             f'<line x1="{x0}" y1="{top}" x2="{x0}" y2="{top + ph}" stroke="var(--text-secondary)" stroke-width="1"/>',
             f'<line x1="{x0}" y1="{top + ph}" x2="{x0 + pw}" y2="{top + ph}" stroke="var(--text-secondary)" stroke-width="1"/>',
             _txt(x0 + pw / 2, top + ph + 24, xlab, anchor="middle", size=10, fill="var(--text-secondary)")]
        if xk == "fpr":  # chance diagonal for ROC
            b.append(f'<line x1="{x0}" y1="{top + ph}" x2="{x0 + pw}" y2="{top}" '
                     f'stroke="var(--track)" stroke-width="1.5" stroke-dasharray="4 4"/>')
        for m in metrics:
            pts = sorted(({"x": _f(r, xk), "y": _f(r, yk)} for r in curves if r["metric"] == m),
                         key=lambda p: p["x"])
            if pts:
                b.append(_curve(pts, x0, top, pw, ph, cmap[m], "x", "y"))
        return "".join(b)

    body.append(panel(left, "ROC", "false-positive rate", "fpr", "recall"))
    body.append(panel(left + pw + gap, "Precision-recall", "recall", "recall", "precision"))
    # legend + AUROC readout
    ly = top + ph + 46
    auroc = {r["metric"]: r.get("auroc", "-") for r in summary}
    for i, m in enumerate(metrics):
        x = left + i * 170
        body.append(_rect(x, ly - 9, 12, 12, cmap[m], rx=2))
        body.append(_txt(x + 18, ly + 1, f"{m}  AUROC {auroc.get(m, '-')}", size=11))
    return _svg(W, max(H, ly + 20), "".join(body), "Benchmark ROC / PR")


# ----------------------------------------------------------------- HTML wrapper
_CSS = """
:root{color-scheme:light;--bg:#fbfbfa;--surface-1:#fff;--surface-2:#f4f6f8;
--text-primary:#191919;--text-secondary:#666;--track:#e6e6e6;--idr:#cce3fd;--border:#e2e2e2}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme=light])){
--bg:#141414;--surface-1:#1d1d1d;--surface-2:#242424;--text-primary:#efefef;
--text-secondary:#9c9c9c;--track:#333;--idr:#1b3a5c;--border:#2c2c2c}}
:root[data-theme=dark]{--bg:#141414;--surface-1:#1d1d1d;--surface-2:#242424;
--text-primary:#efefef;--text-secondary:#9c9c9c;--track:#333;--idr:#1b3a5c;--border:#2c2c2c}
body{margin:0;background:var(--bg);color:var(--text-primary);
font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;line-height:1.5}
.wrap{max-width:900px;margin:0 auto;padding:24px 16px 80px}
h1{font-size:22px;margin:0 0 4px}.sub{color:var(--text-secondary);margin:0 0 24px;font-size:13px}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;
padding:16px 18px;margin:18px 0}
.card h2{font-size:15px;margin:0 0 2px}.card p{color:var(--text-secondary);font-size:12.5px;margin:4px 0 12px}
.draft{display:inline-block;background:var(--surface-2);border:1px solid var(--border);
border-radius:999px;padding:2px 10px;font-size:11px;color:var(--text-secondary);margin-left:8px}
"""


def build(cfg: dict, ents: dict, sticker_entity: str | None = None) -> dict:
    """Write report.html and the individual SVGs into <workdir>/figures. Returns
    a dict of {name: path} for what was produced."""
    out = workdir(cfg, "figures" + ("" if cfg["af3"].get("model", "af3") == "af3"
                                     else f"_{cfg['af3']['model']}"))
    # choose the sticker-map subject: most-tiled protein with PTM sites, else most-tiled
    s2 = _read(run_dir(cfg, "stage2") / "scores.tsv")
    tiled = {}
    for r in s2:
        if r.get("kind") == "tile" and r["a"] in ents:
            tiled[r["a"]] = tiled.get(r["a"], 0) + 1
    if not sticker_entity and tiled:
        sticker_entity = max(sorted(tiled), key=lambda n: (bool(ents[n].get("ptms")), tiled[n]))
    figs = {
        "funnel": ("Screen funnel", "How many pairs/tiles were scored and how many passed "
                   "the stage threshold.", fig_funnel(cfg)),
        "interactions": ("Interaction map", "Best stage-1 score for every pair; a ring marks a "
                         "hit. This is the screen's 'who binds whom'.", fig_interactions(cfg)),
        "stickermap": (f"Sticker map{f' ({sticker_entity})' if sticker_entity else ''}",
                       "Where along the sequence each partner's interface falls, over domains, "
                       "IDRs and PTM sites.", fig_sticker(cfg, sticker_entity, ents) if sticker_entity else None),
        "ptm_switch": ("PTM-dependent change", "delta_mod per modified tile: the PTM-dependent "
                       "hypotheses, each needing a wet-lab test.", fig_switch(cfg, ents)),
        "benchmark": ("Benchmark", "ROC and precision-recall from the positive/decoy set: which "
                      "metric and threshold to trust.", fig_benchmark(cfg)),
    }
    written: dict[str, str] = {}
    cards = []
    for key, (title, blurb, svg) in figs.items():
        if not svg:
            continue
        (out / f"{key}.svg").write_text(svg)
        written[key] = str(out / f"{key}.svg")
        cards.append(f'<section class="card"><h2>{esc(title)}<span class="draft">draft</span></h2>'
                     f'<p>{esc(blurb)}</p>{svg}</section>')
    page = (f'<!doctype html><html><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>stickermap figures</title><style>{_CSS}</style></head><body><div class="wrap">'
            f'<h1>stickermap screen figures</h1>'
            f'<p class="sub">Auto-generated from the stage and benchmark tables. These are drafts '
            f'from the current work directory; a figure never states more than its table.</p>'
            f'{"".join(cards)}</div></body></html>')
    (out / "report.html").write_text(page)
    written["report"] = str(out / "report.html")
    return written
