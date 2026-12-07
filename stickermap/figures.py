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

from .common import Unit, run_dir, workdir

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
    for s in (1, 2):  # stage 3 has verdicts (compete / co-bind), not a hit threshold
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
            cattrs = f'{ring} class="imcell" data-a="{esc(a)}" data-b="{esc(b)}" style="cursor:pointer"'
            body.append(_rect(x + 1, y + 1, cell - 2, cell - 2, _seq_color(v), rx=3,
                              attrs=cattrs, tip=f"{a} x {b}: {metric} {v:.3f} (click: sticker map)"))
    return _svg(W, H, "".join(body), "Interaction map (stage 1)")


# ------------------------------------------------------------- figure: stickermap
def _partner_unit(r: dict) -> str:
    """The partner's unit string (with its range/copies) from the job's units, so
    two constructs of one partner are told apart. Falls back to the partner name."""
    for u in (r.get("units") or "").split(";"):
        u = u.strip()
        if not u:
            continue
        try:
            if Unit.parse(u).entity == r["b"]:
                return u
        except (ValueError, IndexError, SystemExit):
            continue
    return r["b"]


def _construct_label(unit_str: str) -> str:
    try:
        u = Unit.parse(unit_str)
    except (ValueError, IndexError, SystemExit):
        return unit_str
    if u.kind in ("rna", "dna"):
        return f"{u.kind}:{u.entity}"
    return f"{u.entity} {u.start}-{u.end}" + (f" x{u.copies}" if u.copies > 1 else "")


def fig_sticker(cfg: dict, entity: str, ents: dict) -> str | None:
    metric = cfg["stage2"]["metric"]
    thr = float(cfg["stage2"]["threshold"])
    ent = ents.get(entity)
    rows = [r for r in _read(run_dir(cfg, "stage2") / "scores.tsv")
            if r["a"] == entity and r.get("kind") in ("tile", "domain")]
    if not ent:
        return None
    # group by partner CONSTRUCT (not just entity), drop 0-score (no interface) so
    # tiles of different constructs never share a lane and overpaint each other
    lanes: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("state") == "mod" or _f(r, metric) <= 0:
            continue
        lanes.setdefault(_partner_unit(r), []).append(r)
    if not lanes:
        return None
    order = sorted(lanes)
    L = len(ent["sequence"])
    left, top, lane, W = 150, 96, 30, 820
    plot = W - left - 30
    xs = lambda p: left + plot * (p - 1) / max(1, L - 1)  # residue -> x  # noqa: E731
    H = top + lane * len(order) + 70
    vmax = max((_f(r, metric) for rs in lanes.values() for r in rs), default=0.0) or 1.0
    body = [_txt(left, 28, f"{entity}: binding sites", weight="700", size=14),
            _txt(left, 46, f"tile colour = {metric} (darker = stronger); outline = hit (>= {thr:g}); "
                 "pins = PTM sites. 0-score (no interface) tiles omitted.",
                 fill="var(--text-secondary)")]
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
        pin = f"{p['ccd']} @ {p['pos']}"
        body.append(f'<line x1="{x:.1f}" y1="{axis_y - 10}" x2="{x:.1f}" y2="{axis_y - 2}" '
                    f'stroke="{DIV_GAIN}" stroke-width="2"/>')
        body.append(f'<circle cx="{x:.1f}" cy="{axis_y - 12}" r="3" fill="{DIV_GAIN}">'
                    f'{_tip(pin)}</circle>')
    # one lane per partner construct; draw strongest last so a hit is never hidden
    for i, unit_str in enumerate(order):
        y = top + lane * i
        label = _construct_label(unit_str)
        body.append(_txt(left - 10, y + lane * 0.6, label, anchor="end", size=10, weight="600"))
        for r in sorted(lanes[unit_str], key=lambda r: _f(r, metric)):
            s, e = int(r["tile_start"]), int(r["tile_end"])
            v = _f(r, metric)
            hit = v >= thr and thr > 0
            out = ('stroke="var(--text-primary)" stroke-width="1.5" fill-opacity="0.95"'
                   if hit else 'fill-opacity="0.8"')
            body.append(_rect(xs(s), y + 4, xs(e) - xs(s), lane - 10, _seq_color(v / vmax), rx=3,
                              attrs=out, tip=f"{entity} {s}-{e} x {label}: {metric} {v:.3f}"))
    for p in range(0, L + 1, max(20, (L // 6 // 20) * 20 or 20)):  # residue ticks
        if p == 0:
            p = 1
        body.append(_txt(xs(p), H - 40, str(p), anchor="middle", size=10, fill="var(--text-secondary)"))
    return _svg(W, H, "".join(body), f"Sticker map: {entity}")


# ------------------------------------------------------------- figure: PTM switch
def _dumbbell(items, metric, title, subtitle, reflab, testlab, svg_title, better_low):
    """A dumbbell per row: ref score (hollow) -> test score (filled); the gap is
    the delta. ``items`` are (label, ref, test, delta) and share one axis."""
    if not items:
        return None
    items.sort(key=lambda t: t[3])
    left, top, rowh, W = 300, 92, 26, 720
    plot = W - left - 70
    vmax = max([u for _, u, v, _ in items] + [v for _, u, v, _ in items] + [0.3]) or 1.0
    xs = lambda v: left + plot * max(0.0, min(1.0, v / vmax))  # noqa: E731
    H = top + rowh * len(items) + 44
    body = [_txt(24, 28, title, weight="700", size=14),
            _txt(24, 46, subtitle, fill="var(--text-secondary)"),
            _rect(left, top - 14, plot, 1, "var(--track)", rx=0)]
    for p in (0.0, 0.5, 1.0):  # axis ticks in metric units
        body.append(_txt(xs(vmax * p), top - 18, f"{vmax * p:.2f}", anchor="middle", size=9,
                         fill="var(--text-secondary)"))
    # a higher score is a stronger interface unless the metric is better-when-low
    for i, (label, u, v, d) in enumerate(items):
        y = top + rowh * i + rowh * 0.5
        stronger = (d < 0) if better_low else (d > 0)
        col = DIV_GAIN if (d and stronger) else (DIV_LOSS if d else "var(--text-secondary)")
        body.append(_txt(left - 12, y + 4, label, anchor="end", size=10))
        body.append(f'<line x1="{xs(u):.1f}" y1="{y:.1f}" x2="{xs(v):.1f}" y2="{y:.1f}" '
                    f'stroke="{col}" stroke-width="2"/>')
        body.append(f'<circle cx="{xs(u):.1f}" cy="{y:.1f}" r="5" fill="var(--surface-1)" '
                    f'stroke="var(--text-secondary)" stroke-width="2"><title>{reflab} {metric} {u:.3f}</title></circle>')
        body.append(f'<circle cx="{xs(v):.1f}" cy="{y:.1f}" r="5" fill="{col}">'
                    f'<title>{testlab} {metric} {v:.3f} (delta {d:+.3f})</title></circle>')
        body.append(_txt(xs(max(u, v)) + 10, y + 4, f"{d:+.3f}", size=10, fill="var(--text-secondary)"))
    return _svg(W, H, "".join(body), svg_title)


def fig_switch(cfg: dict, ents: dict) -> str | None:
    """A dumbbell per modified tile: unmodified score (hollow) -> modified score
    (filled), the gap is delta_mod. Token-confounded (the modified residue adds
    tokens), so this is a weaker readout than the isomeric dumbbell."""
    rows = _read(run_dir(cfg, "stage2") / "scores.tsv")
    metric = cfg["stage2"]["metric"]
    better_low = metric == "pae_min"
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
    return _dumbbell(
        items, metric, f"Modified vs unmodified: {metric} (token-confounded)",
        "hollow = unmodified, filled = modified; gap = delta_mod. The modified residue "
        "adds atoms (tokens), which shifts the score on its own -- read the isomeric "
        "dumbbell for the clean comparison. Each is a hypothesis to test.",
        "unmodified", "modified", "Modified vs unmodified (dumbbell)", better_low)


def fig_iso(cfg: dict, ents: dict) -> str | None:
    """A dumbbell per tile that has both isomeric twins: ADMA score (hollow) ->
    SDMA score (filled), the gap is delta_iso. Same residue and token count in both,
    so the change is the methyl geometry -- the token-matched PTM readout."""
    rows = _read(run_dir(cfg, "stage2") / "scores.tsv")
    metric = cfg["stage2"]["metric"]
    better_low = metric == "pae_min"
    items = []
    for r in rows:
        d = r.get("delta_iso") or ""
        if r.get("state") != "mod" or d in ("", None):
            continue
        ent = ents.get(r["a"], {})
        lo, hi = int(r["tile_start"]), int(r["tile_end"])
        if not any(lo <= s["pos"] <= hi and s["ccd"] == "2MR" for s in ent.get("ptms", [])):
            continue  # emit once per pair, from the symmetric (SDMA) row
        test = _f(r, metric)                 # SDMA
        dv = float(d)
        items.append((f'{r["a"]} {lo}-{hi} x {r["b"]}', round(test - dv, 3), test, dv))
    return _dumbbell(
        items, metric, f"Symmetric vs asymmetric dimethylarginine: {metric} (token-matched)",
        "hollow = ADMA (asymmetric, type-I PRMT), filled = SDMA (symmetric, PRMT5); "
        "gap = delta_iso. Same residue and token count, so the gap is the methyl "
        "geometry, not a token artefact. Each is a hypothesis to test.",
        "ADMA", "SDMA", "Isomeric dimethylarginine (dumbbell)", better_low)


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
    stages = sorted({r.get("stage", "") for r in curves}, key=lambda s: (s == "", s))
    cmap = {m: CAT[i % len(CAT)] for i, m in enumerate(metrics)}
    sm = {(r.get("stage", ""), r["metric"]): r for r in summary}
    pw, ph, gap, left = 230, 210, 70, 56
    block = ph + 118            # one stage block (title + panels + legend)
    W = max(left + pw * 2 + gap + 40, left + 180 * len(metrics) + 20)
    H = 56 + block * len(stages)
    body = [_txt(24, 28, "Benchmark: how well each metric separates positives from decoys "
                 "(per stage; curves must not be read across stages)", weight="700", size=13)]

    def panel(x0, top, stage, title, xlab, xk, yk):
        b = [_txt(x0, top - 12, title, weight="600", size=12),
             _rect(x0, top, pw, ph, "var(--surface-2)", rx=4),
             f'<line x1="{x0}" y1="{top}" x2="{x0}" y2="{top + ph}" stroke="var(--text-secondary)" stroke-width="1"/>',
             f'<line x1="{x0}" y1="{top + ph}" x2="{x0 + pw}" y2="{top + ph}" stroke="var(--text-secondary)" stroke-width="1"/>',
             _txt(x0 + pw / 2, top + ph + 22, xlab, anchor="middle", size=10, fill="var(--text-secondary)")]
        if xk == "fpr":  # chance diagonal for ROC
            b.append(f'<line x1="{x0}" y1="{top + ph}" x2="{x0 + pw}" y2="{top}" '
                     f'stroke="var(--track)" stroke-width="1.5" stroke-dasharray="4 4"/>')
        for m in metrics:
            pts = sorted(({"x": _f(r, xk), "y": _f(r, yk)} for r in curves
                          if r["metric"] == m and r.get("stage", "") == stage), key=lambda p: p["x"])
            if pts:
                b.append(_curve(pts, x0, top, pw, ph, cmap[m], "x", "y"))
        return "".join(b)

    for si, stage in enumerate(stages):
        top = 70 + block * si
        reps = [sm.get((stage, m)) for m in metrics]
        rep = next((r for r in reps if r), {})
        usable = any((r or {}).get("usable") == "True" for r in reps)
        note = (f"stage {stage}  -  {rep.get('n_positive', '?')} positive(s), "
                f"{rep.get('n_decoy', '?')} decoy(s)")
        if not usable:
            note += "  -  not usable (too few positives; curves are illustrative only)"
        body.append(_txt(24, top - 30, note, weight="600", size=12,
                         fill="var(--text-primary)" if usable else "var(--text-secondary)"))
        body.append(panel(left, top, stage, "ROC", "false-positive rate", "fpr", "recall"))
        body.append(panel(left + pw + gap, top, stage, "Precision-recall", "recall", "recall", "precision"))
        ly = top + ph + 48
        for i, m in enumerate(metrics):
            x = left + i * 180
            auroc = (sm.get((stage, m)) or {}).get("auroc", "-")
            body.append(_rect(x, ly - 9, 12, 12, cmap[m], rx=2))
            body.append(_txt(x + 18, ly + 1, f"{m}  AUROC {auroc}", size=11))
    return _svg(W, H, "".join(body), "Benchmark ROC / PR per stage")


# ------------------------------------------------------- figure: contested sites
def fig_contested(cfg: dict) -> str | None:
    """Competition ladder: at each contested site, partners ranked by interface
    confidence (bar = relative confidence, score over the strongest competitor's)."""
    rows = _read(run_dir(cfg, "stage3") / "ladder.tsv")
    if not rows:
        return None
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["entity"], r["site"], r["residues"]), []).append(r)
    left, W, barh, rowgap, grpgap = 230, 820, 16, 6, 18
    plot = W - left - 150
    body = [_txt(24, 28, "Contested sites", weight="700", size=14),
            _txt(24, 46, "each hub site with >1 partner; bar = relative interface confidence "
                 "(this partner's score / the strongest competitor's). A confidence ordering, "
                 "not occupancy or affinity.",
                 fill="var(--text-secondary)")]
    y = 74
    for (entity, site, residues), parts in sorted(groups.items()):
        parts.sort(key=lambda r: int(r["rank"]))
        mixed = len({r.get("basis", "") for r in parts}) > 1
        head = f"{site}  ({residues})  ·  {len(parts)} partners"
        if mixed:  # full-length and tile confidences are not directly comparable
            head += "  ·  mixed basis (not directly comparable)"
        body.append(_txt(24, y + 10, head, weight="600", size=12))
        y += 20
        for r in parts:
            proxy = _f(r, "rel_confidence")
            bw = plot * max(0.0, min(1.0, proxy))
            tag = f" [{r['basis']}]" if r.get("basis") else ""
            body.append(_rect(left, y, bw, barh, _seq_color(proxy), rx=3,
                              tip=f"{r['partner']} at {site}: score {r['score']} ({r.get('basis','')}), rel {proxy:.2f}"))
            body.append(_txt(left - 10, y + barh - 3, r["partner"], anchor="end", size=10))
            body.append(_txt(left + bw + 8, y + barh - 3, f"{r['score']}  ({proxy:.2f}){tag}", size=10,
                             fill="var(--text-secondary)"))
            y += barh + rowgap
        y += grpgap
    return _svg(W, y + 6, "".join(body), "Contested sites (competition ladder)")


# ------------------------------------------------ residue-resolution (model files)
def _unit_label(u: Unit) -> str:
    return f"{u.kind}:{u.entity}" if u.kind in ("rna", "dna") else f"{u.entity} {u.start}-{u.end}{'*' if u.state == 'mod' else ''}"


def _pick_job(cfg: dict):
    """Top-scoring job whose AF3 model files are on disk, preferring stage 2
    (a 1:1 tile x partner) over stage 1. Returns (row, stage, out_dir) or None."""
    for stage in (2, 1):
        d = run_dir(cfg, f"stage{stage}")
        rows = _read(d / "scores.tsv")
        if not rows:
            continue
        metric = cfg[f"stage{stage}"]["metric"]
        low = metric == "pae_min"
        cand = [r for r in rows if r.get("units") and r.get("job")
                and (d / "outputs" / r["job"] / f"{r['job']}_confidences.json").exists()]
        if not cand:
            continue
        best = (min if low else max)(cand, key=lambda r: _f(r, metric, 1e9 if low else -1e9))
        return best, stage, d / "outputs"
    return None


def _load_pred(cfg: dict, ents: dict):
    picked = _pick_job(cfg)
    if not picked:
        return None
    row, stage, out_dir = picked
    try:
        from .score import Prediction
        units = [Unit.parse(u) for u in row["units"].split(";")]
        pred = Prediction(out_dir, row["job"], units, cfg, ents)
    except Exception:
        return None
    return pred, stage, row


def fig_pae(pred, stage: int, row: dict) -> str | None:
    """Token x token PAE for the top hit: dark = low PAE (confident relative
    position). A dark off-diagonal block between the two chains is the interface."""
    import numpy as np
    pae, chains = pred.pae, pred.tok_chain
    n = len(chains)
    if n < 2:
        return None
    k = min(n, 90)  # downsample for a legible, light SVG
    idx = np.linspace(0, n - 1, k).astype(int)
    sub = pae[np.ix_(idx, idx)]
    vmax = float(np.nanmax(pae)) or 1.0
    chain_at = chains[idx]
    # chain letter -> unit label (first unit whose ids contain it)
    lab: dict = {}
    for u, cids in zip(pred.units, pred.ids):
        for c in cids:
            lab.setdefault(c, _unit_label(u))
    cell = max(3.0, 360 / k)
    left, top = 150, 92
    grid = cell * k
    W, H = left + grid + 40, top + grid + 60
    body = [_txt(24, 28, f"Residue-level PAE  -  {esc(row['job'])}", weight="700", size=14),
            _txt(24, 46, f"token x token expected position error (A); darker = more confident. "
                 f"stage {stage} top hit.", fill="var(--text-secondary)")]
    for a in range(k):
        for b in range(k):
            v = sub[a, b]
            col = _seq_color(1 - (v / vmax))
            body.append(f'<rect x="{left + b * cell:.1f}" y="{top + a * cell:.1f}" '
                        f'width="{cell + 0.5:.1f}" height="{cell + 0.5:.1f}" fill="{col}"/>')
    # chain-block separators + labels (where the sampled chain id changes)
    bounds = [0] + [i for i in range(1, k) if chain_at[i] != chain_at[i - 1]] + [k]
    for i in range(len(bounds) - 1):
        lo, hi = bounds[i], bounds[i + 1]
        mid = (lo + hi) / 2
        name = lab.get(chain_at[lo], str(chain_at[lo]))
        body.append(_txt(left - 8, top + mid * cell + 4, name, anchor="end", size=10, weight="600"))
        x = left + mid * cell
        body.append(f'<text x="{x:.1f}" y="{top - 8}" transform="rotate(-35 {x:.1f} {top - 8})" '
                    f'font-size="10" font-weight="600" fill="var(--text-primary)">{esc(name)}</text>')
        if i:  # divider lines
            p = left + lo * cell
            body.append(f'<line x1="{p:.1f}" y1="{top}" x2="{p:.1f}" y2="{top + grid:.1f}" '
                        f'stroke="var(--surface-1)" stroke-width="1.5"/>')
            body.append(f'<line x1="{left}" y1="{top + lo * cell:.1f}" x2="{left + grid:.1f}" '
                        f'y2="{top + lo * cell:.1f}" stroke="var(--surface-1)" stroke-width="1.5"/>')
    # legend: confident -> uncertain
    ly = top + grid + 30
    for i, s in enumerate(SEQ[::-1]):
        body.append(_rect(left + i * 26, ly - 10, 26, 10, s, rx=0))
    body.append(_txt(left, ly + 14, "confident (0 A)", size=9, fill="var(--text-secondary)"))
    body.append(_txt(left + 26 * len(SEQ), ly + 14, f"uncertain ({vmax:.0f} A)", anchor="end",
                     size=9, fill="var(--text-secondary)"))
    return _svg(W, H, "".join(body), f"PAE {row['job']}")


def fig_contacts(pred, stage: int, row: dict, cfg: dict) -> str | None:
    """Per-residue contact track: for each residue of chain A, its strongest
    contact probability to chain B (and vice versa). Residue-resolution footprint."""
    import numpy as np
    if len(pred.units) < 2:
        return None
    i, j = 0, 1
    mi, mj = np.where(pred._mask(i))[0], np.where(pred._mask(j))[0]
    if not len(mi) or not len(mj):
        return None
    thr = cfg["score"]["contact_prob"]
    left, W, trh, gap = 150, 820, 90, 54
    plot = W - left - 30
    body = [_txt(24, 28, f"Per-residue contacts  -  {esc(row['job'])}", weight="700", size=14),
            _txt(24, 46, f"each residue's strongest contact probability to the partner chain; "
                 f"line = contact cutoff ({thr:g}).", fill="var(--text-secondary)")]
    y = 78
    for (a, b, ma, mb, col) in ((i, j, mi, mj, SEQ[4]), (j, i, mj, mi, CAT[1])):
        ua = pred.units[a]
        res = pred.tok_res[ma] + ua.offset
        prob = pred.contacts[np.ix_(ma, mb)].max(axis=1)
        lo, hi = int(res.min()), int(res.max())
        span = max(1, hi - lo)
        xr = lambda p: left + plot * (p - lo) / span  # noqa: E731
        body.append(_txt(left, y - 6, f"{_unit_label(ua)}  ->  {_unit_label(pred.units[b])}",
                         size=11, weight="600"))
        base = y + trh
        body.append(_rect(left, base, plot, 1, "var(--track)", rx=0))
        ythr = base - trh * thr
        body.append(f'<line x1="{left}" y1="{ythr:.1f}" x2="{left + plot}" y2="{ythr:.1f}" '
                    f'stroke="var(--text-secondary)" stroke-width="1" stroke-dasharray="4 4"/>')
        for p, pr in zip(res, prob):
            x = xr(int(p))
            h = trh * min(1.0, float(pr))
            c = col if pr >= thr else "var(--track)"
            body.append(f'<line x1="{x:.1f}" y1="{base:.1f}" x2="{x:.1f}" y2="{base - h:.1f}" '
                        f'stroke="{c}" stroke-width="2"><title>residue {int(p)}: '
                        f'contact {float(pr):.2f}</title></line>')
        for tick in (lo, (lo + hi) // 2, hi):
            body.append(_txt(xr(tick), base + 14, str(tick), anchor="middle", size=9,
                             fill="var(--text-secondary)"))
        y = base + gap
    return _svg(W, y + 6, "".join(body), f"Contacts {row['job']}")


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
.filters{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:4px 0 12px}
.filters label{font-size:12px;color:var(--text-secondary)}
.filters select,.filters input{font:inherit;font-size:12px;padding:4px 8px;border-radius:7px;
border:1px solid var(--border);background:var(--surface-1);color:var(--text-primary)}
table{border-collapse:collapse;width:100%;font-size:12px}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--border);white-space:nowrap}
th{cursor:pointer;user-select:none;color:var(--text-secondary);font-weight:600;position:sticky;top:0;
background:var(--surface-1)}
th:hover{color:var(--text-primary)}th .ar{opacity:.5;font-size:10px}
tbody tr{cursor:pointer}tbody tr:hover{background:var(--surface-2)}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.pos{color:var(--text-primary);font-weight:600}.tbl-wrap{max-height:420px;overflow:auto;border-radius:8px;
border:1px solid var(--border)}.hitdot{color:#00b894;font-weight:700}
.count{font-size:11px;color:var(--text-secondary);margin-left:8px}
@keyframes fl{0%,100%{box-shadow:0 0 0 0 transparent}30%{box-shadow:0 0 0 3px var(--idr)}}
.flash{animation:fl 1.3s ease-out}
"""


_JS = r"""
const DATA = __DATA__;
const tbody = document.getElementById('hitbody');
const markSel = document.getElementById('f-mark');
const partSel = document.getElementById('f-part');
const q = document.getElementById('f-q');
const hitOnly = document.getElementById('f-hit');
const countEl = document.getElementById('hitcount');
let sortKey = 'score', sortDir = -1;
const NUM = new Set(['score','delta','tokens']);
function opts(sel, vals){ for(const v of vals){const o=document.createElement('option');
  o.value=v; o.textContent=v==='*'?'all':v; sel.appendChild(o);} }
opts(markSel, ['*', ...new Set(DATA.map(d=>d.mark).filter(m=>m&&m!=='-'))].filter((v,i,a)=>a.indexOf(v)===i));
opts(partSel, ['*', ...new Set(DATA.map(d=>d.partner))].sort((a,b)=>a==='*'?-1:a.localeCompare(b)));
function flash(id){ const el=document.getElementById(id); if(!el) return;
  el.scrollIntoView({behavior:'smooth',block:'center'}); el.classList.remove('flash');
  void el.offsetWidth; el.classList.add('flash'); }
function jump(bait, partner){ for(const n of [bait, partner]){ if(document.getElementById('sticker-'+n)){ flash('sticker-'+n); return; } } }
function render(){
  const mk=markSel.value, pt=partSel.value, text=q.value.trim().toLowerCase(), ho=hitOnly.checked;
  let rows=DATA.filter(d=> (mk==='*'||d.mark===mk) && (pt==='*'||d.partner===pt)
    && (!ho||d.hit) && (!text|| (d.bait+' '+d.partner+' '+d.region).toLowerCase().includes(text)));
  rows.sort((a,b)=>{ let x=a[sortKey], y=b[sortKey];
    if(NUM.has(sortKey)){ x=x===''||x==null?-Infinity:+x; y=y===''||y==null?-Infinity:+y; }
    else { x=(x||'').toString(); y=(y||'').toString(); }
    return (x<y?-1:x>y?1:0)*sortDir; });
  tbody.innerHTML='';
  for(const d of rows){ const tr=document.createElement('tr'); tr.onclick=()=>jump(d.bait,d.partner);
    const dm = d.delta===''||d.delta==null ? '' : (d.delta>0?'+':'')+(+d.delta).toFixed(3);
    tr.innerHTML=`<td>${d.stage}</td><td class="pos">${d.bait}</td><td>${d.partner}</td>`
      +`<td>${d.region}</td><td>${d.state}</td><td>${d.mark||'-'}</td>`
      +`<td class="num">${d.score===''?'':(+d.score).toFixed(3)}</td>`
      +`<td class="num">${dm}</td><td>${d.hit?'<span class=hitdot>&#9679;</span>':''}</td>`;
    tbody.appendChild(tr); }
  countEl.textContent = rows.length+' of '+DATA.length+' rows';
}
document.querySelectorAll('th[data-k]').forEach(th=>th.onclick=()=>{
  const k=th.dataset.k; if(sortKey===k) sortDir=-sortDir; else {sortKey=k; sortDir=NUM.has(k)?-1:1;}
  document.querySelectorAll('th .ar').forEach(a=>a.textContent='');
  const ar=th.querySelector('.ar'); if(ar) ar.textContent = sortDir<0?' ▼':' ▲';
  render(); });
[markSel,partSel,hitOnly].forEach(e=>e.onchange=render); q.oninput=render;
document.addEventListener('click',e=>{ const c=e.target.closest('.imcell');
  if(c) jump(c.dataset.a, c.dataset.b); });
render();
"""


def _hit_rows(cfg: dict, ents: dict) -> list[dict]:
    """Flatten stage-1 pairs and stage-2 tiles into one list of dashboard rows."""
    from .hypotheses import _CCD_MARK
    rows = []
    for stage, metric in ((1, cfg["stage1"]["metric"]), (2, cfg["stage2"]["metric"])):
        for r in _read(run_dir(cfg, f"stage{stage}") / "scores.tsv"):
            if stage == 2 and r.get("kind") not in ("tile", "domain"):
                continue
            if stage == 2:
                lo, hi = int(r["tile_start"]), int(r["tile_end"])
                region = f"{lo}-{hi}"
                marks = sorted({_CCD_MARK.get(s["ccd"], "")
                                for s in ents.get(r["a"], {}).get("ptms", []) if lo <= s["pos"] <= hi} - {""})
            else:
                region = "full"
                marks = sorted({_CCD_MARK.get(s["ccd"], "")
                                for s in ents.get(r["a"], {}).get("ptms", [])} - {""})
            rows.append({
                "stage": stage, "bait": r["a"], "partner": r["b"], "region": region,
                "state": r.get("state", ""), "mark": "/".join(marks),
                "metric": metric, "score": r.get(metric, ""),
                "delta": r.get("delta_iso") or r.get("delta_mod", ""),
                "tokens": r.get("tokens", ""), "hit": r.get("hit") == "True",
            })
    return rows


def build(cfg: dict, ents: dict, sticker_entity: str | None = None) -> dict:
    """Write report.html (an interactive dashboard) and the individual SVGs into
    <workdir>/figures. Returns a dict of {name: path} for what was produced."""
    out = workdir(cfg, "figures" + ("" if cfg["af3"].get("model", "af3") == "af3"
                                     else f"_{cfg['af3']['model']}"))
    s2 = _read(run_dir(cfg, "stage2") / "scores.tsv")
    tiled: dict[str, int] = {}
    for r in s2:
        if r.get("kind") == "tile" and r["a"] in ents:
            tiled[r["a"]] = tiled.get(r["a"], 0) + 1
    # sticker map for every tiled protein (PTM-bearing first), each anchored for click-through
    subjects = sorted(tiled, key=lambda n: (not ents[n].get("ptms"), -tiled[n], n))
    if sticker_entity:
        subjects = [sticker_entity] if sticker_entity in tiled else subjects

    # residue-resolution figures from the top hit's AF3 model files (if present)
    loaded = _load_pred(cfg, ents)
    pae_svg = contacts_svg = None
    if loaded:
        pred, stage, row = loaded
        pae_svg = fig_pae(pred, stage, row)
        contacts_svg = fig_contacts(pred, stage, row, cfg)

    written: dict[str, str] = {}
    cards: list[str] = []

    def add(key, title, blurb, svg, anchor=""):
        if not svg:
            return
        (out / f"{key}.svg").write_text(svg)
        written[key] = str(out / f"{key}.svg")
        aid = f' id="{anchor}"' if anchor else ""
        cards.append(f'<section class="card"{aid}><h2>{esc(title)}<span class="draft">draft</span></h2>'
                     f'<p>{esc(blurb)}</p>{svg}</section>')

    add("funnel", "Screen funnel", "How many pairs/tiles were scored and how many passed the "
        "stage threshold.", fig_funnel(cfg))
    add("interactions", "Interaction map", "Best stage-1 score for every pair; a ring marks a hit. "
        "Click a cell to jump to that protein's sticker map.", fig_interactions(cfg))

    # --- interactive hit table ------------------------------------------------
    data = _hit_rows(cfg, ents)
    if data:
        table = (
            '<section class="card"><h2>Hit table<span class="draft">interactive</span></h2>'
            '<p>Every scored pair and tile. Filter by mark or partner, sort any column, click a '
            'row to jump to the bait\'s sticker map.<span class="count" id="hitcount"></span></p>'
            '<div class="filters">'
            '<label>mark <select id="f-mark"></select></label>'
            '<label>partner <select id="f-part"></select></label>'
            '<label>search <input id="f-q" type="search" placeholder="bait / partner / region"></label>'
            '<label><input id="f-hit" type="checkbox"> hits only</label></div>'
            '<div class="tbl-wrap"><table><thead><tr>'
            '<th data-k="stage">stage<span class="ar"></span></th>'
            '<th data-k="bait">bait<span class="ar"></span></th>'
            '<th data-k="partner">partner<span class="ar"></span></th>'
            '<th data-k="region">region<span class="ar"></span></th>'
            '<th data-k="state">state<span class="ar"></span></th>'
            '<th data-k="mark">mark<span class="ar"></span></th>'
            '<th data-k="score">score<span class="ar">&#9660;</span></th>'
            '<th data-k="delta" title="delta_iso (SDMA-ADMA, token-matched) if present, else delta_mod">&#916;<span class="ar"></span></th>'
            '<th data-k="hit">hit<span class="ar"></span></th>'
            '</tr></thead><tbody id="hitbody"></tbody></table></div></section>')
        cards.append(table)

    add("contested", "Contested sites", "Hub sites bound by more than one partner, with the "
        "partners ranked by relative interface confidence: valency beyond pairwise.",
        fig_contested(cfg))

    for ent in subjects:
        svg = fig_sticker(cfg, ent, ents)
        add(f"sticker_{ent}", f"Sticker map ({ent})",
            "Binding sites along the sequence: each partner's interface over domains, IDRs and "
            "PTM sites.", svg, anchor=f"sticker-{ent}")

    add("ptm_iso", "PTM-dependent change (isomeric)", "delta_iso per tile: SDMA vs ADMA on the "
        "same residue (token-matched), the clean PTM readout. Each is a hypothesis to test.",
        fig_iso(cfg, ents))
    add("ptm_switch", "PTM-dependent change (mod vs unmod)", "delta_mod per modified tile: "
        "token-confounded, so weaker than the isomeric comparison. Each needs a wet-lab test.",
        fig_switch(cfg, ents))
    add("pae", "Residue-level PAE", "Token x token predicted aligned error for the top hit, read "
        "from the AF3 model files. A dark off-diagonal block is the interface.", pae_svg)
    add("contacts", "Per-residue contacts", "Each residue's strongest contact to the partner chain "
        "for the top hit: the interface at residue resolution.", contacts_svg)
    add("benchmark", "Benchmark", "ROC and precision-recall from the positive/decoy set: which "
        "metric and threshold to trust.", fig_benchmark(cfg))

    script = ""
    if data:
        script = f'<script>{_JS.replace("__DATA__", json.dumps(data))}</script>'
    page = (f'<!doctype html><html><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>stickermap figures</title><style>{_CSS}</style></head><body><div class="wrap">'
            f'<h1>stickermap screen dashboard</h1>'
            f'<p class="sub">Auto-generated from the stage and benchmark tables. These are drafts '
            f'from the current work directory; a figure never states more than its table.</p>'
            f'{"".join(cards)}</div>{script}</body></html>')
    (out / "report.html").write_text(page)
    written["report"] = str(out / "report.html")
    return written
