"""A standalone HTML picture of the network, for looking at rather than importing.

``network`` writes tables; this draws them. One file, no internet, no JavaScript
library: open it by double-clicking.

Encodings, chosen so nothing depends on colour alone:

====================  ====================================================
protein               blue circle
RNA                   orange diamond
DNA                   aqua square
carries a modified site   filled; otherwise outline only
node size             number of partners
observed interface    solid edge
predicted             dashed edge (a pDockQ or ipTM somebody computed)
reported              dotted edge (interaction evidence, no structure)
edge width            the edge's weight
====================  ====================================================

The layout is a seeded spring embedding, so the same tables always draw the same
picture and two runs can be compared by eye.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

# dataviz reference palette, first three categorical slots (validated all-pairs,
# light and dark): blue, orange, aqua. Shape repeats the distinction, so the
# picture survives being read in greyscale or by a colourblind reader.
_KIND = {
    "protein": {"light": "#257de0", "dark": "#338ced", "shape": "circle", "label": "Protein"},
    "rna": {"light": "#f47230", "dark": "#e76624", "shape": "diamond", "label": "RNA"},
    "dna": {"light": "#00b894", "dark": "#00a888", "shape": "square", "label": "DNA"},
}
_DASH = {"observed": "none", "predicted": "6 3", "reported": "2 3"}
_BASIS_LABEL = {"observed": "Observed interface (structure)",
                "predicted": "Predicted (pDockQ / ipTM)",
                "reported": "Reported (no structure)"}


def _seed_xy(name: str) -> tuple[float, float]:
    """A stable starting point per node, so the layout never moves between runs."""
    h = hashlib.md5(name.encode()).digest()
    a = int.from_bytes(h[:4], "big") / 2**32
    r = int.from_bytes(h[4:8], "big") / 2**32
    return math.cos(a * 2 * math.pi) * (0.3 + 0.7 * r), math.sin(a * 2 * math.pi) * (0.3 + 0.7 * r)


def layout(nodes: list[dict], edges: list[dict], iterations: int = 300) -> dict[str, tuple]:
    """Seeded Fruchterman-Reingold. Deterministic: no RNG anywhere."""
    names = [n["node"] for n in nodes]
    if not names:
        return {}
    idx = {n: i for i, n in enumerate(names)}
    pos = np.array([_seed_xy(n) for n in names], dtype=float)
    adj = np.zeros((len(names), len(names)))
    for e in edges:
        i, j = idx.get(e["a"]), idx.get(e["b"])
        if i is not None and j is not None and i != j:
            adj[i, j] = adj[j, i] = 1.0
    k = 1.0 / math.sqrt(len(names))
    temp = 0.25
    for _ in range(iterations):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(delta, axis=-1)
        np.fill_diagonal(dist, 1e-9)
        unit = delta / dist[..., None]
        repel = (k**2 / dist)[..., None] * unit
        attract = (dist * adj / k)[..., None] * unit
        force = (repel - attract).sum(axis=1)
        norm = np.linalg.norm(force, axis=1, keepdims=True)
        pos += force / np.maximum(norm, 1e-9) * np.minimum(norm, temp)
        temp *= 0.985
    lo, hi = pos.min(axis=0), pos.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    pos = (pos - lo) / span
    return {n: tuple(pos[i]) for i, n in enumerate(names)}


def _esc(s) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def _node_mark(x: float, y: float, r: float, kind: str, filled: bool) -> str:
    fill = f"var(--k-{kind})" if filled else "var(--surface-1)"
    common = (f'fill="{fill}" stroke="var(--k-{kind})" stroke-width="2" '
              f'vector-effect="non-scaling-stroke"')
    shape = _KIND[kind]["shape"]
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" {common}/>'
    if shape == "square":
        s = r * 1.7
        return (f'<rect x="{x - s / 2:.1f}" y="{y - s / 2:.1f}" width="{s:.1f}" '
                f'height="{s:.1f}" rx="2" {common}/>')
    d = r * 1.25
    pts = f"{x:.1f},{y - d:.1f} {x + d:.1f},{y:.1f} {x:.1f},{y + d:.1f} {x - d:.1f},{y:.1f}"
    return f'<polygon points="{pts}" {common}/>'


def _tip(node: dict) -> str:
    bits = [node["node"]]
    if node.get("gene"):
        bits.append(f"gene {node['gene']}")
    bits.append(_KIND[node["kind"]]["label"])
    if node["modified"] == "yes":
        n = node.get("n_sites") or "?"
        bits.append(f"{n} modified site(s) {node.get('states') or ''}".strip())
    bits.append(f"{node['n_partners_protein']} protein, {node['n_partners_na']} nucleic-acid "
                "partner(s)")
    return _esc(" — ".join(str(b) for b in bits if b))


def _edge_tip(e: dict) -> str:
    bits = [f"{e['a']} – {e['b']}", _BASIS_LABEL[e["basis"]], f"{e['source']} / {e['evidence_type']}"]
    if e.get("score"):
        bits.append(f"score {e['score']}")
    if e.get("sites"):
        bits.append(f"from {e['sites']}")
    return _esc(" — ".join(bits))


def render(nodes: list[dict], edges: list[dict], title: str = "Modification network",
           width: int = 1100, height: int = 760) -> str:
    """One self-contained HTML document: the picture, a legend and a table view."""
    pos = layout(nodes, edges)
    pad = 70
    by_name = {n["node"]: n for n in nodes}
    deg = {n["node"]: int(n["degree"] or 0) for n in nodes}
    top = max(deg.values()) if deg else 1

    def xy(name):
        px, py = pos[name]
        return pad + px * (width - 2 * pad), pad + py * (height - 2 * pad)

    def radius(name):
        return 7 + 11 * math.sqrt(deg.get(name, 0) / max(top, 1))

    edge_svg = []
    for e in sorted(edges, key=lambda r: r["basis"] != "observed"):   # observed on top
        if e["a"] not in pos or e["b"] not in pos:
            continue
        x1, y1 = xy(e["a"])
        x2, y2 = xy(e["b"])
        w = 1.2 + 2.6 * float(e["weight"])
        edge_svg.append(
            f'<g class="e"><title>{_edge_tip(e)}</title>'
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="var(--edge)" stroke-width="{w:.1f}" stroke-linecap="round" '
            f'stroke-dasharray="{_DASH[e["basis"]]}"/></g>')

    node_svg = []
    for name in sorted(pos, key=lambda n: deg.get(n, 0)):
        n = by_name[name]
        x, y = xy(name)
        r = radius(name)
        if n["kind"] == "protein":
            shown = n.get("gene") or name
        else:                               # 'rna:U1 snRNA' -> 'U1 snRNA'; unnamed says so
            mol = name.split(":", 1)[1]
            shown = f"{n['kind'].upper()} (unnamed)" if mol == "unnamed" else mol
        node_svg.append(
            f'<g class="n"><title>{_tip(n)}</title>'
            f'{_node_mark(x, y, r, n["kind"], n["modified"] == "yes")}'
            f'<text x="{x:.1f}" y="{y + r + 13:.1f}" text-anchor="middle" class="nl">'
            f'{_esc(shown)}</text></g>')

    legend = []
    for kind, spec in _KIND.items():
        if any(n["kind"] == kind for n in nodes):
            legend.append(f'<span class="li"><svg width="18" height="18" class="viz-root">'
                          f'{_node_mark(9, 9, 6, kind, True)}</svg>{spec["label"]}</span>')
    legend.append('<span class="li"><svg width="18" height="18" class="viz-root">'
                  + _node_mark(9, 9, 6, "protein", False) + "</svg>no modified site</span>")
    for basis, dash in _DASH.items():
        if any(e["basis"] == basis for e in edges):
            legend.append(
                f'<span class="li"><svg width="26" height="18"><line x1="2" y1="9" x2="24" y2="9" '
                f'stroke="var(--edge-strong)" stroke-width="2.5" stroke-dasharray="{dash}"/></svg>'
                f'{_BASIS_LABEL[basis]}</span>')

    hubs = sorted((n for n in nodes if n["kind"] == "protein"),
                  key=lambda n: -int(n["degree"] or 0))[:12]
    rows = "".join(
        f'<tr><td>{_esc(h.get("gene") or h["node"])}</td><td>{_esc(h["node"])}</td>'
        f'<td>{_esc(h["n_sites"] or "")}</td><td>{_esc(h.get("states") or "")}</td>'
        f'<td>{h["n_partners_protein"]}</td><td>{h["n_partners_na"]}</td>'
        f'<td>{_esc(h.get("na_types") or "")}</td></tr>' for h in hubs)

    counts = {k: sum(1 for n in nodes if n["kind"] == k) for k in _KIND}
    obs = sum(1 for e in edges if e["basis"] == "observed")
    sub = (f'{counts["protein"]} proteins · {counts["rna"]} RNA · {counts["dna"]} DNA · '
           f'{len(edges)} edges, {obs} structure-backed')

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)}</title>
<style>
  .viz-root {{
    color-scheme: light;
    --surface-1: #ffffff; --surface-2: #f7f7f7;
    --text-primary: #191919; --text-secondary: #666666; --border: #e3e3e3;
    --edge: #c4c4c4; --edge-strong: #8a8a8a;
    --k-protein: {_KIND["protein"]["light"]};
    --k-rna: {_KIND["rna"]["light"]};
    --k-dna: {_KIND["dna"]["light"]};
  }}
  @media (prefers-color-scheme: dark) {{
    :root:where(:not([data-theme="light"])) .viz-root {{
      color-scheme: dark;
      --surface-1: #191919; --surface-2: #232323;
      --text-primary: #efefef; --text-secondary: #9c9c9c; --border: #3a3a3a;
      --edge: #4d4d4d; --edge-strong: #8a8a8a;
      --k-protein: {_KIND["protein"]["dark"]};
      --k-rna: {_KIND["rna"]["dark"]};
      --k-dna: {_KIND["dna"]["dark"]};
    }}
  }}
  :root[data-theme="dark"] .viz-root {{
    color-scheme: dark;
    --surface-1: #191919; --surface-2: #232323;
    --text-primary: #efefef; --text-secondary: #9c9c9c; --border: #3a3a3a;
    --edge: #4d4d4d; --edge-strong: #8a8a8a;
    --k-protein: {_KIND["protein"]["dark"]};
    --k-rna: {_KIND["rna"]["dark"]};
    --k-dna: {_KIND["dna"]["dark"]};
  }}
  body {{ margin: 0; background: var(--surface-1); color: var(--text-primary);
         font: 14px/1.5 ui-sans-serif, system-ui, -apple-system, sans-serif; }}
  .wrap {{ max-width: 1140px; margin: 0 auto; padding: 28px 20px 60px; }}
  h1 {{ font-size: 20px; margin: 0 0 4px; font-weight: 600; }}
  .sub {{ color: var(--text-secondary); margin: 0 0 18px; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 6px 20px; margin: 0 0 10px;
             color: var(--text-secondary); }}
  .li {{ display: inline-flex; align-items: center; gap: 7px; }}
  svg.net {{ display: block; width: 100%; height: auto;
             background: var(--surface-1); border: 1px solid var(--border); border-radius: 8px; }}
  .nl {{ font: 11px ui-sans-serif, system-ui, sans-serif; fill: var(--text-primary); }}
  .e line {{ transition: stroke .1s; }}
  .e:hover line {{ stroke: var(--edge-strong); }}
  .n:hover circle, .n:hover rect, .n:hover polygon {{ stroke-width: 4; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 26px; font-size: 13px; }}
  caption {{ text-align: left; font-weight: 600; padding-bottom: 8px; }}
  th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--text-secondary); font-weight: 500; }}
  tbody tr:nth-child(odd) {{ background: var(--surface-2); }}
  .note {{ color: var(--text-secondary); margin-top: 22px; max-width: 70ch; }}
</style></head>
<body class="viz-root"><div class="wrap">
<h1>{_esc(title)}</h1>
<p class="sub">{_esc(sub)}</p>
<div class="legend">{"".join(legend)}</div>
<svg class="net viz-root" viewBox="0 0 {width} {height}" role="img"
     aria-label="{_esc(title)}: {_esc(sub)}">
<g>{"".join(edge_svg)}</g><g>{"".join(node_svg)}</g>
</svg>
<table><caption>Most connected proteins</caption>
<thead><tr><th>Gene</th><th>Accession</th><th>Sites</th><th>States</th>
<th>Protein partners</th><th>Nucleic-acid partners</th><th>Binds</th></tr></thead>
<tbody>{rows}</tbody></table>
<p class="note">Node size is the number of partners. Hover any node or edge for its
evidence. A dotted or dashed edge is not a structure: dashed is a model somebody
scored, dotted is an interaction reported without one.</p>
</div></body></html>
"""
