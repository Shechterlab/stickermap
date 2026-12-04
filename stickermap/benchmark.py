"""Benchmark: calibrate score thresholds on known positives and decoys.

Benchmark file (TSV; lines starting with '#' are ignored):

    label     stage  group  units                                    note
    positive  2      g1     SMN1:81-161:unmod;SNRPD3:88-126:mod      ...
    decoy     2      g1     SMN1:81-161:unmod;SNRPD3:88-126:unmod    ...

Optional columns for an affinity ladder:

    kd_um   measured Kd in micromolar: a number ("34", "97±3"), a lower bound
            (">300"), or "NB" for no detectable binding
    series  rows compared with each other (e.g. one receptor); defaults to group

label  positive | decoy, or empty on a row that has kd_um
stage  1 or 2: which stage's threshold this row calibrates. Use the construct
       style of that stage (screen constructs for 1, tile/domain for 2).
group  optional; rows sharing a group are a matched set (one positive and
       its decoys), used for the matched win rate.
units  two units in stickermap notation, separated by ';'. Entities must be
       defined in the entities file.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .common import Unit, run_dir
from .entities import unit_sequence
from .score import Prediction

METRICS = ("iptm", "iptm_mean", "ipsae", "pae_min", "contact_max")
LOWER_IS_BETTER = {"pae_min"}
BENCH_COLS = ["job", "units", "label", "stage", "group", "series", "kd_um", "note"]


def parse_kd(text: str) -> tuple[float, bool] | None:
    """(value in uM, censored). Censored means the true Kd is above the value."""
    t = (text or "").strip().replace(" ", "")
    if not t:
        return None
    if t.upper() == "NB":
        return float("inf"), True
    if t.startswith(">"):
        return float(t[1:].split("(")[0]), True
    return float(t.split("±")[0].split("+")[0].split("(")[0]), False


def read_benchmark(path: str, entities: dict) -> list[dict]:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader((ln for ln in fh if not ln.startswith("#")), delimiter="\t"))
    out, problems = {}, []
    for n, row in enumerate(rows, 2):
        label = (row.get("label") or "").strip().lower()
        try:
            kd = parse_kd(row.get("kd_um", ""))
        except ValueError:
            problems.append(f"row {n}: cannot read kd_um '{row.get('kd_um')}'")
            continue
        if label not in ("positive", "decoy") and not (label == "" and kd):
            problems.append(f"row {n}: label must be 'positive' or 'decoy' (or empty with kd_um)")
            continue
        try:
            units = [Unit.parse(u.strip()) for u in row["units"].split(";")]
        except (ValueError, IndexError):
            problems.append(f"row {n}: cannot parse units '{row.get('units')}'")
            continue
        if len(units) != 2:
            problems.append(f"row {n}: exactly two units are required")
        for u in units:
            ent = entities.get(u.entity)
            if ent is None:
                problems.append(f"row {n}: unknown entity '{u.entity}'")
            elif u.kind != ent["kind"]:
                problems.append(f"row {n}: '{u.entity}' is a {ent['kind']}, not a {u.kind}")
            elif u.kind == "protein":
                if not 1 <= u.start <= u.end <= len(ent["sequence"]):
                    problems.append(f"row {n}: range of '{u}' is outside the sequence")
                elif u.state == "mod" and not any(u.start <= s["pos"] <= u.end
                                                  for s in ent["ptms"]):
                    problems.append(f"row {n}: '{u}' is 'mod' but has no PTM site in range")
        job = "bm_" + "_".join(u.slug for u in units)
        prev = out.get(job)
        if prev and prev["label"] != label:
            problems.append(f"row {n}: same job labelled both positive and decoy ({job})")
        out[job] = {"job": job, "units": ";".join(map(str, units)), "label": label,
                    "stage": str(int(row.get("stage") or 2)), "group": row.get("group") or "",
                    "series": row.get("series") or row.get("group") or "",
                    "kd_um": (row.get("kd_um") or "").strip(), "note": row.get("note") or ""}
    if problems:
        raise SystemExit("Benchmark file problems:\n  " + "\n  ".join(problems))
    return list(out.values())


def score_rows(cfg: dict, combos: list[dict], entities: dict | None = None) -> tuple[list[dict], int]:
    """Score benchmark jobs. ``mod_tokens`` is the number of tokens added by
    modified residues (tokens minus residues), used to match pairs by chemistry."""
    out_dir = run_dir(cfg, "benchmark") / "outputs"
    rows, missing = [], 0
    for combo in combos:
        units = [Unit.parse(u) for u in combo["units"].split(";")]
        try:
            pred = Prediction(out_dir, combo["job"], units, cfg, entities)
        except FileNotFoundError:
            missing += 1
            continue
        row = {**combo, **pred.pair(0, 1)}
        if entities is not None:
            residues = sum(len(unit_sequence(u, entities[u.entity])) * u.copies for u in units)
            row["mod_tokens"] = row["tokens"] - residues
        rows.append(row)
    return rows, missing


# ---- statistics (higher score = more positive; pae_min is negated by callers) ----

def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Probability that a random positive outscores a random decoy (ties count half)."""
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


def pr_curve(pos: np.ndarray, neg: np.ndarray) -> list[dict]:
    """One point per distinct cutoff: call 'hit' when score >= cutoff."""
    points = []
    for cut in sorted(set(pos) | set(neg), reverse=True):
        tp, fp = int((pos >= cut).sum()), int((neg >= cut).sum())
        points.append({"cutoff": float(cut), "tp": tp, "fp": fp, "precision": tp / (tp + fp),
                       "recall": tp / len(pos), "fpr": fp / len(neg)})
    return points


def average_precision(points: list[dict]) -> float:
    ap, prev = 0.0, 0.0
    for p in points:
        ap += (p["recall"] - prev) * p["precision"]
        prev = p["recall"]
    return ap


def pick_cutoff(points: list[dict], target_precision: float) -> dict | None:
    """Most permissive cutoff that still meets the target precision."""
    ok = [p for p in points if p["precision"] >= target_precision and p["tp"] > 0]
    return max(ok, key=lambda p: (p["recall"], -p["fp"])) if ok else None


def matched_win_rate(rows: list[dict], metric: str, sign: float) -> tuple[float | None, int]:
    """Share of matched groups whose positive outscores every decoy in the group."""
    groups: dict[str, dict[str, list[float]]] = {}
    for r in rows:
        if r["group"] and r.get(metric, "") != "":
            groups.setdefault(r["group"], {"positive": [], "decoy": []})[r["label"]].append(
                sign * float(r[metric]))
    usable = [g for g in groups.values() if g["positive"] and g["decoy"]]
    if not usable:
        return None, 0
    wins = sum(min(g["positive"]) > max(g["decoy"]) for g in usable)
    return wins / len(usable), len(usable)


def evaluate(cfg: dict, rows: list[dict]) -> tuple[list[dict], list[dict], dict]:
    """Returns (summary rows, curve rows, calibration for the configured metrics)."""
    bm = cfg["benchmark"]
    summary, curves, calibration = [], [], {}
    labelled = [r for r in rows if r["label"] in ("positive", "decoy")]
    for stage in sorted({r["stage"] for r in labelled}):
        sub = [r for r in labelled if r["stage"] == stage]
        for metric in METRICS:
            sign = -1.0 if metric in LOWER_IS_BETTER else 1.0
            vals = {lab: np.array([sign * float(r[metric]) for r in sub
                                   if r["label"] == lab and r.get(metric, "") != ""])
                    for lab in ("positive", "decoy")}
            pos, neg = vals["positive"], vals["decoy"]
            row = {"stage": stage, "metric": metric, "n_positive": len(pos), "n_decoy": len(neg)}
            if len(pos) and len(neg):
                points = pr_curve(pos, neg)
                best = pick_cutoff(points, bm["target_precision"])
                win, n_groups = matched_win_rate(sub, metric, sign)
                row.update(auroc=round(auroc(pos, neg), 3),
                           average_precision=round(average_precision(points), 3),
                           matched_win_rate="" if win is None else round(win, 3),
                           n_matched_groups=n_groups)
                if best:
                    row.update(threshold=round(sign * best["cutoff"], 3),
                               precision=round(best["precision"], 3),
                               recall=round(best["recall"], 3), fpr=round(best["fpr"], 3))
                for p in points:
                    curves.append({"stage": stage, "metric": metric,
                                   "threshold": round(sign * p["cutoff"], 3),
                                   "precision": round(p["precision"], 3),
                                   "recall": round(p["recall"], 3), "fpr": round(p["fpr"], 3),
                                   "tp": p["tp"], "fp": p["fp"]})
                enough = min(len(pos), len(neg)) >= bm["min_per_class"]
                row["usable"] = str(bool(best) and enough)
                if best and enough and metric == cfg[f"stage{stage}"]["metric"]:
                    calibration[f"stage{stage}"] = {
                        "metric": metric, "threshold": row["threshold"],
                        "precision": row["precision"], "recall": row["recall"],
                        "n_positive": len(pos), "n_decoy": len(neg),
                        "target_precision": bm["target_precision"]}
            summary.append(row)
    # stage 3 scores the same tile/domain constructs as stage 2
    s2 = calibration.get("stage2")
    if s2 and cfg["stage3"]["metric"] == s2["metric"]:
        calibration["stage3"] = dict(s2, inherited_from="stage2")
    return summary, curves, calibration


SUMMARY_COLS = ["stage", "metric", "n_positive", "n_decoy", "auroc", "average_precision",
                "matched_win_rate", "n_matched_groups", "threshold", "precision", "recall",
                "fpr", "usable"]
CURVE_COLS = ["stage", "metric", "threshold", "precision", "recall", "fpr", "tp", "fp"]


# ---- affinity ladder -----------------------------------------------------------

def tighter(a: tuple[float, bool], b: tuple[float, bool]) -> bool:
    """True when Kd a is known to be lower than Kd b (b may be censored)."""
    (va, ca), (vb, cb) = a, b
    if ca:
        return False  # an upper-unknown Kd is never known to be the tighter one
    return va < vb or (cb and va <= vb)


def concordance(scores: list[float], kds: list[tuple[float, bool]],
                matched: list | None = None) -> tuple[float | None, int]:
    """Concordance index with censored Kds: of the pairs whose order is known,
    the share where the tighter binder scores higher (ties count half).
    With ``matched``, only pairs with equal matched values are counted."""
    good = comparable = 0.0
    for i in range(len(kds)):
        for j in range(len(kds)):
            if matched is not None and matched[i] != matched[j]:
                continue
            if i != j and tighter(kds[i], kds[j]):
                comparable += 1
                good += 1.0 if scores[i] > scores[j] else 0.5 if scores[i] == scores[j] else 0.0
    return (good / comparable if comparable else None), int(comparable)


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    rank = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable").astype(float)  # noqa: E731
    rx, ry = rank(np.asarray(x)), rank(np.asarray(y))
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


LADDER_COLS = ["series", "metric", "n_rows", "n_measured", "comparable_pairs", "c_index",
               "mod_matched_pairs", "c_index_mod_matched", "spearman_measured",
               "expected_order", "predicted_order"]


def ladder(rows: list[dict]) -> list[dict]:
    """Per series and metric: does the score order follow the measured Kd order?

    c_index uses every pair whose affinity order is known, censored Kds
    included. c_index_mod_matched counts only pairs whose modified residues add
    the same number of tokens (same chemistry, different sequence), which
    removes the token-count confound between modification states.
    spearman_measured correlates score with -log10(Kd) over rows with a
    measured (uncensored) Kd only. A series 'ALL' pools the within-series pairs.
    """
    with_kd = [r for r in rows if r.get("kd_um")]
    series = sorted({r["series"] for r in with_kd})
    out = []
    for metric in METRICS:
        sign = -1.0 if metric in LOWER_IS_BETTER else 1.0
        pooled_good = pooled_n = pooled_mg = pooled_mn = 0.0
        for name in series:
            sub = [r for r in with_kd if r["series"] == name and r.get(metric, "") != ""]
            kds = [parse_kd(r["kd_um"]) for r in sub]
            scores = [sign * float(r[metric]) for r in sub]
            c, n = concordance(scores, kds)
            matched = [r.get("mod_tokens") for r in sub]
            cm, nm = (concordance(scores, kds, matched) if all(m != "" and m is not None
                                                               for m in matched) else (None, 0))
            measured = [(s, k[0]) for s, k in zip(scores, kds) if not k[1]]
            rho = spearman([m[0] for m in measured], [-np.log10(m[1]) for m in measured])
            name_of = lambda r: r["note"] or r["units"].split(";")[-1]  # noqa: E731
            expected = sorted(range(len(sub)), key=lambda i: kds[i][0])
            predicted = sorted(range(len(sub)), key=lambda i: -scores[i])
            out.append({"series": name, "metric": metric, "n_rows": len(sub),
                        "n_measured": len(measured), "comparable_pairs": n,
                        "c_index": "" if c is None else round(c, 3),
                        "mod_matched_pairs": nm,
                        "c_index_mod_matched": "" if cm is None else round(cm, 3),
                        "spearman_measured": "" if rho is None else round(rho, 3),
                        "expected_order": " > ".join(name_of(sub[i]) for i in expected),
                        "predicted_order": " > ".join(name_of(sub[i]) for i in predicted)})
            if c is not None:
                pooled_good += c * n
                pooled_n += n
            if cm is not None:
                pooled_mg += cm * nm
                pooled_mn += nm
        if len(series) > 1:
            out.append({"series": "ALL", "metric": metric,
                        "n_rows": sum(r["n_rows"] for r in out if r["metric"] == metric),
                        "n_measured": sum(r["n_measured"] for r in out if r["metric"] == metric),
                        "comparable_pairs": int(pooled_n),
                        "c_index": round(pooled_good / pooled_n, 3) if pooled_n else "",
                        "mod_matched_pairs": int(pooled_mn),
                        "c_index_mod_matched": round(pooled_mg / pooled_mn, 3) if pooled_mn else "",
                        "spearman_measured": "", "expected_order": "", "predicted_order": ""})
    return out



# ---- comparing two weight sets on the same benchmark ------------------------------

COMPARE_SUMMARY_COLS = ["stage", "metric", "n_positive", "n_decoy", "auroc_ref", "auroc_alt",
                        "delta", "delta_ci_low", "delta_ci_high"]
COMPARE_LADDER_COLS = ["series", "metric", "comparable_pairs", "c_index_ref", "c_index_alt",
                       "delta", "delta_ci_low", "delta_ci_high", "mod_matched_pairs",
                       "c_index_mod_matched_ref", "c_index_mod_matched_alt"]


def _ci(values: list[float]) -> tuple[str, str]:
    vals = [v for v in values if v is not None and not np.isnan(v)]
    if len(vals) < 20:
        return "", ""
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(float(lo), 3), round(float(hi), 3)


def compare(ref: list[dict], alt: list[dict], n_boot: int = 2000,
            seed: int = 0) -> tuple[list[dict], list[dict], list[dict]]:
    """Same benchmark jobs scored under two weight sets (e.g. af3 vs af3_la).

    Only jobs scored under both are used, so differences come from the weights,
    not from missing jobs. Confidence intervals: percentile bootstrap over jobs
    (stratified by label for AUROC, within series for c-index), paired, so both
    models see the same resampled jobs. Returns (summary, ladder, per-job rows).
    """
    rng = np.random.default_rng(seed)
    a_by = {r["job"]: r for r in ref}
    b_by = {r["job"]: r for r in alt}
    jobs = [j for j in a_by if j in b_by]
    paired, summary, ladder_rows = [], [], []
    for j in jobs:
        row = {k: a_by[j][k] for k in ("job", "label", "stage", "series", "kd_um", "note")
               if k in a_by[j]}
        for m in METRICS:
            va, vb = a_by[j].get(m, ""), b_by[j].get(m, "")
            row[f"{m}_ref"], row[f"{m}_alt"] = va, vb
            row[f"{m}_delta"] = (round(float(vb) - float(va), 3)
                                 if va not in ("", None) and vb not in ("", None) else "")
        paired.append(row)

    def val(r, m):
        return -float(r[m]) if m in LOWER_IS_BETTER else float(r[m])

    labelled = [j for j in jobs if a_by[j].get("label") in ("positive", "decoy")]
    for stage in sorted({a_by[j]["stage"] for j in labelled}):
        sub = [j for j in labelled if a_by[j]["stage"] == stage
               and all(a_by[j].get(m, "") != "" and b_by[j].get(m, "") != "" for m in METRICS)]
        pos = [j for j in sub if a_by[j]["label"] == "positive"]
        neg = [j for j in sub if a_by[j]["label"] == "decoy"]
        if not pos or not neg:
            continue
        for m in METRICS:
            def au(by, p, n):
                return auroc(np.array([val(by[j], m) for j in p]), np.array([val(by[j], m) for j in n]))
            a0, b0 = au(a_by, pos, neg), au(b_by, pos, neg)
            boots = []
            for _ in range(n_boot):
                p = list(rng.choice(pos, len(pos)))
                n = list(rng.choice(neg, len(neg)))
                boots.append(au(b_by, p, n) - au(a_by, p, n))
            lo, hi = _ci(boots)
            summary.append({"stage": stage, "metric": m, "n_positive": len(pos), "n_decoy": len(neg),
                            "auroc_ref": round(a0, 3), "auroc_alt": round(b0, 3),
                            "delta": round(b0 - a0, 3), "delta_ci_low": lo, "delta_ci_high": hi})

    with_kd = [j for j in jobs if a_by[j].get("kd_um")]
    for name in sorted({a_by[j]["series"] for j in with_kd}):
        sub = [j for j in with_kd if a_by[j]["series"] == name]
        kds = {j: parse_kd(a_by[j]["kd_um"]) for j in sub}
        mt = {j: a_by[j].get("mod_tokens") for j in sub}
        has_mt = all(v not in ("", None) for v in mt.values())
        for m in METRICS:
            use = [j for j in sub if a_by[j].get(m, "") != "" and b_by[j].get(m, "") != ""]
            if len(use) < 2:
                continue

            def ci_of(by, js, matched=False):
                return concordance([val(by[j], m) for j in js], [kds[j] for j in js],
                                   [mt[j] for j in js] if matched else None)
            (ca, n), (cb, _) = ci_of(a_by, use), ci_of(b_by, use)
            (cma, nm), (cmb, _) = ((ci_of(a_by, use, True), ci_of(b_by, use, True))
                                   if has_mt else ((None, 0), (None, 0)))
            boots = []
            for _ in range(n_boot):
                js = list(rng.choice(use, len(use)))
                x, y = ci_of(a_by, js)[0], ci_of(b_by, js)[0]
                boots.append(None if x is None or y is None else y - x)
            lo, hi = _ci(boots)
            r3 = lambda v: "" if v is None else round(v, 3)  # noqa: E731
            ladder_rows.append({"series": name, "metric": m, "comparable_pairs": n,
                                "c_index_ref": r3(ca), "c_index_alt": r3(cb),
                                "delta": "" if ca is None or cb is None else round(cb - ca, 3),
                                "delta_ci_low": lo, "delta_ci_high": hi, "mod_matched_pairs": nm,
                                "c_index_mod_matched_ref": r3(cma),
                                "c_index_mod_matched_alt": r3(cmb)})
    return summary, ladder_rows, paired
