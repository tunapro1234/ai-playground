"""Static site generator for play.tunapro.xyz (ai-playground).

Reads site/registry.json plus live runs/*/metrics.jsonl, summary.json, and sample.txt,
and atomically builds site/dist/ (via site/dist-new rename swap) in the crisp minimal
style of sim.tunapro.xyz.

Run:
    make site
    .venv/bin/python site/build.py
"""

from __future__ import annotations

import html
import json
import math
import os
import pathlib
import shutil
import subprocess
import time
from datetime import datetime, timezone
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
SITE_DIR = ROOT / "site"
REGISTRY_PATH = SITE_DIR / "registry.json"
LIVE_DIR = SITE_DIR / "dist"
STAGE_DIR = SITE_DIR / "dist-new"

MENU = [
    ("index.html", "Home"),
    ("experiments.html", "Experiments"),
    ("methods.html", "Methods"),
    ("data.html", "Data"),
    ("research.html", "Research"),
]

VERDICT_COLOR = {
    "held": "good",
    "partial": "warn",
    "failed": "bad",
    "running": "warn",
    "queued": "idle",
    "root": "accent",
}


def esc(text: Any) -> str:
    return html.escape("" if text is None else str(text))


def fmt_num(val: float | None, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "-"
    return f"{val:.{digits}f}"


def fmt_dur(sec: float | None) -> str:
    if sec is None or sec <= 0:
        return "-"
    if sec < 90:
        return f"{sec:.0f} s"
    if sec < 7200:
        return f"{sec / 60:.0f} min"
    return f"{sec / 3600:.2f} h"


def fmt_tokens(n: int | float | None) -> str:
    if n is None or n <= 0:
        return "-"
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{n / 1e3:.0f}k"
    return str(int(n))


def git_short_rev() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def load_experiments(reg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    exps: list[dict[str, Any]] = []
    now = time.time()

    for entry in reg["experiments"]:
        run_dir = ROOT / entry["run_dir"]
        summary_path = run_dir / "summary.json"
        metrics_path = run_dir / "metrics.jsonl"
        sample_path = run_dir / "sample.txt"
        report_path = run_dir / entry.get("report_file", "report.json")

        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
        report_data = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else None
        metrics: list[dict[str, Any]] = []
        if metrics_path.exists():
            for line in metrics_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    try:
                        metrics.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass

        sample_text = sample_path.read_text(encoding="utf-8").strip() if sample_path.exists() else ""

        latest = metrics[-1] if metrics else None
        latest_iter = int(latest["iter"]) if latest else 0
        target_iters = int(entry.get("target_iters", 0))

        # Best record across metrics.jsonl (or summary)
        best_rec = None
        for r in metrics:
            if r.get("val_loss") is not None:
                if best_rec is None or r["val_loss"] < best_rec["val_loss"]:
                    best_rec = r

        best_val_loss = None
        best_bpb = None
        best_ppl = None
        best_top1 = None
        best_top5 = None
        best_iter = 0
        if summary and summary.get("best_val_loss") is not None:
            best_val_loss = float(summary["best_val_loss"])
            best_iter = int(summary.get("best_iter", latest_iter))
            bm = summary.get("best_val_metrics") or {}
            best_bpb = bm.get("bpb")
            best_ppl = bm.get("ppl")
            best_top1 = bm.get("top1_acc")
            best_top5 = bm.get("top5_acc")
        elif best_rec is not None:
            best_val_loss = float(best_rec["val_loss"])
            best_iter = int(best_rec["iter"])
            bm = best_rec.get("val_metrics") or {}
            best_bpb = bm.get("bpb")
            best_ppl = bm.get("ppl")
            best_top1 = bm.get("top1_acc")
            best_top5 = bm.get("top5_acc")

        if best_val_loss is not None:
            if best_ppl is None:
                best_ppl = math.exp(min(best_val_loss, 20.0))
            if best_bpb is None:
                bpt = (summary or {}).get("bytes_per_token") or (1.0 if entry["plane"] == "shakespeare_char" else None)
                if bpt:
                    best_bpb = best_val_loss / (math.log(2.0) * float(bpt))

        # Determine if actively running (metrics.jsonl updated within last 15 min & no final summary)
        is_live = False
        if summary is None and metrics_path.exists():
            mtime = metrics_path.stat().st_mtime
            is_live = (now - mtime) < 900 or len(metrics) > 0

        # Estimate tok/s from metrics or summary
        tok_s = None
        total_sec = None
        if summary and summary.get("total_time_sec"):
            total_sec = float(summary["total_time_sec"])
        elif report_data and report_data.get("elapsed_s"):
            total_sec = float(report_data["elapsed_s"])
        elif latest and latest.get("elapsed_sec"):
            total_sec = float(latest["elapsed_sec"])
        if len(metrics) >= 2:
            # Estimate steady tok/s from consecutive non-resumed eval points
            for a, b in zip(metrics[-2::-1], metrics[:0:-1]):
                dt = (b.get("elapsed_sec") or 0) - (a.get("elapsed_sec") or 0)
                dtok = (b.get("tokens_seen") or 0) - (a.get("tokens_seen") or 0)
                if dt > 10 and dtok > 0:
                    tok_s = dtok / dt
                    break

        latest_tokens = 0
        if latest and latest.get("tokens_seen") is not None:
            latest_tokens = int(latest["tokens_seen"])
        elif summary and summary.get("tokens_seen") is not None:
            latest_tokens = int(summary["tokens_seen"])
        elif summary and summary.get("train_config"):
            tc = summary["train_config"]
            tpi = tc.get("batch_size", 1) * tc.get("gradient_accumulation_steps", 1) * tc.get("block_size", 1)
            latest_tokens = latest_iter * tpi

        has_report_finish = report_data is not None or bool(entry.get("custom_verdict"))
        exps.append(
            {
                **entry,
                "summary": summary,
                "report_data": report_data,
                "metrics": metrics,
                "sample": sample_text,
                "latest_iter": latest_iter,
                "latest_tokens": latest_tokens,
                "best_iter": best_iter,
                "best_val_loss": best_val_loss,
                "best_bpb": best_bpb,
                "best_ppl": best_ppl,
                "best_top1": best_top1,
                "best_top5": best_top5,
                "total_sec": total_sec,
                "tok_s": tok_s,
                "peak_vram_mb": summary.get("peak_vram_mb") if summary else None,
                "gpu_name": (summary.get("gpu_name") if summary else None) or "NVIDIA GeForce RTX 3060",
                "params_total": (
                    (summary.get("num_params_total") if summary else None)
                    or int(entry.get("target_params_m", 0) * 1e6)
                ),
                "is_live": is_live,
                "finished": (summary is not None and (latest_iter >= target_iters or target_iters == 0)) or (summary is None and has_report_finish),
            }
        )

    by_id = {e["id"]: e for e in exps}

    # Compute parent deltas and verdicts
    for e in exps:
        parent = by_id.get(e["parent"]) if e["parent"] else None
        delta_bpb = None
        delta_bpb_matched = None
        matched_iter = None
        if parent and e["best_bpb"] is not None and parent["best_bpb"] is not None:
            delta_bpb = e["best_bpb"] - parent["best_bpb"]
        if parent and e["metrics"] and parent["metrics"]:
            p_by_iter = {int(r["iter"]): r for r in parent["metrics"] if (r.get("val_metrics") or {}).get("bpb")}
            for r in reversed(e["metrics"]):
                it = int(r["iter"])
                if it > 0 and it in p_by_iter and (r.get("val_metrics") or {}).get("bpb"):
                    matched_iter = it
                    delta_bpb_matched = r["val_metrics"]["bpb"] - p_by_iter[it]["val_metrics"]["bpb"]
                    break
        e["delta_bpb"] = delta_bpb
        e["delta_bpb_matched"] = delta_bpb_matched
        e["matched_iter"] = matched_iter

        if e.get("custom_verdict"):
            e["verdict"] = e["custom_verdict"]
        elif e["parent"] is None:
            e["verdict"] = "root"
        elif not e["metrics"] and e["summary"] is None and e["report_data"] is None:
            e["verdict"] = "queued"
        elif not e["finished"]:
            e["verdict"] = "running"
        elif delta_bpb is not None:
            direction = e.get("hypothesis_direction", "lower")
            min_change = float(e.get("hypothesis_min_change", 0.005))
            if direction == "higher":
                e["verdict"] = "held" if delta_bpb >= min_change else "failed"
            else:
                e["verdict"] = "held" if delta_bpb <= -min_change else "failed"
        else:
            e["verdict"] = "failed"

    return exps, by_id


def badge(verdict: str, extra: str = "") -> str:
    col = VERDICT_COLOR.get(verdict, "idle")
    label = f"{verdict} · {extra}" if extra else verdict
    return f'<span class="badge {col}"><span class="dot {col}"></span>{esc(label)}</span>'


def shell(title: str, active: str, body: str, side: str = "", extra_js: list[str] | None = None) -> str:
    menu_html = "".join(
        f'<a href="{href}" class="{"on" if href == active else ""}">{esc(label)}</a>'
        for href, label in MENU
    )
    search_html = (
        '<form class="search" role="search">'
        '<input id="q" type="search" placeholder="Search experiments" autocomplete="off" aria-label="Search experiments">'
        '<div id="hits" class="hits" hidden></div>'
        "</form>"
    )
    find_btn = (
        '<button class="find" type="button" aria-label="Search experiments" aria-expanded="false">'
        '<svg viewBox="0 0 20 20" width="18" height="18" aria-hidden="true">'
        '<circle cx="8.5" cy="8.5" r="5.5" fill="none" stroke="currentColor" stroke-width="1.7"/>'
        '<path d="M12.6 12.6 17 17" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/>'
        "</svg></button>"
    )
    brand = '<a class="brand" href="index.html">ai-playground</a>'
    top = f'<header class="top">{brand}{find_btn}{search_html}<nav class="menu">{menu_html}</nav></header>'

    if side:
        inner = (
            f'<div class="layout">'
            f'<nav class="side desktop">{side}</nav>'
            f'<div class="page">'
            f'<details class="side-mobile"><summary>All experiments</summary><nav class="side">{side}</nav></details>'
            f"{body}"
            f"</div></div>"
        )
    else:
        inner = f'<div class="page">{body}</div>'

    scripts = '<script src="search.js"></script>'
    for js in extra_js or []:
        scripts += f'<script src="{js}"></script>'

    return (
        '<!doctype html><html lang="en"><head>'
        '<meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta name="color-scheme" content="light">'
        '<meta name="robots" content="noindex">'
        f"<title>{esc(title)}</title>"
        '<link rel="stylesheet" href="style.css">'
        f"</head><body>{top}<main>{inner}</main>{scripts}</body></html>"
    )


def render_tree_svg(exps: list[dict[str, Any]], by_id: dict[str, dict[str, Any]]) -> str:
    """Left-to-right directed SVG tree compatible with tree.js pan/zoom canvas."""
    if not exps:
        return '<p class="empty">No experiments in this plane yet.</p>'

    ids = {e["id"] for e in exps}
    children: dict[str | None, list[dict[str, Any]]] = {}
    for e in exps:
        pid = e["parent"] if e["parent"] in ids else None
        children.setdefault(pid, []).append(e)

    box_w, box_h = 250, 82
    x_gap, y_gap = 150, 34
    coords: dict[str, tuple[int, int]] = {}
    leaf_y = [0]

    def place(node: dict[str, Any], depth: int) -> int:
        kids = children.get(node["id"], [])
        x = 24 + depth * (box_w + x_gap)
        if not kids:
            y = 24 + leaf_y[0] * (box_h + y_gap)
            leaf_y[0] += 1
        else:
            ys = [place(k, depth + 1) for k in kids]
            y = int(sum(ys) / len(ys))
        coords[node["id"]] = (x, y)
        return y

    for root in children.get(None, []):
        place(root, 0)

    max_x = max(x for x, _ in coords.values()) + box_w + 32
    max_y = max(y for _, y in coords.values()) + box_h + 32

    edges_svg = []
    for e in exps:
        pid = e["parent"]
        if pid in coords and e["id"] in coords:
            x1, y1 = coords[pid]
            x2, y2 = coords[e["id"]]
            sx, sy = x1 + box_w, y1 + box_h // 2
            ex, ey = x2, y2 + box_h // 2
            mx = (sx + ex) // 2
            edges_svg.append(
                f'<path class="edge" d="M {sx} {sy} C {mx} {sy}, {mx} {ey}, {ex} {ey}"/>'
                f'<polygon class="tip" points="{ex},{ey} {ex-7},{ey-4} {ex-7},{ey+4}"/>'
            )
            label = e.get("edge_label") or ""
            if label:
                lx, ly = (sx + ex) // 2, (sy + ey) // 2 - 8
                edges_svg.append(
                    f'<text class="label" x="{lx}" y="{ly}" text-anchor="middle">{esc(label)}</text>'
                )

    nodes_svg = []
    for e in exps:
        x, y = coords[e["id"]]
        v = e["verdict"]
        col = VERDICT_COLOR.get(v, "idle")
        cls = f"node {col}" + (" plan" if v == "queued" else "") + (" start" if v in ("held", "running") else "")
        if e.get("headline_metric"):
            stat = str(e["headline_metric"])[:34]
        elif e["best_bpb"] is not None:
            stat = f"bpb {e['best_bpb']:.4f} · ppl {e['best_ppl']:.2f}"
        elif v == "queued":
            stat = f"queued · {e['target_iters']:,} iters"
        else:
            stat = "starting..."

        sub2 = ""
        if e.get("headline_delta"):
            d_cls = "better" if v in ("held", "root") else ("worse" if v == "failed" else "")
            sub2 = f'<tspan class="{d_cls}">{esc(str(e["headline_delta"])[:36])}</tspan>'
        elif v == "running" and e["delta_bpb_matched"] is not None:
            d = e["delta_bpb_matched"]
            d_cls = "better" if d < 0 else "worse"
            sub2 = (
                f'step {e["latest_iter"]:,}/{e["target_iters"]:,} · '
                f'<tspan class="{d_cls}">Δbpb {d:+.4f}</tspan>'
            )
        elif e["delta_bpb"] is not None:
            d = e["delta_bpb"]
            d_cls = "better" if d < 0 else "worse"
            sub2 = f'<tspan class="{d_cls}">Δbpb {d:+.4f} vs parent</tspan>'
        else:
            sub2 = f"{e['model_family']} · {e['optimizer']}"

        nodes_svg.append(
            f'<a href="{e["id"]}.html"><g class="{cls}">'
            f'<rect x="{x}" y="{y}" width="{box_w}" height="{box_h}" rx="8"/>'
            f'<text class="b" x="{x+14}" y="{y+26}">{esc(e["title"][:30])}</text>'
            f'<text class="m" x="{x+14}" y="{y+48}">{esc(stat)}</text>'
            f'<text class="m" x="{x+14}" y="{y+67}">{sub2}</text>'
            f"</g></a>"
        )

    return (
        f'<div class="canvas"><div class="graph">'
        f'<svg viewBox="0 0 {max_x} {max_y}" style="min-width:{max_x}px" role="img" aria-label="Experiment tree">'
        + "".join(edges_svg)
        + "".join(nodes_svg)
        + "</svg></div></div>"
    )


def render_line_chart(
    series: list[tuple[str, str, list[tuple[float, float]]]],
    x_label: str,
    y_label: str,
    y_digits: int = 3,
    skip_zero_x: bool = True,
) -> str:
    """Minimal inline SVG line chart matching sim.tunapro.xyz's chart styling."""
    cleaned: list[tuple[str, str, list[tuple[float, float]]]] = []
    for name, cls, pts in series:
        fpts = [(x, y) for x, y in pts if (not skip_zero_x or x > 0) and y is not None and math.isfinite(y)]
        if len(fpts) >= 2:
            cleaned.append((name, cls, fpts))
    if not cleaned:
        return '<p class="note">Not enough evaluation points yet to plot this curve.</p>'

    xs = [x for _, _, pts in cleaned for x, _ in pts]
    ys = [y for _, _, pts in cleaned for _, y in pts]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmax <= xmin:
        xmax = xmin + 1.0
    pad_y = (ymax - ymin) * 0.08 if ymax > ymin else 0.1
    ymin -= pad_y
    ymax += pad_y

    w, h = 680, 260
    pl, pr, pt, pb = 62, 18, 16, 40
    pw, ph = w - pl - pr, h - pt - pb

    def sx(x: float) -> float:
        return pl + (x - xmin) / (xmax - xmin) * pw

    def sy(y: float) -> float:
        return pt + (1.0 - (y - ymin) / (ymax - ymin)) * ph

    grid = []
    for i in range(5):
        frac = i / 4
        yv = ymin + frac * (ymax - ymin)
        yp = sy(yv)
        grid.append(f'<line class="grid" x1="{pl}" y1="{yp:.1f}" x2="{w-pr}" y2="{yp:.1f}"/>')
        grid.append(
            f'<text class="axis" x="{pl-8}" y="{yp+4:.1f}" text-anchor="end">{yv:.{y_digits}f}</text>'
        )
    for i in range(5):
        frac = i / 4
        xv = xmin + frac * (xmax - xmin)
        xp = sx(xv)
        grid.append(
            f'<text class="axis" x="{xp:.1f}" y="{h-14}" text-anchor="middle">{xv:.0f}</text>'
        )
    grid.append(f'<text class="axis" x="{pl + pw / 2:.1f}" y="{h-1}" text-anchor="middle">{esc(x_label)}</text>')

    paths = []
    legend_parts = []
    for name, cls, pts in cleaned:
        d = " ".join(
            f'{"M" if i == 0 else "L"} {sx(x):.1f} {sy(y):.1f}' for i, (x, y) in enumerate(pts)
        )
        paths.append(f'<path class="line {cls}" d="{d}"/>')
        sw_cls = "model" if cls == "model" else ("parent" if cls == "parent" else "")
        legend_parts.append(f'<span><span class="swatch {sw_cls}"></span> {esc(name)}</span>')

    return (
        f'<div class="chart lines">'
        f'<div class="legend note" style="margin-bottom:8px">{"".join(legend_parts)}</div>'
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(y_label)}">'
        + "".join(grid)
        + "".join(paths)
        + "</svg></div>"
    )


def build_plane_picker(planes: list[dict[str, Any]], active_key: str) -> str:
    current = next((p["name"] for p in planes if p["key"] == active_key), "All planes")
    items = []
    for p in planes:
        cls = "on" if p["key"] == active_key else ""
        items.append(f'<li><a href="{p["page"]}" class="{cls}">{esc(p["name"])}</a></li>')
    all_cls = "on" if active_key == "all" else ""
    items.append(f'<li class="all"><a href="tree-all.html" class="{all_cls}">All planes</a></li>')
    return (
        f'<details class="plane-pick"><summary>{esc(current)}</summary>'
        f'<ul>{"".join(items)}</ul></details>'
    )


def build_home_page(
    reg: dict[str, Any],
    plane: dict[str, Any] | None,
    all_exps: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
    built_at: str,
) -> str:
    if plane is not None:
        exps = [e for e in all_exps if e["plane"] == plane["key"]]
        active_key = plane["key"]
        title = f"{plane['name']} — ai-playground"
        intro = (
            f'<section class="head">'
            f'<h1>{esc(plane["name"])}</h1>'
            f'<p class="sub">{esc(plane["question"])}</p>'
            f'<ol class="plane" style="margin-top:20px">'
            f'<li><small>Dataset</small>{esc(plane["dataset"])}</li>'
            f'<li><small>Budget</small>{esc(plane["budget"])}</li>'
            f'<li><small>Metric</small>{esc(plane["metric"])}</li>'
            f'<li><small>Reference bar</small>{esc(plane["bar"])}</li>'
            f"</ol></section>"
        )
    else:
        exps = list(all_exps)
        active_key = "all"
        title = "All planes — ai-playground"
        intro = (
            f'<section class="head">'
            f'<h1>All experiment planes</h1>'
            f'<p class="sub">{esc(reg["tagline"])}</p>'
            f"</section>"
        )

    # Best bpb KPI strip
    completed_or_running = [e for e in exps if e["best_bpb"] is not None]
    best_exp = min(completed_or_running, key=lambda x: x["best_bpb"]) if completed_or_running else None
    live_exps = [e for e in all_exps if e["verdict"] == "running"]

    kpis = [
        ("Experiments", str(len(exps)), f"{len([e for e in exps if e['finished']])} finished"),
        (
            "Best val bpb",
            fmt_num(best_exp["best_bpb"], 4) if best_exp else "-",
            f'<a href="{best_exp["id"]}.html">{esc(best_exp["title"])}</a>' if best_exp else "none yet",
        ),
        (
            "Best perplexity",
            fmt_num(best_exp["best_ppl"], 2) if best_exp else "-",
            f"top-1 {best_exp['best_top1'] * 100:.1f}%" if (best_exp and best_exp["best_top1"]) else "-",
        ),
        (
            "Live status",
            f"step {live_exps[0]['latest_iter']:,}" if live_exps else "Idle",
            f'<a href="{live_exps[0]["id"]}.html">{esc(live_exps[0]["title"])}</a>'
            if live_exps
            else f"Updated {built_at}",
        ),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><h3>{esc(h)}</h3><div class="v">{esc(v)}</div><div class="f">{f}</div></div>'
        for h, v, f in kpis
    )

    picker = build_plane_picker(reg["planes"], active_key)
    tree_svg = render_tree_svg(exps, by_id)
    legend_html = (
        '<div class="legend note">'
        '<span><span class="dot accent"></span> root baseline</span>'
        '<span><span class="dot good"></span> held (beat parent)</span>'
        '<span><span class="dot warn"></span> running live</span>'
        '<span><span class="dot bad"></span> failed</span>'
        '<span><span class="dot plan"></span> queued</span>'
        "</div>"
    )

    latest_rows = []
    for e in reversed(exps):
        sub = " · ".join(f"{k}: {v}" for k, v in list(e["changed"].items())[:2]) or e["question"]
        stat = (
            str(e["headline_metric"])
            if e.get("headline_metric")
            else (
                f"bpb {e['best_bpb']:.4f} (ppl {e['best_ppl']:.2f})"
                if e["best_bpb"] is not None
                else "queued"
            )
        )
        extra = f"{e['latest_iter']:,}/{e['target_iters']:,}" if e["verdict"] == "running" else ""
        latest_rows.append(
            f'<li class="b">'
            f'<span class="t"><a href="{e["id"]}.html">{esc(e["title"])}</a>'
            f'<small>{esc(sub)}</small></span>'
            f'<span class="s">{esc(stat)}</span>'
            f'{badge(e["verdict"], extra)}'
            f"</li>"
        )

    cards = (
        '<section class="panel"><div class="cards">'
        f'<a href="experiments.html"><b>{len(all_exps)} Experiments</b><small>Sortable table with bpb, ppl, speed, VRAM</small></a>'
        f'<a href="methods.html"><b>{len(reg["methods"])} Methods</b><small>Explicit implementations with pros and cons</small></a>'
        f'<a href="data.html"><b>{len(reg["datasets"])} Datasets</b><small>Token counts, bytes/token, HDD layout</small></a>'
        f'<a href="research.html"><b>Research &amp; RTX 3060</b><small>2025-2026 papers and live GPU profiling</small></a>'
        "</div></section>"
    )

    body = (
        intro
        + f'<section class="panel"><div class="kpis progress">{kpi_html}</div></section>'
        + f'<section class="panel"><h2 class="tree-title">Experiment tree</h2>'
        + f'<div class="tree-wrap">{picker}{tree_svg}</div>'
        + '<p class="note hint">Drag to pan, scroll or pinch to zoom. Click any node to open its curves and samples.</p>'
        + legend_html
        + "</section>"
        + f'<section class="panel"><h2>Runs in this plane</h2><ul class="rows">{"".join(latest_rows)}</ul></section>'
        + cards
    )
    return shell(title, "index.html", body, extra_js=["tree.js"])


def build_sidebar(all_exps: list[dict[str, Any]], current_id: str) -> str:
    parts = ["<h2>Experiments</h2>"]
    for e in reversed(all_exps):
        cls = "on" if e["id"] == current_id else ""
        bpb_txt = (
            str(e["headline_metric"])[:22]
            if e.get("headline_metric")
            else (f"bpb {e['best_bpb']:.4f}" if e["best_bpb"] is not None else e["verdict"])
        )
        parts.append(
            f'<a href="{e["id"]}.html" class="{cls}">'
            f'<b>{esc(e["title"])}</b>'
            f'<small class="cost">{esc(e["plane"])} · {esc(bpb_txt)}</small>'
            f"</a>"
        )
    return "".join(parts)


def build_experiment_header(e: dict[str, Any], by_id: dict[str, dict[str, Any]], active_tab: str) -> str:
    parent = by_id.get(e["parent"]) if e["parent"] else None
    parent_link = (
        f'Parent: <a href="{parent["id"]}.html">{esc(parent["title"])}</a>'
        if parent
        else "Root baseline (no parent)"
    )
    changed_html = ""
    if e["changed"]:
        lis = "".join(
            f"<li><b>{esc(k)}</b> <span>{esc(v)}</span></li>" for k, v in e["changed"].items()
        )
        changed_html = f'<ul class="changed">{lis}</ul>'

    extra = f"step {e['latest_iter']:,}/{e['target_iters']:,}" if e["verdict"] == "running" else ""
    facts = [
        ("Parameters", f"{e['params_total'] / 1e6:.2f}M" if e["params_total"] else "-"),
        ("Tokens seen", fmt_tokens(e["latest_tokens"])),
        ("Speed", f"{e['tok_s']:,.0f} tok/s" if e["tok_s"] else "-"),
        ("Peak VRAM", f"{e['peak_vram_mb'] / 1024:.2f} GB" if e["peak_vram_mb"] else "-"),
        ("Wall time", fmt_dur(e["total_sec"])),
        ("GPU", e["gpu_name"].replace("NVIDIA GeForce ", "")),
    ]
    facts_html = "".join(f"<div><dt>{esc(k)}</dt><dd>{esc(v)}</dd></div>" for k, v in facts)

    tab_defs = [
        (f"{e['id']}.html", "Overview & Curves", "overview"),
        (f"{e['id']}-samples.html", "Samples", "samples"),
        (f"{e['id']}-code.html", "Recipe Code", "code"),
    ]
    tabs_html = "".join(
        f'<a href="{href}" class="{"on" if key == active_tab else ""}">{esc(label)}</a>'
        for href, label, key in tab_defs
    )

    idle_tag = " · idle run" if e.get("idle_run") else ""
    return (
        f'<section class="head">'
        f'<h1>{esc(e["title"])}</h1>'
        f'<p class="lede">{parent_link} · {esc(e["date"])}{idle_tag}</p>'
        f"{changed_html}"
        f'<div class="hyp">{badge(e["verdict"], extra)}<span>{esc(e["hypothesis"])}</span></div>'
        f'<dl class="facts">{facts_html}</dl>'
        f'<div class="download"><a href="downloads/{e["id"]}.json" download>Download JSON bundle (metrics + summary + sample)</a></div>'
        f"</section>"
        f'<nav class="tabs">{tabs_html}</nav>'
    )


def build_experiment_pages(
    e: dict[str, Any],
    all_exps: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
) -> dict[str, str]:
    side = build_sidebar(all_exps, e["id"])
    parent = by_id.get(e["parent"]) if e["parent"] else None

    # 1) Overview & Curves page
    delta_txt = "-"
    delta_sub = "root baseline"
    if e["delta_bpb_matched"] is not None:
        delta_txt = f"{e['delta_bpb_matched']:+.4f}"
        delta_sub = f"vs parent at step {e['matched_iter']:,}"
    elif e["delta_bpb"] is not None:
        delta_txt = f"{e['delta_bpb']:+.4f}"
        delta_sub = "best vs parent best"

    if e.get("headline_metric") and e["best_bpb"] is None:
        kpis = [
            ("Headline result", str(e["headline_metric"]), e.get("headline_delta") or e["verdict"]),
            ("Verdict", e["verdict"].upper(), e.get("edge_label") or "controlled experiment"),
            ("Model / Backbone", e["model_family"], f"{e['params_total'] / 1e6:.2f}M params" if e["params_total"] else "-"),
            ("Wall time", fmt_dur(e["total_sec"]), e["optimizer"]),
        ]
    else:
        kpis = [
            ("Best val bpb", fmt_num(e["best_bpb"], 4), f"at step {e['best_iter']:,}" if e["best_bpb"] else "-"),
            ("Δbpb vs parent", delta_txt, delta_sub),
            ("Best perplexity", fmt_num(e["best_ppl"], 2), f"val loss {fmt_num(e['best_val_loss'], 4)}"),
            (
                "Top-1 / Top-5",
                f"{e['best_top1'] * 100:.1f}%" if e["best_top1"] else "-",
                f"top-5 {e['best_top5'] * 100:.1f}%" if e["best_top5"] else "-",
            ),
        ]
    kpi_html = "".join(
        f'<div class="kpi"><h3>{esc(h)}</h3><div class="v">{esc(v)}</div><div class="f">{esc(f)}</div></div>'
        for h, v, f in kpis
    )

    m = e["metrics"]
    pm = parent["metrics"] if parent else []

    def _tok_m(r: dict[str, Any]) -> float:
        if r.get("tokens_seen") is not None:
            return r["tokens_seen"] / 1e6
        return float(r["iter"])

    bpb_series = [
        (
            e["title"],
            "model",
            [(_tok_m(r), (r.get("val_metrics") or {}).get("bpb")) for r in m],
        )
    ]
    if pm:
        bpb_series.append(
            (
                f"{parent['title']} (parent)",
                "parent",
                [(_tok_m(r), (r.get("val_metrics") or {}).get("bpb")) for r in pm],
            )
        )

    loss_series = [
        ("Validation loss", "model", [(r["iter"], r.get("val_loss")) for r in m]),
        ("Train loss", "real", [(r["iter"], r.get("train_loss")) for r in m]),
    ]
    if pm:
        loss_series.append(("Parent val loss", "parent", [(r["iter"], r.get("val_loss")) for r in pm]))

    acc_series = [
        ("Top-1 acc (%)", "model", [(_tok_m(r), (r.get("val_metrics") or {}).get("top1_acc") * 100) for r in m if (r.get("val_metrics") or {}).get("top1_acc") is not None]),
        ("Top-5 acc (%)", "real", [(_tok_m(r), (r.get("val_metrics") or {}).get("top5_acc") * 100) for r in m if (r.get("val_metrics") or {}).get("top5_acc") is not None]),
    ]
    if pm:
        acc_series.append(
            ("Parent top-1 (%)", "parent", [(_tok_m(r), (r.get("val_metrics") or {}).get("top1_acc") * 100) for r in pm if (r.get("val_metrics") or {}).get("top1_acc") is not None])
        )

    logz_series = [
        ("Mean (log Z)^2", "model", [(r["iter"], (r.get("val_metrics") or {}).get("mean_log_z_sq")) for r in m]),
    ]
    if pm:
        logz_series.append(
            ("Parent (log Z)^2", "parent", [(r["iter"], (r.get("val_metrics") or {}).get("mean_log_z_sq")) for r in pm])
        )

    # Checkpoint milestone table
    p_by_iter = {int(r["iter"]): r for r in pm}
    milestone_rows_clean = []
    for r in m:
        it = int(r["iter"])
        vm = r.get("val_metrics") or {}
        pb = (p_by_iter.get(it, {}).get("val_metrics") or {}).get("bpb")
        db = f"{vm['bpb'] - pb:+.4f}" if (vm.get("bpb") and pb) else "-"
        db_cls = "up" if (vm.get("bpb") and pb and vm["bpb"] < pb) else ""
        t1 = f"{vm['top1_acc'] * 100:.1f}%" if vm.get("top1_acc") is not None else "-"
        lr_s = f"{r['lr']:.5f}" if r.get("lr") is not None else "-"
        milestone_rows_clean.append(
            f"<tr><td>{it:,}</td><td>{fmt_tokens(r.get('tokens_seen'))}</td>"
            f"<td>{fmt_num(r.get('train_loss'), 4)}</td><td>{fmt_num(r.get('val_loss'), 4)}</td>"
            f"<td>{fmt_num(vm.get('ppl'), 2)}</td><td>{fmt_num(vm.get('bpb'), 4)}</td>"
            f'<td class="{db_cls}">{db}</td><td>{t1}</td><td>{lr_s}</td></tr>'
        )

    plan_html = ""
    if e.get("question") or e.get("reasoning"):
        q_part = f"<p><b>Question:</b> {esc(e['question'])}</p>" if e.get("question") else ""
        r_part = f"<p><b>Reasoning:</b> {esc(e['reasoning'])}</p>" if e.get("reasoning") else ""
        plan_html = f'<section class="panel"><h2>Preregistered Plan</h2>{q_part}{r_part}</section>'

    report_html = ""
    if e.get("report_data") is not None:
        pretty_rep = json.dumps(e["report_data"], indent=2)
        if len(pretty_rep) > 12000:
            pretty_rep = pretty_rep[:12000] + "\n... (truncated; download full JSON bundle above)"
        report_html = f'<section class="panel"><h2>Empirical Report JSON</h2><pre class="prompt">{esc(pretty_rep)}</pre></section>'

    charts_html = ""
    if m:
        charts_html = (
            f'<section class="panel"><h2>Validation bits-per-byte vs tokens seen</h2>'
            + '<p class="note">Lower is better. Dashed grey line is the parent baseline on identical data.</p>'
            + render_line_chart(bpb_series, "Tokens seen (millions)", "Validation bpb", y_digits=3)
            + "</section>"
            + f'<section class="panel"><h2>Train vs validation loss</h2>'
            + '<p class="note">Divergence between train and validation curves flags overfitting.</p>'
            + render_line_chart(loss_series, "Training step", "Loss (nats)", y_digits=2)
            + "</section>"
            + f'<section class="panel"><h2>Next-token accuracy (Top-1 &amp; Top-5)</h2>'
            + render_line_chart(acc_series, "Tokens seen (millions)", "Accuracy (%)", y_digits=1)
            + "</section>"
            + f'<section class="panel"><h2>Logit magnitude stability (mean log Z²)</h2>'
            + render_line_chart(logz_series, "Training step", "Mean (log Z)^2", y_digits=1)
            + "</section>"
            + '<section class="panel"><h2>Evaluation log</h2>'
            + (
                '<div class="table-wrap"><table><thead><tr>'
                "<th>Step</th><th>Tokens</th><th>Train</th><th>Val</th><th>PPL</th><th>BPB</th><th>ΔBPB</th><th>Top-1</th><th>LR</th>"
                f'</tr></thead><tbody>{"".join(milestone_rows_clean)}</tbody></table></div>'
                if milestone_rows_clean
                else '<p class="note">No evaluation points recorded yet.</p>'
            )
            + "</section>"
        )

    overview_body = (
        build_experiment_header(e, by_id, "overview")
        + f'<section class="panel"><div class="kpis">{kpi_html}</div></section>'
        + plan_html
        + f'<section class="panel"><h2>Abstract</h2><p>{esc(e["abstract"])}</p></section>'
        + report_html
        + charts_html
    )

    # 2) Samples page
    sample_block = (
        f'<pre class="prompt">{esc(e["sample"])}</pre>'
        if e["sample"]
        else '<p class="note">Sample text is generated automatically from the best checkpoint once training completes.</p>'
    )
    parent_sample_html = ""
    if parent and parent["sample"]:
        parent_sample_html = (
            f'<section class="panel"><h2>Parent baseline sample ({esc(parent["title"])})</h2>'
            f'<pre class="prompt">{esc(parent["sample"])}</pre></section>'
        )
    samples_body = (
        build_experiment_header(e, by_id, "samples")
        + f'<section class="panel"><h2>Best checkpoint sample</h2>{sample_block}</section>'
        + parent_sample_html
    )

    # 3) Code page
    recipe_path = ROOT / e["recipe"]
    recipe_code = recipe_path.read_text(encoding="utf-8") if recipe_path.exists() else "# Recipe file not found"
    lines = recipe_code.splitlines()
    linenos = "\n".join(str(i) for i in range(1, len(lines) + 1))
    code_html = (
        '<div id="file"><div class="hl"><table><tr>'
        f'<td class="linenos"><pre>{linenos}</pre></td>'
        f"<td><pre>{esc(recipe_code)}</pre></td>"
        "</tr></table></div></div>"
    )
    comp_html = ""
    comps = ((e["summary"] or {}).get("extra_meta") or {}).get("components")
    if comps:
        comp_rows = "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in comps.items())
        comp_html = f'<section class="panel"><h2>Recorded components</h2><dl class="pairs">{comp_rows}</dl></section>'
    code_body = (
        build_experiment_header(e, by_id, "code")
        + comp_html
        + f'<section class="panel"><h2>Experiment recipe ({esc(e["recipe"])})</h2>{code_html}</section>'
    )

    return {
        f"{e['id']}.html": shell(f"{e['title']} — ai-playground", "experiments.html", overview_body, side=side),
        f"{e['id']}-samples.html": shell(f"{e['title']} · Samples", "experiments.html", samples_body, side=side),
        f"{e['id']}-code.html": shell(f"{e['title']} · Code", "experiments.html", code_body, side=side),
    }


def build_experiments_list(all_exps: list[dict[str, Any]]) -> str:
    planes = sorted({e["plane"] for e in all_exps})
    verdicts = sorted({e["verdict"] for e in all_exps})

    plane_opts = '<option value="">All planes</option>' + "".join(
        f'<option value="{esc(p)}">{esc(p)}</option>' for p in planes
    )
    verdict_opts = '<option value="">All statuses</option>' + "".join(
        f'<option value="{esc(v)}">{esc(v)}</option>' for v in verdicts
    )

    rows_html = []
    for e in reversed(all_exps):
        text_blob = " ".join(
            [e["id"], e["title"], e["plane"], e["model_family"], e["optimizer"], e["verdict"], e["abstract"]]
        ).lower()
        db_val = e["delta_bpb_matched"] if e["delta_bpb_matched"] is not None else e["delta_bpb"]
        bpb_cell = fmt_num(e["best_bpb"], 4) if e["best_bpb"] is not None else esc(e.get("headline_metric") or "-")
        db_str = f"{db_val:+.4f}" if db_val is not None else esc(e.get("headline_delta") or "-")
        db_cls = "n up" if (db_val is not None and db_val < 0) else "n"
        tok_s_str = f"{e['tok_s']:,.0f}" if e["tok_s"] else "-"
        params_str = f"{e['params_total'] / 1e6:.2f}M" if e["params_total"] else "-"
        rows_html.append(
            f'<tr data-plane="{esc(e["plane"])}" data-verdict="{esc(e["verdict"])}" data-text="{esc(text_blob)}">'
            f'<td data-v="{esc(e["date"])}">{esc(e["date"])}</td>'
            f'<td class="name"><a href="{e["id"]}.html">{esc(e["title"])}</a></td>'
            f"<td>{esc(e['plane'])}</td>"
            f"<td>{esc(e['model_family'])}</td>"
            f"<td>{esc(e['optimizer'])}</td>"
            f'<td class="n" data-v="{e["params_total"] or ""}">{params_str}</td>'
            f'<td class="n" data-v="{e["latest_tokens"] or ""}">{fmt_tokens(e["latest_tokens"])}</td>'
            f'<td class="n" data-v="{e["best_bpb"] if e["best_bpb"] is not None else ""}">{bpb_cell}</td>'
            f'<td class="{db_cls}" data-v="{db_val if db_val is not None else ""}">{db_str}</td>'
            f'<td class="n" data-v="{e["best_ppl"] if e["best_ppl"] is not None else ""}">{fmt_num(e["best_ppl"], 2)}</td>'
            f'<td class="n" data-v="{e["tok_s"] if e["tok_s"] is not None else ""}">{tok_s_str}</td>'
            f'<td>{badge(e["verdict"])}</td>'
            f"</tr>"
        )

    body = (
        '<section class="head"><h1>Experiments</h1>'
        '<p class="sub">Every experiment compared on tokenizer-independent bits-per-byte under matched parameter and token budgets.</p></section>'
        '<section class="panel list">'
        '<div class="filters">'
        f'<label>Plane<select data-key="plane">{plane_opts}</select></label>'
        f'<label>Status<select data-key="verdict">{verdict_opts}</select></label>'
        '<label>Filter<input type="search" data-key="text" placeholder="Muon, xIELU, WikiText..."></label>'
        '<span class="count"></span>'
        "</div>"
        '<details class="columns"><summary>Columns</summary><div class="ticks"></div></details>'
        '<div class="table-wrap"><table><thead><tr>'
        '<th data-default="1">Date</th>'
        '<th data-default="1">Experiment</th>'
        '<th data-default="1">Plane</th>'
        '<th data-default="1">Model</th>'
        '<th data-default="1">Optimizer</th>'
        '<th data-default="1">Params</th>'
        '<th data-default="1">Tokens</th>'
        '<th data-default="1">Best BPB</th>'
        '<th data-default="1">ΔBPB</th>'
        '<th data-default="1">PPL</th>'
        '<th data-default="1">tok/s</th>'
        '<th data-default="1">Status</th>'
        f'</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>'
        "</section>"
    )
    return shell("Experiments — ai-playground", "experiments.html", body, extra_js=["list.js"])


def build_methods_page(reg: dict[str, Any]) -> str:
    items = []
    for m in reg["methods"]:
        plus = "".join(f"<li>{esc(p)}</li>" for p in m["plus"])
        minus = "".join(f"<li>{esc(c)}</li>" for c in m["minus"])
        dot = "good" if m["status"] == "Implemented" else "plan"
        items.append(
            f'<li><div class="name"><b>{esc(m["name"])}</b>'
            f'<small>{esc(m["kind"])}</small>'
            f'<small class="disk"><span class="dot {dot}"></span>{esc(m["status"])}</small></div>'
            f'<div class="what"><p>{esc(m["summary"])}</p>'
            f'<div class="pm"><ul class="plus">{plus}</ul><ul class="minus">{minus}</ul></div>'
            f"</div></li>"
        )
    body = (
        '<section class="head"><h1>Methods</h1>'
        '<p class="sub">Explicit, inspectable building blocks implemented beside fast GPU toggles and verified with unit tests.</p></section>'
        f'<section class="panel"><ul class="items">{"".join(items)}</ul></section>'
    )
    return shell("Methods — ai-playground", "methods.html", body)


def build_data_page(reg: dict[str, Any]) -> str:
    items = []
    for d in reg["datasets"]:
        plus = "".join(f"<li>{esc(p)}</li>" for p in d["plus"])
        minus = "".join(f"<li>{esc(c)}</li>" for c in d["minus"])
        items.append(
            f'<li><div class="name"><b>{esc(d["name"])}</b>'
            f'<small>{esc(d["tokens_train"])}</small>'
            f'<small>val: {esc(d["tokens_val"])} · {d["bytes_per_token"]:.3f} B/tok</small>'
            f'<small class="disk"><span class="dot good"></span>{esc(d["disk"])}</small></div>'
            f'<div class="what"><p>{esc(d["summary"])}</p>'
            f'<div class="pm"><ul class="plus">{plus}</ul><ul class="minus">{minus}</ul></div>'
            f"</div></li>"
        )
    body = (
        '<section class="head"><h1>Datasets</h1>'
        '<p class="sub">Tokenized memmap datasets stored on HDD and streamed via pinned uint16 staging.</p></section>'
        f'<section class="panel"><ul class="items">{"".join(items)}</ul></section>'
    )
    return shell("Data — ai-playground", "data.html", body)


def build_research_page(reg: dict[str, Any]) -> str:
    bench_rows = "".join(
        f'<tr><td><b>{esc(b["label"])}</b></td><td>{esc(b["value"])}</td><td class="note">{esc(b["note"])}</td></tr>'
        for b in reg["gpu_benchmarks"]
    )
    paper_rows = "".join(
        f'<li><span class="t">{esc(p["title"])}</span><span class="tag">{esc(p["tag"])}</span>'
        f'<small>{esc(p["meta"])}</small><p>{esc(p["finding"])}</p></li>'
        for p in reg["papers"]
    )
    body = (
        '<section class="head"><h1>Research &amp; Hardware Notes</h1>'
        '<p class="sub">Empirical RTX 3060 (Ampere sm_86) kernel profiling and 2024-2026 frontier mechanisms selected for 50M-150M single-GPU pretraining.</p></section>'
        '<section class="panel"><h2>Measured RTX 3060 ceilings &amp; profiling</h2>'
        f'<div class="table-wrap"><table><thead><tr><th>Measurement</th><th>Result</th><th>Takeaway</th></tr></thead><tbody>{bench_rows}</tbody></table></div></section>'
        f'<section class="panel"><h2>Frontier papers tracked</h2><ul class="papers">{paper_rows}</ul></section>'
    )
    return shell("Research — ai-playground", "research.html", body)


def main() -> None:
    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    all_exps, by_id = load_experiments(reg)
    built_at = datetime.now(timezone.utc).astimezone().strftime("%H:%M")
    commit = git_short_rev()

    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    STAGE_DIR.mkdir(parents=True)
    (STAGE_DIR / "downloads").mkdir()

    # Copy static assets
    for fname in ("style.css", "tree.js", "search.js", "list.js"):
        shutil.copy2(SITE_DIR / fname, STAGE_DIR / fname)
    shutil.copytree(SITE_DIR / "fonts", STAGE_DIR / "fonts")

    # Home & plane pages
    for plane in reg["planes"]:
        (STAGE_DIR / plane["page"]).write_text(
            build_home_page(reg, plane, all_exps, by_id, built_at), encoding="utf-8"
        )
    (STAGE_DIR / "tree-all.html").write_text(
        build_home_page(reg, None, all_exps, by_id, built_at), encoding="utf-8"
    )

    # Top-level sections
    (STAGE_DIR / "experiments.html").write_text(build_experiments_list(all_exps), encoding="utf-8")
    (STAGE_DIR / "methods.html").write_text(build_methods_page(reg), encoding="utf-8")
    (STAGE_DIR / "data.html").write_text(build_data_page(reg), encoding="utf-8")
    (STAGE_DIR / "research.html").write_text(build_research_page(reg), encoding="utf-8")

    # Per-experiment pages & JSON downloads
    search_items = []
    manifest = []
    for e in all_exps:
        for fname, content in build_experiment_pages(e, all_exps, by_id).items():
            (STAGE_DIR / fname).write_text(content, encoding="utf-8")

        bundle = {
            "id": e["id"],
            "title": e["title"],
            "plane": e["plane"],
            "parent": e["parent"],
            "verdict": e["verdict"],
            "question": e["question"],
            "hypothesis": e["hypothesis"],
            "changed": e["changed"],
            "abstract": e["abstract"],
            "git_commit": commit,
            "summary": e["summary"],
            "report": e["report_data"],
            "metrics": e["metrics"],
            "sample": e["sample"],
        }
        (STAGE_DIR / "downloads" / f"{e['id']}.json").write_text(
            json.dumps(bundle, indent=2), encoding="utf-8"
        )
        bpb_str = f"bpb {e['best_bpb']:.4f}" if e["best_bpb"] is not None else e["verdict"]
        search_items.append(
            {
                "href": f"{e['id']}.html",
                "title": e["title"],
                "sub": f"{e['plane']} · {bpb_str} · {e['verdict']}",
                "text": " ".join(
                    [
                        e["id"],
                        e["title"],
                        e["plane"],
                        e["model_family"],
                        e["optimizer"],
                        e["verdict"],
                        e["question"],
                        e["hypothesis"],
                        e["abstract"],
                        " ".join(f"{k} {v}" for k, v in e["changed"].items()),
                    ]
                ).lower(),
            }
        )
        manifest.append(
            {
                "id": e["id"],
                "title": e["title"],
                "plane": e["plane"],
                "parent": e["parent"],
                "verdict": e["verdict"],
                "best_bpb": e["best_bpb"],
                "best_ppl": e["best_ppl"],
                "delta_bpb": e["delta_bpb_matched"] if e["delta_bpb_matched"] is not None else e["delta_bpb"],
                "download": f"downloads/{e['id']}.json",
            }
        )

    (STAGE_DIR / "search.json").write_text(json.dumps(search_items), encoding="utf-8")
    (STAGE_DIR / "experiments.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Ensure nginx (www-data) can read everything
    for p in STAGE_DIR.rglob("*"):
        os.chmod(p, 0o755 if p.is_dir() else 0o644)
    os.chmod(STAGE_DIR, 0o755)

    # Atomic swap into site/dist
    backup = SITE_DIR / "dist-old"
    if backup.exists():
        shutil.rmtree(backup)
    if LIVE_DIR.exists():
        LIVE_DIR.rename(backup)
    STAGE_DIR.rename(LIVE_DIR)
    if backup.exists():
        shutil.rmtree(backup)

    print(f"Built play.tunapro.xyz static site -> {LIVE_DIR} ({len(all_exps)} experiments)")


if __name__ == "__main__":
    main()
