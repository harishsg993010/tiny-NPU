#!/usr/bin/env python3
"""Generate a standalone HTML teaching report from a Graph Mode run.

Inputs in --datadir:
  trace.csv              instruction-level trace (cycle,pc,opcode,event)
  perf.csv               per-sample hardware performance counters
  eval_labels.bin        uint8 labels (optional)
  npu_predictions.bin    uint8 NPU predictions
  npu_logits.bin         int8 NPU logits
  int8_ref_logits.bin    int8 Python INT8 reference logits
  float_pred.bin         uint8 FP32 baseline predictions (optional)
  io_meta.txt            output_size=...

The report contains:
  - accuracy: NPU vs exact INT8 reference vs ideal float
  - confusion matrix
  - performance counter breakdown
  - interactive-style instruction timeline (PC/opcode segments scaled by cycles)
"""
import argparse
import csv
import html
import json
import os
from collections import defaultdict

import numpy as np

OPCODE_NAMES = {
    0x00: "END",
    0x01: "BARRIER",
    0x10: "DMA_LOAD",
    0x11: "DMA_STORE",
    0x12: "DMA_STRIDED",
    0x20: "GEMM",
    0x30: "EW_ADD",
    0x31: "EW_MUL",
    0x32: "EW_SUB",
    0x38: "RELU",
    0x39: "EW_MIN",
    0x3A: "EW_MAX",
    0x40: "SOFTMAX",
    0x50: "REDUCE_SUM",
    0x51: "REDUCE_MAX",
    0x52: "REDUCE_MEAN",
    0x58: "EXP",
    0x59: "LOG",
    0x5A: "SQRT",
    0x5B: "RSQRT",
    0x60: "GATHER",
    0x68: "SLICE",
    0x69: "CONCAT",
    0x6A: "PAD",
    0x70: "AVGPOOL2D",
    0x71: "MAXPOOL2D",
    0x72: "RESIZE_NEAREST",
    0x78: "PREFETCH",
    0x7A: "CAST",
}


def opcode_class(op):
    if op in (0x10, 0x11, 0x12, 0x78):
        return "dma"
    if op == 0x20:
        return "gemm"
    if 0x30 <= op <= 0x3A or op == 0x38:
        return "ew"
    if op == 0x40:
        return "softmax"
    if op == 0x00 or op == 0x01:
        return "ctrl"
    return "other"


COLORS = {
    "dma": "#3b82f6",
    "gemm": "#f97316",
    "ew": "#a855f7",
    "softmax": "#ef4444",
    "ctrl": "#64748b",
    "other": "#14b8a6",
}


def read_uint8(path):
    if not os.path.exists(path):
        return None
    return np.fromfile(path, dtype=np.uint8)


def read_int8(path):
    if not os.path.exists(path):
        return None
    return np.fromfile(path, dtype=np.int8)


def read_perf(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_trace(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                rows.append({
                    "cycle": int(row["cycle"]),
                    "pc": int(row["pc"]),
                    "opcode": int(row["opcode"]),
                    "event": row.get("event", ""),
                })
            except (KeyError, ValueError):
                continue
    return rows


def read_io_meta(path):
    meta = {}
    if not os.path.exists(path):
        return meta
    with open(path) as f:
        for line in f:
            line = line.strip()
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k] = v
    return meta


def build_segments(trace_rows):
    """Convert trace rows into (start, duration, pc, opcode, event) segments."""
    if not trace_rows:
        return [], 0
    # Keep the last event at each cycle for the same (pc, opcode) to avoid noise
    events = []
    for r in trace_rows:
        events.append(r)
    max_cycle = max(r["cycle"] for r in events)
    # Ensure done cycle is the end
    segments = []
    for i, r in enumerate(events[:-1]):
        nxt = events[i + 1]["cycle"]
        dur = nxt - r["cycle"]
        if dur <= 0:
            continue
        segments.append({
            "start": r["cycle"],
            "dur": dur,
            "pc": r["pc"],
            "opcode": r["opcode"],
            "event": r["event"],
        })
    # Merge adjacent segments with same pc/opcode/event
    merged = []
    for seg in segments:
        if (merged and merged[-1]["pc"] == seg["pc"]
                and merged[-1]["opcode"] == seg["opcode"]
                and merged[-1]["event"] == seg["event"]):
            merged[-1]["dur"] += seg["dur"]
        else:
            merged.append(dict(seg))
    total = max_cycle
    return merged, total


def fmt_int(v):
    try:
        return f"{int(float(v)):,}"
    except (ValueError, TypeError):
        return str(v)


def make_report(datadir, title="tiny-npu Graph Mode Report"):
    io_meta = read_io_meta(os.path.join(datadir, "io_meta.txt"))
    out_size = int(io_meta.get("output_size", 10))
    npu_pred = read_uint8(os.path.join(datadir, "npu_predictions.bin"))
    labels = read_uint8(os.path.join(datadir, "eval_labels.bin"))
    float_pred = read_uint8(os.path.join(datadir, "float_pred.bin"))
    npu_logits = read_int8(os.path.join(datadir, "npu_logits.bin"))
    ref_logits = read_int8(os.path.join(datadir, "int8_ref_logits.bin"))
    perf_rows = read_perf(os.path.join(datadir, "perf.csv"))
    trace_rows = read_trace(os.path.join(datadir, "trace.csv"))

    if npu_pred is None:
        raise FileNotFoundError(f"Missing npu_predictions.bin in {datadir}")
    n = len(npu_pred)
    if n == 0 or out_size <= 0:
        raise ValueError('Report requires at least one inference output')
    expected_logits = n * out_size
    if npu_logits is None or len(npu_logits) != expected_logits:
        raise ValueError(f'Expected exactly {expected_logits} bytes in npu_logits.bin')
    if ref_logits is None or len(ref_logits) < expected_logits or len(ref_logits) % out_size:
        raise ValueError(f'Expected at least {n} complete outputs in int8_ref_logits.bin')
    if labels is not None:
        labels = labels[:n]
    if float_pred is not None:
        float_pred = float_pred[:n]

    npu_acc = None
    float_acc = None
    labels_per_class = defaultdict(int)
    npu_correct_per_class = defaultdict(int)
    confusion = np.zeros((out_size, out_size), dtype=int)
    if labels is not None and len(labels) == n:
        npu_acc = float((npu_pred == labels).mean() * 100.0)
        for t, p in zip(labels, npu_pred):
            labels_per_class[int(t)] += 1
            if t == p:
                npu_correct_per_class[int(t)] += 1
            if int(t) < out_size and int(p) < out_size:
                confusion[int(t), int(p)] += 1
        if float_pred is not None and len(float_pred) == n:
            float_acc = float((float_pred == labels).mean() * 100.0)

    mismatch_elems = int(np.count_nonzero(npu_logits != ref_logits[:expected_logits]))
    bit_exact = (mismatch_elems == 0)

    # Performance summary
    perf_keys = [
        ("total_cycles", "Total"),
        ("gemm_cycles", "GEMM"),
        ("dma_cycles", "DMA"),
        ("ew_cycles", "EW/ReLU"),
        ("softmax_cycles", "Softmax"),
        ("overlap_cycles", "DMA||GEMM overlap"),
        ("stall_cycles", "Stall"),
    ]
    perf_avgs = {}
    for key, _ in perf_keys:
        vals = []
        for r in perf_rows:
            try:
                vals.append(float(r.get(key, 0)))
            except (ValueError, TypeError):
                pass
        perf_avgs[key] = (sum(vals) / len(vals)) if vals else 0.0

    segments, trace_total = build_segments(trace_rows)
    class_totals = defaultdict(int)
    for seg in segments:
        class_totals[opcode_class(seg["opcode"])] += seg["dur"]

    # ---- HTML ----
    def card(label, value, sub=""):
        return f"""
        <div class="card">
          <div class="card-label">{html.escape(label)}</div>
          <div class="card-value">{html.escape(str(value))}</div>
          <div class="card-sub">{html.escape(sub)}</div>
        </div>"""

    acc_cards = card("Samples", n)
    if npu_acc is not None:
        acc_cards += card("NPU accuracy", f"{npu_acc:.2f}%", "INT8 hardware")
    if float_acc is not None:
        acc_cards += card("Float baseline accuracy", f"{float_acc:.2f}%",
                          "same MLP architecture, FP32 training")
    if bit_exact is not None:
        acc_cards += card("Bit-exact vs Python INT8 reference",
                          "PASS" if bit_exact else "FAIL",
                          f"{mismatch_elems} mismatched logit elements")

    perf_cards = card("Avg cycles / sample", f"{perf_avgs['total_cycles']:.1f}")
    perf_cards += card("Avg GEMM cycles", f"{perf_avgs['gemm_cycles']:.1f}")
    perf_cards += card("Avg DMA cycles", f"{perf_avgs['dma_cycles']:.1f}")
    perf_cards += card("Avg EW/ReLU cycles", f"{perf_avgs['ew_cycles']:.1f}")

    # Class accuracy bars
    class_rows_html = []
    if labels is not None and len(labels) == n and labels_per_class:
        for c in range(out_size):
            tot = labels_per_class.get(c, 0)
            if tot == 0:
                continue
            acc = 100.0 * npu_correct_per_class.get(c, 0) / tot
            class_rows_html.append(
                f"<tr><td>{c}</td><td>{tot}</td>"
                f"<td>{npu_correct_per_class.get(c, 0)}</td>"
                f"<td>{acc:.1f}%</td>"
                f"<td><div class='mini-bar'><span style='width:{acc:.1f}%'></span></div></td></tr>")

    confusion_html = ""
    if labels is not None and len(labels) == n:
        head = "".join(f"<th>{c}</th>" for c in range(out_size))
        body = ""
        for t in range(out_size):
            cells = "".join(
                f"<td class='{'diag' if t == p else ('off' if confusion[t, p] else '')}'>"
                f"{confusion[t, p]}</td>" for p in range(out_size))
            body += f"<tr><th>true {t}</th>{cells}</tr>"
        confusion_html = f"""
        <h3>Confusion matrix (rows=true, cols=NPU prediction)</h3>
        <div class="scroll"><table class="conf"><tr><th></th>{head}</tr>{body}</table></div>"""

    perf_bars = ""
    max_perf = max([perf_avgs[k] for k, _ in perf_keys] + [1.0])
    for key, label in perf_keys:
        val = perf_avgs[key]
        width = 100.0 * val / max_perf
        perf_bars += (
            f"<div class='bar-row'><div class='bar-label'>{html.escape(label)}</div>"
            f"<div class='bar-track'><span style='width:{width:.2f}%'></span></div>"
            f"<div class='bar-val'>{val:,.1f}</div></div>")

    # Trace timeline
    timeline_html = ""
    if segments:
        cls = opcode_class
        scale = trace_total if trace_total > 0 else 1
        seg_divs = []
        for seg in segments:
            op = seg["opcode"]
            name = OPCODE_NAMES.get(op, f"0x{op:02x}")
            c = COLORS.get(cls(op), COLORS["other"])
            width = 100.0 * seg["dur"] / scale
            left = 100.0 * seg["start"] / scale
            tid = f"seg{seg['start']}_{seg['pc']}_{op}"
            seg_divs.append(
                f"<div class='tl-seg' id='{tid}' style='left:{left:.3f}%;width:{width:.3f}%;"
                f"background:{c}' "
                f"title='PC={seg['pc']} {name} start={seg['start']} "
                f"dur={seg['dur']} cycles event={seg['event']}'></div>")
        timeline_html = "<div class='timeline'>" + "".join(seg_divs) + "</div>"

        # Segment details table (first 60)
        rows = []
        for seg in segments[:60]:
            op = seg["opcode"]
            name = OPCODE_NAMES.get(op, f"0x{op:02x}")
            rows.append(
                f"<tr><td>{seg['start']}</td><td>{seg['dur']}</td>"
                f"<td>{seg['pc']}</td><td>0x{op:02x}</td>"
                f"<td>{html.escape(name)}</td><td>{html.escape(seg['event'])}</td></tr>")
        timeline_details = f"""
        <div class="scroll"><table>
          <tr><th>Start cycle</th><th>Duration</th><th>PC</th>
              <th>Opcode</th><th>Mnemonic</th><th>Event</th></tr>
          {''.join(rows)}
        </table></div>"""
    else:
        timeline_details = "<p>No trace.csv found. Run the testbench to generate a trace.</p>"

    legend = "".join(
        f"<span class='legend-item'><i style='background:{COLORS[k]}'></i>{k}</span>"
        for k in ["dma", "gemm", "ew", "softmax", "ctrl", "other"])

    # Perf breakdown over trace
    trace_breakdown = ""
    if class_totals:
        rows = []
        max_t = max(class_totals.values())
        for k in ["dma", "gemm", "ew", "softmax", "ctrl", "other"]:
            if class_totals.get(k, 0) == 0:
                continue
            val = class_totals[k]
            rows.append(
                f"<div class='bar-row'><div class='bar-label'>{k}</div>"
                f"<div class='bar-track'><span style='width:{100.0 * val / max_t:.2f}%'>"
                f"</span></div><div class='bar-val'>{val:,}</div></div>")
        trace_breakdown = "".join(rows)

    # First samples table
    sample_rows = []
    for i in range(min(n, 20)):
        pred = int(npu_pred[i])
        lab = int(labels[i]) if labels is not None and i < len(labels) else -1
        fpred = int(float_pred[i]) if float_pred is not None and i < len(float_pred) else -1
        sample_rows.append(
            f"<tr><td>{i}</td><td>{pred}</td>"
            f"<td>{lab if lab >= 0 else '-'}</td>"
            f"<td>{'✓' if lab == pred else ('✗' if lab >= 0 else '')}</td>"
            f"<td>{fpred if fpred >= 0 else '-'}</td></tr>")
    sample_table = f"""
    <div class="scroll"><table>
      <tr><th>Sample</th><th>NPU pred</th><th>Label</th><th>Correct</th>
          <th>Float baseline pred</th></tr>
      {''.join(sample_rows)}
    </table></div>"""

    generated_note = ""

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin:0; background:#0b1020; color:#e2e8f0;
         font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif; }}
  header {{ padding:28px 36px 10px; }}
  header h1 {{ margin:0 0 6px; font-size:24px; letter-spacing:.2px; }}
  header p {{ margin:0; color:#94a3b8; font-size:13px; }}
  main {{ padding: 10px 36px 40px; }}
  h2 {{ margin:28px 0 12px; font-size:17px; color:#f8fafc;
        border-left:4px solid #38bdf8; padding-left:10px; }}
  h3 {{ margin:18px 0 8px; font-size:14px; color:#cbd5e1; }}
  .cards {{ display:flex; flex-wrap:wrap; gap:12px; }}
  .card {{ background:#111a33; border:1px solid #1e2a4a; border-radius:10px;
          padding:14px 18px; min-width:180px; flex:1; }}
  .card-label {{ color:#93a4c3; font-size:12px; text-transform:uppercase; letter-spacing:.5px; }}
  .card-value {{ font-size:24px; font-weight:700; margin:4px 0; }}
  .card-sub {{ color:#7c8db0; font-size:12px; }}
  .panel {{ background:#111a33; border:1px solid #1e2a4a; border-radius:10px;
           padding:16px; }}
  table {{ border-collapse:collapse; width:100%; font-size:13px; }}
  th, td {{ padding:6px 10px; border-bottom:1px solid #1e2a4a; text-align:center; }}
  th {{ color:#93c5fd; font-weight:600; }}
  .scroll {{ overflow:auto; max-height:420px; }}
  .mini-bar {{ width:140px; height:8px; background:#1e2a4a; border-radius:4px; overflow:hidden; display:inline-block; }}
  .mini-bar span {{ display:block; height:100%; background:#38bdf8; }}
  .bar-row {{ display:flex; align-items:center; gap:10px; margin:8px 0; }}
  .bar-label {{ width:170px; color:#93a4c3; font-size:13px; }}
  .bar-track {{ flex:1; height:14px; background:#1e2a4a; border-radius:7px; overflow:hidden; }}
  .bar-track span {{ display:block; height:100%; background:linear-gradient(90deg,#2563eb,#38bdf8); }}
  .bar-val {{ width:110px; text-align:right; color:#cbd5e1; font-size:12px; font-variant-numeric:tabular-nums; }}
  .timeline {{ position:relative; height:46px; background:#0f172a; border:1px solid #1e2a4a;
              border-radius:8px; overflow:hidden; white-space:nowrap; }}
  .tl-seg {{ position:absolute; top:0; height:100%; }}
  .tl-seg:hover {{ filter:brightness(1.45); outline:1px solid #fff; z-index:5; }}
  .legend {{ margin-top:10px; display:flex; gap:16px; flex-wrap:wrap; font-size:12px; color:#94a3b8; }}
  .legend-item i {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:6px; }}
  .conf td {{ min-width:34px; }}
  .conf .diag {{ background:#14532d; color:#bbf7d0; font-weight:600; }}
  .conf .off {{ color:#64748b; }}
  .note {{ color:#7c8db0; font-size:12px; margin-top:8px; }}
  code {{ background:#0f172a; padding:2px 6px; border-radius:4px; font-size:12px; }}
</style>
</head>
<body>
<header>
  <h1>{html.escape(title)}</h1>
  <p>Generated by <code>python/tools/trace_report.py</code> from <code>{html.escape(str(datadir))}</code></p>
</header>
<main>
  <h2>Accuracy &amp; Correctness</h2>
  <div class="cards">{acc_cards}</div>
  {confusion_html}
  <h3>Per-class accuracy</h3>
  <div class="scroll"><table>
    <tr><th>Class</th><th>Count</th><th>Correct</th><th>Accuracy</th><th></th></tr>
    {''.join(class_rows_html)}
  </table></div>
  <h3>Sample predictions (first 20)</h3>
  {sample_table}

  <h2>Performance Counters</h2>
  <div class="cards">{perf_cards}</div>
  <div class="panel" style="margin-top:12px">
    <div class="note">Average hardware cycles per sample (counter values include waits; overlap shows concurrent DMA+GEMM cycles).</div>
    {perf_bars}
  </div>

  <h2>Instruction Trace Timeline (sample trace)</h2>
  <div class="panel">
    <div class="note">Total traced cycles: <b>{trace_total:,}</b>. Hover a segment to inspect PC / opcode / duration.</div>
    {timeline_html}
    <div class="legend">{legend}</div>
    <h3>Trace cycles by opcode class</h3>
    {trace_breakdown}
    <h3>Timeline details (first 60 events)</h3>
    {timeline_details}
  </div>
  {generated_note}
</main>
</body>
</html>
"""
    return doc


def main():
    ap = argparse.ArgumentParser(description="Generate HTML report from trace/perf CSVs")
    ap.add_argument("--datadir", required=True)
    ap.add_argument("--out", default=None,
                    help="Output HTML path (default: <datadir>/report.html)")
    ap.add_argument("--title", default="tiny-npu Graph Mode Teaching Report")
    args = ap.parse_args()
    out = args.out or os.path.join(args.datadir, "report.html")
    doc = make_report(args.datadir, title=args.title)
    with open(out, "w", encoding="utf-8") as f:
        f.write(doc)
    print(f"Report written -> {out}")


if __name__ == "__main__":
    main()
