"""Part 5a report page: python build.py RUN STEP [TAG] -> part5a/report/RUN_stepSSSSS.html

Reads paddock-data/run3c/part5a/RUN/stepSSSSS{TAG}/results.json (eval_5a.py), the step-0 baseline it names
(item7 this_run_step0.file), and RUN's train_log.jsonl for the curves. Numbers only; no thresholds or verdicts.
"""
import json, sys, html, statistics as st, datetime as dt
from pathlib import Path

RUN, STEP = sys.argv[1], int(sys.argv[2])
TAG = sys.argv[3] if len(sys.argv) > 3 else ""
P5 = Path("{data.paddock_data}/run3c/part5a")
B = json.load(open(P5 / RUN / f"step{STEP:05d}{TAG}" / "results.json"))
A = json.load(open(B["item7_loss_c_watch"]["this_run_step0"]["file"]))
# LOG_RUNS=a,b,c (env, optional): join resumed runs' train logs in order; each later run replaces the earlier ones from its first step on.
import os
LOG_RUNS = [r for r in os.environ.get("LOG_RUNS", RUN).split(",") if r]
LOG = []
for _r in LOG_RUNS:
    _rows = [json.loads(l) for l in open(f"{data.paddock_data}/run3c/runs/{_r}/train_log.jsonl") if l.strip()]
    if _rows:
        LOG = [x for x in LOG if x["step"] < _rows[0]["step"]] + _rows
LOG_NOTE = "" if LOG_RUNS == [RUN] else " Training log joined from " + " → ".join(LOG_RUNS) + " (each resumed run from its first step on)."
OUT = Path(__file__).parent / f"{RUN}_step{STEP:05d}.html"

FA = ("hit", "offroad", "wrong_way", "red", "stop", "left_route", "ttc", "cutin_brake", "lane_off")
HAZ = ("hit", "offroad", "wrong_way", "red", "stop", "left_route")
NAME = dict(hit="hit", offroad="off road", wrong_way="wrong way", red="red light", stop="stop sign", left_route="left the route",
            ttc="closeness (TTC)", cutin_brake="cut-in braking", lane_off="lane offset")
DS = (("navsim", "NAVSIM"), ("lead", "LEAD"))
E = html.escape


def f(x, d=3):
    return "—" if x is None else f"{x:,.{d}f}"


def pc(x, d=1):
    return "—" if x is None else f"{100 * x:.{d}f}%"


def two(s, z, fmt=f, **k):
    """value at STEP, step 0 underneath in muted text"""
    return f"<td class=n>{fmt(s, **k)}<small>{fmt(z, **k)}</small></td>"


# ---------- training-log curves (binned) ----------
BIN = 25
def binned(get):
    xs, ys = [], []
    for i in range(0, len(LOG), BIN):
        w = [get(r) for r in LOG[i:i + BIN]]
        w = [v for v in w if v is not None]
        if w:
            xs.append(LOG[i]["step"] + BIN / 2); ys.append(st.mean(w))
    return xs, ys

def pick_mean(key):
    return lambda r: st.mean([c["pick"][key] for c in r["chunks"]])

CURVES = [
    ("total loss", lambda r: r["total"], "{:.1f}", True),
    ("imitation", lambda r: r["losses"]["imitation"], "{:.2f}", True),
    ("det (agent decoder)", lambda r: r["losses"]["det"], "{:.1f}", True),
    ("loss A", lambda r: r["losses"]["loss_a"], "{:.3f}", False),
    ("loss C", lambda r: r["losses"]["loss_c"], "{:.3f}", True),
    ("aux_key_l1 (current target)", lambda r: r["losses"]["aux_key_l1"], "{:.2f}", False),
    ("pick stop share (train batches)", pick_mean("stop_share"), "{:.0%}", False),
    ("pick metres in 4 s (train batches)", pick_mean("pick_metres"), "{:.1f}", False),
    ("step time, s", lambda r: r["timing"]["step"], "{:.1f}", False),
]

def spark(title, xs, ys, fmt, logy):
    import math
    W, H, L, R, T, Bt = 330, 150, 46, 12, 26, 26
    tr = (lambda v: math.log10(max(v, 1e-9))) if logy else (lambda v: v)
    lo, hi = min(map(tr, ys)), max(map(tr, ys))
    if hi - lo < 1e-12: hi = lo + 1
    x0, x1 = 0, max(xs[-1], 1)
    X = lambda x: L + (W - L - R) * (x - x0) / (x1 - x0)
    Y = lambda v: T + (H - T - Bt) * (1 - (tr(v) - lo) / (hi - lo))
    pts = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in zip(xs, ys))
    area = f"{X(xs[0]):.1f},{H - Bt} " + pts + f" {X(xs[-1]):.1f},{H - Bt}"
    vmin, vmax = min(ys), max(ys)
    ticks = sorted({vmin, vmax})
    g = "".join(f'<line class=grid x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                f'<text class=tk x="{L - 5}" y="{Y(v) + 4:.1f}" text-anchor="end">{fmt.format(v)}</text>' for v in ticks)
    xt = "".join(f'<text class=tk x="{X(s):.1f}" y="{H - 8}" text-anchor="middle">{s:,}</text>' for s in (0, int(x1 // 500 * 500)) if s <= x1)
    last = f'<circle class=dot cx="{X(xs[-1]):.1f}" cy="{Y(ys[-1]):.1f}" r="3.5"/>'
    first, end = fmt.format(ys[0]), fmt.format(ys[-1])
    return (f'<figure class=spark><svg viewBox="0 0 {W} {H}" role="img" aria-label="{E(title)}: {first} to {end}">'
            f'<text class=ttl x="0" y="15">{E(title)}</text><text class=tk x="{W - R}" y="15" text-anchor="end">{first} → {end}</text>'
            f'{g}<polygon class=area points="{area}"/><polyline class=ln points="{pts}"/>{last}{xt}</svg></figure>')

sparks = "".join(spark(t, *binned(g), fm, lg) for t, g, fm, lg in CURVES)

# ---------- reliability diagrams (hazards, t = 4 s) ----------
def rel_svg(ds, fact):
    W = H = 150; m = 22
    S = lambda v: m + (W - 2 * m) * v
    out = [f'<rect class=frame x="{m}" y="{m}" width="{W - 2 * m}" height="{H - 2 * m}"/>',
           f'<line class=diag x1="{S(0)}" y1="{H - S(0)}" x2="{S(1)}" y2="{H - S(1)}"/>']
    for src, cls in (("planner round 4", "p4"), ("pool test form", "pt")):
        e = B["item2_reliability"].get(f"{src} | {ds} | {fact}")
        if not e: continue
        b = e[7]["bins"]
        for n, mp, rt in zip(b["n"], b["mean_pred"], b["rate"]):
            if n and n >= 20 and mp is not None:
                r = 1.5 + min(4.0, 0.6 * __import__("math").log10(n))
                out.append(f'<circle class="{cls}" cx="{S(mp):.1f}" cy="{H - S(rt):.1f}" r="{r:.1f}"/>')
    out.append(f'<text class=tk x="{m}" y="{H - 6}">0</text><text class=tk x="{W - m}" y="{H - 6}" text-anchor="end">1</text>')
    out.append(f'<text class=ttl x="{m}" y="14">{E(NAME[fact])}</text>')
    return f'<svg class=rel viewBox="0 0 {W} {H}" role="img" aria-label="reliability {ds} {fact}">{"".join(out)}</svg>'

rel_blocks = "".join(f'<div class=relrow><p class=eyebrow>{lab}, at 4 s</p><div class=relgrid>{"".join(rel_svg(ds, k) for k in HAZ)}</div></div>' for ds, lab in DS)

# ---------- item 1 ----------
L1b, L1a = B["item1_trainlog"], A["item1_trainlog"]
loss_rows = "".join(
    f"<tr><td>{E(k)}</td><td class=n>{f(L1a['losses'][k]['mean'], 4)}</td><td class=n>{f(v['mean'], 4)}</td><td class=n>{pc(v['share_mean'])}</td></tr>"
    for k, v in L1b["losses"].items())

# ---------- item 2 pairwise ----------
def pw_table(ds):
    cols = ["planner round 1", "planner round 2", "planner round 3", "planner round 4", "pool"]
    head = "<tr><th>Fact</th>" + "".join(f"<th class=n>{c.replace('planner ', '')}</th>" for c in cols) + "<th class=n>pairs, round 4</th></tr>"
    rows = ""
    for k in FA:
        rows += f"<tr><td>{NAME[k]}</td>"
        for c in cols:
            s = B["item2_pairwise"].get(f"{ds} | {c} | {k}", {}); z = A["item2_pairwise"].get(f"{ds} | {c} | {k}", {})
            rows += two(s.get("acc"), z.get("acc"))
        s4 = B["item2_pairwise"].get(f"{ds} | planner round 4 | {k}", {})
        rows += f"<td class=n>{s4.get('pairs', 0):,}<small>{s4.get('scenes', 0):,} scenes</small></td></tr>"
    return head + rows

def rel_table(ds):
    rows = ""
    for src in ("planner round 4", "pool test form", "pool draw form (+offset)"):
        for k in FA:
            e = B["item2_reliability"].get(f"{src} | {ds} | {k}"); z = A["item2_reliability"].get(f"{src} | {ds} | {k}")
            if not e: continue
            if "ece" in e[7]:
                cells = "".join(f"<td class=n>{f(x['ece'], 4)}</td>" for x in e)
                tail = f"<td class=n>{f(e[7]['mean_pred'], 4)} / {f(e[7]['base_rate'], 4)}</td><td class=n>{f(z[7]['ece'], 4) if z else '—'}</td>"
            else:
                cells = "".join(f"<td class=n>{f(x['mean_abs_err'], 3)}</td>" for x in e)
                tail = f"<td class=n>{f(e[7]['mean_pred'], 3)} / {f(e[7]['mean_true'], 3)}</td><td class=n>{f(z[7]['mean_abs_err'], 3) if z else '—'}</td>"
            rows += f"<tr><td>{E(src)}</td><td>{NAME[k]}</td>{cells}{tail}</tr>"
    head = ("<tr><th>Rows</th><th>Fact</th>" + "".join(f"<th class=n>{(t + 1) * 0.5:.1f} s</th>" for t in range(8))
            + "<th class=n>4 s: mean pred / true</th><th class=n>4 s, step 0</th></tr>")
    return head + rows

# ---------- item 3 pick ----------
def pick_rows():
    spec = [("true score of the pick, mean", lambda p: p["true_score_of_pick"]["mean"], f),
            ("true score of the pick, p50", lambda p: p["true_score_of_pick"]["p50"], f),
            ("best of 32, mean", lambda p: p["best_of_32"]["mean"], f),
            ("gap to best of 32, mean", lambda p: p["gap_to_best_of_32"]["mean"], f),
            ("gap to best of 32, p90", lambda p: p["gap_to_best_of_32"]["p90"], f),
            ("share where the pick is a true top", lambda p: p["share_true_top"], pc),
            ("stop share (&lt; 3 m in 4 s), all samples", lambda p: p["stop_share_all"]["share"], pc),
            ("… where the expert moves (≥ 5 m)", lambda p: p["stop_share_expert_moves"]["share"], pc),
            ("… where the expert stops (&lt; 3 m)", lambda p: p["stop_share_expert_stops"]["share"], pc),
            ("… where the expert goes 3–5 m", lambda p: p["stop_share_expert_3_to_5m"]["share"], pc),
            ("pick metres in 4 s, mean", lambda p: p["pick_metres"]["mean"], f),
            ("expert metres in 4 s, mean", lambda p: p["expert_metres"]["mean"], f)]
    out = ""
    for lab, g, fm in spec:
        out += f"<tr><td>{lab}</td>" + "".join(two(g(B["item3_pick"][d]), g(A["item3_pick"][d]), fm) for d, _ in DS) + "</tr>"
    ns = "".join(f"<td class=n>{B['item3_pick'][d]['stop_share_expert_moves']['n']} / {B['item3_pick'][d]['stop_share_expert_stops']['n']} / {B['item3_pick'][d]['stop_share_expert_3_to_5m']['n']}</td>" for d, _ in DS)
    out += f"<tr><td class=mute>n: expert moves / stops / 3–5 m</td>{ns}</tr>"
    return out

# ---------- item 4 ----------
def ref_rows():
    spec = [("round-1 predicted hits (p ≥ 0.5)", "round1_predicted_hits", lambda x: f"{x:,}"),
            ("gone by round 4", "gone_by_round4", lambda x: f"{x:,}"),
            ("share gone", "share_gone", pc),
            ("of those gone, true clean at round 4", "of_gone_share_true_clean_round4", pc),
            ("of those gone, true hit at round 1", "of_gone_true_hit_round1", lambda x: f"{x:,}"),
            ("… and true clean at round 4", "of_those_share_true_clean_round4", pc)]
    return "".join(f"<tr><td>{lab}</td>" + "".join(two(B['item4_refinement'][d][k], A['item4_refinement'][d][k], fm) for d, _ in DS) + "</tr>" for lab, k, fm in spec)

# ---------- item 5 + 7 ----------
I7b, I7a, R3 = B["item7_loss_c_watch"], A["item7_loss_c_watch"], B["item7_loss_c_watch"]["run3b_same_step"]
def prop_rows():
    out = ""
    for lab, k, k3 in (("nearest-proposal distance to the expert, mean (m)", "min_dist_to_expert", "min_dist"),
                       ("… p90 (m)", "min_dist_to_expert", "min_dist"), ("spread of the 32, mean (m)", "spread_of_32", "spread"),
                       ("share of the 32 clean, 5 gates", "share_of_32_clean_5_gates", None), ("share of the 32 clean, 6 gates", "share_of_32_clean_6_gates", None)):
        q = "p90" if "p90" in lab else "mean"
        fm = pc if "share" in k else f
        out += f"<tr><td>{lab}</td>"
        for d, _ in DS:
            s, z = I7b["heldout"][d][k][q], I7a["heldout"][d][k][q]
            r3 = fm(R3[d][k3][q]) if k3 else "not in Run 3B's eval"
            out += f"<td class=n>{fm(s)}</td><td class=n>{fm(z)}</td><td class=n>{r3}</td>"
        out += "</tr>"
    return out

lc_b, lc_a = I7b["trainlog"], A["item7_loss_c_watch"]["trainlog"]
lc_rows = "".join(f"<tr><td>{lab}</td><td class=n>{pc(lc_a[k], 2)}</td><td class=n>{pc(lc_b[k], 2)}</td></tr>" for lab, k in
                  (("loss C share of the total", "share_of_total_mean"), ("share of scenes where loss C is active", "active_share_mean"),
                   ("… active and above 0", "active_and_positive_share_mean")))

# ---------- item 6 agents ----------
def ag_table(name):
    keys = ["all", "ring 0-10 m", "ring 10-20 m", "ring 20-32 m", "ring 32-46 m", "dir front", "dir beside", "dir behind", "dir left", "dir right",
            "class vehicle", "class pedestrian", "class bicycle"]
    rows = ""
    for k in keys:
        s, z = B["item6_agents"][name].get(k), A["item6_agents"][name].get(k)
        if not s: continue
        rows += f"<tr><td>{E(k)}</td>{two(s['recall'], z['recall'] if z else None)}{two(s['precision'], z['precision'] if z else None)}<td class=n>{s['n_true']:,}</td><td class=n>{s['n_det']:,}</td></tr>"
    return rows

ag_html = "".join(f"<h3>{E(n)}</h3><div class=scroll><table><tr><th>Slice</th><th class=n>recall</th><th class=n>precision</th><th class=n>n true</th><th class=n>n detected</th></tr>{ag_table(n)}</table></div>"
                  for n in B["item6_agents"])

# ---------- item 8 ----------
I8b, I8a = B["item8_aux_key_l1"], A["item8_aux_key_l1"]
FIXA = "fixed A (nearest proposal vs expert's key agents)"
def ak_rows():
    out = ""
    for lab, k in (("current (each proposal's own key agents)", "current (own key agents)"),
                   ("fixed A (nearest proposal vs the expert's key agents)", "fixed A (nearest proposal vs expert's key agents)"),
                   ("fixed B (all 32 vs the expert's key agents)", "fixed B (all 32 vs expert's key agents)")):
        out += f"<tr><td>{lab}</td>"
        for d, _ in DS:
            s, z = I8b[d][k], I8a[d][k]
            out += f"{two(s['l1'], z['l1'])}<td class=n>{s['samples_with_valid']:,}</td>"
        out += "</tr>"
    return out

# ---------- item 9 ----------
I9 = B["item9_finish"]
gpu_users = ", ".join(f"{E(u)} {g:.1f}" for u, g in I9["gpu"]["mem_by_user_gb"].items())

stamp = dt.datetime.now().strftime("%d %b %Y %H:%M")
lab_note = (f"Eval label errors: {B['label_errors']}." if TAG == "" else
            f"This page uses the eval re-run <code>step{STEP:05d}{E(TAG)}</code> (labeller cap 5 GB, eval micro-batch {B['knobs']['micro']}): "
            f"label errors {B['label_errors']}. The first eval at this step (<code>step{STEP:05d}</code>, kept unchanged) lost 56 NAVSIM samples "
            f"to labeller out-of-memory at its 3 GB cap while the GPU was full, so its NAVSIM labelled items had 952 samples, not step 0's 1,008. "
            f"A second try (<code>step{STEP:05d}_lab5</code>, empty folder kept) stopped on CUDA out-of-memory when another user's 15.6 GB job started. "
            f"Step 0 used eval micro-batch {A['knobs']['micro']}.")
nb3, nl3 = B["item3_pick"]["navsim"], B["item3_pick"]["lead"]

css = open("{runs}/run3c/smoke/report/smoke_v33.html").read().split("<header")[0]
css = css.replace("<title>Run 3C v3.3 smoke run</title>", f"<title>Run 3C step {STEP:,}</title>")
css = css.replace("</style>", """td small{display:block;color:var(--mute);font-size:12px}h3{font-size:17px;margin:14px 0 4px}
.sparks{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,300px),1fr));gap:6px 22px;margin:12px 0}
.spark{margin:0}.spark svg,.rel{width:100%;height:auto;display:block}
.grid{stroke:var(--line);stroke-width:1}.ln{fill:none;stroke:var(--ink);stroke-width:1.6}.area{fill:var(--plane);stroke:none}
.dot{fill:var(--ink)}.tk{fill:var(--mute);font:11px var(--mono)}.ttl{fill:var(--ink);font:600 12.5px var(--sans)}
.relgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,140px),1fr));gap:8px}
.frame{fill:none;stroke:var(--line)}.diag{stroke:var(--mute);stroke-dasharray:3 3}
.p4{fill:var(--ink);stroke:none}.pt{fill:none;stroke:var(--ink);stroke-width:1.4}
.key{display:flex;gap:18px;flex-wrap:wrap;font-size:13.5px;color:var(--mute)}.key svg{vertical-align:-2px}
</style>""")

page = css + f"""<header class="band"><div class="wrap">
<p class="eyebrow">Driving World Models · Run 3C v3.3 · Part 5a · {E(RUN)} · step {STEP:,} of {I9['total_steps']:,}</p>
<h1>Run 3C at step {STEP:,}: held-out NAVSIM and LEAD</h1>
<p class="prose">Part 5a items 1–7 plus the 26 Nov additions (aux_key_l1 on a fixed target, the pick's stop share where the expert stops, step time and the projected finish), on 1,008 held-out NAVSIM and 1,008 held-out LEAD samples. Every number sits next to step 0 of the same run (small grey figure underneath, or its own column). Training itself: {L1b['label_errors']} label errors and {L1b['nan_steps']} NaN steps in steps {L1b['first_step']:,}–{L1b['last_step']:,}; none since the start.</p>
<div class="tiles">
<div class="tile"><b>{I9['window_median_step_s']:.1f} s</b><span>median step, steps {L1b['first_step']:,}–{L1b['last_step']:,}</span></div>
<div class="tile"><b>{E(I9['projected_finish_ist'])}</b><span>projected finish (IST) at the current GPU load</span></div>
<div class="tile"><b>{L1a['total_mean']:.1f} → {L1b['total_mean']:.1f}</b><span>total loss, first 10 steps → steps {L1b['first_step']:,}–{L1b['last_step']:,}</span></div>
<div class="tile"><b>{pc(nb3['stop_share_expert_stops']['share'], 0)} / {pc(nb3['stop_share_expert_moves']['share'], 0)}</b><span>NAVSIM pick stops: expert stops / expert moves</span></div>
<div class="tile"><b>{pc(nl3['stop_share_expert_stops']['share'], 0)} / {pc(nl3['stop_share_expert_moves']['share'], 0)}</b><span>LEAD pick stops: expert stops / expert moves</span></div>
</div></div></header>

<section class="band plane"><div class="wrap">
<h2>Training curves, steps 0–{LOG[-1]['step']:,}</h2>
<p class="prose mute">Means over {BIN}-step bins from train_log.jsonl; total, imitation, det and loss C on a log scale. Pick values are on training batches (both datasets).{LOG_NOTE}</p>
<div class="sparks">{sparks}</div>
</div></section>

<section class="band"><div class="wrap">
<h2>1. Step time and every loss with its share</h2>
<p class="prose">Window: {E(L1b['window'])} ({L1b['n_steps']} steps); step 0's column is {E(L1a['window'])}. Median step {L1b['step_time_median_s']:.1f} s (step 0 window {L1a['step_time_median_s']:.1f} s). Total {L1a['total_mean']:.2f} → {L1b['total_mean']:.2f}.</p>
<div class="scroll"><table><tr><th>Loss</th><th class=n>first 10 steps</th><th class=n>steps {L1b['first_step']:,}–{L1b['last_step']:,}</th><th class=n>share of total</th></tr>{loss_rows}</table></div>

<h2>2. Facts</h2>
<p class="prose">Within-scene pairwise accuracy: over pairs of paths in one scene whose true value differs at 4 s, the share ranked the right way. Planner proposals per round and the pool.</p>
{"".join(f"<h3>{lab}</h3><div class=scroll><table>{pw_table(d)}</table></div>" for d, lab in DS)}
<h3>Reliability at 4 s, hazards</h3>
<p class="key"><span><svg width="12" height="12"><circle class=p4 cx="6" cy="6" r="4"/></svg> planner round 4</span><span><svg width="12" height="12"><circle class=pt cx="6" cy="6" r="4"/></svg> pool, test form</span><span>bins with ≥ 20 paths; dot size grows with the bin count; dashed line = perfect</span></p>
{rel_blocks}
<h3>Reliability per step</h3>
<p class="prose mute">Hazards: expected calibration error (10 bins) per step; numbers (closeness, cut-in braking, lane offset): mean absolute error. Pool draw form adds the calibration offset.</p>
{"".join(f"<h3>{lab}</h3><div class=scroll><table>{rel_table(d)}</table></div>" for d, lab in DS)}

<h2>3. The pick (default formula)</h2>
<p class="prose mute">Default formula: m = {E(str(B['knobs']['pick']['m']))}, w = {E(str(B['knobs']['pick']['w']))}, ruler {E(B['knobs']['pick']['ruler'])}, d_min {B['knobs']['pick']['d_min']} m. True score = the live labeller's score of the picked path. Stop = under 3 m in 4 s; expert moves = 5 m or more; expert stops = under 3 m.</p>
<div class="scroll"><table><tr><th></th><th class=n>NAVSIM</th><th class=n>LEAD</th></tr>{pick_rows()}</table></div>

<h2>4. Refinement reacting</h2>
<div class="scroll"><table><tr><th></th><th class=n>NAVSIM</th><th class=n>LEAD</th></tr>{ref_rows()}</table></div>

<h2>5 and 7. Proposals, and the loss C watch</h2>
<p class="prose">Next to step 0 and to Run 3B at the same step ({E(Path(R3['file']).name)}). Clean = no hazard under the live labeller.</p>
<div class="scroll"><table><tr><th></th><th class=n>NAVSIM step {STEP:,}</th><th class=n>step 0</th><th class=n>Run 3B</th><th class=n>LEAD step {STEP:,}</th><th class=n>step 0</th><th class=n>Run 3B</th></tr>{prop_rows()}</table></div>
<div class="scroll"><table><tr><th>Loss C, training log</th><th class=n>first 10 steps</th><th class=n>steps {L1b['first_step']:,}–{L1b['last_step']:,}</th></tr>{lc_rows}</table></div>

<h2>6. Auxiliary decoder recall by range and direction</h2>
{ag_html}

<h2>aux_key_l1: current target and fixed targets</h2>
<p class="prose">Current = the training loss's own target (each proposal's key agents, which move with the proposals). Fixed = the expert path's key agents. The labeller marks an agent key only when the path hits it at fault or it sets the TTC, so the expert has key agents in {I8b['navsim'][FIXA]['samples_with_valid']:,} of {I8b['navsim']['n_samples']:,} NAVSIM and {I8b['lead'][FIXA]['samples_with_valid']:,} of {I8b['lead']['n_samples']:,} LEAD samples; the fixed rows cover only those.</p>
<div class="scroll"><table><tr><th></th><th class=n>NAVSIM L1</th><th class=n>samples</th><th class=n>LEAD L1</th><th class=n>samples</th></tr>{ak_rows()}</table></div>
<p class="prose mute">Training log, steps {L1b['first_step']:,}–{L1b['last_step']:,}: aux_key_l1 {I8b['trainlog_aux_key_l1']['mean']:.3f}. Both datasets: current {I8b['both']['aux_cur']:.3f} (step 0 {I8a['both']['aux_cur']:.3f}), fixed A {f(I8b['both']['aux_A'])} (step 0 {f(I8a['both']['aux_A'])}), fixed B {f(I8b['both']['aux_B'])} (step 0 {f(I8a['both']['aux_B'])}).</p>

<h2>Step time and the projected finish</h2>
<p class="prose">Median step {I9['latest200_median_step_s']:.1f} s over the latest 200 logged steps ({I9['logged_steps']:,} of {I9['total_steps']:,} logged at {E(I9['now_ist'])}). At that pace the run ends <b>{E(I9['projected_finish_ist'])} IST</b>, {I9['days_left']:.1f} days from then. GPU at that moment: {I9['gpu']['util_pct']:.0f}% busy, {I9['gpu']['mem_used_gb']:.1f} of {I9['gpu']['mem_total_gb']:.1f} GB used by {I9['gpu']['n_processes']} processes (GB by user: {gpu_users}). Part 4's sheet assumed 10.3 s/step on a quiet GPU.</p>

<h2>Knobs and files</h2>
<p class="prose mute">{lab_note} Samples: {E(B['knobs']['sample_rule'])}; pool: {E(B['knobs']['pool'])}; hit threshold {B['knobs']['hit_pred_thr']}; eval micro-batch {B['knobs']['micro']}. Weights {E(B['weights'])} ({B['updates_in_ckpt']:,} updates). Eval {B['eval_seconds'] / 60:.1f} min, peak {B['peak_gpu_gb_model_process']:.1f} GB. Code {E(B['code'])}; page run3c/part5a/report/build.py, built {stamp}.</p>
</div></section>"""
OUT.write_text(page)
print("ok", OUT, len(page))
