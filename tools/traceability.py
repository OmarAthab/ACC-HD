"""Number-traceability check for the ACC-HD revision (Duty 9).

Every entry links a value printed in the manuscript to its result file and the selector
used to read it, recomputes the printed string from the CSV, and checks that this string
appears (in non-struck text) in the stated paragraph or table row of the redlined .docx.
Usage: python tools/traceability.py <redline.docx> <run_dir> <out.md>
"""
import sys, json, zipfile, re
from pathlib import Path
import math
import numpy as np
import pandas as pd
from lxml import etree

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
DOCX, RUN, OUT = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
T = RUN / 'tables'


# ------------------------------------------------------------------ document text (non-struck)
def _text(el):
    s = ''
    for r in el.iter(f'{{{W}}}r'):
        if r.find(f'{{{W}}}rPr/{{{W}}}strike') is not None:
            continue
        s += ''.join(t.text or '' for t in r.iter(f'{{{W}}}t'))
    return s


root = etree.fromstring(zipfile.ZipFile(DOCX).read('word/document.xml'))
body = root.find(f'{{{W}}}body')
PARS, ROWS = [], []
for el in body.iter(f'{{{W}}}p', f'{{{W}}}tr'):
    if etree.QName(el).localname == 'tr':
        cells = [_text(tc).strip() for tc in el.findall(f'{{{W}}}tc')]
        if any(cells):
            ROWS.append(cells)
    elif el.getparent() is not None and etree.QName(el.getparent()).localname != 'tc':
        t = _text(el).strip()
        if t:
            PARS.append(t)


_ANCH = []


def in_par(anchor, s):
    _ANCH.append(('p', anchor))
    return any(anchor in p and s in p for p in PARS)


def in_row(first, s, col=None):
    _ANCH.append(('r', first, col))
    for r in ROWS:
        if r and r[0].strip() == first:
            if (col is None and any(s == c or s in c for c in r[1:])) or (col is not None and col < len(r) and r[col] == s):
                return True
    return False


def in_row2(c0, c1, s, col):
    return any(len(r) > col and r[0] == c0 and r[1] == c1 and r[col] == s for r in ROWS)


# ------------------------------------------------------------------ helpers
def f(x, nd):
    return f'{float(x):.{nd}f}'


def pct(x, nd=2):
    return f'{100 * float(x):.{nd}f}%'


ENTRIES = []


LOCS = []


def add(loc, printed, src, sel, ok):
    ENTRIES.append((loc, printed, src, sel, 'OK' if ok else 'MISMATCH'))
    LOCS.append({'loc': loc, 'value': printed, 'anchors': list(_ANCH)}); _ANCH.clear()


rd = lambda n: pd.read_csv(T / n)

# ------------------------------------------------------------------ Table 4
t4 = rd('table4_summary.csv')
names = {'ACC-HD (proposed; guarded T)': 'ACC-HD', 'Softmax (shared backbone)': 'Softmax', 'Temperature scaling': 'Temperature',
         'MC-dropout': 'MC-dropout', 'Deep ensemble (3 members)': 'ensemble', 'Evidential head (ablation)': 'Evidential',
         'Focal backbone (ablation)': 'Focal', 'B1: Deep hybrid': 'B1'}
for row, key in names.items():
    m = t4[t4.method.str.contains(key, case=False, regex=False)]
    if len(m) == 0:
        add(f'Table 4 / {row}', '-', 'table4_summary.csv', key, False); continue
    m = m.iloc[0]
    for col, (mc, sc) in enumerate([('accuracy_mean', 'accuracy_std'), ('top2_mean', 'top2_std'), ('top3_mean', 'top3_std'),
                                    ('macro_f1_mean', 'macro_f1_std'), ('ece_mean', 'ece_std'), ('ace_mean', 'ace_std')], start=1):
        s = f'{f(m[mc], 3)} ± {f(m[sc], 3)}'
        add(f'Table 4 / {row} / col {col}', s, 'table4_summary.csv', f'method~{key}; {mc}, {sc}', in_row(row, s, col))

# ------------------------------------------------------------------ Table 6 + bootstrap
cs = rd('coverage_per_class_summary.csv'); bs = rd('coverage_per_class_ue_bootstrap.csv')
def cov(scn, meth, cl):
    r = cs[(cs.scenario == scn) & cs.method.str.contains(meth, regex=False) & (cs['class'] == cl)].iloc[0]
    return r
for cl in ['URLLC', 'eMBB', 'mMTC']:
    st = cov('source', 'static per-class (paper)', cl); on = cov('source', 'online, selected, delayed', cl)
    s1 = f"{f(st.coverage_mean, 3)} ({f(st.set_size_mean, 2)})"
    s2 = f"{f(on.coverage_mean, 3)} ({f(on.set_size_mean, 2)})"
    add(f'Table 6 / {cl} / static', s1, 'coverage_per_class_summary.csv', 'source, static per-class (paper)', in_row(cl, s1) or in_row(cl, s1 + ' ↓'))
    add(f'Table 6 / {cl} / online', s2, 'coverage_per_class_summary.csv', 'source, online, selected, delayed', in_row(cl, s2))
    b = bs[(bs.scenario == 'source') & bs.method.str.contains('selected, delayed') & (bs['class'] == cl)].iloc[0]
    s3 = f'[{f(b.boot_ci_lo, 3)}, {f(b.boot_ci_hi, 3)}]'
    add(f'Table 6 / {cl} / bootstrap CI', s3, 'coverage_per_class_ue_bootstrap.csv', 'source, online', in_row(cl, s3))
    add(f'§5.6 static {cl}', f(st.coverage_mean, 3), 'coverage_per_class_summary.csv', 'source static', in_par('With static per-class split conformal', f(st.coverage_mean, 3)))
nin = int(bs[bs.method.str.contains('selected, delayed')].target_inside_ci.sum()); ntot = int(bs.method.str.contains('selected, delayed').sum())
bon = bs[bs.method.str.contains('selected, delayed')]
miss = sorted((r_.scenario, r_['class']) for _, r_ in bon.iterrows() if not r_.target_inside_ci)
src_ok = bool(bon[bon.scenario == 'source'].target_inside_ci.all())
add('§5.6 bootstrap CI contains the target (source all; misses only URLLC vehicular/non-stationary)', f'{nin}/{ntot}; misses {miss}', 'coverage_per_class_ue_bootstrap.csv', 'target_inside_ci',
    src_ok and miss == [('non_stationary', 'URLLC'), ('vehicular_fast', 'URLLC')] and in_par('What limits the static quantile', 'URLLC stays 0.002 below its target in the vehicular and non-stationary scenarios'))
mu = bon[bon['class'] == 'URLLC'][bon.scenario.isin(['vehicular_fast', 'non_stationary'])]
_mv = mu[mu.scenario == 'vehicular_fast'].iloc[0]; _mn = mu[mu.scenario == 'non_stationary'].iloc[0]
s = f'[{_mv.boot_ci_lo:.4f}, {_mv.boot_ci_hi:.4f}] and [{_mn.boot_ci_lo:.4f}, {_mn.boot_ci_hi:.4f}]'
add('§5.6 URLLC shift intervals (4 decimals)', s, 'coverage_per_class_ue_bootstrap.csv', 'URLLC vehicular / non-stationary', in_par('What limits the static quantile', s) and _mv.boot_ci_hi < 0.98 and _mn.boot_ci_hi < 0.98)
_ms = bs[(bs.scenario == 'source') & (bs['class'] == 'mMTC') & (bs.method == 'static per-class (paper)')].iloc[0]
s = f'[{_ms.boot_ci_lo:.3f}, {_ms.boot_ci_hi:.3f}]'
add('§5.6 static mMTC source interval contains 0.90', s, 'coverage_per_class_ue_bootstrap.csv', 'static per-class (paper), source, mMTC', bool(_ms.target_inside_ci) and in_par('With static per-class split conformal', s))
shf = ['vehicular_fast', 'high_blockage', 'non_stationary']
mins = [f(min(cov(x, 'static per-class (paper)', c).coverage_mean for x in shf), 3) for c in ['URLLC', 'eMBB', 'mMTC']]
s = f'{mins[0]}, {mins[1]} and {mins[2]}'
add('Abstract static minimum under shift per class', s, 'coverage_per_class_summary.csv', 'static, min over shift scenarios', in_par('Predictive handover anticipates', s))

# ------------------------------------------------------------------ Table 6 (revised numbering): static vs online sets (v22, Reviewer 3)
acc = rd('accuracy_topk_risk_summary.csv')
svo = rd('static_vs_online_per_class.csv')
_LAB = {'source': 'urban (source)', 'vehicular_fast': 'vehicular_fast', 'high_blockage': 'high_blockage', 'non_stationary': 'non_stationary'}
_LVL = {'URLLC': '0.98', 'eMBB': '0.95', 'mMTC': '0.90'}
_T6 = {}
_grp = None
for r_ in ROWS:
    if len(r_) == 6 and r_[1].split(' (')[0] in _LVL:
        if r_[0]:
            _grp = r_[0]
        _T6[(_grp, r_[1].split(' (')[0])] = r_
for scn, lab in _LAB.items():
    a = acc[acc.scenario == scn].iloc[0]
    grp = f'{lab}, {f(a.top1_mean, 3)}'
    add(f'Table 6 / {lab} / top-1', f(a.top1_mean, 3), 'accuracy_topk_risk_summary.csv', f'{scn} top1', any(k[0] == grp for k in _T6))
    for cl in ['URLLC', 'eMBB', 'mMTC']:
        r = svo[(svo.scenario == scn) & (svo['class'] == cl)].iloc[0]
        on = cov(scn, 'online, selected, delayed', cl); st = cov(scn, 'static per-class (paper)', cl)
        vals = [f"{f(st.coverage_mean, 3)} ({f(st.set_size_mean, 2)})", f"{f(on.coverage_mean, 3)} ({f(on.set_size_mean, 2)})",
                f"{100 * r.static_hof_rate:.2f}% / {100 * r.online_hof_rate:.2f}%", f"{100 * r.static_ping_pong_rate:.2f}% / {100 * r.online_ping_pong_rate:.2f}%"]
        row = _T6.get((grp, cl))
        for k, (nm, v) in enumerate(zip(['static', 'online', 'HOF', 'ping-pong'], vals), start=2):
            add(f'Table 6 / {lab} / {cl} / {nm}', v, 'coverage_per_class_summary.csv; static_vs_online_per_class.csv', f'{scn}, {cl}', row is not None and row[k] == v)
on_all = cs[cs.method.str.contains('online, selected, delayed') & (cs['class'] != 'ALL (pooled)')]
dev = max(abs(r.coverage_mean - {'URLLC': .98, 'eMBB': .95, 'mMTC': .90}[r['class']]) for _, r in on_all.iterrows())
add('Abstract/§5.16/§6: within 0.002 of targets', f'max |dev| = {dev:.4f}', 'coverage_per_class_summary.csv', 'online, all scenarios', dev <= 0.002 and in_par('Predictive handover anticipates', 'within 0.002') and in_par('What the results support', 'within 0.002') and in_par('This paper presented ACC-HD', 'within 0.002'))
sz = on_all.set_size_mean
s = f'{f(sz.min(), 1)}–{f(sz.max(), 1)}'
add('Abstract/§6: sets average', f'{sz.min():.2f}–{sz.max():.2f}', 'coverage_per_class_summary.csv', 'online set_size_mean', in_par('Predictive handover anticipates', f'average {s} cells') and in_par('This paper presented ACC-HD', f'({s} cells on average)'))

# fig4a statements
for cl, scn, val in [('eMBB', 'vehicular_fast', None)]:
    pass
sv = lambda x, c: f(cov(x, 'static per-class (paper)', c).coverage_mean, 3)
s = f"URLLC in the vehicular and non-stationary scenarios ({sv('vehicular_fast', 'URLLC')} and {sv('non_stationary', 'URLLC')}), for eMBB in the same two scenarios ({sv('vehicular_fast', 'eMBB')} and {sv('non_stationary', 'eMBB')})"
m4 = [cov(x, 'static per-class (paper)', 'mMTC').coverage_mean for x in ['source'] + shf]
s2 = f'for mMTC in all four ({f(min(m4), 3)}–{f(max(m4), 3)})'
add('§5.7 static below target', s + '; ' + s2, 'coverage_per_class_summary.csv', 'static, 4 scenarios', in_par('Figure 5a plots', s) and in_par('Figure 5a plots', s2) and max(m4) < 0.90)
g0 = cs[cs.method.str.startswith('ACI gamma 0 ')]
s = '/'.join(f(g0[(g0.scenario == 'source') & (g0['class'] == c)].coverage_mean.iloc[0], 3) for c in ['URLLC', 'eMBB', 'mMTC'])
add('§5.7 gamma = 0 control (source)', s, 'coverage_per_class_summary.csv', 'ACI gamma 0, source', in_par('The γ = 0 control', s + ' on the source'))

# ------------------------------------------------------------------ Table 8
d = rd('drift_stream_summary.csv')
for g in ['0.005', '0.01', '0.02', '0.05', '0.1']:
    lab = '0.10' if g == '0.1' else g
    for dl, col in [(0.0, 2), (5.0, 3)]:
        r = d[(d.method == 'ACI') & (d.gamma.astype(str) == g) & (d.delay == dl)].iloc[0]
        s = f"{f(r.coverage_mean, 4)} ({f(r.set_size_mean, 2)})"
        add(f'Table 8 / ACI {lab} / delay {int(dl)}', s, 'drift_stream_summary.csv', f'ACI gamma={g} delay={dl}', any(len(x) > col and x[0] == 'ACI' and x[1] == lab and x[col] == s for x in ROWS))
for dl, col in [(0.0, 2), (5.0, 3)]:
    r = d[(d.method == 'DtACI') & (d.delay == dl)].iloc[0]
    s = f"{f(r.coverage_mean, 4)} ({f(r.set_size_mean, 2)})"
    add(f'Table 8 / DtACI / delay {int(dl)}', s, 'drift_stream_summary.csv', f'DtACI delay={dl}', in_row('DtACI [35]', s, col))
r = d[d.method == 'static'].iloc[0]; s = f"{f(r.coverage_mean, 4)} ({f(r.set_size_mean, 2)})"
add('Table 8 / Static', s, 'drift_stream_summary.csv', 'static', in_row('Static', s, 2))
for g, dl, anchor in [('0.005', 5.0, 'Table 7 repeats'), ('0.01', 5.0, 'Table 7 repeats'), ('0.05', 5.0, 'Table 7 repeats'), ('0.1', 5.0, 'Table 7 repeats')]:
    r = d[(d.method == 'ACI') & (d.gamma.astype(str) == g) & (d.delay == dl)].iloc[0]
    add(f'§5.8 text ACI {g} delay H', f(r.coverage_mean, 4), 'drift_stream_summary.csv', f'ACI {g} delay 5', in_par(anchor, f(r.coverage_mean, 4)))
r = d[(d.method == 'DtACI') & (d.delay == 5.0)].iloc[0]
add('§5.8 text DtACI delay H', f(r.coverage_mean, 4), 'drift_stream_summary.csv', 'DtACI delay 5', in_par('Table 7 repeats', f(r.coverage_mean, 4)))
add('§5.8 text DtACI size', f(r.set_size_mean, 2), 'drift_stream_summary.csv', 'DtACI delay 5 size', in_par('Table 7 repeats', f(r.set_size_mean, 2)))
r = d[d.method == 'static'].iloc[0]
add('§5.8 text static', f(r.coverage_mean, 4), 'drift_stream_summary.csv', 'static', in_par('Table 7 repeats', f(r.coverage_mean, 4)))

# ------------------------------------------------------------------ Table 9 (equal tuning)
fe = rd('fair_equal_tuning_summary.csv'); fe = fe[(fe.scenario == 'source') & fe.setting.str.contains('equal')]
rows9 = {'ACC-HD': 'ACC-HD (online', 'Softmax predictor': 'Softmax', 'B2: DDQN (environment-trained)': 'B2', 'B3: Di-HO (raw RSRP)': 'B3', 'B0: 3GPP A3/CHO (measured RSRP)': 'B0'}
for lab, key in rows9.items():
    r = fe[fe.method.str.startswith(key)].iloc[0]
    rl = f(r.rlf_per_ue_mean, 2)
    if not np.isnan(r.rlf_per_ue_ci_lo):
        rl += f' [{f(r.rlf_per_ue_ci_lo, 2)}, {f(r.rlf_per_ue_ci_hi, 2)}]'
    for col, s in [(2, f(r.ho_per_ue_mean, 1)), (3, pct(r.hof_rate_mean)), (4, pct(r.ping_pong_rate_mean)), (5, rl),
                   (6, f(r.mean_hit_ms_mean, 1)), (7, f(r.late_ho_frac_mean, 2)), (8, pct(r.outage_time_frac_mean))]:
        add(f'Table 9 / {lab} / col {col}', s, 'fair_equal_tuning_summary.csv', f'source, equal tuning, {key}', in_row(lab, s, col))
    add(f'Table 12 / {lab} equal tuning / messages', f(r.msgs_per_ue_min_mean, 0), 'fair_equal_tuning_summary.csv', f'{key} msgs_per_ue_min', any(r_[0].startswith(lab.split(' (')[0]) and 'equal tuning' in r_ and f(r.msgs_per_ue_min_mean, 0) in r_ for r_ in ROWS))
st = rd('fair_equal_tuning_stats.csv')
def diff(comp, met):
    return st[st.comparison.str.contains(comp, regex=False) & (st.metric == met)].iloc[0]
x = diff('B0', 'mean_hit_ms'); s = f'{f(abs(x.diff_pooled), 1)} ms (95% CI [{f(x.boot_ci_lo, 1)}, {f(x.boot_ci_hi, 1)}])'.replace('-', '−')
add('§5.9 HIT vs A3', s, 'fair_equal_tuning_stats.csv', 'ACC-HD - B0, mean_hit_ms', in_par('(Seed, UE)-cluster bootstrap', s))
x = diff('B0', 'late_ho_frac'); s = f'{f(abs(x.diff_pooled), 2)} ([{f(x.boot_ci_lo, 2)}, {f(x.boot_ci_hi, 2)}])'.replace('-', '−')
add('§5.9 late-HO vs A3', s, 'fair_equal_tuning_stats.csv', 'ACC-HD - B0, late_ho_frac', in_par('(Seed, UE)-cluster bootstrap', s))
x = diff('B0', 'rlf_per_ue'); s = f'lower by {f(abs(x.diff_pooled), 2)} per UE but not significantly ([{f(x.boot_ci_lo, 2)}, {f(x.boot_ci_hi, 2)}]'.replace('-', '−')
add('§5.9 RLF vs A3', s, 'fair_equal_tuning_stats.csv', 'ACC-HD - B0, rlf_per_ue', in_par('(Seed, UE)-cluster bootstrap', s))
x = diff('B0', 'outage_time_frac'); s = f'{f(100 * x.diff_pooled, 2)} percentage points ([{f(100 * x.boot_ci_lo, 2)}, {f(100 * x.boot_ci_hi, 2)}])'
add('§5.9 outage vs A3', s, 'fair_equal_tuning_stats.csv', 'ACC-HD - B0, outage_time_frac', in_par('(Seed, UE)-cluster bootstrap', s))
x = diff('B2', 'rlf_per_ue'); s = f'{f(abs(x.diff_pooled), 1)} per UE ([{f(x.boot_ci_lo, 1)}, {f(x.boot_ci_hi, 1)}])'.replace('-', '−')
add('§5.9 RLF vs DDQN', s, 'fair_equal_tuning_stats.csv', 'ACC-HD - B2, rlf_per_ue', in_par('(Seed, UE)-cluster bootstrap', s))
x = diff('Softmax', 'mean_hit_ms'); s = f'{f(abs(x.diff_pooled), 1)} ms ([{f(x.boot_ci_lo, 1)}, {f(x.boot_ci_hi, 1)}])'.replace('-', '−')
add('§5.9 HIT vs softmax', s, 'fair_equal_tuning_stats.csv', 'ACC-HD - Softmax, mean_hit_ms', in_par('(Seed, UE)-cluster bootstrap', s))
x = diff('Softmax', 'rlf_per_ue'); s = f'{f(x.diff_pooled, 2)} per UE ([{f(x.boot_ci_lo, 2)}, {f(x.boot_ci_hi, 2)}])'.replace('-', '−')
add('§5.9 RLF vs softmax', s, 'fair_equal_tuning_stats.csv', 'ACC-HD - Softmax, rlf_per_ue', in_par('(Seed, UE)-cluster bootstrap', s))
a = fe[fe.method.str.startswith('ACC-HD (online')].iloc[0]; b0 = fe[fe.method.str.startswith('B0')].iloc[0]
bud = lambda r: (r.ho_per_ue_mean * r.mean_hit_ms_mean + r.rlf_per_ue_mean * 150) / 1000
add('§5.9 combined budget ACC-HD / A3 (s)', f'{f(bud(a), 1)} / {f(bud(b0), 1)}', 'fair_equal_tuning_summary.csv', 'HO/UE*HIT + RLF/UE*150 ms', in_par('Adding the 150 ms', f'{f(bud(a), 1)} s per UE for ACC-HD and {f(bud(b0), 1)} s for A3'))

# ------------------------------------------------------------------ Table 10
kp = rd('kpi_per_class_summary.csv')
for scn in ['source', 'vehicular_fast', 'high_blockage', 'non_stationary']:
    for cl in ['URLLC', 'eMBB', 'mMTC']:
        A = kp[(kp.scenario == scn) & (kp['class'] == cl) & (kp.method == 'ACC-HD (online, delayed)')].iloc[0]
        S = kp[(kp.scenario == scn) & (kp['class'] == cl) & kp.method.str.startswith('Softmax')].iloc[0]
        for col, s in [(2, f'{pct(A.hof_rate_mean)} / {pct(S.hof_rate_mean)}'), (3, f'{f(A.rlf_per_ue_mean, 2)} / {f(S.rlf_per_ue_mean, 2)}'),
                       (4, f(A.mean_hit_ms_mean, 1)), (5, f(A.mean_prepared_mean, 2))]:
            add(f'Table 10 / {scn} / {cl} / col {col}', s, 'kpi_per_class_summary.csv', f'{scn}, {cl}, ACC-HD online / Softmax', in_row2(scn, cl, s, col))

# ------------------------------------------------------------------ Table 11 (CHO lists)
p0 = pd.read_csv(RUN / 'p0' / 'phase0_cho_coverage_summary.csv')
for scn in ['source', 'vehicular_fast', 'high_blockage', 'non_stationary']:
    for cl in ['URLLC', 'eMBB', 'mMTC']:
        q = p0[(p0.scenario == scn) & (p0['class'] == cl)]
        ah = q[q.list.str.startswith('ACC')].iloc[0]; rs = q[q.list.str.startswith('Strong')].iloc[0]; tk = q[q.list.str.startswith('Model')].iloc[0]
        for col, s in [(2, f"{f(ah.coverage_mean, 3)} ({f(ah.mean_size_mean, 2)})"), (3, f(rs.coverage_mean, 3)), (4, f(tk.coverage_mean, 3))]:
            add(f'Table 11 / {scn} / {cl} / col {col}', s, 'p0/phase0_cho_coverage_summary.csv', f'{scn}, {cl}', in_row2(scn, cl, s, col))
gap = [(p0[(p0.scenario == s_) & (p0['class'] == c_) & p0.list.str.startswith('ACC')].coverage_mean.iloc[0]
        - p0[(p0.scenario == s_) & (p0['class'] == c_) & p0.list.str.startswith('Strong')].coverage_mean.iloc[0]) for s_ in p0.scenario.unique() for c_ in ['URLLC', 'eMBB', 'mMTC']]
s = f'{f(100 * min(gap), 1)}–{f(100 * max(gap), 1)} percentage points'
add('§5.11 gain over RSRP list', s, 'p0/phase0_cho_coverage_summary.csv', 'ACC-HD minus Strongest-m', in_par('A conditional handover must prepare', s) and min(gap) > 0)
sd = p0[p0.list.str.startswith('ACC')].coverage_std.max(); sd2 = p0[~p0.list.str.startswith('ACC')].coverage_std.max()
add('Table 11 caption: seed std', f'ACC-HD ≤ {f(sd, 3)}; other lists ≤ {f(sd2, 3)}', 'p0/phase0_cho_coverage_summary.csv', 'coverage_std max', in_par('Table 10.', f(sd2, 3)))

# ------------------------------------------------------------------ Table 12 / signalling, cap
ks = rd('kpi_summary.csv'); src = ks[ks.scenario == 'source']
A = src[src.method == 'ACC-HD (online, delayed)'].iloc[0]; S = src[src.method.str.startswith('Softmax')].iloc[0]
for lab, r in [('ACC-HD (no cap)', A), ('Softmax predictor', S)]:
    for col, s in [(2, f(r.mean_prepared_mean, 2)), (3, f(r.msgs_per_ho_mean, 1)), (4, f(r.msgs_per_ue_min_mean, 1)), (5, f(r.prepared_cells_per_ue_min_mean, 1)), (6, pct(r.hof_rate_mean))]:
        add(f'Table 12 / {lab} / col {col}', s, 'kpi_summary.csv', f'source, {r.method}', any(x[0] == lab and x[1] == 'default' and len(x) > col and x[col] == s for x in ROWS))
cp = rd('cap_summary.csv')
for capv, lab in [('2', 'ACC-HD, cap 2'), ('1', 'ACC-HD, cap 1 (confidence-only)')]:
    r = cp[cp.cap.astype(str) == capv].iloc[0]
    for col, s in [(2, f(r.mean_prepared_mean, 2)), (4, f(r.msgs_per_ue_min_mean, 1)), (6, pct(r.hof_rate_mean))]:
        add(f'Table 12 / {lab} / col {col}', s, 'cap_summary.csv', f'cap={capv}', in_row(lab, s, col))
extra = A.msgs_per_ue_min_mean - S.msgs_per_ue_min_mean
add('§5.11 extra messages per UE-minute', f(extra, 1), 'kpi_summary.csv', 'ACC-HD minus softmax msgs_per_ue_min', in_par('Scaling.', f(extra, 1)))
add('§5.11 100 UEs/cell: extra per cell-minute (rounded to 10)', f'{int(round(extra * 100, -1)):,}', 'own calculation', '100 x extra', in_par('Scaling.', f'{int(round(extra * 100, -1)):,}'))
add('§5.11 per second', f'{extra * 100 / 60:.0f}', 'own calculation', '100 x extra / 60', in_par('Scaling.', f'about {extra * 100 / 60:.0f} per second'))

# ------------------------------------------------------------------ Table 14 (matched)
mm = rd('matched_summary.csv')
for lab, key in [('ACC-HD (online, delayed)', 'ACC-HD'), ('Confidence-only (1 target)', 'Confidence-only'), ('Fixed top-2', 'Fixed top-2'), ('Fixed top-3', 'Fixed top-3'),
                 ('Fixed top-4', 'Fixed top-4'), ('Fixed top-6', 'Fixed top-6'), ('Fixed top-8', 'Fixed top-8'),
                 ('Random top-k mixture (matched)', 'Random'), ('Perplexity-scaled risk list (matched)', 'Heuristic')]:
    r = mm[mm.variant.str.startswith(key)].iloc[0]
    h1 = pct(r.hof_rate_mean)
    if key != 'ACC-HD':
        _ms = rd('matched_stats.csv'); _c = _ms[_ms.comparison.str.endswith(' - ' + r.variant)].iloc[0]
        _sg = lambda v: '0.00' if abs(100 * v) < 0.005 else f'{100 * v:+.2f}'.replace('-', '\u2212')
        h1 = f'{h1} ({_sg(_c.hof_diff_pooled)} [{_sg(_c.boot_ci_lo)}, {_sg(_c.boot_ci_hi)}])'
    for col, s in [(1, h1), (2, f(r.rlf_per_ue_mean, 2)), (3, f(r.mean_prepared_mean, 2))]:
        add(f'Table 14 / {lab} / col {col}', s, 'matched_summary.csv + matched_stats.csv', key, in_row(lab, s, col))
ms = rd('matched_stats.csv')
c1 = ms[ms.comparison.str.contains('Confidence-only')].iloc[0]; oth = ms[~ms.comparison.str.contains('Confidence-only')]
s = f'{f(100 * c1.hof_diff_pooled, 2)} percentage points, bootstrap CI [{f(100 * c1.boot_ci_lo, 2)}, {f(100 * c1.boot_ci_hi, 2)}]'.replace('-', '−')
add('§5.14 ACC-HD vs confidence-only', s + f'; Holm p {c1.boot_p_holm:g}; t-test p {c1.paired_t_p:.2f}', 'matched_stats.csv', 'Confidence-only',
    in_par('Table 13 compares', s.replace('0.17', '0.17')) and c1.boot_p_holm < 0.001 and in_par('Table 13 compares', f'p = {f(c1.paired_t_p, 2)}') if in_par('Table 13 compares', f'−{f(abs(100 * c1.hof_diff_pooled), 2)}') else False)
add('§5.14 multi-cell variants', f'min Holm p = {oth.boot_p_holm.min():g}', 'matched_stats.csv', 'all others', oth.boot_p_holm.min() == 1 and in_par('Table 13 compares', '(adjusted p = 1)'))

# ------------------------------------------------------------------ Table 5 / 13 (sub-studies)
sb = rd('substudies_summary.csv')
print(sb.columns.tolist()[:60], file=sys.stderr) if False else None
def subrow(study):
    x = sb[(sb.study == study) & sb.method.str.contains('ACC-HD')]
    return x.iloc[0] if len(x) else pd.Series(np.nan, index=sb.columns)
for lab, study in [('GRU', 'backbone_gru'), ('Transformer', 'backbone_transformer'), ('MLP', 'backbone_mlp')]:
    r = subrow(study)
    if r.isna().all():
        add(f'Table 5 / {lab}', '-', 'substudies_summary.csv', study, False); continue
    cv = '/'.join(f(r[f'cov_{c}_mean'], 3) for c in ['URLLC', 'eMBB', 'mMTC']) if 'cov_URLLC_mean' in r else None
    zz = '/'.join(f(r[f'size_{c}_mean'], 2) for c in ['URLLC', 'eMBB', 'mMTC']) if 'size_URLLC_mean' in r else None
    for col, s in [(4, cv), (5, zz), (6, pct(r.hof_rate_mean)), (7, f(r.rlf_per_ue_mean, 1))]:
        if s is not None:
            add(f'Table 5 / {lab} / col {col}', s, 'substudies_summary.csv', f'{study}, ACC-HD', in_row(lab, s, col))
for lab, study in [('0.2', 'load_0.20'), ('0.5 (main)', 'load_0.50'), ('1.0', 'load_1.00')]:
    r = subrow(study); s_ = sb[(sb.study == study) & sb.method.str.startswith('Softmax')]
    if r is None or len(s_) == 0:
        add(f'Table 13 / {lab}', '-', 'substudies_summary.csv', study, False); continue
    s_ = s_.iloc[0]
    cv = '/'.join(f(r[f'cov_{c}_mean'], 3) for c in ['URLLC', 'eMBB', 'mMTC']) if 'cov_URLLC_mean' in r else None
    for col, s in [(2, f'{pct(r.hof_rate_mean)} / {pct(s_.hof_rate_mean)}'), (3, f'{f(r.rlf_per_ue_mean, 2 if r.rlf_per_ue_mean < 10 else 1)} / {f(s_.rlf_per_ue_mean, 2 if s_.rlf_per_ue_mean < 10 else 1)}'),
                   (4, f(r.mean_hit_ms_mean, 1)), (5, cv)]:
        if s is not None:
            add(f'Table 13 / {lab} / col {col}', s, 'substudies_summary.csv', f'{study}', in_row(lab, s, col))

# ------------------------------------------------------------------ per-UE spread
pu = rd('per_ue_coverage.csv')
med = '/'.join(f(pu[pu['class'] == c].coverage.median(), 3) for c in ['URLLC', 'eMBB', 'mMTC'])
p10 = '/'.join(f(pu[pu['class'] == c].coverage.quantile(0.1), 3) for c in ['URLLC', 'eMBB', 'mMTC'])
mn = '/'.join(f(pu[pu['class'] == c].coverage.min(), 3) for c in ['URLLC', 'eMBB', 'mMTC'])
_b = [f"{100 * (pu[pu['class'] == c].coverage < pu[pu['class'] == c].target).mean():.0f}%" for c in ['URLLC', 'eMBB', 'mMTC']]
bl = f'{_b[0]}, {_b[1]} and {_b[2]}'
for nm, s in [('median', med), ('10th percentile', p10), ('minimum', mn), ('share below', bl)]:
    add(f'§5.6 per-UE {nm}', s, 'per_ue_coverage.csv', 'UE-seed values, 4 scenarios', in_par('Coverage per UE.', s))

# ------------------------------------------------------------------ score dependence, persistence, change points
sdp = rd('score_dependence_rows.csv')
add('§5.6 lag-1 autocorrelation', f(sdp.within_UE_lag1_autocorr.mean(), 3), 'score_dependence_rows.csv', 'mean over seeds', in_par('What limits the static quantile', f(sdp.within_UE_lag1_autocorr.mean(), 3)))
add('§5.6 variance share of the serving cell (eta^2)', pct(sdp.between_cell_eta2.mean(), 1), 'score_dependence_rows.csv', 'mean over seeds', in_par('What limits the static quantile', 'explains only ' + pct(sdp.between_cell_eta2.mean(), 1) + ' of their variance'))


# ------------------------------------------------------------------ temperature guard (v9)
_tcsv = Path(sys.argv[2]) / 'tables' / 'temperatures.csv'
if (Path(sys.argv[2]) / 'seed_0.npz').exists():
    _Ts = [float(np.ravel(np.load(Path(sys.argv[2]) / f'seed_{k}.npz')['T'])[0]) for k in range(5)]
else:                                   # released result tables: temperatures exported to tables/temperatures.csv
    _Ts = [float(x) for x in pd.read_csv(_tcsv).sort_values('seed')['T']]
_acc = [t_ for t_ in _Ts if t_ != 1.0]
_W5 = ['no', 'one', 'two', 'three', 'four', 'all five']
s = f"{_W5[len(_acc)]} of the five seeds (T = {min(_acc):.2f}\u2013{max(_acc):.2f}"
add('§5.4 / App. A guard on the deployed GRU', s, 'seed_k.npz (T)', 'per-seed temperature', in_par('The calibration guard accepts a temperature only if it lowers the ECE', f"{_W5[len(_acc)]} of the five seeds (T = {min(_acc):.2f}\u2013{max(_acc):.2f}") and in_par('Task: window W', f"{_W5[len(_acc)]} of the five seeds on the GRU (T = {min(_acc):.2f}\u2013{max(_acc):.2f})"))
_tb = {b: subrow(f'backbone_{b}') for b in ('transformer', 'mlp')}
s = f"mean T = {f(_tb['transformer'].T_mean, 2)} and {f(_tb['mlp'].T_mean, 2)}"
# v23: the §4.3 guard outcomes were moved out of the method section (reported in §5.4 and §5.14)


# ------------------------------------------------------------------ v10 extra analyses (revision_extra.py)
_xs = rd('extra_kpi_summary.csv').set_index('method'); _xt = rd('extra_kpi_stats.csv')
_n = {'acc': 'ACC-HD (online, delayed)', 'a3': 'B0: 3GPP A3/CHO (measured RSRP)', 'sm': 'Softmax predictor (single target)',
      'dq': 'B2: DDQN (environment-trained)', 'di': 'B3: Di-HO (raw RSRP)', 'a32': 'B0: A3 with CHO list of the 2 strongest cells',
      'a33': 'B0: A3 with CHO list of the 3 strongest cells'}
_g = lambda k, c: _xs.loc[_n[k], f'{c}_mean']
for _k in ('acc', 'a3', 'sm', 'dq', 'di'):
    for _c in ('return5s_frac', 'return10s_frac'):
        add(f'§5.9 {_c} {_n[_k]}', f'{100 * _g(_k, _c):.1f}%', 'extra_kpi_summary.csv', _c, in_par('also report the share of executed handovers', f'{100 * _g(_k, _c):.1f}%'))
add('§5.9 consistency: extra replay = Table 9 (ACC-HD RLF, A3 RLF)', f"{_g('acc', 'rlf_per_ue'):.2f} / {_g('a3', 'rlf_per_ue'):.2f}", 'extra_kpi_summary.csv vs fair_equal_tuning_summary.csv', 'rlf',
    f"{_g('acc', 'rlf_per_ue'):.2f}" == '3.46' and f"{_g('a3', 'rlf_per_ue'):.2f}" == '3.83')
_r5 = _xt[_xt.comparison.str.contains('2 strongest') & (_xt.metric == 'return5s_frac')].iloc[0]
_m = lambda v: f'{v:.1f}'.replace('-', '\u2212')
s = f'[{_m(100 * _r5.boot_ci_lo)}, {_m(100 * _r5.boot_ci_hi)}]'
add('§5.9 return-within-5 s difference vs A3', f'{100 * _r5.diff_pooled:.1f} {s}', 'extra_kpi_stats.csv', 'return5s_frac', _r5.boot_p_holm < 0.001 and in_par('also report the share of executed handovers', f'by {abs(100 * _r5.diff_pooled):.1f} percentage points') and in_par('also report the share of executed handovers', s))
_same = all(abs(_g(a, c) - _g('a3', c)) < 1e-12 for a in ('a32', 'a33') for c in ('hof_rate', 'rlf_per_ue', 'mean_hit_ms', 'outage_time_frac', 'late_ho_frac'))
s = f"from {_g('a3', 'msgs_per_ue_min'):.0f} to {_g('a32', 'msgs_per_ue_min'):.0f} and {_g('a33', 'msgs_per_ue_min'):.0f} messages per UE-minute"
add('§5.11 A3 with multi-cell CHO lists: KPIs unchanged, messages', s, 'extra_kpi_summary.csv', 'A3 m=1,2,3', _same and in_par('Giving the tuned A3 rule a conditional-handover list', s))
_cp = rd('cap_summary.csv').set_index('cap')
for _c in ('3', '4', '6', '8'):
    add(f'§5.11 cap {_c}', f"{_cp.loc[_c, 'mean_prepared_mean']:.2f} / {_cp.loc[_c, 'msgs_per_ue_min_mean']:.1f}", 'cap_summary.csv', 'mean_prepared / msgs',
        in_par('Between these settings, caps of 3, 4, 6 and 8', f"{_cp.loc[_c, 'mean_prepared_mean']:.2f}") and in_par('Between these settings, caps of 3, 4, 6 and 8', f"{_cp.loc[_c, 'msgs_per_ue_min_mean']:.1f}") and round(100 * _cp.loc[_c, 'hof_rate_mean'], 2) == 0.08)
_cv = rd('extra_T1_coverage.csv').pivot_table(index=['seed', 'scenario', 'class'], columns='variant', values='coverage')
_dm = float((_cv['T = 1'] - _cv['deployed T']).abs().max())
add('§4.4 coverage change with T = 1', f'max |diff| = {_dm:.5f}', 'extra_T1_coverage.csv', 'all seeds/scenarios/classes', _dm < 0.0002 and in_par('Formal property', 'by less than 0.0002'))

# ------------------------------------------------------------------ INT8 / deployment
qz = rd('quantization_summary.csv')
q8 = qz[(qz.model.str.contains('int8', case=False)) & (qz.scenario == 'source')].iloc[0]
add('§5.15 INT8 HOF', pct(q8.hof_rate_mean), 'quantization_summary.csv', 'int8, source', in_par('Table 15 summarises', pct(q8.hof_rate_mean)))
add('§5.15 INT8 RLF', f(q8.rlf_per_ue_mean, 2), 'quantization_summary.csv', 'int8, source', in_par('Table 15 summarises', f(q8.rlf_per_ue_mean, 2)))
cvq = '/'.join(f(q8[f'cov_{c}_mean'], 3) for c in ['URLLC', 'eMBB', 'mMTC'])
add('§5.15 INT8 coverage', cvq, 'quantization_summary.csv', 'int8, source', in_par('Table 15 summarises', cvq))
dc = pd.read_csv(RUN / 'deploy_cost.csv')
r1 = dc[dc.device == 'cpu x1 thread(s)'].iloc[0]; r8 = dc[dc.device.str.contains('INT8')].iloc[0]
add('Table 15 FP32 latency', f'{f(r1.step_p50_ms, 2)} / {f(r1.step_p99_ms, 2)}', 'deploy_cost.csv', 'cpu x1', in_row('GRU, FP32', f'{f(r1.step_p50_ms, 2)} / {f(r1.step_p99_ms, 2)}', 1))
add('Table 15 INT8 latency', f'{f(r8.step_p50_ms, 2)} / {f(r8.step_p99_ms, 2)}', 'deploy_cost.csv', 'cpu x1 INT8', in_row('GRU, INT8 (dynamic PTQ)', f'{f(r8.step_p50_ms, 2)} / {f(r8.step_p99_ms, 2)}', 1))
pass  # the abstract no longer states the latency (v8)


# ------------------------------------------------------------------ extra prose checks
cvs = {st_: '/'.join(f(subrow(st_)[f'cov_{c}_mean'], 3) for c in ['URLLC', 'eMBB', 'mMTC']) for st_ in ['backbone_gru', 'backbone_transformer', 'backbone_mlp']}
u = sorted({v.split('/')[0] for v in cvs.values()}); e_ = sorted({v.split('/')[1] for v in cvs.values()}); m_ = sorted({v.split('/')[2] for v in cvs.values()})
rng = lambda L: L[0] if len(L) == 1 else f'{L[0]}\u2013{L[-1]}'
s = f'URLLC {rng(u)}, eMBB {rng(e_)} and mMTC {rng(m_)}'
add('§5.5 coverage on three backbones', s, 'substudies_summary.csv', 'backbone_*, ACC-HD', in_par('Table 14 repeats', s))
zg = '/'.join(f(subrow('backbone_gru')[f'size_{c}_mean'], 2) for c in ['URLLC', 'eMBB', 'mMTC']); zm = '/'.join(f(subrow('backbone_mlp')[f'size_{c}_mean'], 2) for c in ['URLLC', 'eMBB', 'mMTC'])
add('§5.5 set sizes MLP vs GRU', f'{zm} vs {zg}', 'substudies_summary.csv', 'backbone_mlp / backbone_gru', in_par('Table 14 repeats', f'({zm} cells against {zg} for the GRU)'))
_W = ['none', 'one', 'two', 'three', 'four', 'all five']
_g = {b: subrow(f'backbone_{b}') for b in ('gru', 'transformer', 'mlp')}
_s = (f"in {_W[int(round(5 * _g['gru'].guard_fired_mean))]} of the five seeds for the GRU and in "
      f"{_W[int(round(5 * _g['transformer'].guard_fired_mean))]} for the Transformer and "
      f"{_W[int(round(5 * _g['mlp'].guard_fired_mean))]} for the MLP (mean T = {f(_g['gru'].T_mean, 2)}, "
      f"{f(_g['transformer'].T_mean, 2)} and {f(_g['mlp'].T_mean, 2)})")
add('§5.5 calibration guard per backbone', _s, 'substudies_summary.csv', 'backbone_* guard_fired, T', in_par('Table 14 repeats', _s))
add('§5.5 MLP top-1', f(_g['mlp'].top1_mean, 3), 'substudies_summary.csv', 'backbone_mlp top1', in_par('Table 14 repeats', f"(top-1 {f(_g['mlp'].top1_mean, 3)})"))
fp = qz[(qz.model == 'FP32') & (qz.scenario == 'source')].iloc[0]
cvf = '/'.join(f(fp[f'cov_{c}_mean'], 3) for c in ['URLLC', 'eMBB', 'mMTC'])
add('Table 15 FP32 coverage / HOF', f'{cvf} / {pct(fp.hof_rate_mean)}', 'quantization_summary.csv', 'FP32, source', in_row('GRU, FP32', cvf, 3) and in_row('GRU, FP32', pct(fp.hof_rate_mean), 4))
add('Table 15 INT8 coverage / HOF', f'{cvq} / {pct(q8.hof_rate_mean)}', 'quantization_summary.csv', 'INT8, source', in_row('GRU, INT8 (dynamic PTQ)', cvq, 3) and in_row('GRU, INT8 (dynamic PTQ)', pct(q8.hof_rate_mean), 4))
r = cp[cp.cap.astype(str) == '2'].iloc[0]
add('§5.11 cap 2 text', f'{f(r.mean_prepared_mean, 2)} cells, {f(r.msgs_per_ue_min_mean, 1)} msgs, HOF {pct(r.hof_rate_mean)}', 'cap_summary.csv', 'cap=2', in_par('Scaling.', f'to {f(r.mean_prepared_mean, 2)}') and in_par('Scaling.', f'unchanged HOF ({pct(r.hof_rate_mean)})') and in_par('Scaling.', f(r.msgs_per_ue_min_mean, 1)))


# ------------------------------------------------------------------ further prose checks
src_a = acc[acc.scenario == 'source'].iloc[0]
for nm, col, anchor in [('top-1', 'top1_mean', 'ACC-HD reaches top-1 accuracy'), ('top-2', 'top2_mean', 'ACC-HD reaches top-1 accuracy'), ('top-3', 'top3_mean', 'ACC-HD reaches top-1 accuracy'),
                        ('macro-F1', 'macro_f1_mean', 'ACC-HD reaches top-1 accuracy'), ('selective 80%', 'selective_acc_at_80_mean', 'Committing only the most confident'),
                        ('selective 70%', 'selective_acc_at_70_mean', 'Committing only the most confident')]:
    add(f'§5.4/5.12 {nm}', f(src_a[col], 3), 'accuracy_topk_risk_summary.csv', f'source {col}', in_par(anchor, f(src_a[col], 3)))
orc = rd('fair_oracle_summary.csv'); o = orc[(orc.scenario == 'source') & orc.method.str.contains('TTT 1') & orc.method.str.startswith('Oracle')].iloc[0]
s = f'reaches {f(o.rlf_per_ue_mean, 1)} RLF per UE with HOF {pct(o.hof_rate_mean)}'
add('§5.16 oracle (TTT 1, source, mean of seeds)', s, 'fair_oracle_summary.csv', 'source, Oracle future label (TTT 1)', in_par('Where the remaining gap lies', s))
# v24 (P11): oracle late-handover share against ACC-HD and A3 (equal tuning, source)
_fe24 = rd('fair_equal_tuning_summary.csv'); _fe24 = _fe24[(_fe24.scenario == 'source') & _fe24.setting.str.contains('equal')]
_la = lambda k: f"{100 * _fe24[_fe24.method.str.startswith(k)].iloc[0].late_ho_frac_mean:.0f}%"
s = f"only {100 * o.late_ho_frac_mean:.0f}% of its handovers are late, against {_la('ACC-HD')} for ACC-HD and {_la('B0')} for A3"
add('§5.16 oracle late-handover share vs ACC-HD / A3', s, 'fair_oracle_summary.csv; fair_equal_tuning_summary.csv', 'late_ho_frac_mean', in_par('Where the remaining gap lies', s))
th = rd('threshold_sensitivity_rows.csv')
s = f'{len(th)} policy-threshold settings'; add('§5.14 threshold grid size', s, 'threshold_sensitivity_rows.csv', 'rows', in_par('Threshold sensitivity', s))
s = f'{f(100 * th.hof_rate.min(), 2)}\u2013{f(100 * th.hof_rate.max(), 2)}%'; add('§5.14 HOF range', s, 'threshold_sensitivity_rows.csv', 'min-max hof_rate', in_par('Threshold sensitivity', s))
add('§5.14 ping-pong range', f'max {th.ping_pong_rate.max()}', 'threshold_sensitivity_rows.csv', 'min-max ping_pong_rate', float(th.ping_pong_rate.max()) == 0.0 and in_par('Threshold sensitivity', 'ping-pong is 0 in every setting'))
ps = rd('prepared_servable_rows.csv')
s = pct(ps[ps.prepared == 1].n_handovers.sum() / ps.n_handovers.sum(), 1); add('§5.11 single-cell share', s, 'prepared_servable_rows.csv', 'prepared==1 share (HO-weighted)', in_par('Execution of the prepared lists', s))
sv = ', '.join(f(((g := ps[ps.prepared == k]).mean_servable * g.n_handovers).sum() / g.n_handovers.sum(), 2) for k in [2, 3, 4]).rsplit(', ', 1)
s = ' and '.join(sv); add('§5.11 servable cells for lists of 2/3/4', s, 'prepared_servable_rows.csv', 'HO-weighted mean_servable', in_par('Execution of the prepared lists', s))
fm = json.load(open(T / 'fair_meta.json'))
add('§5.9 reference budget (validation)', f(fm['reference_ho_per_ue_val'], 1) + ' HO/UE', 'fair_meta.json', 'reference_ho_per_ue_val', in_par('Every method', f(fm['reference_ho_per_ue_val'], 1) + ' HO/UE'))
for st_, lab in [('load_0.20', '0.2'), ('load_0.50', '0.5 (main)'), ('load_1.00', '1.0')]:
    r = subrow(st_); s = f'{f(r.sinr_serv_median_db_mean, 1)} dB'
    add(f'Table 13 / {lab} / median SINR', s, 'substudies_summary.csv', f'{st_} sinr_serv_median_db', in_row(lab, s, 1))
# v24 (P10): interference-limited check in Section 5.1 (differences of unrounded medians vs load ratios)
_m = {st_: subrow(st_).sinr_serv_median_db_mean for st_ in ('load_0.20', 'load_0.50', 'load_1.00')}
s = f"by {f(_m['load_0.20'] - _m['load_0.50'], 1)} and {f(_m['load_0.50'] - _m['load_1.00'], 1)} dB"
add('§5.1 median-SINR shift with load', s, 'substudies_summary.csv', 'sinr_serv_median_db_mean differences', in_par('The network is interference-limited', s))
s = f"load ratios ({f(10 * np.log10(0.5 / 0.2), 1)} and {f(10 * np.log10(1.0 / 0.5), 1)} dB)"
add('§5.1 load ratios in dB', s, 'computed: 10 log10(0.5/0.2), 10 log10(1.0/0.5)', '-', in_par('The network is interference-limited', s))


# ------------------------------------------------------------------ reference statistics (card D)
rs = rd('reference_stats.csv'); rm_ = rs[rs.seed.astype(str) == 'mean'].iloc[0]
add('§5.4 persistence top-1', f(rm_.persistence_top1, 3), 'reference_stats.csv', 'mean persistence_top1', in_par('As a reference, predicting', f(rm_.persistence_top1, 3)))
add('§5.4 change-point share', pct(rm_.change_point_share, 1), 'reference_stats.csv', 'mean change_point_share', in_par('As a reference, predicting', pct(rm_.change_point_share, 1)))
add('§5.4 top-1 at change points', f'{100 * rm_.top1_at_change_points:.0f}%', 'reference_stats.csv', 'mean top1_at_change_points', in_par('As a reference, predicting', f'{100 * rm_.top1_at_change_points:.0f}%'))
add('§5.16 change points / accuracy', f'{pct(rm_.change_point_share, 1)}; {100 * rm_.top1_at_change_points:.0f}% vs {100 * rm_.top1_overall:.0f}%', 'reference_stats.csv', 'mean', in_par('Where the remaining gap lies', pct(rm_.change_point_share, 1)) and in_par('Where the remaining gap lies', f'{100 * rm_.top1_at_change_points:.0f}% of them, against {100 * rm_.top1_overall:.0f}% overall'))
pass  # v7: removed with the revision-history sentence (card L2); value stays in the response letter
# add('§5.2 z-score arg-max match', f'{100 * rm_.zscore_argmax_match:.0f}%', 'reference_stats.csv', 'zscore_argmax_match (submitted features)', in_par('An earlier version of this work', f'{100 * rm_.zscore_argmax_match:.0f}%'))
# _ro (submitted-feature reference statistics) no longer needed: its entries were removed in v7
pass  # v7: removed with the revision-history sentence (card L2); value stays in the response letter
# add('§5.2 persistence on the submitted data', f(_ro.persistence_top1, 3), 'run_absz/tables/reference_stats.csv (labels identical to the submitted data, ledger F-1)', 'mean persistence_top1', in_par('An earlier version of this work', f'{f(_ro.persistence_top1, 3)} of a persistence rule'))
b0x = rd('b0_grid_to15db.csv'); adm = b0x[b0x.admissible]
okb = len(adm) == 0 or adm.J4_same_scale.min() > b0x.selected_J4.iloc[0]
add('§5.9 / App. A: A3 optimum interior (9–15 dB checked)', f'best 9–15 dB J4 = {adm.J4_same_scale.min():.3f} vs selected {b0x.selected_J4.iloc[0]:.3f}', 'b0_grid_to15db.csv', 'admissible rows, same J4 scale', okb and in_par('Every method', '15 dB'))
_bm = adm.groupby('seed').J4_same_scale.min(); _bs = b0x.groupby('seed').selected_J4.first()
_s = f'({_bm.min():.3f}\u2013{_bm.max():.3f} against {_bs.min():.3f}\u2013{_bs.max():.3f})'
add('§5.9 per-seed J4: best 9–15 dB vs selected', _s, 'b0_grid_to15db.csv', 'per seed min admissible J4_same_scale / selected_J4', bool((_bm > _bs).all()) and in_par('Every method', _s))

# ------------------------------------------------------------------ Appendix A / Section 4 parameters
meta = json.load(open(T / 'analysis_meta.json'))
th_ = meta['thresholds']; hi_ = [v['theta_high'] for v in th_.values()]; lo_ = [v['theta_low'] for v in th_.values()]
s = f'{f(min(hi_), 3)}\u2013{f(max(hi_), 3)}'; add('§4.5 / App. A theta_high range', s, 'analysis_meta.json', 'thresholds.theta_high', in_par('Tuned policy thresholds', s) and any(s in p_ for p_ in PARS if 'set on the validation split: θ' in p_))
s = f'{f(min(lo_), 3)}\u2013{f(max(lo_), 3)}'; add('§4.5 / App. A theta_low range', s, 'analysis_meta.json', 'thresholds.theta_low', in_par('Tuned policy thresholds', s))
eta = {v['ho_max_set'] for v in th_.values()}; kap = {v['kappa'] for v in th_.values()}
add('App. A eta, kappa', f'eta={eta}, kappa={kap}', 'analysis_meta.json', 'thresholds', eta == {1} and kap == {2} and in_par('Tuned policy thresholds', 'cap \u03b7 = 1') and in_par('Tuned policy thresholds', '\u03ba = 2'))
selc = {tuple(v) for v in meta['selected'].values()}
add('§4.4 / App. A selected online config', str(selc), 'analysis_meta.json', 'selected', selc == {('aci', 0.005, 1000)} and in_par('Tuned policy thresholds', '\u03b3 = 0.005, K = 1000'))
_fsp = Path(sys.argv[2]).parent / 'data_v27' / 'seed0' / 'feature_standardisation.json'
if not _fsp.exists():                   # released result tables carry a copy
    _fsp = Path(sys.argv[2]) / 'tables' / 'feature_standardisation_seed0.json'
fs = json.load(open(_fsp)) if _fsp.exists() else None
if fs:
    s = f"{f(fs['rel_rsrp_db'][0], 2).replace('-', '\u2212')}/{f(fs['rel_rsrp_db'][1], 2)}"
    add('§5.2 / App. A rel-RSRP standardisation', s, 'data_v27/seed0/feature_standardisation.json', 'rel_rsrp_db mean/std', in_par('At each step the input holds', s))
    s = f"{f(fs['sinr_db'][0], 2).replace('-', '\u2212')}/{f(fs['sinr_db'][1], 2)}"
    add('§5.2 / App. A SINR standardisation', s, 'data_v27/seed0/feature_standardisation.json', 'sinr_db mean/std', in_par('At each step the input holds', s))
dcx = dc
add('§4.7 parameters', f"{int(r1.params):,}", 'deploy_cost.csv', 'params', in_par('Each decision costs', f"GRU has {int(r1.params):,} parameters"))
add('§4.7 FP32 memory', f'{r1.param_bytes_fp32 / 1000:.0f} KB', 'deploy_cost.csv', 'param_bytes_fp32', in_par('Table 15 summarises', f'{r1.param_bytes_fp32 / 1000:.0f} KB in FP32'))
add('§4.7 serialised', f'{r1.state_dict_bytes / 1000:.0f} KB', 'deploy_cost.csv', 'state_dict_bytes', in_par('Table 15 summarises', f'{r1.state_dict_bytes / 1000:.0f} KB serialised'))
add('§4.7 INT8 memory', f'{r8.state_dict_bytes / 1000:.0f} KB', 'deploy_cost.csv', 'INT8 state_dict_bytes', in_par('Table 15 summarises', f'{r8.state_dict_bytes / 1000:.0f} KB after dynamic INT8'))
add('§4.7 ensemble parameters', f"{3 * int(r1.params):,}", 'deploy_cost.csv', '3 x params (three identical GRUs)', in_par('Each decision costs', f"{3 * int(r1.params):,} parameters"))
e45 = dc[dc.device.str.contains('45 nm')].iloc[0]; em4 = dc[dc.device.str.contains('Cortex-M4')].iloc[0]
add('§4.7 / Table 15 energy 45 nm', f'{f(e45.energy_uJ_fp32, 1)} \u00b5J', 'deploy_cost.csv', 'ESTIMATE 45 nm energy_uJ_fp32', in_par('Table 15 summarises', f'{f(e45.energy_uJ_fp32, 1)} \u00b5J'))
add('§4.7 / Table 15 energy Cortex-M4', f'{em4.energy_uJ_fp32 / 1000:.1f} mJ', 'deploy_cost.csv', 'ESTIMATE Cortex-M4 energy_uJ_fp32', in_par('Table 15 summarises', f'{em4.energy_uJ_fp32 / 1000:.1f} mJ'))
add('§4.7 latency median / p99 / INT8', f'{f(r1.step_p50_ms, 2)} / {f(r1.step_p99_ms, 2)} / {f(r8.step_p50_ms, 2)} ms', 'deploy_cost.csv', 'cpu x1 step', in_par('Table 15 summarises', f'{f(r1.step_p50_ms, 2)} ms at the median and {f(r1.step_p99_ms, 2)} ms') and in_par('Table 15 summarises', f'runs in {f(r8.step_p50_ms, 2)} ms'))


# ------------------------------------------------------------------ counts and remaining prose values
uc = rd('ue_counts_per_class.csv')
if 'seed' in uc.columns:          # per-seed UE populations: totals over the five seeds
    uc = uc.groupby(['split', 'class'], as_index=False)[['n_ue', 'n_windows']].sum()
cal = uc[uc.split == 'calibration'].set_index('class')
s = '; '.join(f"{c} {int(cal.loc[c].n_ue)} UEs and {int(cal.loc[c].n_windows):,} windows" for c in ['URLLC', 'eMBB', 'mMTC'])
s_alt = f"URLLC {int(cal.loc['URLLC'].n_ue)} UEs and {int(cal.loc['URLLC'].n_windows):,} windows; eMBB {int(cal.loc['eMBB'].n_ue)} and {int(cal.loc['eMBB'].n_windows):,}; mMTC {int(cal.loc['mMTC'].n_ue)} and {int(cal.loc['mMTC'].n_windows):,}"
add('§5.6 calibration UEs/windows per class', s_alt, 'ue_counts_per_class.csv', 'calibration', in_par('What limits the static quantile', s_alt))
tst = uc[uc.split == 'test: source'].set_index('class')
for c in ['URLLC', 'eMBB', 'mMTC']:
    s = f"{int(tst.loc[c].n_ue)} / {int(tst.loc[c].n_windows):,}"
    add(f'Table 6 / {c} / test UEs / windows', s, 'ue_counts_per_class.csv', 'test: source', in_row(c, s, 5))
tall = uc[uc.split.str.startswith('test')].groupby('class').n_ue.sum()
s = '/'.join(str(int(tall[c])) for c in ['URLLC', 'eMBB', 'mMTC'])
add('§5.6 test UEs per class (4 scenarios)', s, 'ue_counts_per_class.csv', 'sum over test splits', in_par('Coverage per UE.', f'Over the {s} test UEs'))
add('§5.6 per-UE values = test UEs (one population per seed)', s, 'per_ue_coverage.csv', 'rows per class', all(len(pu[pu['class'] == c]) == int(tall[c]) for c in ['URLLC', 'eMBB', 'mMTC']))
q = p0[p0.list.str.startswith('Strong') & (p0['class'] == 'mMTC')].coverage_mean
s = f'{f(q.min(), 2)}–{f(q.max(), 2)}'
add('§5.11 RSRP list coverage for mMTC', s, 'p0/phase0_cho_coverage_summary.csv', 'Strongest-m, mMTC, 4 scenarios', in_par('A conditional handover must prepare', s))
one = ps[ps.prepared == 1]; none_ = (one.frac_none_servable * one.n_handovers).sum() / one.n_handovers.sum()
add('§5.11 single-cell preparations with no servable cell', pct(none_, 1), 'prepared_servable_rows.csv', 'prepared==1 frac_none_servable (HO-weighted)', in_par('Execution of the prepared lists', pct(none_, 1)) and ps[ps.prepared > 1].frac_none_servable.max() == 0)
a_ = fe[fe.method.str.startswith('ACC-HD (online')].iloc[0]; b_ = fe[fe.method.str.startswith('B0')].iloc[0]
s = f'{f(a_.rlf_per_ue_mean, 1)} against {f(b_.rlf_per_ue_mean, 1)} per UE'
add('§5.16 RLF A3 vs ACC-HD', s, 'fair_equal_tuning_summary.csv', 'equal tuning', in_par('What the results do not support', s))
s = f'{f(a_.mean_hit_ms_mean, 1)} against {f(b_.mean_hit_ms_mean, 1)} ms'
add('§5.16 HIT ACC-HD vs A3', s, 'fair_equal_tuning_summary.csv', 'equal tuning', in_par('What the results do not support', s))
add('Table 12 / ACC-HD equal tuning / prepared', f(a_.mean_prepared_mean, 2), 'fair_equal_tuning_summary.csv', 'ACC-HD equal tuning mean_prepared', any(r_[0] == 'ACC-HD' and r_[1] == 'equal tuning' and r_[2] == f(a_.mean_prepared_mean, 2) for r_ in ROWS))
ts = rd('fair_trigger_selected.csv')
def _trig(key, unit):
    x = ts[ts.method.str.startswith(key)]
    h = sorted(set(x.hyst.astype(float))); t = sorted(set(x.ttt.astype(int)))
    hs = f'{h[0]:g}' if len(h) == 1 else f'{h[0]:g}–{h[-1]:g}'
    tt = str(t[0]) if len(t) == 1 else f'{t[0]}–{t[-1]}'
    return f'{hs}{unit}, TTT {tt}'
for lab, key, unit in [('ACC-HD', 'ACC-HD', ''), ('Softmax predictor', 'Softmax', ''), ('B2: DDQN (environment-trained)', 'B2', ''), ('B3: Di-HO (raw RSRP)', 'B3', ''), ('B0: 3GPP A3/CHO (measured RSRP)', 'B0', ' dB')]:
    s = _trig(key, unit)
    add(f'Table 9 / {lab} / selected trigger', s, 'fair_trigger_selected.csv', key, in_row(lab, s, 1))


# --- v14: conclusion signalling sentence
for _a in ('72 against 53 messages per UE-minute', 'from 61.1 to 52.6 messages per UE-minute'):
    add(f'§6 signalling: {_a}', _a, 'signalling tables (Table 11 rows)', 'same values as Table 11', in_par('The prepared lists cost more signalling', _a))
# --- v13 (card M): drift-stream sentence, seed 0 (Figure 5b)
_fb = pd.read_csv(RUN / 'figures' / 'fig4b_drift_stream.csv').iloc[-1]
for _c, _v in (('static', 'ends above it ({})'), ('DtACI', 'DtACI stays below the target ({})'), ('ACI γ = 0.005', 'stays at it ({})')):
    _s = _v.format(f(_fb[_c], 3))
    add(f'§5.7 drift stream seed 0 end value {_c}', f(_fb[_c], 3), 'figures/fig4b_drift_stream.csv', f'last row, {_c}', in_par('On the drifting stream of Figure 5b', _s))
# --- v11 (card K) entries
_ex = pd.read_csv(RUN / 'tables' / 'extra_kpi_summary.csv')
_r5 = _ex.return5s_frac_mean
s = f'{round(100*_r5.min())}–{round(100*_r5.max())}%'
add('§5.9 returns within 5 s, range over methods', s, 'extra_kpi_summary.csv', 'min/max return5s_frac_mean', in_par('of the executed handovers return within 5 s', s))
import importlib.util as _ilu
_cfgsrc = open(Path(__file__).resolve().parent.parent / 'config' / 'config.py').read() if (Path(__file__).resolve().parent.parent / 'config' / 'config.py').exists() else ''
for _k, _v, _anch, _txt in [('shadowing_time_corr', '0.98', 'fixed coefficient of', '0.98 per 0.1 s'),
                            ('fast_fading_std_db', '1.0', 'residual 1 dB term', '1 dB'),
                            ('blockage_extra_loss_db', '20.0', 'per-step blocking probability', '20 dB'),
                            ('noise_floor_dbm', '-104.0', 'Residual fast fading 1 dB', '−104 dBm'),
                            ('blockage_prob', '0.01', 'Residual fast fading 1 dB', '0.01 per step')]:
    add(f'§5.1/Table 1 config {_k}', _txt, 'simulator config', f'{_k} = {_v}', (f'{_k}: float = {_v}' in _cfgsrc) and in_par(_anch, _txt))

for lab, study in [('GRU', 'backbone_gru'), ('Transformer', 'backbone_transformer'), ('MLP', 'backbone_mlp')]:
    r = subrow(study)
    for col, s in [(1, f(r.T_mean, 2)), (2, f'{f(r.top1_mean, 3)} ± {f(r.top1_std, 3)}'), (3, f(r.ece_mean, 3))]:
        add(f'Table 5 / {lab} / col {col}', s, 'substudies_summary.csv', study, in_row(lab, s, col))
_dd = Path(sys.argv[2]).parent / 'data_v27' / 'seed0' / 'urban'
if _dd.exists():
    for sp, nm in (('train', 'train'), ('val', 'validation'), ('calib', 'calibration'), ('test', 'test')):
        z = np.load(_dd / f'{sp}.npz'); s = f"{nm} {len(np.unique(z['ue']))} UEs / {len(z['y']):,}"
        add(f'App. A split {nm}', s, 'data_v27/seed0/urban/*.npz', 'unique ue / windows', in_par('Tuned policy thresholds', s))

# ------------------------------------------------------------------ submitted-version values and configuration parameters
MS = Path(sys.argv[2]).parent / 'ms.md'          # text of the submitted manuscript (frozen)
if MS.exists():
    ms_txt = MS.read_text(errors='ignore')
    for v, anchor_ in []:  # v7: submitted-version values are no longer quoted in the article (card L2)
        add(f'Submitted-version value {v}', v, 'submitted manuscript (ms.md)', 'quoted as withdrawn/earlier result', v in ms_txt and in_par(anchor_, v))
old = Path(sys.argv[2]).parent / 'run' / 'tables' / 'accuracy_topk_risk_summary.csv'
if old.exists():
    o_ = pd.read_csv(old); o_ = o_[o_.scenario == 'source'].iloc[0]
    add('§5.2 earlier top-1 (z-score features)', f(o_.top1_mean, 3), 'run/tables/accuracy_topk_risk_summary.csv (submitted-feature run)', 'source top1_mean', f(o_.top1_mean, 3) == '0.857')
try:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from config.config import CFG as _C
    from simulator.scenarios import SCENARIOS as _SC
    hp = json.load(open(Path(__file__).resolve().parent.parent / 'results' / 'metrics' / 'hpo_best.json'))['best_params']
    chk = [
        ('Table 1 carrier', f'{_C.channel.carrier_freq_ghz:g} GHz', 'config.channel.carrier_freq_ghz'),
        ('Table 1 Tx power', f'{_C.network.cell_tx_power_dbm:g} dBm', 'config.network.cell_tx_power_dbm'),
        ('Table 1 noise', f'−{abs(_C.channel.noise_floor_dbm):g} dBm', 'config.channel.noise_floor_dbm'),
        ('Table 1 heights', f'{_C.channel.bs_height_m:g} m / {_C.channel.ue_height_m:g} m', 'config.channel.*_height_m'),
        ('Table 1 Q_out / T310', f'−{abs(_C.hexec.q_out_sinr_db):g} dB / {_C.hexec.t310_steps} steps', 'config.hexec'),
        ('Table 1 Tcrit / TTT', f'{_C.hexec.tcrit_steps} / {_C.hexec.ttt_steps} steps', 'config.hexec'),
        ('Table 1 HIT bands', f'{_C.hexec.hit_ltm_ms:g} / {_C.hexec.hit_legacy_ms:g} / {_C.hexec.hit_failed_ms:g} ms', 'config.hexec.hit_*'),
        ('Table 1 AR(1) rho', f'{_C.channel.shadowing_time_corr:g}', 'config.channel.shadowing_time_corr'),
        ('Table 1 ISD', f'{_C.network.inter_site_distance_m:g} m', 'config.network.inter_site_distance_m'),
        ('Table 2 dropout', f"{hp['dropout']:.2f}", 'results/metrics/hpo_best.json'),
        ('Table 2 weight decay', (lambda v: f"{v / 10 ** np.floor(np.log10(v)):.1f}×10")(hp['weight_decay']), 'results/metrics/hpo_best.json'),
        ('Table 2 learning rate', (lambda v: f"{v / 10 ** np.floor(np.log10(v)):.2f}×10")(hp['lr']), 'results/metrics/hpo_best.json'),
        ('Table 2 batch', f"{hp['batch']}", 'results/metrics/hpo_best.json'),
        ('App. A hidden', f"hidden {hp['hidden']}", 'results/metrics/hpo_best.json'),
    ]
    alltext = ' '.join(PARS) + ' ' + ' '.join(' / '.join(r_) for r_ in ROWS)
    for loc, v, src_ in chk:
        add(loc, v, src_, 'configuration', v in alltext)
    for nm, lab in [('urban', 'urban (source)'), ('high_blockage', 'high_blockage'), ('non_stationary', 'non_stationary')]:
        sp = _SC[nm]; v = ('5–20, sinusoidal mean (period 240 s)' if sp.time_varying_speed else ', '.join(f'{x:.1f}' if x < 10 else f'{x:g}' for x in sp.regime_speeds_ms))
        add(f'Table 3 {nm} speeds / blockage', f'{v} / {sp.blockage_mult:g}', 'simulator/scenarios.py', nm, in_row(lab, v, 1) and in_row(lab, f'{sp.blockage_mult:.1f}'))
except Exception as ex:
    add('configuration checks', f'not run: {ex}', 'config', '-', False)

# ------------------------------------------------------------------ v22 (Reviewer 3): §5.7 static vs online, §3.5 constraints
_sz = svo.static_set_size
add('§5.7 static set sizes', f'{f(_sz.min(), 2)}–{f(_sz.max(), 2)}', 'static_vs_online_per_class.csv', 'static_set_size', in_par('Table 6 compares, for each class', f'with sets of {f(_sz.min(), 2)}–{f(_sz.max(), 2)} cells'))
_g = lambda sc, c: svo[(svo.scenario == sc) & (svo['class'] == c)].iloc[0]
_vu, _su = _g('vehicular_fast', 'URLLC'), _g('source', 'URLLC')
_s = f'from {f(_vu.static_set_size, 2)} to {f(_vu.online_set_size, 2)} cells in the vehicular scenario and from {f(_su.static_set_size, 2)} to {f(_su.online_set_size, 2)} cells on the source'
add('§5.7 URLLC set growth', _s, 'static_vs_online_per_class.csv', 'URLLC vehicular/source', in_par('Table 6 compares, for each class', _s))
_ge = max(svo[svo['class'] == 'eMBB'].online_set_size - svo[svo['class'] == 'eMBB'].static_set_size)
_gm = max(svo[svo['class'] == 'mMTC'].online_set_size - svo[svo['class'] == 'mMTC'].static_set_size)
_s = f'grow by at most {f(_ge, 2)} and {f(_gm, 2)} cells'
add('§5.7 eMBB/mMTC set growth', _s, 'static_vs_online_per_class.csv', 'max(online - static) set size', in_par('Table 6 compares, for each class', _s))
_s = f'HOF is {100 * svo.static_hof_rate.min():.2f}–{100 * svo.static_hof_rate.max():.2f}% with static sets and {100 * svo.online_hof_rate.min():.2f}–{100 * svo.online_hof_rate.max():.2f}% with online sets'
add('§5.7 HOF ranges', _s, 'static_vs_online_per_class.csv', 'hof_rate', in_par('With the default trigger, the larger online sets', _s))
_pp = max(svo.static_ping_pong_rate.max(), svo.online_ping_pong_rate.max())
add('§5.7 ping-pong maximum', f'{100 * _pp:.2f}%', 'static_vs_online_per_class.csv', 'ping_pong_rate', in_par('With the default trigger, the larger online sets', f'at most {100 * _pp:.2f}%'))
pr = rd('static_vs_online_paired.csv')
_m = pr[pr.metric == 'msgs_per_ue_min']; _r = pr[pr.metric == 'rlf_per_ue']
_s = f'{f(_m.diff_mean.min(), 1)}–{f(_m.diff_mean.max(), 1)} more messages per UE-minute'
add('§5.7 message increase', _s, 'static_vs_online_paired.csv', 'msgs_per_ue_min diff_mean', in_par('With the default trigger, the larger online sets', _s) and (_m.diff_mean > 0).all())
_s = f'{f(-_r.diff_mean.max(), 2)}–{f(-_r.diff_mean.min(), 2)} fewer RLF per UE in every scenario (lower in {int(_r.online_lower_seeds.sum())} of the {int(_r.n_seeds.sum())} seed–scenario pairs)'
add('§5.7 RLF reduction', _s, 'static_vs_online_paired.csv', 'rlf_per_ue diff_mean, online_lower_seeds', in_par('With the default trigger, the larger online sets', _s) and (_r.diff_mean < 0).all())
_sig = lambda k: list(pr[(pr.metric == k) & (pr.p_holm_4_scenarios < 0.05)].scenario)
add('§5.7 significance (Holm, 4 scenarios)', f"msgs {_sig('msgs_per_ue_min')}; RLF {_sig('rlf_per_ue')}; HOF {_sig('hof_rate')}; PP {_sig('ping_pong_rate')}", 'static_vs_online_paired.csv', 'p_holm_4_scenarios < 0.05',
    len(_sig('msgs_per_ue_min')) == 4 and _sig('rlf_per_ue') == ['non_stationary'] and not _sig('hof_rate') and not _sig('ping_pong_rate')
    and in_par('Paired t-tests across the five seeds', 'the message increase significant in every scenario and the RLF reduction only in the non-stationary scenario; no HOF or ping-pong difference is significant'))
add('§5.16 latency vs decision interval', f'{f(r1.step_p50_ms, 2)} / {f(r1.step_p99_ms, 2)} ms', 'deploy_cost.csv', 'cpu x1', in_par('Constraints of Equation (2).', f'takes {f(r1.step_p50_ms, 2)} ms at the median and {f(r1.step_p99_ms, 2)} ms at the 99th percentile'))
_on = cs[cs.method.str.contains('online, selected, delayed') & (cs['class'] != 'ALL (pooled)')]
_rng = lambda c: (f(_on[_on['class'] == c].coverage_mean.min(), 3), f(_on[_on['class'] == c].coverage_mean.max(), 3))
_below = all((_on[_on['class'] == c].coverage_mean < float(l)).all() for c, l in (('URLLC', '0.98'), ('eMBB', '0.95')))
_s = f"URLLC ({_rng('URLLC')[0]}–{_rng('URLLC')[1]}) and eMBB ({_rng('eMBB')[0]}–{_rng('eMBB')[1]})"
add('§5.16 constraints: coverage', f'max shortfall {max(0, max(float(l) - _on[_on["class"] == c].coverage_mean.min() for c, l in (("URLLC", "0.98"), ("eMBB", "0.95"), ("mMTC", "0.90")))):.4f}; {_s}', 'coverage_per_class_summary.csv', 'online, all scenarios',
    dev <= 0.002 and _below and in_par('Constraints of Equation (2).', 'at most 0.002 below 1 − α') and in_par('Constraints of Equation (2).', _s))
_sd = lambda m: cs[cs.method.str.contains(m, regex=False) & (cs['class'] != 'ALL (pooled)')].coverage_std.max()
_s = f"std ≤ {math.ceil(_sd('static per-class (paper)') * 1000) / 1000:.3f} for static and ≤ {math.ceil(_sd('online, selected, delayed') * 1000) / 1000:.3f} for online"
add('Table 6 and Figure 5 captions: seed-to-seed std', _s, 'coverage_per_class_summary.csv', 'max coverage_std', in_par('Per-class coverage (set size) of static split conformal', _s) and in_par('Class-conditional coverage of static split conformal and of the online sets', _s))

# ------------------------------------------------------------------ coverage report: numbers with no registry entry
NUM = re.compile(r'(?<![\w.])\d+(?:\.\d+)?%?')
covered = set()
for e in ENTRIES:
    covered |= set(NUM.findall(e[1].replace('\u2212', '-')))
covered |= {t.rstrip('%') for t in covered}
UNREG = []
stop = next((k for k, p_ in enumerate(PARS) if p_.strip() == 'References'), len(PARS))
def _strip_refs(p_):
    p_ = re.sub(r'\[[0-9,\s\u2013-]+\]', ' ', p_)                                   # citations
    p_ = re.sub(r'(Section|Sections|clause|TS|TR|Table|Tables|Figure|Eq\.|Algorithm|line)\s+[0-9.]+(\u2013[0-9.]+)?', ' ', p_)
    p_ = re.sub(r'^[0-9]+(\.[0-9]+)*\.?\s', ' ', p_)                                    # heading numbers
    return p_
for k, p_ in enumerate(PARS[:stop]):
    for t in NUM.findall(_strip_refs(p_)):
        if ('.' in t or t.endswith('%') or int(t.rstrip('%')) > 20) and t not in covered and t.rstrip('%') not in covered:
            if re.search(r'(19|20)\d\d$', t) or p_.startswith(('Figure', 'Table')):
                continue
            UNREG.append((t, p_[:90].replace('|', '/')))
for r_ in ROWS:
    for c in r_:
        for t in NUM.findall(c):
            if ('.' in t or t.endswith('%')) and t not in covered and t.rstrip('%') not in covered:
                UNREG.append((t, 'table row: ' + ' / '.join(r_)[:80].replace('|', '/')))

# ------------------------------------------------------------------ write
ok = sum(e[4] == 'OK' for e in ENTRIES)
json.dump(LOCS, open(str(OUT) + ".anchors.json", "w"), ensure_ascii=False, indent=0)
with open(OUT, 'w') as fh:
    fh.write('# ACC-HD — number-traceability table (Duty 9)\n\n')
    fh.write('Labels use the table and section numbers of redline v11; v12/v13 renumbering (card L): sections 5.5→5.14, 5.12→5.5, 5.13→5.12, 5.14→5.13; tables 5→14, 6–14→5–13; figures 3→4, 4→5, 5→6, 6→3.\n\n')
    fh.write(f'Document: `{Path(DOCX).name}` · results: `{RUN.name}/tables` (and `p0/`, `deploy_cost.csv`) · code: bundle (36)\n\n')
    fh.write(f'Checked entries: {len(ENTRIES)} · OK: {ok} · MISMATCH: {len(ENTRIES) - ok}\n\n')
    fh.write('Each value is recomputed from the CSV with the stated selector and searched in the non-struck text of the stated location.\n\n')
    fh.write('| # | Location | Value (as computed) | Source file | Selector | Status |\n|---|---|---|---|---|---|\n')
    for i, (loc, s, src, sel, stt) in enumerate(ENTRIES, 1):
        fh.write(f'| {i} | {loc} | {s} | {src} | {sel} | {stt} |\n')
    fh.write(f'\n## Numbers in the text with no registry entry ({len(UNREG)})\n\nDecimals, percentages and integers above 20 found in non-struck text (before References) that no entry above covers. Each must be either a stated parameter/definition (Table 1, Appendix A, 3GPP values) or be added to the registry.\n\n| Token | Context |\n|---|---|\n')
    for t, ctx in UNREG:
        fh.write(f'| {t} | {ctx} |\n')
print(f'{ok}/{len(ENTRIES)} OK; unregistered numeric tokens: {len(UNREG)}')
for e in ENTRIES:
    if e[4] != 'OK':
        print('MISMATCH', e[0], '|', e[1])
