"""Fig. 2 of the paper (single column, printed size): forest plot of the neural-network encoders.

Rows are encoders, each read out with BP, BMI and sex. Two panels share the rows:
(a) encoder minus the mean beat (both with the covariates);
(b) encoder minus the same architecture with random weights at the same layer (for MOMENT, Mantis,
    Chronos-Bolt and PaPaGei-P from protocol amendment 7, random_fm_comparisons.json).
Points are paired differences in MAE (years) with 95% bootstrap intervals over people; both panels use the same
horizontal scale. Every number is read from the result files. Writes fig2.pdf / fig2.png.
"""
import json
from pathlib import Path

import paperstyle as ps

plt = ps.setup()
HERE = Path(__file__).resolve().parent
R = HERE.parent / 'experiments' / 'results' / 'pulse_va'
c = json.load(open(R / 'comparisons.json'))['comparisons']
d5 = json.load(open(R / 'c5_comparisons.json'))['comparisons']
g = lambda d: (d['diff'], d['lo'], d['hi'])
rf = json.load(open(R / 'random_fm_comparisons.json'))['comparisons']   # protocol amendment 7
main = lambda k: g(c[f'main|age|{k}'])
five = lambda k: g(d5[k])
rand = lambda k: g(rf[f'main|age|{k}'])

# (label, minus mean beat, minus random weights); None where the comparison does not exist
GROUPS = [
    ('Public models', [
        ('MOMENT-1-large', main('mom+COV - tpl+COV'), rand('mom+COV - rnd_mom+COV')),
        ('Mantis-8M', main('man+COV - tpl+COV'), rand('man+COV - rnd_man+COV')),
        ('Chronos-Bolt-base', main('chr+COV - tpl+COV'), rand('chr+COV - rnd_chr+COV')),
        ('PaPaGei-S', main('ppg_s+COV - tpl+COV'), main('ppg_s+COV - rnd_s+COV')),
        ('PaPaGei-P', main('ppg_p+COV - tpl+COV'), rand('ppg_p+COV - rnd_s+COV'))]),
    ('Random weights', [
        ('Output layer', main('rnd_s+COV - tpl+COV'), None),       # = C5 random init at outputs[0]
        ('Pooled layer', five('rndp_o1+COV - tpl+COV'), None)]),
    ('C5, pooled layer', [
        ('ABP-pretrained', five('abp_o1+COV - tpl+COV'), five('abp_o1+COV - rndp_o1+COV')),
        ('PPG-pretrained', five('ppg_o1+COV - tpl+COV'), five('ppg_o1+COV - rndp_o1+COV'))]),
    ('C5, output layer', [
        ('ABP-pretrained', five('abp_o0+COV - tpl+COV'), five('abp_o0+COV - rndp_o0+COV')),
        ('PPG-pretrained', five('ppg_o0+COV - tpl+COV'), five('ppg_o0+COV - rndp_o0+COV'))]),
]

# ---- geometry (inches) ------------------------------------------------------------------------------
W = ps.COLW
ROW, HDR, GAP = 0.142, 0.150, 0.05            # row pitch, header pitch, extra space before a header
TOP, BOTTOM = 0.20, 0.30                      # panel titles above, ticks and axis label below
LAB_X, IND = 0.02, 0.10                       # header and row label x
A0 = 1.02                                     # left edge of panel (a)
NUMW, PANEL_GAP = 0.32, 0.10                  # estimate column width, space between the panels


def span(col):
    vals = [v for _, rows in GROUPS for r in rows if (v := r[col]) is not None]
    return min(v[1] for v in vals), max(v[2] for v in vals)


def nice(lo, hi, pad=0.12):
    return lo - pad, hi + pad


xa, xb = nice(*span(1)), nice(*span(2))
scale = (W - A0 - 2 * NUMW - PANEL_GAP - 0.02) / ((xa[1] - xa[0]) + (xb[1] - xb[0]))   # inches per year
WA, WB = scale * (xa[1] - xa[0]), scale * (xb[1] - xb[0])
B0 = A0 + WA + NUMW + PANEL_GAP

# rows, top-down, in inches from the top of the plotting area
items, y = [], 0.0
for gi, (name, rows) in enumerate(GROUPS):
    if gi:
        y += GAP
    y += HDR; items.append(('hdr', name, y))
    for r in rows:
        y += ROW; items.append(('row', r, y))
PLOT_H = y + 0.07
H = TOP + PLOT_H + BOTTOM

fig = plt.figure(figsize=(W, H))
ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, W); ov.set_ylim(H, 0); ov.axis('off')   # inches, y downward
yd = lambda yy: TOP + yy                                                               # plot y -> figure y


def panel(x0, width, xlim):
    ax = fig.add_axes([x0 / W, BOTTOM / H, width / W, PLOT_H / H])
    ax.set_xlim(*xlim); ax.set_ylim(PLOT_H, 0)
    ax.spines['left'].set_visible(False)
    ax.set_yticks([])
    ax.axvline(0, color=ps.INK2, lw=0.5, zorder=0)
    ax.set_xticks([t for t in range(-3, 4) if xlim[0] <= t <= xlim[1]])
    return ax


axa, axb = panel(A0, WA, xa), panel(B0, WB, xb)
for kind, it, yy in items:
    if kind == 'hdr':
        ov.text(LAB_X, yd(yy), it, fontsize=ps.LABEL, fontweight='bold', va='center')
        continue
    label, va, vb = it
    ov.text(IND, yd(yy), label, fontsize=ps.LABEL, va='center')
    for ax, v, xnum in ((axa, va, A0 + WA + NUMW), (axb, vb, B0 + WB + NUMW)):
        if v is None:
            continue
        d, lo, hi = v
        ax.errorbar(d, yy, xerr=[[d - lo], [hi - d]], fmt='none', ecolor=ps.INK, elinewidth=0.8,
                    capsize=1.8, capthick=0.8)
        ax.plot(d, yy, 's', ms=3.4, color=ps.INK, mew=0)
        ov.text(xnum, yd(yy), ps.minus(f'{d:+.2f}'), fontsize=ps.NOTE, color=ps.INK2, ha='right', va='center')

for ax, x0, width, title in ((axa, A0, WA, '(a) Minus mean beat'), (axb, B0, WB, '(b) Minus random weights')):
    ov.text(x0 + width / 2, TOP - 0.09, title, fontsize=ps.LABEL, ha='center', va='center')
ov.text((A0 + B0 + WB) / 2, H - 0.06, 'Difference in MAE (years); negative = lower error', fontsize=ps.LABEL,
        ha='center', va='center')

fig.savefig(HERE / 'fig2.pdf')
fig.savefig(HERE / 'fig2.png', dpi=300)
print(f'wrote fig2.pdf ({W:.2f} x {H:.2f} in; {scale:.3f} in per year in both panels)')
