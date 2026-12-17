"""Fig. 3 of the paper (single column, printed size): how pulse-cycle splitting inflates the dataset authors' pipeline.

The authors' random forest (226 people, their data) under 20 random 70/30 splits by person and by pulse cycle,
with its 15 cycle features plus SBP and sex, and with SBP and sex only (protocol amendment 6, S3).
Points are mean test R^2, whiskers +-1 SD over the 20 splits. Colours follow Fig. 1(c): blue = split by person,
orange = split by pulse cycle; the markers also differ (open / filled) for grey-scale print.
Every number is read from the result files. Writes fig3.pdf / fig3.png.
"""
import json
from pathlib import Path

from matplotlib.lines import Line2D

import paperstyle as ps

plt = ps.setup()
HERE = Path(__file__).resolve().parent
R = HERE.parent / 'experiments' / 'results' / 'pulse_va'
lk = json.load(open(R / 'leakage_summary.json'))
lc = json.load(open(R / 'leakage_cov_summary.json'))
get = lambda src, split: (src[f'all226|{split}']['r2_mean'], src[f'all226|{split}']['r2_sd'])
ROWS = [('Cycle features + SBP + sex', get(lk, 'subject'), get(lk, 'cycle')),
        ('SBP + sex only', get(lc, 'subject'), get(lc, 'cycle'))]

W, H = ps.COLW, 1.28
L, RGT, B, T = 1.42, 0.58, 0.36, 0.26          # margins in inches: labels, numbers, axis, legend
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([L / W, B / H, (W - L - RGT) / W, (H - B - T) / H])
ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, W); ov.set_ylim(0, H); ov.axis('off')

lo = min(m - s for _, a, b in ROWS for m, s in (a, b))
hi = max(m + s for _, a, b in ROWS for m, s in (a, b))
ax.set_xlim(lo - 0.05, hi + 0.05); ax.set_ylim(len(ROWS) - 0.45, -0.55)
ax.spines['left'].set_visible(False); ax.set_yticks([])
ax.axvline(0, color=ps.INK2, lw=0.5, zorder=0)
ax.set_xticks([t / 4 for t in range(-4, 5) if lo - 0.05 <= t / 4 <= hi + 0.05])
ax.set_xticklabels([ps.minus(f'{t / 4:.2f}') for t in range(-4, 5) if lo - 0.05 <= t / 4 <= hi + 0.05])
ax.set_xlabel('Test R² (mean ± SD, 20 random 70/30 splits)', labelpad=2)

for i, (label, (mp, sp), (mc, sc)) in enumerate(ROWS):
    ax.annotate('', xy=(mc - sc - 0.015, i), xytext=(mp + 0.025, i), zorder=1,
                arrowprops=dict(arrowstyle='-|>', color=ps.FAINT, lw=1.6, mutation_scale=8, shrinkA=0, shrinkB=0))
    for m, s, col, face in ((mp, sp, ps.BLUE, 'white'), (mc, sc, ps.ORANGE, ps.ORANGE)):
        ax.errorbar(m, i, xerr=s, fmt='none', ecolor=col, elinewidth=0.8, capsize=2.2, capthick=0.8, zorder=3)
        ax.plot(m, i, 'o', ms=4.6, mfc=face, mec=col, mew=1.0, zorder=4)
    y = ov.transData.inverted().transform(ax.transData.transform((0, i)))[1]   # row centre in inches
    ov.text(0.02, y, label, fontsize=ps.LABEL, va='center')
    ov.text(W - 0.02, y, ps.minus(f'{mp:.2f} → {mc:.2f}'), fontsize=ps.NOTE, color=ps.INK2, ha='right', va='center')

handles = [Line2D([], [], marker='o', ls='', ms=4.6, mfc='white', mec=ps.BLUE, mew=1.0, label='Split by person'),
           Line2D([], [], marker='o', ls='', ms=4.6, mfc=ps.ORANGE, mec=ps.ORANGE, mew=1.0, label='Split by pulse cycle')]
fig.legend(handles=handles, loc='upper center', bbox_to_anchor=((L + (W - RGT)) / 2 / W, 1.0), ncol=2,
           fontsize=ps.NOTE, handletextpad=0.3, columnspacing=1.4, borderaxespad=0.2)

fig.savefig(HERE / 'fig3.pdf')
fig.savefig(HERE / 'fig3.png', dpi=300)
print(f'wrote fig3.pdf ({W:.2f} x {H:.2f} in)')
