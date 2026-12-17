"""Fig. 1 of the paper (full width): method overview, panels 1-2 of the graphical abstract redrawn
at print size. (a) the pulse-diagnosis device (AI-generated illustration, disclosed in the paper),
(b) one participant's 10-s radial pressure pulse, (c) split by pulse cycle versus by person and the
evaluation design, (d) mean beat of the youngest and oldest age groups (+-SD).
Data: graphical_abstract/ga_data.json, written from the result files by export_ga_data.py.
Writes fig_overview.pdf / fig_overview.png.
"""
import json, sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import Affine2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE / 'graphical_abstract'))
from make_ga import PERSON_GRAYS, cropped_hero  # noqa: E402  (same illustration crop as the abstract)
sys.path.insert(0, str(ROOT / 'experiments' / 'common'))
import figstyle  # noqa: E402

import paperstyle  # noqa: E402  (Tinos, the Times-compatible face shared by all paper figures)

plt = figstyle.setup()
for _f in sorted(paperstyle.FONT_DIR.glob(f'{paperstyle.FONT}-*.ttf')):
    figstyle.font_manager.fontManager.addfont(str(_f))
plt.rcParams.update({'font.size': 7, 'font.family': [paperstyle.FONT], 'axes.unicode_minus': True,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
INK, INK2, GRID, AXIS = figstyle.INK, figstyle.INK2, figstyle.GRID, figstyle.AXIS
BLUE, ORANGE = figstyle.SERIES[0], figstyle.SERIES[1]
AGE_COLORS = (figstyle.BLUE_RAMP[3], figstyle.BLUE_RAMP[11])
TITLE, BODY, SMALL = 8.0, 7.0, 7.0

data = json.loads((HERE / 'graphical_abstract' / 'ga_data.json').read_text(encoding='utf-8'))
num, ev, raw = data['numbers'], data['figure_context']['evaluation'], data['raw_example']

W, H = paperstyle.TEXTW, 1.70
fig = plt.figure(figsize=(W, H))
T = Affine2D().scale(1 / W, -1 / H).translate(0, 1) + fig.transFigure   # inches from top-left


def text(x, y, s, size=BODY, color=INK, **kw):
    fig.text(x, y, s, fontsize=size, color=color, transform=T, va=kw.pop('va', 'center'), **kw)


def line(x1, y1, x2, y2, color=GRID, lw=0.6):
    fig.add_artist(Line2D([x1, x2], [y1, y2], color=color, lw=lw, transform=T))


def axes(left, top, width, height):
    return fig.add_axes([left / W, 1 - (top + height) / H, width / W, height / H])


def x_only(ax):
    ax.grid(False)
    ax.set_yticks([])
    for side in ('left', 'top', 'right'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(AXIS)
    ax.tick_params(axis='x', length=2, width=0.6, pad=1.5, color=AXIS, labelsize=SMALL, labelcolor=INK2)


# (a) the device ---------------------------------------------------------------------------------
XA, WA = 0.02, 1.55
text(XA, 0.08, '(a) Wrist sensor (schematic)', TITLE)
hero = cropped_hero()
ha = WA * hero.height / hero.width
ax = axes(XA, 0.20, WA, ha)
ax.imshow(hero, interpolation='none')
ax.set_axis_off()
text(XA, 0.30 + ha, 'Pressure sensor on the radial artery', SMALL, INK2)
text(XA, 0.43 + ha, f"{num['n_main']} people, age {num['AgeMin']}–{num['AgeMax']} y", SMALL, INK2)
text(XA, 0.56 + ha, 'Labels: age, sex, BMI, cuff BP', SMALL, INK2)

# (b) one participant's pulse --------------------------------------------------------------------
XB, WB = 1.78, 1.62
text(XB, 0.08, f"(b) Radial pressure pulse, {raw['seconds']} s", TITLE)
ax = axes(XB, 0.22, WB, 1.18)
sig = np.asarray(raw['signal'])
t = np.arange(sig.size) / raw['fs_hz']
ax.plot(t, sig, color=BLUE, lw=0.9)
ax.set_xlim(0, raw['seconds'])
ax.margins(y=0.06)
ticks = np.linspace(0, raw['seconds'], 6)
labels = [f'{v:g}' for v in ticks]
labels[-1] += ' s'
ax.set_xticks(ticks, labels)
ax.get_xticklabels()[-1].set_ha('right')
x_only(ax)
text(XB, 1.60, 'One participant, z-scored', SMALL, INK2)

# (c) evaluation ---------------------------------------------------------------------------------
XC, WC = 3.62, 1.80
text(XC, 0.08, '(c) Evaluation', TITLE)


def split(x, title, train, color, note):
    line(x, 0.21, x, 0.31, color=color, lw=1.6)
    text(x + 0.06, 0.26, title, BODY)
    gx = (x + 0.20, x + 0.62)
    line(x + 0.41, 0.39, x + 0.41, 0.66)
    for g, name in zip(gx, ('Train', 'Test')):
        text(g, 0.40, name, SMALL, INK2, ha='center')
    for row, (count, grey) in enumerate(zip(train, PERSON_GRAYS)):
        y = 0.50 + 0.075 * row
        for g, cycles in zip(gx, (count, 3 - count)):
            for c in range(cycles):
                fig.add_artist(Rectangle((g + 0.075 * (c - 1) - 0.029, y - 0.029), 0.058, 0.058,
                                         facecolor=grey, edgecolor='white', lw=0.3, transform=T))
    text(x + 0.41, 0.80, note, SMALL, INK2, ha='center', linespacing=1.1)


split(XC, 'By pulse cycle', (2, 2, 2), ORANGE, 'same person\nin train and test')
split(XC + 0.96, 'By person', (3, 3, 0), BLUE, 'each person\non one side')
line(XC, 0.93, XC + WC, 0.93)
text(XC, 1.03, 'Baseline: cuff BP + BMI + sex', BODY, weight='bold')
text(XC, 1.15, '+ one waveform representation:', BODY)
text(XC, 1.27, 'mean beat · PaPaGei · MOMENT · Mantis', BODY)
text(XC, 1.38, 'Chronos · random-init ResNet', BODY)
text(XC, 1.50, f"Ridge · {ev['cv_folds']}-fold CV × {ev['cv_repeats']} repeats", SMALL, INK2)
text(XC, 1.62, f"{ev['ci_percent']}% bootstrap CIs over people", SMALL, INK2)

# (d) mean beat by age group ---------------------------------------------------------------------
XD, WD = 5.66, 1.48
text(XD, 0.08, '(d) Mean beat by age group', TITLE)
ax = axes(XD, 0.22, WD, 1.10)
tt = np.asarray(data['template_time_s'])
groups = sorted(data['templates'].items(), key=lambda g: int(g[0].split()[1].split('-')[0]))
for (group, beat), color in zip(groups, AGE_COLORS):
    m, s = np.asarray(beat['mean']), np.asarray(beat['sd'])
    ax.fill_between(tt, m - s, m + s, color=color, alpha=0.15, lw=0)
    ages = group.split()[1].replace('-', '–')
    ax.plot(tt, m, color=color, lw=1.1, label=f"{ages} y (n={beat['n']})")
ax.set_xlim(tt[0], tt[-1])
ax.set_ylim(-0.025, 1.40)   # headroom for the legend above the peak
ax.axvline(0, color=GRID, lw=0.6, zorder=0)
ax.legend(loc='upper right', fontsize=SMALL, handlelength=1.2, borderaxespad=0.1, labelcolor=INK)
x_only(ax)
ax.set_xlabel('time from systolic peak (s)', fontsize=SMALL, color=INK2, labelpad=1.5)

for ext in ('pdf', 'png'):
    fig.savefig(HERE / f'fig_overview.{ext}', dpi=300)
print('wrote fig_overview.pdf/png')
