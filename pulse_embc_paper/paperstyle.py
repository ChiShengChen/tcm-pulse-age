"""Print style shared by the paper figures (Figs. 1-3).

Text is set in Tinos, a TrueType face metric-compatible with Times New Roman, so figure text matches the
IEEEtran body and embeds as Type 42 (no Type 3 fonts). Figures are drawn at their printed size
(IEEE column 3.5 in, text width 7.17 in) and included without scaling, so 8 pt here is 8 pt on the page.
Colour carries one meaning across the paper: blue = split by person, orange = split by pulse cycle (Fig. 1c, Fig. 3).
Estimates in the forest plot (Fig. 2) are drawn in ink only; groups are named in the row labels.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

FONT_DIR = Path('/usr/share/fonts/truetype/croscore')
FONT = 'Tinos'
COLW, TEXTW = 3.5, 516 / 72          # IEEEtran conference \columnwidth and \textwidth, inches
INK, INK2, RULE, FAINT = '#1a1a1a', '#5a5a5a', '#9e9e9e', '#d9d9d9'
BLUE, ORANGE = '#257de0', '#f47230'   # person split / pulse-cycle split (checked with the dataviz palette validator)
LABEL, TICK, NOTE = 8.0, 7.0, 7.0     # point sizes


def setup():
    faces = sorted(FONT_DIR.glob(f'{FONT}-*.ttf'))
    assert faces, f'{FONT} not found in {FONT_DIR} (fonts-croscore)'
    for f in faces:
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({
        'font.family': FONT, 'font.size': LABEL, 'text.color': INK,
        'axes.labelsize': LABEL, 'axes.labelcolor': INK, 'axes.titlesize': LABEL,
        'axes.edgecolor': INK2, 'axes.linewidth': 0.5, 'axes.grid': False, 'axes.unicode_minus': True,
        'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.labelsize': TICK, 'ytick.labelsize': LABEL, 'xtick.color': INK, 'ytick.color': INK,
        'xtick.major.size': 2.5, 'xtick.major.width': 0.5, 'xtick.major.pad': 1.5,
        'ytick.major.size': 0, 'ytick.major.pad': 2,
        'lines.solid_capstyle': 'butt', 'legend.frameon': False, 'legend.fontsize': TICK,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white',
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    })
    return plt


def minus(s):
    """Typographic minus for numbers written as text."""
    return s.replace('-', '−')
