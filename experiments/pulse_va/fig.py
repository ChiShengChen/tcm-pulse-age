"""Summary figure: (A) what each waveform representation adds over covariates, (B) PaPaGei-S vs random init
by signal type, (C) cycle-level vs subject-level split.   Usage: python fig.py --res ../results/pulse_va"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
import figstyle  # noqa: E402

plt = figstyle.setup()
C1, INK2 = figstyle.SERIES[0], figstyle.INK2


def forest(ax, rows, title, xlabel):
    """rows: [(label, diff, lo, hi)] drawn top to bottom."""
    for k, (lab, d, lo, hi) in enumerate(rows):
        y = len(rows) - 1 - k
        ax.plot([lo, hi], [y, y], color=C1, lw=2, solid_capstyle='round')
        ax.plot(d, y, 'o', ms=8, color=C1, mec='white', mew=2)
        ax.text(d, y + 0.22, f'{d:+.2f}', ha='center', va='bottom', fontsize=8.5, color=INK2)
    ax.axvline(0, color=figstyle.AXIS, lw=1, zorder=0)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_ylim(-0.5, len(rows) - 0.3)
    ax.set_title(title, loc='left', fontsize=10.5); ax.set_xlabel(xlabel)
    ax.grid(axis='y', visible=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--res', required=True)
    res = Path(ap.parse_args().res)
    c = json.load(open(res / 'comparisons.json'))['comparisons']
    p = json.load(open(res / 'pulsedb_comparisons.json'))
    lk = json.load(open(res / 'leakage_summary.json'))
    names = [('tpl', '平均單拍'), ('mom', 'MOMENT'), ('man', 'Mantis'), ('chr', 'Chronos-Bolt'),
             ('hc', '原作者手工特徵'), ('rnd_s', '隨機初始化 ResNet'), ('ppg_s', 'PaPaGei-S'), ('ppg_p', 'PaPaGei-P')]
    A = [(lab, *(c[f'main|age|{k}+COV - COV'][q] for q in ('diff', 'lo', 'hi'))) for k, lab in names]
    pc = p['comparisons']
    B = [('湖南 橈動脈壓力計', *(c['main|age|ppg_s+COV - rnd_s+COV'][q] for q in ('diff', 'lo', 'hi'))),
         ('PulseDB 橈動脈導管', *(pc['abp|ppg_s+COV - rnd_s+COV'][q] for q in ('diff', 'lo', 'hi'))),
         ('PulseDB 指尖 PPG', *(pc['ppg|ppg_s+COV - rnd_s+COV'][q] for q in ('diff', 'lo', 'hi')))]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw=dict(width_ratios=[1.25, 1, 0.8], wspace=0.8))
    forest(axs[0], A, 'A  加進共變量之後,波形表徵讓 MAE 變多少(湖南,n = 223)', 'MAE 差(年),負值 = 比只用血壓/BMI/性別好')
    forest(axs[1], B, f'B  PaPaGei-S 減隨機初始化(+共變量)', 'MAE 差(年),負值 = 預訓練較好')
    ax = axs[2]
    for k, (key, lab) in enumerate([('all226|cycle', '週期層級 70/30\n(原作者做法)'), ('all226|subject', '依受試者 70/30')]):
        y = 1 - k; m, s = lk[key]['r2_mean'], lk[key]['r2_sd']
        ax.plot([m - s, m + s], [y, y], color=C1, lw=2, solid_capstyle='round')
        ax.plot(m, y, 'o', ms=8, color=C1, mec='white', mew=2)
        ax.text(m, y + 0.18, f'R² {m:.2f}', ha='center', fontsize=8.5, color=INK2)
    ax.set_yticks([0, 1]); ax.set_yticklabels(['依受試者 70/30', '週期層級 70/30\n(原作者做法)'])
    ax.set_ylim(-0.6, 1.6); ax.set_xlim(-0.1, 0.9); ax.grid(axis='y', visible=False)
    ax.set_title('C  同一條流程,只換切分(226 人)', loc='left', fontsize=10.5); ax.set_xlabel('測試集 R²(20 次切分,平均 ± 標準差)')
    fig.text(0.01, -0.04, 'A、B 的線段是對受試者 bootstrap 的 95% 區間;A 的差都是對「只用 SBP、DBP、BMI、性別」。'
             'B 的 PulseDB 兩列來自同一批 300 人的同一個 10 秒視窗。', fontsize=8.5, color=INK2)
    out = res / 'summary.png'
    fig.savefig(out, bbox_inches='tight'); print('wrote', out)


if __name__ == '__main__':
    main()
