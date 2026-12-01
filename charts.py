"""Slide-ready charts (16:9 PNG) from results/ produced by backtest.py"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
INK, INK2, GRID, MUTED = '#191919', '#666666', '#e6e6e6', '#b3b3b3'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 15, 'axes.edgecolor': MUTED,
                     'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 1, 'axes.axisbelow': True,
                     'axes.titlesize': 22, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                     'axes.titlepad': 14, 'figure.dpi': 100})
S = json.load(open('results/summary.json'))
D = pd.read_csv('results/backtest_daily.csv', parse_dates=['date'])
OUT = 'charts/'

def title(fig, t):
    fig.text(0.055, 0.935, t, color=INK, fontsize=24, fontweight='bold')

def finish(fig, name, sub=None, src='Data: EIA-930 (PJM hourly demand & day-ahead forecast), Open-Meteo. Walk-forward backtest, 2017–2026.'):
    if sub: fig.text(0.055, 0.885, sub, color=INK2, fontsize=15)
    fig.text(0.055, 0.025, src, color=INK2, fontsize=11)
    fig.savefig(OUT + name, dpi=100, facecolor='white'); plt.close(fig)

# 1 ---- Summer 2026 holdout -------------------------------------------------------------
g = D[D.year == 2026].sort_values('date')
fig, ax = plt.subplots(figsize=(16, 9)); fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.12)
for _, r in g[g.alert].iterrows():
    ax.axvspan(r.date - pd.Timedelta(hours=12), r.date + pd.Timedelta(hours=12), color=BLUE, alpha=0.13, lw=0)
ax.plot(g.date, g.peak_mw / 1000, color=INK2, lw=2, zorder=2)
cp = g[g.is5cp]
ax.scatter(cp.date, cp.peak_mw / 1000, s=150, color=ORANGE, edgecolor='white', linewidth=2, zorder=4)
for lbl, dd in [('Jul 1–2', ['2026-07-01', '2026-07-02']), ('Jul 15–16', ['2026-07-15', '2026-07-16']), ('Sep 1', ['2026-09-01'])]:
    r = cp[cp.date.isin(pd.to_datetime(dd))]
    ax.annotate(lbl, (r.date.mean(), r.peak_mw.max() / 1000), xytext=(0, 14), textcoords='offset points',
                ha='center', fontsize=15, color=INK, fontweight='bold')
ax.set_ylabel('PJM daily peak demand (GW)')
ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b 1'))
ax.set_ylim(70, 172)
title(fig, 'Summer 2026, never seen in training: PeakShave caught all 5 peaks')
n_al = int(g.alert.sum())
ax.legend(handles=[plt.Line2D([], [], color=INK2, lw=2, label='Daily peak demand'),
                   plt.Line2D([], [], marker='o', ls='', ms=12, color=ORANGE, label='Official 5CP peak day'),
                   matplotlib.patches.Patch(color=BLUE, alpha=0.25, label=f'PeakShave alert day ({n_al} alerts)')],
          loc='lower left', frameon=False, fontsize=14, ncol=3)
finish(fig, '1_summer2026_holdout.png', f'{n_al} alerts on {int(g.eligible.sum())} eligible weekdays. Each alert was issued the morning before, using only data available then.')

# 2 ---- Per-year backtest ---------------------------------------------------------------
py = pd.DataFrame(S['per_year']['PeakShave model'])
fig, ax = plt.subplots(figsize=(16, 9)); fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.12)
x = np.arange(len(py))
ax.bar(x, [5] * len(py), width=0.6, color=GRID, zorder=1)
ax.bar(x, py.caught, width=0.6, color=BLUE, zorder=2)
for i, r in py.iterrows():
    ax.text(i, r.caught + 0.12, f'{int(r.caught)}/5', ha='center', fontsize=16, color=INK, fontweight='bold')
ax.set_xticks(x, [f'{int(r.year)}\n{int(r.alerts)} alerts' for _, r in py.iterrows()])
ax.set_ylim(0, 5.8); ax.set_yticks(range(6)); ax.set_ylabel('Peak days caught (of 5)')
ax.grid(axis='x', visible=False)
tot = int(py.caught.sum())
title(fig, f'10 summers of backtesting: {tot} of 50 peak days caught ({tot*2}%)')
finish(fig, '2_backtest_by_year.png', f'About {py.alerts.mean():.0f} alerts per summer. Last 4 summers: {int(py.caught.tail(4).sum())}/20. Each summer was predicted using only earlier summers.')

# 3 ---- Trade-off curve -----------------------------------------------------------------
C = pd.read_csv('results/alert_curves_all_sims.csv')
B = np.arange(2, 26)
fig, ax = plt.subplots(figsize=(16, 9)); fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.12)
for lab, col, nm in [('PeakShave model', BLUE, 'PeakShave'), ('Grid forecast rule', ORANGE, 'Grid forecast\nthreshold'),
                     ('Heat rule (forecast temp)', AQUA, '"It\'s hot" rule\n(heat index)')]:
    c = C[C.model == lab]
    ys = [np.mean([s[s.alerts <= b].caught.max() if (s.alerts <= b).any() else 0 for _, s in c.groupby('sim')]) for b in B]
    ax.plot(B, ys, color=col, lw=3, marker='o', ms=8, markeredgecolor='white', markeredgewidth=2, label=nm.replace('\n', ' '))
ax.axvline(9, color=MUTED, lw=1, ls=':'); ax.text(9.2, 2.1, 'PeakShave default: ~9 alerts', color=INK2, fontsize=12)
ax.axhline(5, color=MUTED, lw=1, ls='--'); ax.text(2, 5.06, 'Perfect: 5 of 5', color=INK2, fontsize=12)
ax.set_xlabel('Alert days per summer (curtailment events the building accepts)')
ax.set_ylabel('Peak days caught per summer (of 5)')
ax.set_ylim(2, 5.3); ax.set_xlim(1.5, 25.5); ax.legend(loc='lower right', frameon=False, fontsize=15)
title(fig, 'More alerts catch more peaks, but each alert has a cost')
finish(fig, '3_alert_tradeoff.png', 'Every approach ranks the same 10 test summers. Heat rule uses simulated day-ahead temperature forecasts (±2.5°F error).')

# 4 ---- Forecast accuracy ---------------------------------------------------------------
A = S['accuracy_mape']
order = ["Naive: yesterday's peak", 'PeakShave weather model', 'PeakShave blend', 'PJM day-ahead forecast']
names = ["Naive: yesterday's peak", 'Our weather model\n(temp. forecasts only)', 'Our blend\n(weather + PJM)', "PJM's day-ahead forecast"]
vals = [A[k]['all_days'] for k in order]
fig, ax = plt.subplots(figsize=(16, 9)); fig.subplots_adjust(left=0.24, right=0.95, top=0.80, bottom=0.12)
y = np.arange(len(order))[::-1]
ax.barh(y, vals, height=0.55, color=[MUTED, BLUE, BLUE, ORANGE])
for yi, v in zip(y, vals):
    ax.text(v + 0.08, yi, f'{v:.1f}%', va='center', fontsize=17, color=INK, fontweight='bold')
ax.set_yticks(y, names); ax.grid(axis='y', visible=False)
ax.set_xlabel('Mean absolute % error of daily peak, eligible weekdays 2017–2026'); ax.set_xlim(0, 7)
title(fig, 'Stage 1: forecasting tomorrow\'s grid peak to about 2%')
finish(fig, '4_forecast_accuracy.png', "PJM's own forecast is the most accurate input, so PeakShave builds on it rather than replacing it.")

# 5 ---- Peak hour -----------------------------------------------------------------------
h = {int(k): v for k, v in S['peak_hours'].items()}
hrs = list(range(12, 21)); cnt = [h.get(k, 0) for k in hrs]
fig, ax = plt.subplots(figsize=(16, 9)); fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.12)
lab = [('11 AM–12 PM' if k == 12 else f'{(k-1)%12 or 12}–{k%12 or 12} PM') for k in hrs]
ax.bar(range(len(hrs)), cnt, width=0.6, color=[BLUE if k in (17, 18) else MUTED for k in hrs])
for i, c in enumerate(cnt):
    if c: ax.text(i, c + 0.6, str(c), ha='center', fontsize=16, color=INK, fontweight='bold')
ax.set_xticks(range(len(hrs)), lab, fontsize=13); ax.grid(axis='x', visible=False)
ax.set_ylabel('Number of 5CP peaks, 2015–2026')
tot = sum(cnt); share = (h.get(17, 0) + h.get(18, 0)) / tot
title(fig, f'{share:.0%} of peaks land between 4 and 6 PM, so a short curtailment window works')
finish(fig, '5_peak_hour.png', f'Hour of the PJM peak on all {tot} coincident-peak days. Times are Eastern prevailing time (hour ending 17 = 4–5 PM).',
       src='Data: EIA-930 PJM hourly demand.')
print('done')
