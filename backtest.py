"""
PeakShave - PJM 5CP day-ahead alert backtest
============================================
Data  : data/pjm_summer_daily.csv
        - EIA-930 hourly demand for the PJM balancing authority -> daily peak (Jun-Sep, 2015-2026)
        - PJM's own day-ahead demand forecast (reported to EIA)
        - Open-Meteo daily max temperature / apparent temperature, avg of 7 PJM load centres
Method: walk-forward. For each test summer Y (2017-2026) every model is trained only on summers < Y.
        Weather inputs get simulated day-ahead forecast error (N(0, 2.5F)), averaged over N_SIMS runs,
        because on the morning of the decision nobody knows the actual temperature.
Stage 1  day-ahead forecast of today's PJM peak load
Stage 2  P(today becomes one of this summer's five coincident peaks) -> alert if P >= cutoff
"""
import numpy as np, pandas as pd, json, warnings
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore')

N_SIMS, TEMP_ERR_SD, AHEAD_ERR_SD = 20, 2.5, 4.0
TEST_YEARS = list(range(2017, 2027))
PRICE, CURTAIL_MW = 325.0, 2.0      # $/MW-day (PJM 2028/29 BRA), MW a campus can shed for ~3-4 h

# ------------------------------------------------------------------ data prep
df = pd.read_csv('data/pjm_summer_daily.csv', parse_dates=['date'])
df['year'] = df.date.dt.year

def observed(d):
    d = pd.Timestamp(d)
    return d - pd.Timedelta(days=1) if d.dayofweek == 5 else (d + pd.Timedelta(days=1) if d.dayofweek == 6 else d)
hol = set()
for y in range(2015, 2027):
    hol.add(observed(f'{y}-07-04'))
    sept = pd.date_range(f'{y}-09-01', f'{y}-09-07'); hol.add(sept[sept.dayofweek == 0][0])   # Labor Day
df['holiday'] = df.date.isin(hol)
df['eligible'] = (df.date.dt.dayofweek < 5) & ~df.holiday          # 5CP: non-holiday weekdays only

# telemetry spikes: daily peak > 20% above the 7-day centred median (e.g. 2020-07-13 = 224 GW)
med = df.groupby('year').peak_mw.transform(lambda s: s.rolling(7, center=True, min_periods=3).median())
raw_f = df.fcst_mw.where(df.fcst_mw > 0.7 * med)
df['actual_flag'] = (df.peak_mw > 1.25 * med) & (df.peak_mw > 1.15 * raw_f.fillna(0))
                    # broken DA forecasts (Jul 2015, 2020-08-04)
df.loc[df.actual_flag, 'peak_mw'] = raw_f.fillna(med)[df.actual_flag]
df['fcst_mw'] = raw_f

df['is5cp'] = False
for y, g in df[df.eligible].groupby('year'):
    df.loc[g.nlargest(5, 'peak_mw').index, 'is5cp'] = True

df['dow'] = df.date.dt.dayofweek
df['doy'] = df.date.dt.dayofyear
df['lag1'] = df.groupby('year').peak_mw.shift(1)                    # yesterday's actual peak (known in the morning)
lvl = df[df.eligible].groupby('year').peak_mw.mean()                # previous summer's average weekday peak
df['level'] = df.year.map(lambda y: lvl.get(y - 1, lvl[2015]))
df['lag1_r'] = (df.lag1 / df.level).fillna(1.0)
df['y_r'] = df.peak_mw / df.level
prev5 = df[df.is5cp].groupby('year').peak_mw.mean()
df['prev5'] = df.year.map(lambda y: prev5.get(y - 1, prev5[2015]))

# running 5th-highest eligible actual peak BEFORE today (what an operator knows each morning)
s5 = []
for y, g in df.groupby('year', sort=False):
    seen = []
    for _, r in g.iterrows():
        s5.append(sorted(seen, reverse=True)[4] if len(seen) >= 5 else np.nan)
        if r.eligible: seen.append(r.peak_mw)
df['s5'] = s5
df['frac_left'] = (pd.to_datetime(df.year.astype(str) + '-09-30') - df.date).dt.days / 121

X1 = ['app_f', 'tmax_f', 'app_lag1', 'app_3d', 'lag1_r', 'dow', 'doy', 'holiday']
F2 = ['x_level', 'x_s5', 'frac_left']   # 'ahead' (week-ahead outlook) tested: hurt results, dropped

def add_weather(d, rng):
    d = d.copy()
    e = rng.normal(0, TEMP_ERR_SD, len(d)) if rng is not None else 0.0
    d['app_f'] = d.app_tmax + e
    d['tmax_f'] = d.tmax + e * 0.8
    d['app_lag1'] = d.groupby('year').app_tmax.shift(1)                  # yesterday's temp is known
    d['app_3d'] = (2 * d.app_lag1.fillna(d.app_f) + d.app_f) / 3
    # week-ahead outlook: hottest forecast apparent temp over the next 4 days (larger error: N(0, 4F))
    e2 = rng.normal(0, AHEAD_ERR_SD, len(d)) if rng is not None else 0.0
    fut = d.app_tmax + e2
    d['ahead_max'] = pd.concat([fut.groupby(d.year).shift(-k) for k in range(1, 5)], axis=1).max(axis=1)
    d['ahead'] = ((d.ahead_max - d.app_f) / 5).fillna(-1.0)
    return d

def stage1(d):
    """walk-forward day-ahead peak forecast; years 2016..2026 each predicted from earlier years only"""
    d = d.copy(); d['own_fcst'] = np.nan
    for Y in range(2016, 2027):
        tr = d[d.year < Y]
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=4, random_state=0)
        m.fit(tr[X1], tr.y_r)
        i = d.year == Y
        d.loc[i, 'own_fcst'] = m.predict(d.loc[i, X1]) * d.loc[i, 'level']
    d['blend_fcst'] = np.where(d.fcst_mw.notna(), 0.5 * d.own_fcst + 0.5 * d.fcst_mw, d.own_fcst)
    d['load_in'] = d.fcst_mw.fillna(d.own_fcst)    # Stage-2 input: grid operator's DA forecast, our model as fallback
    return d

def stage2(d, fc_col='load_in'):
    d = d.copy()
    fc = d[fc_col]
    d['x_level'] = fc / d.prev5 - 1                                       # vs last summer's 5CP level
    d['x_s5'] = (fc / d.s5 - 1).fillna(d.x_level)                         # margin over current 5th-highest
    d['heat'] = (d.app_f - 95) / 5
    d['p'] = 0.0
    for Y in TEST_YEARS:
        tr = d[(d.year < Y) & (d.year >= 2016) & d.eligible]
        clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000).fit(tr[F2], tr.is5cp)
        i = (d.year == Y) & d.eligible
        d.loc[i, 'p'] = clf.predict_proba(d.loc[i, F2])[:, 1]
        # live cutoff: ~10 alerts per summer on the TRAINING years (in-sample of this year's model)
        ptr = np.sort(clf.predict_proba(tr[F2])[:, 1])[::-1]
        d.loc[d.year == Y, 'p_cut'] = ptr[min(len(ptr) - 1, 10 * tr.year.nunique())]
    return d

def curve(d, score, label):
    e = d[d.eligible & d.year.isin(TEST_YEARS)]
    rows = []
    for t in np.unique(np.quantile(e[score].dropna(), np.linspace(0, 1, 300))):
        a = e[e[score] >= t]
        rows.append((len(a) / len(TEST_YEARS), a.is5cp.sum() / len(TEST_YEARS), t))
    r = pd.DataFrame(rows, columns=['alerts', 'caught', 'thr']).sort_values('alerts')
    r['caught'] = r.caught.cummax()        # best achievable with <= this many alerts
    r['model'] = label
    return r

def caught_at(c, n):
    c = c[c.alerts <= n + 1e-9]
    return float(c.caught.max()) if len(c) else 0.0

def mape(a, p):
    m = a.notna() & p.notna(); return float((abs(a[m] - p[m]) / a[m]).mean() * 100)

# ------------------------------------------------------------------ run simulations
BUDGETS = [5, 8, 10, 12, 15, 20]
LABELS = ['Heat rule (forecast temp)', 'Grid forecast rule', 'PeakShave model']
budget_runs = {l: [] for l in LABELS}
curve_runs, acc_runs, last = [], [], None
for s in range(N_SIMS):
    d = stage2(stage1(add_weather(df, np.random.default_rng(s))))
    d['temp_score'] = d.app_f
    d['pjm_score'] = d.fcst_mw / d.prev5
    cs = {LABELS[0]: curve(d, 'temp_score', LABELS[0]),
          LABELS[1]: curve(d, 'pjm_score', LABELS[1]),
          LABELS[2]: curve(d, 'p', LABELS[2])}
    for l, c in cs.items():
        budget_runs[l].append([caught_at(c, b) for b in BUDGETS])
        curve_runs.append(c.assign(sim=s))
    E = d[d.eligible & d.year.isin(TEST_YEARS) & ~d.actual_flag]
    H = E[E.peak_mw >= E.groupby('year').peak_mw.transform(lambda x: x.quantile(0.8))]
    acc_runs.append({k: (mape(E.peak_mw, E[c]), mape(H.peak_mw, H[c])) for k, c in
                     [("Naive: yesterday's peak", 'lag1'), ('PeakShave weather model', 'own_fcst'),
                      ('PJM day-ahead forecast', 'fcst_mw'), ('PeakShave blend', 'blend_fcst')]})
    if s == 0: last = d

budget_table = {l: dict(zip(BUDGETS, np.mean(budget_runs[l], axis=0).round(2).tolist())) for l in LABELS}
accuracy = {k: dict(all_days=round(np.mean([a[k][0] for a in acc_runs]), 2),
                    hottest_20pct=round(np.mean([a[k][1] for a in acc_runs]), 2)) for k in acc_runs[0]}

# oracle: if today's peak were known exactly -> upper bound on what better forecasts could buy


# live operation: alert cutoff learned from PAST summers only (~10 alerts per past summer)
def live_rule(d, score):
    d = d.copy(); d['alert'] = False
    for Y in TEST_YEARS:
        tr = d[(d.year < Y) & (d.year >= 2016) & d.eligible]
        cut = np.sort(tr[score].dropna().values)[::-1][min(len(tr) - 1, 10 * tr.year.nunique())]
        if score == 'p': cut = d.loc[d.year == Y, 'p_cut'].iloc[0]
        i = (d.year == Y) & d.eligible
        d.loc[i, 'alert'] = d.loc[i, score] > cut
    py = d[d.year.isin(TEST_YEARS)].groupby('year').apply(
        lambda g: pd.Series(dict(alerts=int(g.alert.sum()), caught=int((g.alert & g.is5cp).sum()))), include_groups=False)
    return d, py
live_runs = {l: [] for l in LABELS}
for s in range(N_SIMS):
    d = stage2(stage1(add_weather(df, np.random.default_rng(s))))
    d['temp_score'] = d.app_f; d['pjm_score'] = d.fcst_mw / d.prev5
    for l, sc in zip(LABELS, ['temp_score', 'pjm_score', 'p']):
        dd, py = live_rule(d, sc)
        live_runs[l].append(py)
        if s == 0 and l == LABELS[2]: daily = dd
value = lambda caught: CURTAIL_MW * (caught / 5) * PRICE * 365
live = {}
for l in LABELS:
    a = np.mean([py.alerts.mean() for py in live_runs[l]]); c = np.mean([py.caught.mean() for py in live_runs[l]])
    live[l] = dict(alerts_per_summer=round(a, 1), caught_of_5=round(c, 2), savings_2MW=round(value(c)))
per_year = {l: pd.concat(live_runs[l]).groupby(level=0).mean().round(2).reset_index().to_dict('records') for l in LABELS}

summary = dict(n_sims=N_SIMS, temp_err_sd=TEMP_ERR_SD, accuracy_mape=accuracy, budget_table=budget_table,
               live_operation=live, perfect_savings_2MW=value(5), per_year=per_year,
               peak_hours=df[df.is5cp].peak_hour.value_counts().sort_index().to_dict(),
               fivecp_2026=df[(df.year == 2026) & df.is5cp].date.dt.strftime('%Y-%m-%d').tolist(),
               cleaned_days=df[df.actual_flag].date.dt.strftime('%Y-%m-%d').tolist(),
               n_test_5cp=5 * len(TEST_YEARS))
json.dump(summary, open('results/summary.json', 'w'), indent=2, default=str)
pd.concat(curve_runs).to_csv('results/alert_curves_all_sims.csv', index=False)
daily.to_csv('results/backtest_daily.csv', index=False)
print(json.dumps({k: v for k, v in summary.items() if k != 'per_year'}, indent=1, default=str))
print(json.dumps(per_year['PeakShave model']))
