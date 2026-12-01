"""
Rebuild data/pjm_summer_daily.csv from public sources (no API keys needed).
  - EIA-930 six-month BALANCE files (~50 MB each, 23 files)  -> PJM hourly demand + day-ahead forecast
  - Open-Meteo historical archive                             -> daily max temp / apparent temp, 7 PJM cities
Run:  pip install pandas requests  &&  python fetch_data.py
"""
import io, requests, pandas as pd

files = ['2015_Jul_Dec'] + [f'{y}_{h}' for y in range(2016, 2027) for h in ('Jan_Jun', 'Jul_Dec')]
days = []
for f in files:
    url = f'https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_{f}.csv'
    print('downloading', url)
    raw = pd.read_csv(io.BytesIO(requests.get(url, timeout=300).content), low_memory=False, thousands=',')
    p = raw[raw['Balancing Authority'] == 'PJM'].copy()
    p['date'] = pd.to_datetime(p['Data Date'])
    p = p[p.date.dt.month.between(6, 9)]
    dem = p['Demand (MW) (Adjusted)'] if 'Demand (MW) (Adjusted)' in p else p['Demand (MW)']
    dem = dem.fillna(p.get('Demand (MW) (Imputed)')).fillna(p['Demand (MW)'])
    p['dem'] = pd.to_numeric(dem, errors='coerce')
    p['fc'] = pd.to_numeric(p['Demand Forecast (MW)'], errors='coerce')
    g = p.groupby('date')
    d = pd.DataFrame({'peak_mw': g.dem.max(), 'fcst_mw': g.fc.max(),
                      'peak_hour': p.loc[g.dem.idxmax(), ['date', 'Hour Number']].set_index('date')['Hour Number']})
    days.append(d)
load = pd.concat(days).reset_index()
load['peak_mw'] = (load.peak_mw / 100).round() * 100      # same 0.1 GW rounding as the shipped file
load['fcst_mw'] = (load.fcst_mw / 100).round() * 100

lat = '39.95,38.90,41.88,39.96,37.54,40.44,40.74'      # PHL, DC, CHI, CMH, RIC, PIT, EWR
lon = '-75.17,-77.04,-87.63,-83.00,-77.43,-80.00,-74.17'
w = requests.get('https://archive-api.open-meteo.com/v1/archive', params=dict(
    latitude=lat, longitude=lon, start_date='2015-06-01', end_date='2026-09-30',
    daily='temperature_2m_max,apparent_temperature_max', temperature_unit='fahrenheit',
    timezone='America/New_York'), timeout=120).json()
wx = pd.DataFrame({'date': pd.to_datetime(w[0]['daily']['time'])})
wx['tmax'] = sum(pd.Series(c['daily']['temperature_2m_max']) for c in w) / len(w)
wx['app_tmax'] = sum(pd.Series(c['daily']['apparent_temperature_max']) for c in w) / len(w)
wx[['tmax', 'app_tmax']] = wx[['tmax', 'app_tmax']].round()

out = load.merge(wx, on='date', how='left').sort_values('date')
out.to_csv('data/pjm_summer_daily.csv', index=False)
print(out.shape, out.date.min(), out.date.max())
