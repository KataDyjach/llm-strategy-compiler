import pandas as pd, numpy as np, os

link = pd.read_parquet('/inputs/link.parquet', columns=['cusip', 'date', 'permco'])
link['cusip'] = link['cusip'].astype(str).str.strip().str.upper()
link['ym'] = link['date'].values.astype('datetime64[M]')

crsp = pd.read_parquet('/inputs/crsp_monthly.parquet',
                       columns=['PERMNO', 'SecurityType', 'PERMCO', 'MthCalDt', 'MthCap'])
crsp['ym'] = pd.to_datetime(crsp['MthCalDt']).values.astype('datetime64[M]')
crsp['isfund'] = crsp['SecurityType'].astype('string').str.upper().eq('FUND').fillna(False).astype(bool)
crsp.loc[~(crsp['MthCap'] > 0), 'MthCap'] = np.nan

# one row per permno-month (duplicates agree on cap); exclude funds
g = crsp.groupby(['PERMNO', 'ym'], as_index=False).agg(
    PERMCO=('PERMCO', 'first'), cap=('MthCap', 'max'), isfund=('isfund', 'max'))
g = g[~g['isfund']]
# company-level market cap: sum across share classes
co = g.groupby(['PERMCO', 'ym'], as_index=False)['cap'].sum(min_count=1)
co = co.rename(columns={'PERMCO': 'permco', 'cap': 'value'})

link = link.dropna(subset=['permco']).copy()
link['permco'] = link['permco'].astype('int64')
co['permco'] = co['permco'].astype('int64')
m = link.merge(co, on=['permco', 'ym'], how='left')
m = m.drop_duplicates(['cusip', 'ym'])
m['date'] = (m['ym'].values.astype('datetime64[M]') + np.timedelta64(1, 'M')).astype('datetime64[D]') - np.timedelta64(1, 'D')
out = pd.DataFrame({'cusip': m['cusip'].astype(str),
                    'date': pd.to_datetime(m['date']).astype('datetime64[ns]'),
                    'value': m['value'].astype('float64')})
os.makedirs('/output', exist_ok=True)
out.to_parquet('/output/result.parquet', index=False)
