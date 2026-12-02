import pandas as pd
import numpy as np
import os

cols = ['GVKEY', 'fyear', 'datadate', 'cogs', 'xt', 'revt', 'ebitda']
main = pd.read_parquet('/inputs/ccm_annual.parquet', columns=cols)
d1 = pd.read_parquet('/inputs/ccm_annual_d1.parquet', columns=cols)
d1_keys = set(d1['GVKEY'].unique())
main = main[~main['GVKEY'].isin(d1_keys)]


def combine(df):
    df = df.copy()
    df['_ord'] = np.arange(len(df))
    df['_dd'] = pd.to_datetime(df['datadate'])
    df['_pri'] = np.where(df['cogs'].notna(), 0, np.where(df['xt'].notna(), 1, 2))
    df = df.sort_values(['GVKEY', 'fyear', '_pri', '_dd', '_ord'], kind='mergesort')
    g = df.groupby(['GVKEY', 'fyear'], sort=False)
    out = g[['revt', 'ebitda']].first()
    out['dd'] = g['_dd'].max()
    return out.reset_index()


acc = pd.concat([combine(main), combine(d1)], ignore_index=True)
acc = acc.dropna(subset=['dd'])
acc['start'] = (acc['dd'].dt.year.astype('int64') * 12 + acc['dd'].dt.month.astype('int64') - 1 + 6).astype('int64')
acc['end'] = (acc['start'] + 11).astype('int64')
acc['GVKEY'] = acc['GVKEY'].astype('int64')
acc['ol'] = np.where(acc['ebitda'] > 0, (acc['revt'] - acc['ebitda']) / acc['ebitda'], np.nan)
acc = acc.sort_values(['GVKEY', 'start', 'fyear'])
acc = acc.drop_duplicates(['GVKEY', 'start'], keep='last')
acc = acc[['GVKEY', 'start', 'end', 'ol']].sort_values('start').reset_index(drop=True)

link = pd.read_parquet('/inputs/link.parquet', columns=['cusip', 'date', 'gvkey'])
link['cusip'] = link['cusip'].astype(str).str.strip().str.upper()
d = pd.to_datetime(link['date'])
link['m'] = (d.dt.year.astype('int64') * 12 + d.dt.month.astype('int64') - 1).astype('int64')
link['date'] = (d.dt.to_period('M').dt.to_timestamp('M')).astype('datetime64[ns]')
link = link.drop_duplicates(['cusip', 'date']).reset_index(drop=True)
link['g'] = link['gvkey'].astype('Int64')

has = link['g'].notna()
left = link.loc[has, ['cusip', 'date', 'm', 'g']].copy()
left['GVKEY'] = left['g'].astype('int64')
left['m'] = left['m'].astype('int64')
left = left.drop(columns=['g']).sort_values('m').reset_index(drop=True)
mg = pd.merge_asof(left, acc, left_on='m', right_on='start', by='GVKEY', direction='backward')
mg['value'] = np.where(mg['m'] <= mg['end'], mg['ol'], np.nan)

res = link[['cusip', 'date']].merge(mg[['cusip', 'date', 'value']], on=['cusip', 'date'], how='left')
res['value'] = res['value'].astype('float64')
res = res.drop_duplicates(['cusip', 'date'])
os.makedirs('/output', exist_ok=True)
res[['cusip', 'date', 'value']].to_parquet('/output/result.parquet', index=False)
