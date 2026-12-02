import pandas as pd, numpy as np

# bond-month link
lk = pd.read_parquet('/inputs/link.parquet', columns=['cusip', 'date', 'gvkey'])
lk['cusip'] = lk['cusip'].astype('string').str.strip().str.upper()
lk['date'] = pd.to_datetime(lk['date']).astype('datetime64[ns]')
lk['mend'] = lk['date'] + pd.offsets.MonthEnd(0)
lk['mper'] = lk['mend'].dt.to_period('M').astype('int64')   # month ordinal
lk = lk.drop_duplicates(['cusip', 'mend']).reset_index(drop=True)

# annual accounts (ratio is currency-free, so CAD file can be appended as-is)
cols = ['GVKEY', 'LINKPRIM', 'datadate', 'sale', 'ebitda']
a = pd.concat([pd.read_parquet('/inputs/ccm_annual.parquet', columns=cols),
               pd.read_parquet('/inputs/ccm_annual_d1.parquet', columns=cols)],
              ignore_index=True)
a['dd'] = pd.to_datetime(a['datadate'])
a['ok'] = (a['sale'].notna() & a['ebitda'].notna()).astype(int)
a['pri'] = a['LINKPRIM'].map({'P': 0, 'C': 1, 'J': 2, 'N': 3}).fillna(4)
# one record per gvkey-datadate: prefer complete rows, then primary links
a = a.sort_values(['GVKEY', 'dd', 'ok', 'pri'], ascending=[True, True, False, True])
a = a.drop_duplicates(['GVKEY', 'dd'], keep='first')
a['start'] = a['dd'].dt.to_period('M').astype('int64') + 6   # first usable month
ebd = a['ebitda']
a['val'] = np.where(ebd > 0, (a['sale'] - ebd) / ebd.where(ebd > 0), np.nan)
a = a[['GVKEY', 'start', 'val']].sort_values('start')

l = lk[lk['gvkey'].notna()].copy()
l['gvkey'] = l['gvkey'].astype('int64')
l = l.sort_values('mper')
m = pd.merge_asof(l, a.rename(columns={'GVKEY': 'gvkey'}), left_on='mper',
                  right_on='start', by='gvkey', direction='backward')
m.loc[(m['mper'] - m['start']) > 11, 'val'] = np.nan   # usable for 12 months
m = m[['cusip', 'mend', 'val']]

out = lk[['cusip', 'mend']].merge(m, on=['cusip', 'mend'], how='left')
out = out.rename(columns={'mend': 'date', 'val': 'value'})
out['value'] = out['value'].astype('float64')
out['date'] = out['date'].astype('datetime64[ns]')
out['cusip'] = out['cusip'].astype(str)
out = out.drop_duplicates(['cusip', 'date'])

import os
os.makedirs('/output', exist_ok=True)
out[['cusip', 'date', 'value']].to_parquet('/output/result.parquet', index=False)
