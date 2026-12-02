import pandas as pd, numpy as np, os

link = pd.read_parquet('/inputs/link.parquet', columns=['cusip', 'date', 'gvkey'])
link['cusip'] = link['cusip'].astype(str).str.strip().str.upper()
link['date'] = pd.to_datetime(link['date']).astype('datetime64[ns]')
link = link.drop_duplicates(['cusip', 'date'])

cols = ['GVKEY', 'LINKPRIM', 'datadate', 'at', 'ceq', 'che', 'dlc', 'dltt', 'invt',
        'lt', 'mib', 'pstk', 'pstkl', 'pstkrv', 'seq']
a1 = pd.read_parquet('/inputs/ccm_annual.parquet', columns=cols)
a1['src'] = 0
a2 = pd.read_parquet('/inputs/ccm_annual_d1.parquet', columns=cols)
a2['src'] = 1
a = pd.concat([a1, a2], ignore_index=True)
pr = {'P': 0, 'C': 1, 'J': 2, 'N': 3}
a['pr'] = a['LINKPRIM'].map(pr).fillna(4)
a = a.sort_values(['GVKEY', 'datadate', 'src', 'pr'], kind='mergesort')
val = ['at', 'ceq', 'che', 'dlc', 'dltt', 'invt', 'lt', 'mib', 'pstk', 'pstkl', 'pstkrv', 'seq']
g = a.groupby(['GVKEY', 'datadate'], as_index=False)[val].first()

be = g['seq']
be = be.where(be.notna(), g['ceq'] + g['pstk'])
be = be.where(be.notna(), g['at'] - g['lt'] - g['mib'].fillna(0))
pref = g['pstkrv'].where(g['pstkrv'].notna(), g['pstkl'])
pref = pref.where(pref.notna(), g['pstk']).fillna(0)
debt = g['dlc'].fillna(0) + g['dltt'].fillna(0)
debt = debt.where(g['dlc'].notna() | g['dltt'].notna())
num = be + debt + g['mib'].fillna(0) - g['che'] - g['invt'].fillna(0)
den = be - pref
lev = num / den
lev = lev.where(den > 0)
lev = lev.replace([np.inf, -np.inf], np.nan)

dd = pd.to_datetime(g['datadate'])
acc = pd.DataFrame({'gvkey': g['GVKEY'].astype('int64'),
                    'm': (dd.dt.year * 12 + dd.dt.month - 1).astype('int64'),
                    'lev': lev.values})
acc = acc.sort_values('m')

link['obs'] = (link['date'].dt.year * 12 + link['date'].dt.month - 1).astype('int64')
link['key'] = link['obs'] - 6
ok = link['gvkey'].notna()
L = link[ok].copy()
L['gvkey'] = L['gvkey'].astype('int64')
L = L.sort_values('key')
acc2 = acc.rename(columns={'m': 'macc'}).copy()
acc2['key'] = acc2['macc']
M = pd.merge_asof(L, acc2[['gvkey', 'key', 'macc', 'lev']], on='key', by='gvkey',
                  direction='backward')
M.loc[(M['obs'] - M['macc']) > 17, 'lev'] = np.nan
M.loc[M['macc'].isna(), 'lev'] = np.nan

out = link[['cusip', 'date', 'obs']].copy()
out = out.merge(M[['cusip', 'date', 'lev']], on=['cusip', 'date'], how='left')
out['date'] = (out['date'] + pd.offsets.MonthEnd(0)).astype('datetime64[ns]')
out['value'] = out['lev'].astype('float64')
out = out[['cusip', 'date', 'value']].drop_duplicates(['cusip', 'date'])
os.makedirs('/output', exist_ok=True)
out.to_parquet('/output/result.parquet', index=False)
