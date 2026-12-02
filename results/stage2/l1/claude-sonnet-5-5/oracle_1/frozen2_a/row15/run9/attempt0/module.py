import pandas as pd, numpy as np, os

link = pd.read_parquet('/inputs/link.parquet', columns=['cusip', 'date', 'gvkey'])
link['cusip'] = link['cusip'].astype(str).str.strip().str.upper()
link['date'] = pd.to_datetime(link['date']).astype('datetime64[ns]')
link['date'] = link['date'] + pd.offsets.MonthEnd(0)
link['gvkey'] = link['gvkey'].astype('Int64')
link = link.drop_duplicates(['cusip', 'date'], keep='first').reset_index(drop=True)

cols = ['GVKEY', 'LINKPRIM', 'datadate', 'at', 'ceq', 'che', 'dlc', 'dltt', 'invt', 'lt',
        'mib', 'pstk', 'pstkl', 'pstkrv', 'seq']
a1 = pd.read_parquet('/inputs/ccm_annual.parquet', columns=cols)
a2 = pd.read_parquet('/inputs/ccm_annual_d1.parquet', columns=cols)
acc = pd.concat([a1, a2], ignore_index=True)
acc['datadate'] = pd.to_datetime(acc['datadate'])
prio = {'P': 0, 'C': 1, 'J': 2, 'N': 3}
acc['pr'] = acc['LINKPRIM'].map(prio).fillna(9)
acc = acc.sort_values(['GVKEY', 'datadate', 'pr'])
vals = ['at', 'ceq', 'che', 'dlc', 'dltt', 'invt', 'lt', 'mib', 'pstk', 'pstkl', 'pstkrv', 'seq']
acc = acc.groupby(['GVKEY', 'datadate'], as_index=False)[vals].first()

z = lambda c: acc[c].fillna(0.0)
be = acc['seq'].copy()
be = be.fillna(acc['ceq'] + acc['pstk'].fillna(0.0).where(acc['ceq'].notna()))
be = be.fillna(acc['at'] - acc['lt'] - acc['mib'].fillna(0.0))
pref = acc['pstkrv'].fillna(acc['pstkl']).fillna(acc['pstk']).fillna(0.0)
den = be - pref
debt_ok = acc['dlc'].notna() | acc['dltt'].notna()
num = be + z('dlc') + z('dltt') + z('mib') - acc['che'] - z('invt')
lev = num / den
lev = lev.where((den > 0) & debt_ok & acc['che'].notna() & be.notna())
lev = lev.replace([np.inf, -np.inf], np.nan)
acc['lev'] = lev
acc['start'] = acc['datadate'].dt.year * 12 + acc['datadate'].dt.month + 6
acc = acc[['GVKEY', 'start', 'lev', 'datadate']].sort_values('start').reset_index(drop=True)
acc['GVKEY'] = acc['GVKEY'].astype('int64')

lk = link[link['gvkey'].notna()].copy()
lk['gv'] = lk['gvkey'].astype('int64')
lk['m'] = lk['date'].dt.year * 12 + lk['date'].dt.month
lk = lk.sort_values('m')
mg = pd.merge_asof(lk[['cusip', 'date', 'gv', 'm']], acc, left_on='m', right_on='start',
                   left_by='gv', right_by='GVKEY', direction='backward')
ok = mg['start'].notna() & (mg['m'] <= mg['start'] + 11)
mg['value'] = mg['lev'].where(ok)
res = link[['cusip', 'date']].merge(mg[['cusip', 'date', 'value']], on=['cusip', 'date'], how='left')
res['value'] = res['value'].astype('float64')
res = res.drop_duplicates(['cusip', 'date'])
os.makedirs('/output', exist_ok=True)
res[['cusip', 'date', 'value']].to_parquet('/output/result.parquet', index=False)
