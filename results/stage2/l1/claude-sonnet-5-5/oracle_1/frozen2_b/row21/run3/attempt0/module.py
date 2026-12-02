import pandas as pd
import numpy as np
from pandas.tseries.offsets import MonthEnd

I = '/inputs/'
items = ['at', 'ceq', 'cogs', 'dp', 'lt', 'pstk', 'pstkl', 'pstkrv', 'revt', 'seq', 'xt', 'sich']
linkcols = ['LINKPRIM', 'LPERMNO', 'LINKDT', 'LINKENDDT']
base = ['GVKEY', 'fyear', 'datadate']

# ---------------- annual accounts (family rule) ----------------
main = pd.read_parquet(I + 'ccm_annual.parquet', columns=base + linkcols + items)
d1 = pd.read_parquet(I + 'ccm_annual_d1.parquet', columns=base + linkcols + items)
d1g = set(d1['GVKEY'].unique())
main = main[~main['GVKEY'].isin(d1g)]
ann = pd.concat([main, d1], ignore_index=True)
ann['ord'] = np.arange(len(ann))
ann['datadate'] = pd.to_datetime(ann['datadate'])

# combine records per GVKEY / fiscal year
ann['prio'] = np.where(ann['cogs'].notna(), 0, np.where(ann['xt'].notna(), 1, 2))
s = ann.sort_values(['GVKEY', 'fyear', 'prio', 'datadate', 'ord'], kind='mergesort')
rec = s.groupby(['GVKEY', 'fyear'], sort=False)[items].first()
rec['datadate'] = s.groupby(['GVKEY', 'fyear'], sort=False)['datadate'].max()
rec = rec.reset_index()

# ---------------- bank evidence ----------------
bm = pd.read_parquet(I + 'ccm_bank.parquet', columns=['GVKEY', 'fyear', 'tcoe'])
bd = pd.read_parquet(I + 'ccm_bank_d1.parquet', columns=['GVKEY', 'fyear', 'tcoe'])
bdg = set(bd['GVKEY'].unique())
bm = bm[~bm['GVKEY'].isin(bdg)]
bk = pd.concat([bm, bd], ignore_index=True)
bk = bk[bk['tcoe'].notna()].drop_duplicates(['GVKEY', 'fyear'], keep='first')
rec = rec.merge(bk[['GVKEY', 'fyear', 'tcoe']], on=['GVKEY', 'fyear'], how='left')
rec['isbank'] = rec['tcoe'].notna()

# ---------------- CRSP fallback ----------------
need = rec[(~rec['isbank']) & rec['sich'].isna()][['GVKEY', 'fyear', 'datadate']].copy()
lk = ann[['GVKEY'] + linkcols].drop_duplicates().copy()
lk['ld'] = pd.to_datetime(lk['LINKDT'], errors='coerce')
le = lk['LINKENDDT'].astype('string')
lk['le'] = pd.to_datetime(le.where(le != 'E'), errors='coerce')
lk['lp'] = np.where(lk['LINKPRIM'] == 'P', 0, np.where(lk['LINKPRIM'] == 'C', 1, 2))
m = need.merge(lk, on='GVKEY', how='inner')
ok = (m['ld'].isna() | (m['ld'] <= m['datadate'])) & (m['le'].isna() | (m['le'] >= m['datadate']))
m = m[ok].sort_values(['GVKEY', 'fyear', 'lp', 'LPERMNO'], kind='mergesort')
m = m.drop_duplicates(['GVKEY', 'fyear'], keep='first')
m['midx'] = m['datadate'].dt.year * 12 + m['datadate'].dt.month - 1

cr = pd.read_parquet(I + 'crsp_monthly.parquet', columns=['PERMNO', 'MthCalDt', 'SICCD'])
cr = cr[cr['SICCD'].notna() & (cr['SICCD'] > 0)].copy()
cd = pd.to_datetime(cr['MthCalDt'])
cr['midx'] = cd.dt.year * 12 + cd.dt.month - 1
cr = cr.drop_duplicates(['PERMNO', 'midx'], keep='first')
m = m.merge(cr[['PERMNO', 'midx', 'SICCD']], left_on=['LPERMNO', 'midx'],
            right_on=['PERMNO', 'midx'], how='left')
rec = rec.merge(m[['GVKEY', 'fyear', 'SICCD']], on=['GVKEY', 'fyear'], how='left')

sic = rec['sich'].where(rec['sich'].notna(), rec['SICCD'])
branch = np.where(rec['isbank'], 1,
                  np.where(sic.notna(), np.where((sic >= 6000) & (sic <= 6799), 2, 0), np.nan))
rec['branch'] = branch

# ---------------- profitability ----------------
pref = rec['pstkrv'].fillna(rec['pstkl']).fillna(rec['pstk']).fillna(0.0)
be = (rec['seq'] - pref)
be = be.where(rec['seq'].notna(), rec['ceq'])
be = be.where(rec['seq'].notna() | rec['ceq'].notna(), rec['at'] - rec['lt'] - pref)

nf = (rec['revt'] - rec['cogs']) / rec['at']
nf = nf.where(rec['at'].notna() & (rec['at'] != 0) & rec['revt'].notna() & rec['cogs'].notna())
exp = np.where(rec['isbank'], rec['tcoe'], rec['xt'])
fin = (rec['revt'] - exp + rec['dp']) / be
fin = fin.where(be.notna() & (be > 0) & rec['revt'].notna() & rec['dp'].notna() & pd.Series(exp, index=rec.index).notna())
prof = np.where(rec['branch'] == 0, nf, np.where(rec['branch'].isin([1, 2]), fin, np.nan))
rec['prof'] = prof
rec.loc[rec['branch'].isna(), 'prof'] = np.nan

prev = rec[['GVKEY', 'fyear', 'branch', 'prof']].copy()
prev['fyear'] = prev['fyear'] + 5
prev = prev.rename(columns={'branch': 'branch0', 'prof': 'prof0'})
rec = rec.merge(prev, on=['GVKEY', 'fyear'], how='left')
good = rec['prof'].notna() & rec['prof0'].notna() & rec['branch'].notna() & (rec['branch'] == rec['branch0'])
rec['chg'] = np.where(good, rec['prof'] - rec['prof0'], np.nan)

# ---------------- availability windows ----------------
rec['avail'] = rec['datadate'].dt.year * 12 + rec['datadate'].dt.month - 1 + 6
r = rec[['GVKEY', 'fyear', 'avail', 'chg']]
ex = pd.concat([r.assign(midx=r['avail'] + k) for k in range(12)], ignore_index=True)
ex = ex.sort_values(['GVKEY', 'midx', 'avail', 'fyear'], ascending=[True, True, False, False], kind='mergesort')
ex = ex.drop_duplicates(['GVKEY', 'midx'], keep='first')[['GVKEY', 'midx', 'chg']]

# ---------------- bonds ----------------
lkb = pd.read_parquet(I + 'link.parquet', columns=['cusip', 'date', 'gvkey'])
lkb['cusip'] = lkb['cusip'].astype(str).str.strip().str.upper()
d = pd.to_datetime(lkb['date'])
lkb['midx'] = d.dt.year * 12 + d.dt.month - 1
lkb['outdate'] = (d.dt.normalize() + MonthEnd(0)).astype('datetime64[ns]')
lkb['GVKEY'] = lkb['gvkey'].astype('float64')
has = lkb['GVKEY'].notna()
a = lkb[has].copy()
a['GVKEY'] = a['GVKEY'].astype('int64')
a = a.merge(ex, on=['GVKEY', 'midx'], how='left')
b = lkb[~has][['cusip', 'outdate']].copy()
b['chg'] = np.nan
out = pd.concat([a[['cusip', 'outdate', 'chg']], b], ignore_index=True)
out = out.rename(columns={'outdate': 'date', 'chg': 'value'})
out['value'] = out['value'].astype('float64')
out = out.sort_values('value', na_position='last', kind='mergesort')
out = out.drop_duplicates(['cusip', 'date'], keep='first').reset_index(drop=True)
out['date'] = out['date'].astype('datetime64[ns]')

import os
os.makedirs('/output', exist_ok=True)
out[['cusip', 'date', 'value']].to_parquet('/output/result.parquet', index=False)
