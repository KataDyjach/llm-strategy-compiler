import pandas as pd
import numpy as np

I = '/inputs/'
OUT = '/output/result.parquet'

# ---------------- link ----------------
link = pd.read_parquet(I + 'link.parquet', columns=['cusip', 'date', 'gvkey'])
link['cusip'] = link['cusip'].astype(str).str.strip().str.upper()
link['date'] = pd.to_datetime(link['date']).astype('datetime64[ns]')
link['outdate'] = (link['date'] + pd.offsets.MonthEnd(0)).astype('datetime64[ns]')
link['obs'] = link['date'].dt.year * 12 + link['date'].dt.month
link['gvkey'] = link['gvkey'].astype('Int64')

# ---------------- annual ----------------
items = ['at', 'ceq', 'cogs', 'dp', 'lt', 'pstk', 'pstkl', 'pstkrv', 'revt', 'seq', 'xt', 'sich']
base = ['GVKEY', 'datadate', 'fyear']
linkc = ['LINKPRIM', 'LPERMNO', 'LINKDT', 'LINKENDDT']
a_m = pd.read_parquet(I + 'ccm_annual.parquet', columns=base + items + linkc)
a_d = pd.read_parquet(I + 'ccm_annual_d1.parquet', columns=base + items + linkc)

# link records (all rows, both files)
lk = pd.concat([a_m[['GVKEY', 'LINKPRIM', 'LPERMNO', 'LINKDT', 'LINKENDDT']],
                a_d[['GVKEY', 'LINKPRIM', 'LPERMNO', 'LINKDT', 'LINKENDDT']]]).drop_duplicates()
lk['ls'] = pd.to_datetime(lk['LINKDT'], errors='coerce')
le = lk['LINKENDDT'].astype(object)
lk['le'] = pd.to_datetime(lk['LINKENDDT'], errors='coerce')  # 'E' -> NaT (open-ended)
lk['prio'] = np.where(lk['LINKPRIM'] == 'P', 0, np.where(lk['LINKPRIM'] == 'C', 1, 2))
lk = lk[['GVKEY', 'LPERMNO', 'ls', 'le', 'prio']]

d1g = set(a_d['GVKEY'].unique())
a = pd.concat([a_m[~a_m['GVKEY'].isin(d1g)], a_d], ignore_index=True)
a = a[base + items]
a['ord'] = np.arange(len(a))
a.loc[~(a['sich'] > 0), 'sich'] = np.nan
a['prio'] = np.where(a['cogs'].notna(), 0, np.where(a['xt'].notna(), 1, 2))
a = a.sort_values(['GVKEY', 'fyear', 'prio', 'datadate', 'ord'], kind='mergesort')
g = a.groupby(['GVKEY', 'fyear'], sort=False)
rec = g[items].first()
rec['datadate'] = g['datadate'].max()
rec = rec.reset_index()
rec['dt'] = pd.to_datetime(rec['datadate'])
rec['dix'] = rec['dt'].dt.year * 12 + rec['dt'].dt.month

# ---------------- bank ----------------
b_m = pd.read_parquet(I + 'ccm_bank.parquet', columns=['GVKEY', 'fyear', 'tcoe'])
b_d = pd.read_parquet(I + 'ccm_bank_d1.parquet', columns=['GVKEY', 'fyear', 'tcoe'])
bd1 = set(b_d['GVKEY'].unique())
b = pd.concat([b_m[~b_m['GVKEY'].isin(bd1)], b_d], ignore_index=True)
b = b[b['tcoe'].notna()].drop_duplicates(['GVKEY', 'fyear'], keep='first')
rec = rec.merge(b[['GVKEY', 'fyear', 'tcoe']], on=['GVKEY', 'fyear'], how='left')

# ---------------- CRSP fallback ----------------
need = rec['tcoe'].isna() & rec['sich'].isna()
rn = rec.loc[need, ['GVKEY', 'fyear', 'dt', 'dix']].copy()
m = rn.merge(lk, on='GVKEY', how='inner')
ok = ((m['ls'].isna()) | (m['ls'] <= m['dt'])) & ((m['le'].isna()) | (m['le'] >= m['dt']))
m = m[ok].sort_values(['GVKEY', 'fyear', 'prio', 'LPERMNO'], kind='mergesort')
m = m.drop_duplicates(['GVKEY', 'fyear'], keep='first')[['GVKEY', 'fyear', 'LPERMNO', 'dix']]
cr = pd.read_parquet(I + 'crsp_monthly.parquet', columns=['PERMNO', 'SICCD', 'MthCalDt'])
cr = cr[cr['SICCD'] > 0].copy()
cd = pd.to_datetime(cr['MthCalDt'])
cr['dix'] = cd.dt.year * 12 + cd.dt.month
cr = cr.drop_duplicates(['PERMNO', 'dix'], keep='first')
m = m.merge(cr[['PERMNO', 'dix', 'SICCD']], left_on=['LPERMNO', 'dix'], right_on=['PERMNO', 'dix'], how='left')
rec = rec.merge(m[['GVKEY', 'fyear', 'SICCD']], on=['GVKEY', 'fyear'], how='left')

# ---------------- branch & profitability ----------------
sic = rec['sich'].fillna(rec['SICCD'])
branch = np.where(rec['tcoe'].notna(), 1,
                  np.where(sic.isna(), np.nan,
                           np.where((sic >= 6000) & (sic <= 6799), 2, 0)))
rec['branch'] = branch

pref = rec['pstkrv'].fillna(rec['pstkl']).fillna(rec['pstk']).fillna(0.0)
be = np.where(rec['seq'].notna(), rec['seq'] - pref,
              np.where(rec['ceq'].notna(), rec['ceq'], rec['at'] - rec['lt'] - pref))
be = pd.Series(be, index=rec.index).astype(float)
be_ok = be > 0

nonfin = (rec['revt'] - rec['cogs']) / rec['at']
nonfin = nonfin.where(rec['at'].notna() & (rec['at'] != 0))
bank = (rec['revt'] - rec['tcoe'] + rec['dp']) / be
bank = bank.where(be_ok)
ofin = (rec['revt'] - rec['xt'] + rec['dp']) / be
ofin = ofin.where(be_ok)
prof = np.where(rec['branch'] == 0, nonfin, np.where(rec['branch'] == 1, bank,
                np.where(rec['branch'] == 2, ofin, np.nan)))
rec['prof'] = pd.Series(prof, index=rec.index).replace([np.inf, -np.inf], np.nan)

prev = rec[['GVKEY', 'fyear', 'prof', 'branch']].copy()
prev['fyear'] = prev['fyear'] + 5
prev = prev.rename(columns={'prof': 'prof0', 'branch': 'branch0'})
rec = rec.merge(prev, on=['GVKEY', 'fyear'], how='left')
chg = rec['prof'] - rec['prof0']
chg = chg.where(rec['branch'].notna() & (rec['branch'] == rec['branch0']))
rec['chg'] = chg.replace([np.inf, -np.inf], np.nan)

# ---------------- eligibility expansion ----------------
r = rec[['GVKEY', 'fyear', 'dix', 'chg']].copy()
r['avail'] = r['dix'] + 6
parts = []
for k in range(12):
    t = r[['GVKEY', 'fyear', 'avail', 'chg']].copy()
    t['obs'] = t['avail'] + k
    parts.append(t)
ex = pd.concat(parts, ignore_index=True)
ex = ex.sort_values(['GVKEY', 'obs', 'avail', 'fyear'], kind='mergesort')
ex = ex.drop_duplicates(['GVKEY', 'obs'], keep='last')[['GVKEY', 'obs', 'chg']]

# ---------------- merge to bond-months ----------------
l = link.copy()
l['GVKEY'] = l['gvkey'].astype('float64')
ex['GVKEY'] = ex['GVKEY'].astype('float64')
res = l.merge(ex, on=['GVKEY', 'obs'], how='left')
res = res[['cusip', 'outdate', 'chg']].rename(columns={'outdate': 'date', 'chg': 'value'})
res['value'] = res['value'].astype('float64')
res = res.drop_duplicates(['cusip', 'date'], keep='first').reset_index(drop=True)
res['date'] = res['date'].astype('datetime64[ns]')

import os
os.makedirs('/output', exist_ok=True)
res.to_parquet(OUT, index=False)
