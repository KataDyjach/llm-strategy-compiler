import os
import numpy as np
import pandas as pd

I = '/inputs/'
O = '/output/'
items = ['at', 'ceq', 'cogs', 'dp', 'lt', 'pstk', 'pstkl', 'pstkrv', 'revt', 'seq', 'xt', 'sich']
lcols = ['GVKEY', 'LINKPRIM', 'LPERMNO', 'LINKDT', 'LINKENDDT']


def midx(s):
    return s.dt.year * 12 + s.dt.month - 1


# ---------------- annual accounts ----------------
cols = lcols + ['datadate', 'fyear'] + items
am = pd.read_parquet(I + 'ccm_annual.parquet', columns=cols)
ad = pd.read_parquet(I + 'ccm_annual_d1.parquet', columns=cols)
links = pd.concat([am[lcols], ad[lcols]]).drop_duplicates().reset_index(drop=True)
am['_ord'] = np.arange(len(am))
ad['_ord'] = np.arange(len(ad))
am = am[~am['GVKEY'].isin(set(ad['GVKEY']))]
a = pd.concat([am, ad], ignore_index=True)
a['dd'] = pd.to_datetime(a['datadate'])
a['pri'] = np.where(a['cogs'].notna(), 0, np.where(a['xt'].notna(), 1, 2))
a = a.sort_values(['GVKEY', 'fyear', 'pri', 'dd', '_ord'], kind='mergesort')
g = a.groupby(['GVKEY', 'fyear'], sort=True)
comb = g[items].first()
comb['dd'] = g['dd'].max()
comb = comb.reset_index()
del a, am, ad

# ---------------- bank ----------------
bm = pd.read_parquet(I + 'ccm_bank.parquet', columns=['GVKEY', 'fyear', 'tcoe'])
bd = pd.read_parquet(I + 'ccm_bank_d1.parquet', columns=['GVKEY', 'fyear', 'tcoe'])
bm = bm[~bm['GVKEY'].isin(set(bd['GVKEY']))]
b = pd.concat([bm, bd], ignore_index=True)
b = b[b['tcoe'].notna()]
b = b.groupby(['GVKEY', 'fyear'], sort=False)['tcoe'].first().reset_index()
comb = comb.merge(b, on=['GVKEY', 'fyear'], how='left')

# ---------------- CRSP fallback ----------------
comb['isbank'] = comb['tcoe'].notna()
need = comb[(~comb['isbank']) & comb['sich'].isna()][['GVKEY', 'fyear', 'dd']].copy()
comb['siccrsp'] = np.nan
if len(need):
    lk0 = links.copy()
    lk0['lstart'] = pd.to_datetime(lk0['LINKDT'], errors='coerce')
    lk0['lend'] = pd.to_datetime(lk0['LINKENDDT'], errors='coerce')  # 'E' -> NaT
    lk0 = lk0[['GVKEY', 'LPERMNO', 'LINKPRIM', 'lstart', 'lend']].drop_duplicates()
    m = need.merge(lk0, on='GVKEY', how='inner')
    ok = (m['lstart'].isna() | (m['lstart'] <= m['dd'])) & (m['lend'].isna() | (m['lend'] >= m['dd']))
    m = m[ok].copy()
    m['rk'] = np.where(m['LINKPRIM'] == 'P', 0, np.where(m['LINKPRIM'] == 'C', 1, 2))
    m = m.sort_values(['GVKEY', 'fyear', 'rk', 'LPERMNO'], kind='mergesort')
    m = m.drop_duplicates(['GVKEY', 'fyear'])
    m['mid'] = midx(m['dd'])
    cr = pd.read_parquet(I + 'crsp_monthly.parquet', columns=['PERMNO', 'SICCD', 'MthCalDt'])
    cr = cr[cr['SICCD'].notna() & (cr['SICCD'] > 0)]
    cr['mid'] = midx(pd.to_datetime(cr['MthCalDt']))
    cr = cr.groupby(['PERMNO', 'mid'], sort=False)['SICCD'].first().reset_index()
    m = m.merge(cr, left_on=['LPERMNO', 'mid'], right_on=['PERMNO', 'mid'], how='left')
    m = m[['GVKEY', 'fyear', 'SICCD']].rename(columns={'SICCD': 'siccrsp'})
    comb = comb.drop(columns=['siccrsp']).merge(m, on=['GVKEY', 'fyear'], how='left')

sic = comb['sich'].where(comb['sich'].notna(), comb['siccrsp'])
branch = np.where(comb['isbank'], 1,
                  np.where(sic.isna(), -1,
                           np.where((sic >= 6000) & (sic <= 6799), 2, 0)))
comb['branch'] = branch

# ---------------- profitability ----------------
pref = comb['pstkrv'].fillna(comb['pstkl']).fillna(comb['pstk']).fillna(0.0)
be = np.where(comb['seq'].notna(), comb['seq'] - pref,
              np.where(comb['ceq'].notna(), comb['ceq'], comb['at'] - comb['lt'] - pref))
be = pd.Series(be, index=comb.index)
nf = (comb['revt'] - comb['cogs']) / comb['at']
nf = nf.where(comb['at'].notna() & (comb['at'] != 0))
bk = (comb['revt'] - comb['tcoe'] + comb['dp']) / be
of = (comb['revt'] - comb['xt'] + comb['dp']) / be
bk = bk.where(be > 0)
of = of.where(be > 0)
prof = pd.Series(np.nan, index=comb.index)
prof = prof.where(comb['branch'] != 0, nf)
prof = prof.where(comb['branch'] != 1, bk)
prof = prof.where(comb['branch'] != 2, of)
prof = prof.replace([np.inf, -np.inf], np.nan)
comb['prof'] = prof

# ---------------- 5-year change ----------------
past = comb[['GVKEY', 'fyear', 'prof', 'branch']].copy()
past['fyear'] = past['fyear'] + 5
past = past.rename(columns={'prof': 'prof0', 'branch': 'branch0'})
c = comb.merge(past, on=['GVKEY', 'fyear'], how='left')
val = c['prof'] - c['prof0']
good = c['prof'].notna() & c['prof0'].notna() & (c['branch'] == c['branch0']) & (c['branch'] >= 0)
c['val'] = val.where(good)
c['start'] = midx(c['dd']) + 6
c = c[['GVKEY', 'fyear', 'start', 'val']].sort_values(['GVKEY', 'start', 'fyear'])
c = c.drop_duplicates(['GVKEY', 'start'], keep='last')
c = c.sort_values('start').reset_index(drop=True)

# ---------------- bond panel ----------------
lk = pd.read_parquet(I + 'link.parquet', columns=['cusip', 'date', 'gvkey'])
lk['cusip'] = lk['cusip'].astype(str).str.strip().str.upper()
lk['date'] = pd.to_datetime(lk['date']).astype('datetime64[ns]')
lk['mid'] = midx(lk['date'])
lk['row'] = np.arange(len(lk))
sub = lk[lk['gvkey'].notna()][['row', 'gvkey', 'mid']].copy()
sub['GVKEY'] = sub['gvkey'].astype('int64')
sub = sub.drop(columns='gvkey').sort_values('mid')
mg = pd.merge_asof(sub, c, left_on='mid', right_on='start', by='GVKEY', direction='backward')
mg['val'] = mg['val'].where(mg['mid'] <= mg['start'] + 11)
lk['value'] = np.nan
lk.loc[mg['row'].values, 'value'] = mg['val'].values

out = pd.DataFrame({
    'cusip': lk['cusip'].astype(str),
    'date': (lk['date'] + pd.offsets.MonthEnd(0)).astype('datetime64[ns]'),
    'value': lk['value'].astype('float64'),
})
out = out.drop_duplicates(['cusip', 'date'], keep='first')
os.makedirs(O, exist_ok=True)
out.to_parquet(O + 'result.parquet', index=False)
