import pandas as pd, numpy as np

I = '/inputs/'
ITEMS = ['at', 'ceq', 'cogs', 'dp', 'lt', 'pstk', 'pstkl', 'pstkrv', 'revt', 'seq', 'xt', 'sich']
LINKC = ['GVKEY', 'LINKPRIM', 'LPERMNO', 'LINKDT', 'LINKENDDT']


def combine(df):
    df = df.copy()
    df['_ord'] = np.arange(len(df))
    df['prio'] = np.where(df['cogs'].notna(), 0, np.where(df['xt'].notna(), 1, 2))
    df = df.sort_values(['GVKEY', 'fyear', 'prio', 'datadate', '_ord'], kind='mergesort')
    g = df.groupby(['GVKEY', 'fyear'], sort=False)
    out = g[ITEMS + ['curncd']].first()
    out['datadate'] = g['datadate'].max()
    return out.reset_index()


# ---------------- annual accounts ----------------
am = pd.read_parquet(I + 'ccm_annual.parquet', columns=['GVKEY', 'datadate', 'fyear'] + ITEMS + LINKC[1:])
ad = pd.read_parquet(I + 'ccm_annual_d1.parquet', columns=['GVKEY', 'datadate', 'fyear', 'curncd'] + ITEMS + LINKC[1:])
d1set = set(ad['GVKEY'].unique())
am = am[~am['GVKEY'].isin(d1set)].copy()
am['curncd'] = 'USD'
links = pd.concat([am[LINKC], ad[LINKC]], ignore_index=True).drop_duplicates()
rec = pd.concat([combine(am), combine(ad)], ignore_index=True)
rec['curncd'] = rec['curncd'].fillna('CAD')
rec['dd'] = pd.to_datetime(rec['datadate'])
del am, ad

# ---------------- bank ----------------
bm = pd.read_parquet(I + 'ccm_bank.parquet', columns=['GVKEY', 'fyear', 'tcoe'])
bd = pd.read_parquet(I + 'ccm_bank_d1.parquet', columns=['GVKEY', 'curcd', 'fyear', 'tcoe'])
bdset = set(bd['GVKEY'].unique())
bm = bm[~bm['GVKEY'].isin(bdset)].copy()
bm['bcur'] = 'USD'
bd = bd.rename(columns={'curcd': 'bcur'})
bd['bcur'] = bd['bcur'].fillna('CAD')
bank = pd.concat([bm, bd], ignore_index=True)
bank = bank[bank['tcoe'].notna()].drop_duplicates(['GVKEY', 'fyear'], keep='first')
rec = rec.merge(bank[['GVKEY', 'fyear', 'tcoe', 'bcur']], on=['GVKEY', 'fyear'], how='left')
isbank = rec['tcoe'].notna()

fx = pd.read_parquet(I + 'fx_monthly.parquet', columns=['datadate', 'tocurm', 'exratm'])
fx = fx.drop_duplicates(['datadate', 'tocurm'])
r1 = rec[['datadate', 'curncd']].merge(fx.rename(columns={'tocurm': 'curncd', 'exratm': 'ea'}),
                                        on=['datadate', 'curncd'], how='left')
r2 = rec[['datadate', 'bcur']].fillna({'bcur': 'USD'}).merge(
    fx.rename(columns={'tocurm': 'bcur', 'exratm': 'eb'}), on=['datadate', 'bcur'], how='left')
factor = (r1['ea'].values / r2['eb'].values)
same = (rec['curncd'].values == rec['bcur'].fillna('USD').values)
factor = np.where(same, 1.0, factor)
rec['tcoe'] = rec['tcoe'].values * factor

# ---------------- CRSP fallback ----------------
need = rec[(~isbank) & rec['sich'].isna()][['GVKEY', 'fyear', 'dd']]
lk = links.copy()
lk['ls'] = pd.to_datetime(lk['LINKDT'], errors='coerce').fillna(pd.Timestamp.min)
lk['le'] = pd.to_datetime(lk['LINKENDDT'].where(lk['LINKENDDT'] != 'E'), errors='coerce').fillna(pd.Timestamp.max)
lk['rk'] = np.where(lk['LINKPRIM'] == 'P', 0, np.where(lk['LINKPRIM'] == 'C', 1, 2))
m = need.merge(lk[['GVKEY', 'LPERMNO', 'ls', 'le', 'rk']], on='GVKEY', how='inner')
m = m[(m['ls'] <= m['dd']) & (m['dd'] <= m['le'])]
m = m.sort_values(['GVKEY', 'fyear', 'rk', 'LPERMNO']).drop_duplicates(['GVKEY', 'fyear'])
m['ym'] = m['dd'].dt.year * 12 + m['dd'].dt.month - 1
cr = pd.read_parquet(I + 'crsp_monthly.parquet', columns=['PERMNO', 'SICCD', 'MthCalDt'])
cr = cr[cr['SICCD'].notna() & (cr['SICCD'] > 0)]
cr['ym'] = cr['MthCalDt'].str[:4].astype(int) * 12 + cr['MthCalDt'].str[5:7].astype(int) - 1
cr = cr.drop_duplicates(['PERMNO', 'ym'], keep='first')
m = m.merge(cr[['PERMNO', 'ym', 'SICCD']], left_on=['LPERMNO', 'ym'], right_on=['PERMNO', 'ym'], how='left')
rec = rec.merge(m[['GVKEY', 'fyear', 'SICCD']], on=['GVKEY', 'fyear'], how='left')
sic = rec['sich'].where(rec['sich'].notna(), rec['SICCD'])

# ---------------- profitability ----------------
pref = rec['pstkrv'].fillna(rec['pstkl']).fillna(rec['pstk']).fillna(0.0)
be = (rec['seq'] - pref)
be = be.where(rec['seq'].notna(), rec['ceq'])
be = be.where(be.notna() | rec['ceq'].notna() | rec['seq'].notna(), rec['at'] - rec['lt'] - pref)
fin = isbank | ((sic >= 6000) & (sic <= 6799))
known = isbank | sic.notna()

nonfin_val = (rec['revt'] - rec['cogs']) / rec['at'].where(rec['at'] != 0)
exp_ = rec['tcoe'].where(isbank, rec['xt'])
fin_val = (rec['revt'] - exp_ + rec['dp']) / be.where(be > 0)
val = np.where(fin, fin_val, nonfin_val)
val = np.where(known, val, np.nan)
rec['value'] = pd.Series(val, index=rec.index).replace([np.inf, -np.inf], np.nan)

# ---------------- expand to months ----------------
rec['avail'] = rec['dd'].dt.year * 12 + rec['dd'].dt.month - 1 + 6
base = rec[['GVKEY', 'fyear', 'avail', 'value']]
parts = []
for k in range(12):
    t = base.copy()
    t['mon'] = t['avail'] + k
    parts.append(t)
ex = pd.concat(parts, ignore_index=True)
ex = ex.sort_values(['GVKEY', 'mon', 'avail', 'fyear'], ascending=[True, True, False, False])
ex = ex.drop_duplicates(['GVKEY', 'mon'], keep='first')[['GVKEY', 'mon', 'value']]

# ---------------- link to bonds ----------------
lnk = pd.read_parquet(I + 'link.parquet', columns=['cusip', 'date', 'gvkey'])
lnk['cusip'] = lnk['cusip'].astype(str).str.strip().str.upper()
lnk['date'] = pd.to_datetime(lnk['date']).astype('datetime64[ns]')
lnk['mon'] = lnk['date'].dt.year * 12 + lnk['date'].dt.month - 1
lnk['GVKEY'] = lnk['gvkey'].astype('float64')
ex['GVKEY'] = ex['GVKEY'].astype('float64')
out = lnk.merge(ex, on=['GVKEY', 'mon'], how='left')
out['date'] = (out['date'].dt.normalize() + pd.offsets.MonthEnd(0)).astype('datetime64[ns]')
out = out[['cusip', 'date', 'value']].drop_duplicates(['cusip', 'date'], keep='first')
out['value'] = out['value'].astype('float64')

import os
os.makedirs('/output', exist_ok=True)
out.to_parquet('/output/result.parquet', index=False)
