import pandas as pd, numpy as np

I = '/inputs/'
ITEMS = ['at', 'ceq', 'cogs', 'dp', 'lt', 'pstk', 'pstkl', 'pstkrv', 'revt', 'seq', 'xt', 'sich']
LINKC = ['LINKPRIM', 'LPERMNO', 'LINKDT', 'LINKENDDT']


def combine(df, extra=()):
    df = df.reset_index(drop=True).copy()
    df['_o'] = np.arange(len(df))
    df['_p'] = np.where(df['cogs'].notna(), 0, np.where(df['xt'].notna(), 1, 2))
    df = df.sort_values(['GVKEY', 'fyear', '_p', 'datadate', '_o'], kind='mergesort')
    g = df.groupby(['GVKEY', 'fyear'], sort=False)
    comb = g[ITEMS + list(extra)].first()
    comb['dd'] = g['datadate'].max()
    return comb.reset_index()


# ---------------- annual accounts ----------------
am = pd.read_parquet(I + 'ccm_annual.parquet', columns=['GVKEY', 'fyear', 'datadate'] + ITEMS + LINKC)
ad = pd.read_parquet(I + 'ccm_annual_d1.parquet', columns=['GVKEY', 'fyear', 'datadate', 'curncd'] + ITEMS + LINKC)
d1_ann = set(ad['GVKEY'].unique())
links = pd.concat([am[['GVKEY'] + LINKC], ad[['GVKEY'] + LINKC]]).drop_duplicates().reset_index(drop=True)

cm = combine(am[~am['GVKEY'].isin(d1_ann)])
cm['acur'] = 'USD'
cd = combine(ad, extra=['curncd'])
cd['acur'] = cd['curncd'].fillna('CAD')
cd = cd.drop(columns=['curncd'])
ann = pd.concat([cm, cd], ignore_index=True)
del am, ad

# ---------------- bank ----------------
bm = pd.read_parquet(I + 'ccm_bank.parquet', columns=['GVKEY', 'fyear', 'datadate', 'tcoe'])
bd = pd.read_parquet(I + 'ccm_bank_d1.parquet', columns=['GVKEY', 'fyear', 'datadate', 'curcd', 'tcoe'])
d1_bank = set(bd['GVKEY'].unique())
bm = bm[~bm['GVKEY'].isin(d1_bank)].copy()
bm['bcur'] = 'USD'
bd = bd.copy()
bd['bcur'] = bd['curcd'].fillna('CAD')
bank = pd.concat([bm[['GVKEY', 'fyear', 'tcoe', 'bcur']], bd[['GVKEY', 'fyear', 'tcoe', 'bcur']]], ignore_index=True)
bank = bank[bank['tcoe'].notna()].drop_duplicates(['GVKEY', 'fyear'], keep='first')
ann = ann.merge(bank, on=['GVKEY', 'fyear'], how='left')
ann['is_bank'] = ann['tcoe'].notna()

# currency conversion of tcoe where currencies differ
fx = pd.read_parquet(I + 'fx_monthly.parquet', columns=['datadate', 'tocurm', 'exratm'])
fx = fx.drop_duplicates(['datadate', 'tocurm'])
fxd = {(a, b): c for a, b, c in zip(fx['datadate'], fx['tocurm'], fx['exratm'])}
need = ann['is_bank'] & (ann['bcur'] != ann['acur'])
if need.any():
    for ix in ann.index[need]:
        dd = ann.at[ix, 'dd']
        ra = fxd.get((dd, ann.at[ix, 'acur']), np.nan)
        rb = fxd.get((dd, ann.at[ix, 'bcur']), np.nan)
        ann.at[ix, 'tcoe'] = ann.at[ix, 'tcoe'] * ra / rb

# ---------------- CRSP SIC fallback ----------------
ann['siccd'] = np.nan
fb = ann[~ann['is_bank'] & ann['sich'].isna()][['GVKEY', 'fyear', 'dd']]
if len(fb):
    m = fb.merge(links, on='GVKEY', how='inner')
    ok = (m['LINKDT'].isna() | (m['LINKDT'] <= m['dd'])) & \
         (m['LINKENDDT'].isna() | (m['LINKENDDT'] == 'E') | (m['dd'] <= m['LINKENDDT']))
    m = m[ok].copy()
    m['_lp'] = np.where(m['LINKPRIM'] == 'P', 0, np.where(m['LINKPRIM'] == 'C', 1, 2))
    m = m.sort_values(['GVKEY', 'fyear', '_lp', 'LPERMNO'], kind='mergesort')
    m = m.drop_duplicates(['GVKEY', 'fyear'], keep='first')
    m['ym'] = m['dd'].str[:7]
    cr = pd.read_parquet(I + 'crsp_monthly.parquet', columns=['PERMNO', 'SICCD', 'MthCalDt'])
    cr = cr[cr['SICCD'] > 0].copy()
    cr['ym'] = cr['MthCalDt'].str[:7]
    cr = cr.drop_duplicates(['PERMNO', 'ym'], keep='first')
    m = m.merge(cr[['PERMNO', 'ym', 'SICCD']], left_on=['LPERMNO', 'ym'], right_on=['PERMNO', 'ym'], how='left')
    ann = ann.merge(m[['GVKEY', 'fyear', 'SICCD']], on=['GVKEY', 'fyear'], how='left')
    ann['siccd'] = ann['SICCD']
    ann = ann.drop(columns=['SICCD'])

# ---------------- profitability ----------------
sic = ann['sich'].where(ann['sich'].notna(), ann['siccd'])
has_ind = ann['is_bank'] | sic.notna()
fin = ann['is_bank'] | ((sic >= 6000) & (sic <= 6799))

pref = ann['pstkrv'].fillna(ann['pstkl']).fillna(ann['pstk']).fillna(0.0)
be = (ann['seq'] - pref)
be = be.where(ann['seq'].notna(), ann['ceq'])
be = be.where(ann['seq'].notna() | ann['ceq'].notna(), ann['at'] - ann['lt'] - pref)

expense = np.where(ann['is_bank'], ann['tcoe'], ann['xt'])
num_f = ann['revt'] - expense + ann['dp']
val_f = (num_f / be).where(be > 0)
val_n = ((ann['revt'] - ann['cogs']) / ann['at']).where(ann['at'].notna() & (ann['at'] != 0))
val = pd.Series(np.where(fin, val_f, val_n), index=ann.index)
val = val.where(has_ind)
val = val.replace([np.inf, -np.inf], np.nan)
ann['val'] = val.astype('float64')

# ---------------- expand to observation months ----------------
dt = pd.to_datetime(ann['dd'])
ann['avail'] = dt.dt.year * 12 + dt.dt.month - 1 + 6
rec = ann[['GVKEY', 'fyear', 'avail', 'val']].copy()
rec['GVKEY'] = rec['GVKEY'].astype('float64')
parts = []
for k in range(12):
    p = rec.copy()
    p['mi'] = p['avail'] + k
    parts.append(p)
ex = pd.concat(parts, ignore_index=True)
ex = ex.sort_values(['GVKEY', 'mi', 'avail', 'fyear'], ascending=[True, True, False, False], kind='mergesort')
ex = ex.drop_duplicates(['GVKEY', 'mi'], keep='first')[['GVKEY', 'mi', 'val']]

# ---------------- link to bonds ----------------
link = pd.read_parquet(I + 'link.parquet', columns=['cusip', 'date', 'gvkey'])
link['cusip'] = link['cusip'].astype(str).str.strip().str.upper()
d = pd.to_datetime(link['date']).astype('datetime64[ns]')
link['mend'] = (d.dt.to_period('M').dt.to_timestamp() + pd.offsets.MonthEnd(0)).astype('datetime64[ns]')
link['mi'] = d.dt.year * 12 + d.dt.month - 1
link['GVKEY'] = link['gvkey'].astype('float64')
out = link[['cusip', 'mend', 'mi', 'GVKEY']].merge(ex, on=['GVKEY', 'mi'], how='left')
out = out.rename(columns={'mend': 'date', 'val': 'value'})
out['value'] = out['value'].astype('float64')
out = out.assign(_n=out['value'].isna()).sort_values('_n', kind='mergesort')
out = out.drop_duplicates(['cusip', 'date'], keep='first')[['cusip', 'date', 'value']]
out['date'] = out['date'].astype('datetime64[ns]')

import os
os.makedirs('/output', exist_ok=True)
out.reset_index(drop=True).to_parquet('/output/result.parquet', index=False)
