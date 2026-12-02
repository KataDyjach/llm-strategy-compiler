import pandas as pd, numpy as np, os

cols = ['GVKEY','LINKPRIM','LINKDT','LINKENDDT','datadate','at','ceq','che','dlc','dltt',
        'invt','lt','mib','pstk','pstkl','pstkrv','seq']
a1 = pd.read_parquet('/inputs/ccm_annual.parquet', columns=cols)
cols2 = [c for c in cols]
a2 = pd.read_parquet('/inputs/ccm_annual_d1.parquet', columns=cols2)
a = pd.concat([a1, a2], ignore_index=True)

a['dd'] = pd.to_datetime(a['datadate'])
for c in ['at','ceq','che','dlc','dltt','invt','lt','mib','pstk','pstkl','pstkrv','seq']:
    a[c] = pd.to_numeric(a[c], errors='coerce')

# preferred stock
pref = a['pstkrv'].copy()
pref = pref.fillna(a['pstkl']).fillna(a['pstk'])
pref = pref.fillna(0.0)
mib = a['mib'].fillna(0.0)
# total book equity (including preferred)
be = a['seq']
be = be.fillna(a['ceq'] + pref)
be = be.fillna(a['at'] - a['lt'] - mib)
a['be'] = be
a['pref'] = pref
debt_missing = a['dlc'].isna() & a['dltt'].isna()
debt = a['dlc'].fillna(0.0) + a['dltt'].fillna(0.0)
num = be + debt + mib - a['che'].fillna(0.0) - a['invt'].fillna(0.0)
den = be - pref
lev = num / den
lev[(den <= 0) | debt_missing | be.isna()] = np.nan
lev = lev.replace([np.inf, -np.inf], np.nan)
a['lev'] = lev

# choose one row per gvkey-datadate
ld = pd.to_datetime(a['LINKDT'], errors='coerce')
le = pd.to_datetime(a['LINKENDDT'].where(a['LINKENDDT'] != 'E', None), errors='coerce')
valid = (ld.isna() | (ld <= a['dd'])) & ((a['LINKENDDT'] == 'E') | le.isna() | (le >= a['dd']))
a['valid'] = valid.astype(int)
a['prim'] = a['LINKPRIM'].isin(['P', 'C']).astype(int)
a['hasv'] = a['lev'].notna().astype(int)
a['nn'] = a[['at','ceq','che','dlc','dltt','invt','lt','mib','seq']].notna().sum(axis=1)
a = a.sort_values(['GVKEY','dd','hasv','valid','prim','nn'], ascending=[True,True,False,False,False,False])
a = a.drop_duplicates(['GVKEY','dd'], keep='first')

a['k'] = a['dd'].dt.year * 12 + a['dd'].dt.month
a['start'] = a['k'] + 6
a['end'] = a['k'] + 17
r = a[['GVKEY','start','end','lev']].dropna(subset=['GVKEY']).copy()
r['GVKEY'] = r['GVKEY'].astype('int64')
r = r.sort_values('start')

lk = pd.read_parquet('/inputs/link.parquet', columns=['cusip','date','gvkey'])
lk['cusip'] = lk['cusip'].astype(str).str.strip().str.upper()
lk['date'] = pd.to_datetime(lk['date'])
lk['date'] = lk['date'] + pd.offsets.MonthEnd(0)
lk = lk.drop_duplicates(['cusip','date'], keep='first').reset_index(drop=True)
lk['m'] = lk['date'].dt.year * 12 + lk['date'].dt.month

has = lk['gvkey'].notna()
left = lk.loc[has, ['m','gvkey']].copy()
left['gvkey'] = left['gvkey'].astype('int64')
left['idx'] = left.index
left = left.sort_values('m')
mg = pd.merge_asof(left, r, left_on='m', right_on='start', left_by='gvkey',
                   right_by='GVKEY', direction='backward')
val = mg['lev'].where(mg['m'] <= mg['end'])
lk['value'] = np.nan
lk.loc[mg['idx'].values, 'value'] = val.values

out = lk[['cusip','date','value']].copy()
out['value'] = out['value'].astype('float64')
os.makedirs('/output', exist_ok=True)
out.to_parquet('/output/result.parquet', index=False)
