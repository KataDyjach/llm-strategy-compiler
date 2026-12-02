import pandas as pd
import numpy as np
import os

link = pd.read_parquet('/inputs/link.parquet', columns=['cusip', 'date', 'permno'])
link['cusip'] = link['cusip'].astype(str).str.strip().str.upper()
link['pm'] = pd.to_datetime(link['date']).dt.to_period('M')
link['m'] = link['pm'].astype('int64')  # months since epoch

st = pd.read_parquet('/inputs/crsp_monthly.parquet', columns=['PERMNO', 'MthCalDt', 'MthRet'])
st['pm'] = pd.to_datetime(st['MthCalDt']).dt.to_period('M')
st['m'] = st['pm'].astype('int64')
# first record in input order per PERMNO-month
st = st.drop_duplicates(subset=['PERMNO', 'm'], keep='first')
st = st[['PERMNO', 'm', 'MthRet']]

# panel of returns
ret = st.set_index(['PERMNO', 'm'])['MthRet']
exists = st.set_index(['PERMNO', 'm'])['MthRet'].index

link = link.drop_duplicates(subset=['cusip', 'm'], keep='first').reset_index(drop=True)
pn = link['permno'].astype('float64')  # NaN when missing
valid = pn.notna().values
pnum = pn.fillna(-1).astype('int64').values
mm = link['m'].values

total = np.zeros(len(link))
ok = np.ones(len(link), dtype=bool)
for k in range(1, 6):
    key = pd.MultiIndex.from_arrays([pnum, mm - k])
    v = ret.reindex(key).values
    ok &= ~np.isnan(v)
    total += np.nan_to_num(v)
# observation at t
key0 = pd.MultiIndex.from_arrays([pnum, mm])
ok &= exists.isin(key0) if False else key0.isin(exists)
ok &= valid
value = np.where(ok, total, np.nan)

out = pd.DataFrame({
    'cusip': link['cusip'].astype(str).values,
    'date': (link['pm'].dt.to_timestamp(how='end').dt.normalize()).values.astype('datetime64[ns]'),
    'value': value.astype('float64'),
})
os.makedirs('/output', exist_ok=True)
out.to_parquet('/output/result.parquet', index=False)
