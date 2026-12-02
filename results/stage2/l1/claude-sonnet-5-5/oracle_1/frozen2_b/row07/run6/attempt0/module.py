import pandas as pd, numpy as np, os

link = pd.read_parquet('/inputs/link.parquet', columns=['cusip', 'date', 'permno'])
link['cusip_key'] = link['cusip'].astype(str).str.strip().str.upper()
link['m'] = (link['date'].dt.year.astype('int64') * 12 + link['date'].dt.month.astype('int64') - 1)
link['permno'] = link['permno'].astype('Int64')

st = pd.read_parquet('/inputs/crsp_monthly.parquet', columns=['PERMNO', 'MthCalDt', 'MthRet', 'source_file'])
st['_ord'] = np.arange(len(st))
sf = st['source_file'].astype(str).str.lower()
st['_pri'] = np.where(sf.str.contains('main'), 0, 1)
st = st.sort_values(['_pri', '_ord'], kind='stable')
dt = pd.to_datetime(st['MthCalDt'])
st['m'] = dt.dt.year.astype('int64') * 12 + dt.dt.month.astype('int64') - 1
st = st.drop_duplicates(['PERMNO', 'm'], keep='first')
ret = st.set_index(['PERMNO', 'm'])['MthRet']

valid = link['permno'].notna()
perm = link['permno'].fillna(-1).astype('int64').values
m = link['m'].values

def lookup(shift):
    idx = pd.MultiIndex.from_arrays([perm, m - shift])
    return ret.reindex(idx).values

# existence at t
exist = pd.MultiIndex.from_arrays([perm, m]).isin(ret.index)
total = np.zeros(len(link))
for k in range(1, 6):
    total = total + lookup(k)  # NaN propagates -> requires all five
total = np.where(exist & valid.values, total, np.nan)

out = pd.DataFrame({
    'cusip': link['cusip'].astype(str).values,
    'date': (link['date'] + pd.offsets.MonthEnd(0)).astype('datetime64[ns]').values,
    'value': total.astype('float64'),
})
out['_k'] = link['cusip_key'].values
out = out.drop_duplicates(['_k', 'date'], keep='first').drop(columns='_k')
os.makedirs('/output', exist_ok=True)
out.to_parquet('/output/result.parquet', index=False)
