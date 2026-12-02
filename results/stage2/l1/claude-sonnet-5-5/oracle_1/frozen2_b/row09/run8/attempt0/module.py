import pandas as pd, numpy as np, os

link = pd.read_parquet('/inputs/link.parquet', columns=['cusip', 'date', 'permno', 'permco'])
crsp = pd.read_parquet('/inputs/crsp_monthly.parquet',
                       columns=['PERMNO', 'SecurityType', 'PERMCO', 'MthCalDt', 'MthCap', 'source_file'])

# ---- stock data: dedupe PERMNO-month, first record in input order (main extract first)
crsp['_ord'] = np.arange(len(crsp))
sf = crsp['source_file'].astype(str).str.lower()
crsp['_pri'] = np.where(sf.str.contains('main'), 0, 1)
crsp = crsp.sort_values(['_pri', '_ord'], kind='mergesort')
crsp['month'] = pd.to_datetime(crsp['MthCalDt']).dt.to_period('M').dt.to_timestamp()
crsp = crsp.drop_duplicates(['PERMNO', 'month'], keep='first')

st = crsp['SecurityType'].astype('object')
st = st.where(st.notna(), None)
stu = st.map(lambda x: None if x is None or str(x).strip() == '' else str(x).strip().upper())
elig = stu.isna() | (stu == 'EQTY')
ok = elig & (crsp['MthCap'] > 0)
co = (crsp[ok].groupby(['PERMCO', 'month'])['MthCap'].sum(min_count=1)
      .rename('co_cap').reset_index())
pn = crsp[['PERMNO', 'month', 'MthCap']].rename(columns={'MthCap': 'pn_cap'})

# ---- link
link['cusip'] = link['cusip'].astype('string').str.strip().str.upper()
link['month'] = pd.to_datetime(link['date']).dt.to_period('M').dt.to_timestamp()
link = link.drop_duplicates(['cusip', 'month'], keep='first').copy()
link['permno'] = link['permno'].astype('Int64')
link['permco'] = link['permco'].astype('Int64')

m = link.merge(co, left_on=['permco', 'month'], right_on=['PERMCO', 'month'], how='left')
m = m.merge(pn, left_on=['permno', 'month'], right_on=['PERMNO', 'month'], how='left')
val = m['co_cap'].where(m['co_cap'].notna(), m['pn_cap'])
out = pd.DataFrame({
    'cusip': m['cusip'].astype(str),
    'date': (m['month'] + pd.offsets.MonthEnd(0)).astype('datetime64[ns]'),
    'value': val.astype('float64'),
})
os.makedirs('/output', exist_ok=True)
out.to_parquet('/output/result.parquet', index=False)
