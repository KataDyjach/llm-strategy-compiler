import pandas as pd
import numpy as np
import os

link = pd.read_parquet('/inputs/link.parquet', columns=['cusip', 'date', 'permno', 'permco'])
crsp = pd.read_parquet('/inputs/crsp_monthly.parquet',
                       columns=['PERMNO', 'SecurityType', 'PERMCO', 'MthCalDt', 'MthCap', 'source_file'])

# ---- stock data: dedupe PERMNO-month, keep first record (main extract before supplements)
crsp['_order'] = np.arange(len(crsp))
crsp['month'] = pd.to_datetime(crsp['MthCalDt']).dt.to_period('M').dt.to_timestamp().astype('datetime64[ns]')
src_rank = {s: i for i, s in enumerate(pd.unique(crsp['source_file']))}
crsp['_rank'] = crsp['source_file'].map(src_rank)
crsp = crsp.sort_values(['_rank', '_order'], kind='mergesort')
crsp = crsp.drop_duplicates(['PERMNO', 'month'], keep='first')

# ---- PERMCO-level sum of positive MthCap of EQTY/missing-type securities
st = crsp['SecurityType']
elig = crsp[(st.isna() | (st.astype(str).str.strip().str.upper() == 'EQTY')) & (crsp['MthCap'] > 0)]
co = (elig.groupby(['PERMCO', 'month'])['MthCap'].sum().rename('co_cap').reset_index())

# ---- PERMNO-level fallback
pn = crsp[['PERMNO', 'month', 'MthCap']].rename(columns={'MthCap': 'pn_cap'})

# ---- link
link['cusip'] = link['cusip'].astype(str).str.strip().str.upper()
link['month'] = pd.to_datetime(link['date']).dt.to_period('M').dt.to_timestamp().astype('datetime64[ns]')
link = link.drop_duplicates(['cusip', 'month'], keep='first').copy()
link['permco'] = link['permco'].astype('Int64')
link['permno'] = link['permno'].astype('Int64')

co['PERMCO'] = co['PERMCO'].astype('Int64')
pn['PERMNO'] = pn['PERMNO'].astype('Int64')

m = link.merge(co, left_on=['permco', 'month'], right_on=['PERMCO', 'month'], how='left')
m = m.merge(pn, left_on=['permno', 'month'], right_on=['PERMNO', 'month'], how='left')

val = m['co_cap'].astype('float64')
val = val.where(val.notna(), m['pn_cap'].astype('float64'))
# no usable link -> missing
nolink = m['permco'].isna() & m['permno'].isna()
val = val.where(~nolink, np.nan)

out = pd.DataFrame({
    'cusip': m['cusip'].astype(str),
    'date': (m['month'] + pd.offsets.MonthEnd(0)).astype('datetime64[ns]'),
    'value': val.astype('float64').values,
})
out = out.drop_duplicates(['cusip', 'date'], keep='first')
os.makedirs('/output', exist_ok=True)
out.to_parquet('/output/result.parquet', index=False)
