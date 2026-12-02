import numpy as np
import pandas as pd
from scipy.stats import norm
import os

o = pd.read_parquet('/inputs/supplied_oas.parquet', columns=['cusip', 'date', 'oas'])
d = pd.read_parquet('/inputs/supplied_d2d.parquet', columns=['cusip', 'date', 'd2d'])

for df in (o, d):
    df['cusip'] = df['cusip'].astype(str).str.strip().str.upper()
    df['date'] = pd.to_datetime(df['date']).astype('datetime64[ns]')
    df.drop_duplicates(['cusip', 'date'], keep='last', inplace=True)

m = o.merge(d, on=['cusip', 'date'], how='outer')
oas = m['oas'].to_numpy(float)
d2d = m['d2d'].to_numpy(float)
ok = np.isfinite(oas) & np.isfinite(d2d)

val = np.full(len(m), np.nan)
pdef = norm.cdf(-d2d[ok])
r = oas[ok] / (0.05 + pdef)
val[ok] = np.sign(r) * np.log1p(np.abs(r))
val[~np.isfinite(val)] = np.nan

out = pd.DataFrame({'cusip': m['cusip'].astype(str),
                    'date': m['date'].astype('datetime64[ns]'),
                    'value': val.astype('float64')})
os.makedirs('/output', exist_ok=True)
out.to_parquet('/output/result.parquet', index=False)
