import os
import numpy as np
import pandas as pd

SP = {'AAA': 1, 'AA+': 2, 'AA': 3, 'AA-': 4, 'A+': 5, 'A': 6, 'A-': 7,
      'BBB+': 8, 'BBB': 9, 'BBB-': 10, 'BB+': 11, 'BB': 12, 'BB-': 13,
      'B+': 14, 'B': 15, 'B-': 16, 'CCC+': 17, 'CCC': 18, 'CCC-': 19,
      'CC': 20, 'C': 21, 'D': 22, 'SD': 22, 'DD': 22, 'DDD': 22}
MD = {'AAA': 1, 'AA1': 2, 'AA2': 3, 'AA3': 4, 'A1': 5, 'A2': 6, 'A3': 7,
      'BAA1': 8, 'BAA2': 9, 'BAA3': 10, 'BA1': 11, 'BA2': 12, 'BA3': 13,
      'B1': 14, 'B2': 15, 'B3': 16, 'CAA1': 17, 'CAA2': 18, 'CAA3': 19,
      'CAA': 18, 'AA': 3, 'BAA': 9, 'BA': 12, 'CA': 20, 'C': 21}


def main():
    panel = pd.read_parquet('/inputs/panel.parquet', columns=['cusip', 'date'])
    panel['cusip'] = panel['cusip'].astype(object).astype(str).str.strip().str.upper()
    panel['date'] = pd.to_datetime(panel['date']).astype('datetime64[ns]')
    panel = panel.drop_duplicates(['cusip', 'date']).reset_index(drop=True)
    cus = set(panel['cusip'].unique())

    iss = pd.read_parquet('/inputs/fisd_issue.parquet', columns=['complete_cusip', 'issue_id'])
    iss = iss.dropna()
    iss['cusip'] = iss['complete_cusip'].astype(str).str.strip().str.upper()
    iss = iss[iss['cusip'].isin(cus)][['cusip', 'issue_id']].drop_duplicates()
    iss['issue_id'] = iss['issue_id'].astype('float64')

    rt = pd.read_parquet('/inputs/fisd_ratings.parquet')
    rt['issue_id'] = rt['issue_id'].astype('float64')
    rt = rt[rt['issue_id'].isin(iss['issue_id'])]
    rt = rt.dropna(subset=['rating', 'rating_date', 'rating_type'])
    rt['rd'] = pd.to_datetime(rt['rating_date'], errors='coerce')
    rt = rt.dropna(subset=['rd'])
    r = rt['rating'].astype(str).str.strip().str.upper().str.replace(' ', '', regex=False)
    rtype = rt['rating_type'].astype(str).str.strip().str.upper()
    sp = r.map(SP)
    md = r.map(MD)
    num = np.where(rtype == 'MR', md, sp)
    num = pd.Series(num, index=rt.index).astype(float)
    # fallback to other scale for unmapped
    fb = np.where(rtype == 'MR', sp, md)
    num = num.fillna(pd.Series(fb, index=rt.index).astype(float))
    rt = rt.assign(num=num, rtype=rtype)
    rt = rt.dropna(subset=['num'])
    rt = rt.merge(iss, on='issue_id', how='inner')
    rt['me'] = (rt['rd'] + pd.offsets.MonthEnd(0)).astype('datetime64[ns]')
    # last rating per cusip/agency/month (mean if same day ties)
    rt = rt.sort_values(['cusip', 'rtype', 'rd'])
    last_day = rt.groupby(['cusip', 'rtype', 'me'])['rd'].transform('max')
    rt = rt[rt['rd'] == last_day]
    ev = rt.groupby(['cusip', 'rtype', 'me'], as_index=False)['num'].mean()

    base = panel.sort_values('date').reset_index(drop=True)
    cols = []
    for t, g in ev.groupby('rtype'):
        g = g[['cusip', 'me', 'num']].rename(columns={'me': 'date', 'num': 'r_' + t})
        g = g.sort_values('date')
        m = pd.merge_asof(base[['cusip', 'date']], g, on='date', by='cusip',
                          direction='backward')
        base['r_' + t] = m['r_' + t].values
        cols.append('r_' + t)
    if cols:
        base['value'] = base[cols].mean(axis=1, skipna=True)
    else:
        base['value'] = np.nan
    out = base[['cusip', 'date', 'value']].copy()
    out['value'] = out['value'].astype('float64')
    out['date'] = out['date'].astype('datetime64[ns]')
    os.makedirs('/output', exist_ok=True)
    out.to_parquet('/output/result.parquet', index=False)


main()
