import numpy as np
import pandas as pd
import os

SP = {'AAA': 1, 'AA+': 2, 'AA': 3, 'AA-': 4, 'A+': 5, 'A': 6, 'A-': 7,
      'BBB+': 8, 'BBB': 9, 'BBB-': 10, 'BB+': 11, 'BB': 12, 'BB-': 13,
      'B+': 14, 'B': 15, 'B-': 16, 'CCC+': 17, 'CCC': 18, 'CCC-': 19,
      'CC': 20, 'C': 21, 'D': 22, 'DD': 22, 'DDD': 22, 'SD': 22}
MD = {'AAA': 1, 'AA1': 2, 'AA2': 3, 'AA3': 4, 'A1': 5, 'A2': 6, 'A3': 7,
      'BAA1': 8, 'BAA2': 9, 'BAA3': 10, 'BA1': 11, 'BA2': 12, 'BA3': 13,
      'B1': 14, 'B2': 15, 'B3': 16, 'CAA1': 17, 'CAA2': 18, 'CAA3': 19,
      'CA': 20, 'C': 21, 'D': 22}


def main():
    panel = pd.read_parquet('/inputs/panel.parquet', columns=['cusip', 'date'])
    panel['cusip'] = panel['cusip'].astype(object).astype(str).str.strip().str.upper()
    panel['date'] = pd.to_datetime(panel['date']).astype('datetime64[ns]')
    panel = panel.drop_duplicates(['cusip', 'date']).reset_index(drop=True)

    iss = pd.read_parquet('/inputs/fisd_issue.parquet', columns=['complete_cusip', 'issue_id'])
    iss['cusip'] = iss['complete_cusip'].astype(str).str.strip().str.upper()
    iss = iss.drop_duplicates(['cusip', 'issue_id'])
    iss = iss[~iss['cusip'].duplicated(keep=False)]  # ambiguous link -> missing
    iss = iss[['cusip', 'issue_id']]

    panel = panel.merge(iss, on='cusip', how='left')
    ids = panel['issue_id'].dropna().unique()

    rt = pd.read_parquet('/inputs/fisd_ratings.parquet')
    rt = rt[rt['issue_id'].isin(ids)].copy()
    rt['rating_date'] = pd.to_datetime(rt['rating_date'], errors='coerce').astype('datetime64[ns]')
    rt = rt.dropna(subset=['rating_date'])
    rt['r'] = rt['rating'].astype(str).str.strip().str.upper().str.replace(r'[\*\s]', '', regex=True)
    rt['rating_type'] = rt['rating_type'].astype(str).str.strip().str.upper()
    is_m = rt['rating_type'] == 'MR'
    num = pd.Series(np.nan, index=rt.index)
    num[is_m] = rt.loc[is_m, 'r'].map(MD)
    num[~is_m] = rt.loc[~is_m, 'r'].map(SP)
    rt['num'] = num  # NaN for NR / unmapped -> ends that agency's rating

    base = panel[panel['issue_id'].notna()][['issue_id', 'date']].drop_duplicates()
    base = base.sort_values('date').reset_index(drop=True)

    cols = []
    for k, (typ, g) in enumerate(rt.groupby('rating_type')):
        g = g.sort_values(['rating_date']).drop_duplicates(['issue_id', 'rating_date'], keep='last')
        g = g[['issue_id', 'rating_date', 'num']].rename(columns={'num': 'v%d' % k})
        m = pd.merge_asof(base[['issue_id', 'date']], g, left_on='date',
                          right_on='rating_date', by='issue_id', direction='backward')
        base['v%d' % k] = m['v%d' % k].values
        cols.append('v%d' % k)

    if cols:
        base['value'] = base[cols].mean(axis=1, skipna=True)
    else:
        base['value'] = np.nan
    base = base[['issue_id', 'date', 'value']]

    out = panel.merge(base, on=['issue_id', 'date'], how='left')
    out = out[['cusip', 'date', 'value']]
    out['value'] = out['value'].astype('float64')
    os.makedirs('/output', exist_ok=True)
    out.to_parquet('/output/result.parquet', index=False)


main()
