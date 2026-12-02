import pandas as pd
import numpy as np

# ---------- rating scale ----------
SCALE = {
    # S&P / Fitch / Duff style
    'AAA': 1, 'AA+': 2, 'AA': 3, 'AA-': 4, 'A+': 5, 'A': 6, 'A-': 7,
    'BBB+': 8, 'BBB': 9, 'BBB-': 10, 'BB+': 11, 'BB': 12, 'BB-': 13,
    'B+': 14, 'B': 15, 'B-': 16, 'CCC+': 17, 'CCC': 18, 'CCC-': 19,
    'CC': 20, 'C': 21, 'D': 22, 'DD': 22, 'DDD': 22, 'SD': 22, 'RD': 22,
    # Moody's style (uppercased)
    'AA1': 2, 'AA2': 3, 'AA3': 4, 'A1': 5, 'A2': 6, 'A3': 7,
    'BAA1': 8, 'BAA2': 9, 'BAA3': 10, 'BA1': 11, 'BA2': 12, 'BA3': 13,
    'B1': 14, 'B2': 15, 'B3': 16, 'CAA1': 17, 'CAA2': 18, 'CAA3': 19,
    'CAA': 18, 'CA': 20,
}
AGENCY = {'SPR': 'S', 'SNP': 'S', 'MR': 'M', 'FR': 'F', 'DPR': 'D'}


def main():
    panel = pd.read_parquet('/inputs/panel.parquet', columns=['cusip', 'date'])
    panel['cusip'] = panel['cusip'].astype(object).astype(str).str.strip().str.upper()
    panel['date'] = pd.to_datetime(panel['date']).astype('datetime64[ns]')
    panel = panel.drop_duplicates(['cusip', 'date']).reset_index(drop=True)

    iss = pd.read_parquet('/inputs/fisd_issue.parquet',
                          columns=['complete_cusip', 'issue_id'])
    iss['cusip'] = iss['complete_cusip'].astype(str).str.strip().str.upper()
    iss = iss.dropna(subset=['issue_id'])
    dup = iss['cusip'].duplicated(keep=False)
    iss = iss[~dup][['cusip', 'issue_id']]
    iss = iss[iss['cusip'].isin(set(panel['cusip']))]

    rt = pd.read_parquet('/inputs/fisd_ratings.parquet')
    rt = rt[rt['issue_id'].isin(set(iss['issue_id']))].copy()
    rt['agency'] = rt['rating_type'].astype(str).str.strip().str.upper().map(AGENCY)
    rt = rt.dropna(subset=['agency'])
    rt['rdate'] = pd.to_datetime(rt['rating_date'], errors='coerce').astype('datetime64[ns]')
    rt = rt.dropna(subset=['rdate'])
    rt['num'] = rt['rating'].astype(str).str.strip().str.upper().map(SCALE)  # NR/unknown -> NaN
    rt = rt.merge(iss, on='issue_id', how='inner')
    rt = rt[['cusip', 'agency', 'rdate', 'num']]

    panel_sorted = panel.sort_values('date').reset_index(drop=True)
    cols = []
    for ag in ['S', 'M', 'F', 'D']:
        r = rt[rt['agency'] == ag][['cusip', 'rdate', 'num']]
        if r.empty:
            continue
        r = r.sort_values('rdate', kind='stable')
        m = pd.merge_asof(panel_sorted[['cusip', 'date']], r,
                          left_on='date', right_on='rdate', by='cusip',
                          direction='backward')
        cols.append(m['num'].to_numpy(dtype='float64'))

    if cols:
        arr = np.vstack(cols)
        cnt = (~np.isnan(arr)).sum(axis=0)
        s = np.where(np.isnan(arr), 0.0, arr).sum(axis=0)
        val = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    else:
        val = np.full(len(panel_sorted), np.nan)

    out = pd.DataFrame({'cusip': panel_sorted['cusip'].astype(str),
                        'date': panel_sorted['date'].astype('datetime64[ns]'),
                        'value': val.astype('float64')})
    import os
    os.makedirs('/output', exist_ok=True)
    out.to_parquet('/output/result.parquet', index=False)


main()
