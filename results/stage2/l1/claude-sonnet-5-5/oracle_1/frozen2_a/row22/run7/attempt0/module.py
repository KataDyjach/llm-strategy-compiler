import numpy as np
import pandas as pd

SP = ['AAA', 'AA+', 'AA', 'AA-', 'A+', 'A', 'A-', 'BBB+', 'BBB', 'BBB-',
      'BB+', 'BB', 'BB-', 'B+', 'B', 'B-', 'CCC+', 'CCC', 'CCC-', 'CC', 'C', 'D']
SP_MAP = {k: i + 1 for i, k in enumerate(SP)}
SP_MAP.update({'SD': 22, 'DD': 22, 'DDD': 22, 'CCC+': 17})
MD = ['AAA', 'AA1', 'AA2', 'AA3', 'A1', 'A2', 'A3', 'BAA1', 'BAA2', 'BAA3',
      'BA1', 'BA2', 'BA3', 'B1', 'B2', 'B3', 'CAA1', 'CAA2', 'CAA3', 'CA', 'C']
MD_MAP = {k: i + 1 for i, k in enumerate(MD)}
MD_MAP['AAA'] = 1
NR = {'NR', 'WR', 'NA', 'N/A', 'WD', 'NM', 'W', ''}

GROUP = {'SPR': 'S', 'SNP': 'S', 'MR': 'M', 'FR': 'F', 'DPR': 'F'}


def main():
    pan = pd.read_parquet('/inputs/panel.parquet', columns=['cusip', 'date'])
    pan['cusip'] = pan['cusip'].astype(str).str.strip().str.upper()
    pan['date'] = pd.to_datetime(pan['date']).astype('datetime64[ns]')
    pan = pan.drop_duplicates(['cusip', 'date']).reset_index(drop=True)

    iss = pd.read_parquet('/inputs/fisd_issue.parquet', columns=['complete_cusip', 'issue_id'])
    iss['cusip'] = iss['complete_cusip'].astype(str).str.strip().str.upper()
    iss = iss.dropna(subset=['issue_id'])

    rt = pd.read_parquet('/inputs/fisd_ratings.parquet')
    rt = rt.dropna(subset=['issue_id', 'rating', 'rating_type'])
    rt['rating_type'] = rt['rating_type'].astype(str).str.strip().str.upper()
    rt['grp'] = rt['rating_type'].map(GROUP)
    rt = rt.dropna(subset=['grp'])
    rt['r'] = rt['rating'].astype(str).str.strip().str.upper()
    rt['rdate'] = pd.to_datetime(rt['rating_date'], errors='coerce').astype('datetime64[ns]')
    rt = rt.dropna(subset=['rdate'])

    # numeric mapping per agency scale
    val = pd.Series(np.nan, index=rt.index)
    is_m = rt['grp'] == 'M'
    val[is_m] = rt.loc[is_m, 'r'].map(MD_MAP)
    val[~is_m] = rt.loc[~is_m, 'r'].map(SP_MAP)
    rt['val'] = val
    isnr = rt['r'].isin(NR)
    rt = rt[rt['val'].notna() | isnr]  # drop unmapped junk; keep NR as "rating ended"

    # resolve duplicate cusip -> issue_id: keep the issue with most rating rows
    cnt = rt.groupby('issue_id').size()
    iss['n'] = iss['issue_id'].map(cnt).fillna(0)
    iss = iss.sort_values(['cusip', 'n', 'issue_id']).drop_duplicates('cusip', keep='last')
    iss = iss[['cusip', 'issue_id']]

    pan = pan.merge(iss, on='cusip', how='left')
    has = pan['issue_id'].notna()
    left = pan[has].copy()
    left = left.sort_values('date').reset_index()

    vals = []
    for g in ['S', 'M', 'F']:
        e = rt[rt['grp'] == g][['issue_id', 'rdate', 'val']]
        e = e.sort_values(['rdate'], kind='mergesort')
        e = e.groupby(['issue_id', 'rdate'], as_index=False).last()
        e = e.sort_values('rdate')
        m = pd.merge_asof(left[['issue_id', 'date']], e, left_on='date', right_on='rdate',
                          by='issue_id', direction='backward')
        vals.append(m['val'].to_numpy())
    arr = np.vstack(vals)
    with np.errstate(all='ignore'):
        avg = np.nanmean(arr, axis=0)
    left['value'] = avg
    pan['value'] = np.nan
    pan.loc[left['index'].to_numpy(), 'value'] = avg

    out = pan[['cusip', 'date', 'value']].copy()
    out['value'] = out['value'].astype('float64')
    import os
    os.makedirs('/output', exist_ok=True)
    out.to_parquet('/output/result.parquet', index=False)


if __name__ == '__main__':
    main()
