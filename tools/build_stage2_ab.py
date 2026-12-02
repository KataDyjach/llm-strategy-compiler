"""Build both Stage 2 information conditions from the reviewed resolution overlay.

Run python tools/build_stage2_ab.py to regenerate, or add --check to compare.
A changed source or schema requires a new source review before serving.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm_pipeline.stage2_codegen.contract import L1, generated_rows
from llm_pipeline.stage2_codegen.levels import CONTRACT

OVERLAY = 'reference_pipeline/stage2_ab_resolution.json'
DEST = 'reference_pipeline'
MONEY_FILES = ('ccm_annual.parquet', 'ccm_quarterly.parquet', 'ccm_bank.parquet')


def read(root, path):
    return json.loads((root / path).read_text())


def schemas(root):
    l1 = read(root, 'data/stage2_l1/schema.json')
    # The FF classification is supplied. Its source-selection recipe would
    # disclose part of the separate profitability task through the common panel.
    panel = l1['panel.parquet']['column_notes']
    panel.update(ff17num="Supplied dated FF17 industry code (1 to 17).",
                 ff30num="Supplied dated FF30 industry code (1 to 30).")
    for file in MONEY_FILES:
        l1[file]['notes'] = 'Main USD accounting extract.'
    levels = read(root, 'data/stage2_levels/oracle_1/schema.json')
    # These values arrive precomputed. Describe what the model receives without
    # giving A a reconstruction recipe in the common input dictionary.
    levels['L2']['ice_universe.parquet']['column_notes'].update(
        lockout_date='Observation date for the supplied ICE fields in the formation month.',
        composite_rating='Supplied composite grade at that date, from 1 (AAA) to 22 (D).',
        amount_outstanding='Amount outstanding at that date in thousands of US dollars.',
        in_default='Supplied default indicator at that date.')
    levels['L2']['chars.parquet']['notes'] = (
        'One row per bond and construction month. All columns other than cusip and date are characteristics.')
    for row, (name, _, column, _) in L1.items():
        levels['L2']['chars.parquet']['column_notes'].setdefault(column, f'{name} (row {row}) at the construction month.')
    return l1, levels


def render(root):
    overlay = read(root, OVERLAY)
    for filename, wanted in overlay['reference'].items():
        if hashlib.sha256((root / filename).read_bytes()).hexdigest() != wanted:
            raise ValueError(f'Review changed reference before building: {filename}')
    ledger = read(root, 'reference_pipeline/strategy_resolution.json')
    l1, levels = schemas(root)
    support = overlay['support']
    a, b = {}, {}
    for key, task in overlay['tasks'].items():
        blocks = [overlay['shared'][g] for g in task['groups']] + [task]
        common = [r['a'] for r in blocks if r['a']]
        extra = [r['b'] for r in blocks if r['b']]
        if any(r['b'] and not (r['alternative'] and r['evidence']) for r in blocks):
            raise ValueError(f'Missing evidence or alternative for {key}')
        payload = {'name': task['name'], 'kind': task['kind']}
        if key.startswith('row'):
            row = int(key[3:])
            assert ledger['characteristics'][task['name']]['spec']['row'] == row
            if task['kind'] == 'generated':
                payload['inputs'] = {f: l1[f] for f in L1[row][3]}
                payload['output'] = support['L1']
        else:
            payload['inputs'] = {f: levels[key][f] for f in CONTRACT[key]['inputs']['oracle_1']}
            payload['output'] = support[key]
        if 'inputs' in payload:
            payload['execution'] = ('Read only from /inputs and write only to /output. Use numpy, pandas, pyarrow and scipy.'
                                    + (' The ipca package (0.6.7) is also available.' if key == 'L3' else ''))
        a[key] = dict(payload, specification=common)
        b[key] = dict(payload, specification=common + extra)
        if any(sentence in json.dumps(a[key], ensure_ascii=False) for sentence in extra):
            raise ValueError(f'B addition already present in A for {key}')
    expected_rows = {f'row{i:02d}' for i in range(1, 30)}
    assert set(a) == expected_rows | {'L2', 'L3', 'L4'}
    assert {k for k, v in a.items() if v['kind'] == 'generated'} == {f'row{i:02d}' for i in generated_rows('oracle_1')}
    for view in (a,b):
        view['L5'] = {'kind': 'chain', 'specification': [support['L5']]}
    return {'stage2_a': a, 'stage2_b': b}


def encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + '\n').encode()


def comparison(root, views):
    overlay = read(root, OVERLAY)
    a, b = views['stage2_a'], views['stage2_b']
    lines = ['# Stage 2 proposed specifications', '',
             'Historical return-conditioned Oracle 1, 6 November 2026. Each task below contains the exact strategy text and common output contract. The two served JSON files also contain the task-specific input dictionaries and execution instructions. Evidence and alternatives are for the reviewer.', '']
    order = ['L2', 'L3', 'L4', 'L5', *(f'row{i:02}' for i in range(1, 30))]
    for key in order:
        task = a[key]
        label = task.get('name', 'End-to-end chain')
        lines += [f"## {key} · {label} ({task['kind']})", '', '**A receives**', '', *task['specification'], '',
                  '**B additionally receives**', '']
        extra = b[key]['specification'][len(task['specification']):]
        lines.extend(extra or ['*No additional sentence.*'])
        if 'output' in task:
            lines += ['', '**Shared output contract**', '', task['output']]
        if key in overlay['tasks']:
            authored = overlay['tasks'][key]
            entries = [overlay['shared'][g] for g in authored['groups']] + [authored]
            for entry in entries:
                if entry['b']:
                    lines += ['', f"Reviewer evidence · {entry['evidence']}. A permits this alternative · {entry['alternative']}"]
        lines.append('')
    return ('\n'.join(lines) + '\n').encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    views = render(ROOT)
    files = {ROOT / DEST / f'{name}_served.json': encoded(view) for name, view in views.items()}
    review = ROOT / 'data/_build/stage2_ab_spec_20261106/COMPARISON.md'
    files[review] = comparison(ROOT, views)
    for path, data in files.items():
        if args.check:
            if path.read_bytes() != data:
                raise SystemExit(f'Stale served view: {path}')
        else:
            import os, tempfile
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                tmp.write(data)
            os.replace(tmp.name, path)
        print(path.name, hashlib.sha256(data).hexdigest())


if __name__ == '__main__':
    main()
