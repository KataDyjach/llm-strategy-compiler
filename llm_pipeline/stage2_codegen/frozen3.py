"""Runtime support for the frozen3 A/B design, without editing any file of the frozen2 design.

The frozen3 design differs from frozen2 only in what the model reads:
  * reference_pipeline/frozen3_a_served.json and frozen3_b_served.json (tools/make_frozen3_design_2026_11_20.py);
  * the distance-to-default input under a neutral column name: data/stage2_l1/inputs/oracle_d2d_v3.parquet, whose column
    default_probability holds exactly the values of oracle_d2d.parquet's former column (tools/make_frozen3_inputs_2026_11_20.py).
Everything else (system message, opening message, thinking setting, error-only repair, grader, answer files, chain) is the
frozen2 design's.

active() patches, for the time of a with-block, the module attributes the runners read, and restores them afterwards:
  ab_spec.FROZEN, SOURCES, served_names, system_for     frozen3 is a frozen condition with the frozen2 system message;
                                                        oracle_d2d_v3.parquet is mounted as supplied_d2d.parquet
  contract.L1[26]                                       row 26 reads oracle_d2d_v3.parquet in place of oracle_d2d.parquet
  levels.CHAIN_SUBST["oracle_1"]                        the chain writes row 23's generated values into oracle_d2d_v3.parquet:
                                                        d2d, and default_probability = N(-d2d)
  truncation_check.DATECOL                              the new file is cut by its date column, as the old one
  run_l1.full_connection                                the get_task server is frozen3_server.py
  run_l1.settings                                       the run record also fingerprints the frozen3 runtime files and the
                                                        frozen3 data contract
Run the runners through run_frozen3.py, which enters active() before their main().
"""
import hashlib
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FROZEN3 = {'frozen3_a': '098ac7c57f7d70aec2646c35411e7dbb83e31c1e1bb5647fb31e2fcd79dc318d',
           'frozen3_b': '5b4627fed70bfb605b06339ed7d2dbbde6f4a78f085b3f372d88d290cfb3d7ba'}
D2D_OLD, D2D_NEW = 'oracle_d2d.parquet', 'oracle_d2d_v3.parquet'
COL_OLD, COL_NEW = 'pd_naive', 'default_probability'
SERVER = Path(__file__).with_name('frozen3_server.py')
SCHEMA3 = ROOT / 'data' / 'stage2_l1' / 'schema_frozen3.json'
INPUT3 = ROOT / 'data' / 'stage2_l1' / 'inputs' / D2D_NEW
RUNTIME_FILES = [Path(__file__), SERVER, Path(__file__).with_name('run_frozen3.py'), SCHEMA3, INPUT3]


def is_frozen3(source):
    return source in FROZEN3


def served_names_frozen3():
    """File name on disk -> name the model sees, for frozen3: the frozen2 names, with the new distance-to-default file."""
    from llm_pipeline.stage2_codegen import ab_spec
    names = dict(ab_spec.SUPPLIED_NAMES)
    names[D2D_NEW] = names.pop(D2D_OLD)
    return names


def runtime_sha256():
    h = hashlib.sha256()
    for f in RUNTIME_FILES:
        h.update(str(f.relative_to(ROOT)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def register_sources(ab_spec):
    """The part of the patch the get_task server needs: frozen3 known as a frozen condition. Returns an undo function."""
    old_frozen, old_sources = dict(ab_spec.FROZEN), ab_spec.SOURCES
    ab_spec.FROZEN.update(FROZEN3)
    ab_spec.SOURCES = (*old_sources, *[s for s in FROZEN3 if s not in old_sources])

    def undo():
        ab_spec.FROZEN.clear()
        ab_spec.FROZEN.update(old_frozen)
        ab_spec.SOURCES = old_sources
    return undo


def _replace_key(d, old, new, value):
    """d with key old replaced by key new (value given), keeping the order of the other keys; in place."""
    items = [(new, value) if k == old else (k, v) for k, v in d.items()]
    d.clear()
    d.update(items)


@contextmanager
def active():
    from llm_pipeline.stage2_codegen import ab_spec, contract, levels, run_l1, truncation_check

    undo_sources = register_sources(ab_spec)
    old_served_names, old_system_for = ab_spec.served_names, ab_spec.system_for
    old_row26 = contract.L1[26]
    old_subst = dict(levels.CHAIN_SUBST['oracle_1'])
    old_datecol = dict(truncation_check.DATECOL)
    old_full_connection, old_settings = run_l1.full_connection, run_l1.settings

    def served_names(source):
        return served_names_frozen3() if is_frozen3(source) else old_served_names(source)

    def system_for(source):
        return ab_spec.FROZEN2_SYSTEM if is_frozen3(source) else old_system_for(source)

    def full_connection(args, task):
        if not is_frozen3(args.source):
            return old_full_connection(args, task)
        env = {"STAGE2_TASK": task, "STAGE2_SOURCE": args.source, "STAGE2_ORACLE": args.oracle,
               "STAGE2_AB_SHA": run_l1.settings(args)["served_visible_sha256"]}
        return run_l1.spec_connection(env, SERVER)

    def settings(args):
        base = old_settings(args)
        if is_frozen3(getattr(args, 'source', None)):
            base["frozen3_runtime_sha256"] = runtime_sha256()
            base["frozen3_data_contract_sha256"] = hashlib.sha256(SCHEMA3.read_bytes()).hexdigest()
        return base

    try:
        name, fname, col, files = old_row26
        assert files == ['oracle_oas.parquet', D2D_OLD], files
        contract.L1[26] = (name, fname, col, ['oracle_oas.parquet', D2D_NEW])
        subst = levels.CHAIN_SUBST['oracle_1']
        assert subst[D2D_OLD] == {'d2d': 23, COL_OLD: 'ncdf:23'}, subst[D2D_OLD]
        _replace_key(subst, D2D_OLD, D2D_NEW, {'d2d': 23, COL_NEW: 'ncdf:23'})
        truncation_check.DATECOL[D2D_NEW] = truncation_check.DATECOL[D2D_OLD]
        ab_spec.served_names, ab_spec.system_for = served_names, system_for
        run_l1.full_connection, run_l1.settings = full_connection, settings
        yield
    finally:
        run_l1.full_connection, run_l1.settings = old_full_connection, old_settings
        ab_spec.served_names, ab_spec.system_for = old_served_names, old_system_for
        truncation_check.DATECOL.clear()
        truncation_check.DATECOL.update(old_datecol)
        levels.CHAIN_SUBST['oracle_1'].clear()
        levels.CHAIN_SUBST['oracle_1'].update(old_subst)
        contract.L1[26] = old_row26
        undo_sources()
