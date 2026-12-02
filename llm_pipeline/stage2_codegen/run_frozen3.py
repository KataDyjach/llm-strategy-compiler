"""Run a stage-two runner on the frozen3 design: the runner's own main(), inside frozen3.active().

  python3 llm_pipeline/stage2_codegen/run_frozen3.py l1 <run_l1.py arguments>      for example --source frozen3_a ...
  python3 llm_pipeline/stage2_codegen/run_frozen3.py levels <run_levels.py arguments>

The arguments are passed unchanged to run_l1.main() or run_levels.main(). Results go to the runners' own folders, under the
source name (frozen3_a or frozen3_b), apart from every frozen2 record.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from llm_pipeline.stage2_codegen import frozen3  # noqa: E402


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ('l1', 'levels'):
        raise SystemExit('usage: run_frozen3.py l1|levels <runner arguments>')
    which = sys.argv.pop(1)
    if '--source' in sys.argv and not frozen3.is_frozen3(sys.argv[sys.argv.index('--source') + 1]):
        raise SystemExit('run_frozen3.py runs the frozen3 sources only (frozen3_a, frozen3_b).')
    from llm_pipeline.stage2_codegen import run_l1, run_levels
    with frozen3.active():
        (run_l1 if which == 'l1' else run_levels).main()


if __name__ == '__main__':
    main()
