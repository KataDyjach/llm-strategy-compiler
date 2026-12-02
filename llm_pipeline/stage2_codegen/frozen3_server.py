"""The get_task server of the frozen3 design: ab_spec's server, with frozen3 registered as a frozen condition.

Started by the runner as a subprocess (frozen3.active patches run_l1.full_connection to start this file). It serves exactly
what ab_spec.py serves: one tool, get_task, returning the assigned task of the served file, after checking the file's checksum.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from llm_pipeline.stage2_codegen import ab_spec, frozen3  # noqa: E402

if __name__ == '__main__':
    if os.environ['STAGE2_ORACLE'] != 'oracle_1':
        raise SystemExit('This specification requires Oracle 1.')
    if not frozen3.is_frozen3(os.environ['STAGE2_SOURCE']):
        raise SystemExit('This server serves the frozen3 design only.')
    frozen3.register_sources(ab_spec)
    ab_spec.server(ab_spec.task_payload(os.environ['STAGE2_SOURCE'], os.environ['STAGE2_TASK'],
                                        os.environ['STAGE2_AB_SHA'])).run()
