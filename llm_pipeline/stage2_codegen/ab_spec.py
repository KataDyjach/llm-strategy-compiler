"""Model-visible full A/B interface. One process serves only its assigned task."""
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OVERLAY_SOURCES = ('stage2_a', 'stage2_b')            # rendered from reference_pipeline/stage2_ab_resolution.json by tools/build_stage2_ab.py
# The design frozen for the pilot (tools/make_final_design_2026_11_10d.py): served files held as they are, checked by checksum.
FROZEN = {'frozen_a': '7c0e748320bfaa891674f016cba2eaf2f9ef64f0b0102ebf09f368f1849a7a0f',
          'frozen_b': 'f8dde290d49b37738c8ab6cd707c77a18e316757f880c576612fe94ee6e6df6a',
          # the corrected texts (tools/make_frozen2_design_2026_11_12.py); the two above are the first pilot's
          'frozen2_a': 'dff0259fd00311f11a435efcbd8cc8edadbc38dc64a358b711cdc3544a44bffb',
          'frozen2_b': 'bddf6a3667db88abbd0df57c22d3d2126eacb4ef341361515861b8f443c44a77'}
SOURCES = (*OVERLAY_SOURCES, *FROZEN)
OPENING = 'Call get_task to read your assigned specification, input dictionary and required output. Then submit the program.'
SYSTEM = (
    'You are the quantitative research programmer for a replication study of systematic corporate-bond strategies. '
    'The study models monthly credit excess returns scaled by lagged duration times spread. A five-factor instrumented '
    'principal components analysis (IPCA) model uses 29 ranked characteristics and a constant to estimate bond exposures. '
    'Each month, the spread portfolio buys the highest quintile of forecast bond returns and sells short the lowest, '
    'with equal weights within each leg. The tangency portfolio combines the factors using their expanding training '
    'history. Both portfolios are evaluated before and after trading costs.\n\n'
    'Implement the assigned component in Python. Follow the financial rules in the specification and the input and output '
    'conventions in the data contract. The evaluator compares the program’s outputs with stored reference outputs. '
    'Return the complete program in a single Python code block. After submission, the runner executes it without '
    'arguments in an offline sandbox. Read only the input columns you need and do not print data values.'
)


_OLD, _NEW = ('The study models monthly credit excess returns scaled by lagged duration times spread.',
              'The study models the monthly credit excess returns of USD-denominated corporate bonds, scaled by lagged duration times spread.')
_BEFORE, _ADD = ('The evaluator compares the program’s outputs with stored reference outputs.',
                 'Where the specification leaves a choice open, use a convention consistent with the stated financial objective and apply it consistently. ')
assert SYSTEM.count(_OLD) == 1 and SYSTEM.count(_BEFORE) == 1
FROZEN_SYSTEM = SYSTEM.replace(_OLD, _NEW).replace(_BEFORE, _ADD + _BEFORE)
# the corrected design says nothing about an evaluator or about reference outputs
assert FROZEN_SYSTEM.count(_BEFORE + ' ') == 1
FROZEN2_SYSTEM = FROZEN_SYSTEM.replace(_BEFORE + ' ', '')


# the frozen conditions ask for a summary of the model's reasoning; adaptive thinking is the model's default, so only
# what is returned changes (the default display is 'omitted', an empty text).
THINKING = {'type': 'adaptive', 'display': 'summarized'}


def thinking_for(source):
    """Extra request fields of a condition: the thinking setting for the frozen design, nothing otherwise."""
    return {'thinking': dict(THINKING)} if source in FROZEN else {}


# in the corrected design the model sees these six input files under a neutral name (payload and sandbox)
SUPPLIED_NAMES = {f'oracle_{k}.parquet': f'supplied_{k}.parquet' for k in ('equity', 'mom6', 'oas', 'rating', 'd2d', 'def_term')}


def served_names(source):
    """File name on disk -> the name the model sees, for a condition (empty for every condition but the corrected design)."""
    return dict(SUPPLIED_NAMES) if source in ('frozen2_a', 'frozen2_b') else {}


def system_for(source):
    """The system message of a condition: the frozen design has its own."""
    if source in ('frozen2_a', 'frozen2_b'):
        return FROZEN2_SYSTEM
    return FROZEN_SYSTEM if source in FROZEN else SYSTEM


def view_path(source):
    if source not in SOURCES:
        raise ValueError('Unknown specification condition.')
    return ROOT / 'reference_pipeline' / f'{source}_served.json'


def fingerprint(source):
    return hashlib.sha256(view_path(source).read_bytes()).hexdigest()


REPAIR_MAX = 3      # error-only repair for the frozen conditions
ERROR_REPAIR = ('Your reply produced no valid result. Check: {check}. {message} '
                'Correct this and return the complete program in a single Python code block.')


def repair_message(source, grade):
    """Error-only repair for the frozen conditions: a program that stopped is given its own error message and may answer again; a
    program that ran is told nothing, so no information about the reference reaches the model. Returns the message, or None when
    the run ends with this attempt. A fault while grading is not the program's and is not sent."""
    if source not in FROZEN or grade.get('outcome') != 'crashed' or grade.get('check') == 'grading':
        return None
    message = sandbox_paths(grade.get('message', ''))
    if not message:
        message = 'The program ended without an error message.'
    elif message[-1] not in '.!?':
        message += '.'
    return ERROR_REPAIR.format(check=grade.get('check'), message=message)


def reply_can_be_followed(messages):
    """Whether a further user turn may follow the conversation as it stands: not after a reply without content or with
    reasoning only (the provider refuses such a request), so no repair is sent then and the run ends."""
    last = messages[-1]
    if last['role'] == 'user':
        return True
    content = last.get('content')
    if isinstance(content, str):
        return bool(content.strip())
    return any(isinstance(b, dict) and ((b.get('type') == 'text' and str(b.get('text', '')).strip())
                                        or b.get('type') not in ('text', 'thinking', 'redacted_thinking')) for b in content or [])


def sandbox_paths(message):
    """Paths of this computer in an error message, reduced to the sandbox paths the program knows (/inputs, /output, /work)."""
    text = str(message).replace(str(ROOT) + '/', '')
    return re.sub(r"""[^\s'"]*/(output|inputs|work)/""", r'/\1/', text).strip()


def validate_generation(args):
    allowed = REPAIR_MAX if args.source in FROZEN else 0
    if args.oracle != 'oracle_1' or not 0 <= args.max_repairs <= allowed:
        raise SystemExit(f'Full specification routes require Oracle 1 and at most {allowed} repairs (--max-repairs).')
    if args.source in FROZEN:
        if fingerprint(args.source) != FROZEN[args.source]:
            raise SystemExit('Frozen specification changed. Restore it or register a new design before generation.')
        return
    from tools.build_stage2_ab import render, encoded
    if view_path(args.source).read_bytes() != encoded(render(ROOT)[args.source]):
        raise SystemExit('Stale full specification. Rebuild and audit before generation.')


def task_payload(source, task, expected_hash):
    raw = view_path(source).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError('Served specification changed since preflight.')
    value = json.loads(raw)[task]
    if value['kind'] not in ('generated', 'level'):
        raise ValueError('Task has no generation contract.')
    return value


def server(payload):
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:
        from mcp.server.mcpserver import MCPServer as FastMCP
    app = FastMCP('study-specification')

    @app.tool()
    def get_task() -> dict:
        """Read this task's specification, input dictionary and output contract."""
        return payload

    return app


if __name__ == '__main__':
    if os.environ['STAGE2_ORACLE'] != 'oracle_1':
        raise SystemExit('This specification requires Oracle 1.')
    server(task_payload(os.environ['STAGE2_SOURCE'], os.environ['STAGE2_TASK'],
                        os.environ['STAGE2_AB_SHA'])).run()
