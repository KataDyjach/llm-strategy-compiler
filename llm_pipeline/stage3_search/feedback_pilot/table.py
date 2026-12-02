"""Read the audited November search-period catalogue for the feedback cost experiment."""
import hashlib
import json
from pathlib import Path


RESULTS_NAMESPACE = "ac0e9e3118475579"
VERSION = f"stage3-bond-evaluator/0.4.0/results-{RESULTS_NAMESPACE}/fits-f146041d71f2b8a9"

# These five outputs were produced by the release check on the designated Mac.
AUDIT_DIGESTS = {
    "coverage": "e4f4744f67877cda247ae45d2cba06547676f9ae98003b3bbc6bc5b059c216d8",
    "decimal_scores": "a8a937d373fecab4a4874d385196f07b31f380e1f2710aa2812e4d2c5003ccc0",
    "monthly_rows": "247dd49cb21d81d3020fed30e1d8e6172e21d7c8e412eee9530c59a84948cd4b",
    "numerical_screen": "ac0ed2b73235aff91bd025801c1c985074ef2c9892c922df7d53380e6f93fef4",
    "release": "4274fa3b901de714a499f9d21f74084efb7b7fc8c7f6c291c67521d0d50ffe98",
}
# Digest of the sorted file names and binary SHA-256 digests in each portfolio.
PORTFOLIO_DIGESTS = {
    "spread": "6a38cd4963d4af25babff63caea16baa95c7474077763a7d3da86c17cda38fe8",
    "tangency": "34521414cc81549a018a265f998f17483f8b64e5bad8706d8b5b6078ab56f08a",
}


def verify_table_files(directory, expected_digest):
    if any(directory.glob("*.unconfirmed")):
        raise ValueError(f"Unconfirmed write in table for {directory.name}")
    digest = hashlib.sha256()
    for path in sorted(directory.glob("*.jsonl")):
        with path.open("rb") as source:
            file_digest = hashlib.file_digest(source, "sha256")
        digest.update(path.name.encode() + b"\0" + file_digest.digest())
    if digest.hexdigest() != expected_digest:
        raise ValueError(f"Incomplete or altered table for {directory.name}")


def open_table(project_root):
    """Return a read-only BondEvaluator. Only the prompt adapter may disclose financial fields."""
    from llm_pipeline.stage3_search.evaluator import config, interface

    root = Path(project_root).resolve()
    if config.ROOT != root:
        raise ValueError("Imported evaluator belongs to a different project")
    cache = root / "data/_build/stage3_table_mac_2026-11-26"
    audits = root / "results/stage3/full_2026_11_26b_audits"
    reports = {}
    for name, expected in AUDIT_DIGESTS.items():
        raw = (audits / f"{name}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Changed release audit: {name}")
        reports[name] = json.loads(raw)
    if reports["release"]["accepted"] is not True or reports["release"]["evaluator_version"] != VERSION:
        raise ValueError("Table was not accepted for this evaluator")
    if config.environment() != reports["coverage"]["fingerprints"]["environment"]:
        raise ValueError("Use the Mac interpreter and numerical library versions recorded for this release")
    manifest = json.loads((cache / f"manifest_{RESULTS_NAMESPACE}.json").read_bytes())
    if manifest["version"] != VERSION or manifest["fingerprints"] != reports["coverage"]["fingerprints"]:
        raise ValueError("Table manifest is inconsistent with its release")
    directory = cache / "results" / RESULTS_NAMESPACE
    for strategy, expected in PORTFOLIO_DIGESTS.items():
        verify_table_files(directory / strategy, expected)
    evaluator = interface.BondEvaluator(cache, root=root, read_only=True)
    if evaluator.version != VERSION or evaluator.fingerprints != manifest["fingerprints"]:
        raise ValueError("Runtime evaluator is incompatible with the released table")
    return evaluator
