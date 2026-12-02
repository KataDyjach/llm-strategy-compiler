"""
Verification of empirical claims made in docstrings and in the dissertation.

Most docstrings describe what code does, which a reader checks by reading the
code.  A minority make EMPIRICAL claims: that something was measured, observed,
or is true of the world.  Those are not checkable by reading, they propagate
into the dissertation, and nothing verifies them.

One such claim was found to be false: chunking.parse_pdf_cached asserted that
Docling produced 263 chunks and 207 chunks from the same PDF.  The 207-chunk
parse came from a different document (the main paper without its internet
appendix).  The claim had appeared in three files and would have entered the
write-up.

This module recomputes each surviving claim from the artifacts in results/.  A
claim that cannot be recomputed does not belong in a docstring.

Tests skip rather than fail when an artifact is absent, so the suite still runs
on a fresh checkout; a skip means "not verified here", never "verified".

Run with: pytest tests/test_empirical_claims.py -v
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"

#: Decision threshold for the NLI entailment track, as used by attribution.
NLI_THRESHOLD = 0.5


def _load(name: str):
    path = RESULTS / name
    if not path.exists():
        pytest.skip(f"{name} not present; claim not verified here")
    return json.loads(path.read_text(encoding="utf-8"))


def _spec_field(version: str, section: str, field: str):
    path = RESULTS / f"strategy_spec_{version}.json"
    if not path.exists():
        pytest.skip(f"strategy_spec_{version}.json not present")
    return json.loads(path.read_text(encoding="utf-8")).get(section, {}).get(field)


# ---------------------------------------------------------------------------
# Claim 1: attribution calibration
# ---------------------------------------------------------------------------

class TestCalibrationClaim:
    """
    Claim, as stated in the v31 development log and the attribution docstrings:

        "the lexical track was correct on all thirteen items it scored (it
        abstains on booleans by design); the NLI track was correct on twelve of
        fourteen, with both errors false negatives on notation-heavy or
        indirectly phrased premises, and zero false positives."

    Recomputed from results/calibration_gold_v31b.json, which holds the
    human-adjudicated labels.
    """

    @pytest.fixture
    def labels(self):
        return _load("calibration_gold_v31b.json")["labels"]

    def test_sample_size_is_fourteen(self, labels):
        assert len(labels) == 14

    def test_lexical_scored_thirteen_and_was_correct_on_all(self, labels):
        scored = [L for L in labels if L["lexical"] is not None]
        correct = [L for L in scored
                   if L["lexical"] == (L["human"] == "SUPPORTED")]
        assert len(scored) == 13, "lexical abstains on one item by design"
        assert len(correct) == 13, f"lexical correct on {len(correct)}/13, not 13/13"

    def test_nli_correct_on_twelve_of_fourteen(self, labels):
        correct = [L for L in labels
                   if (L["nli"] >= NLI_THRESHOLD) == (L["human"] == "SUPPORTED")]
        assert len(correct) == 12, f"NLI correct on {len(correct)}/14, not 12/14"

    def test_nli_had_zero_false_positives(self, labels):
        """
        The property that permits enforcement to act on NLI verdicts.  A false
        positive would mean an unsupported value passing verification, which is
        the failure the layer exists to prevent.
        """
        fp = [L for L in labels
              if L["nli"] >= NLI_THRESHOLD and L["human"] != "SUPPORTED"]
        assert fp == [], f"NLI false positives: {[L['field'] for L in fp]}"

    def test_both_nli_errors_are_false_negatives(self, labels):
        fn = [L for L in labels
              if L["nli"] < NLI_THRESHOLD and L["human"] == "SUPPORTED"]
        assert len(fn) == 2, f"expected 2 false negatives, found {len(fn)}"

    def test_nli_errors_are_on_notation_heavy_fields(self, labels):
        """
        The characterisation attached to the error count: both misses are on
        values stated in notation rather than prose (a factor count given in an
        equation, a scaling floor given as a numeral).  This is what justifies
        the calibrated policy making the lexical track primary where it speaks.
        """
        fn_fields = {L["field"] for L in labels
                     if L["nli"] < NLI_THRESHOLD and L["human"] == "SUPPORTED"}
        assert any("n_factors_K" in f for f in fn_fields), fn_fields
        assert any("floor" in f for f in fn_fields), fn_fields

    def test_adjudication_provenance_is_recorded(self, labels):
        """A single-adjudicator sample must say so; it bounds the claim."""
        gold = _load("calibration_gold_v31b.json")
        assert gold.get("adjudicated")
        assert "Single adjudicator" in gold["description"]

    @pytest.mark.parametrize("threshold", [0.05, 0.20, 0.50, 0.80, 0.85])
    def test_result_does_not_depend_on_the_threshold(self, labels, threshold):
        """
        The 12/14 figure holds anywhere in the band 0.02 to 0.88, because the
        scores are bimodal: ten below 0.02 and four above 0.88, with nothing
        between.  The classifier is decisive on this sample rather than
        marginal, so the reported accuracy is not an artefact of where the
        threshold was placed.

        This matters for how the figure is quoted.  "12/14 at threshold 0.5"
        invites the question of why 0.5; "12/14 for any threshold in the band"
        does not, and it is the stronger and equally true statement.
        """
        correct = [L for L in labels
                   if (L["nli"] >= threshold) == (L["human"] == "SUPPORTED")]
        assert len(correct) == 12, f"12/14 does not hold at threshold {threshold}"

    def test_scores_are_bimodal_with_an_empty_middle(self, labels):
        scores = sorted(L["nli"] for L in labels)
        middle = [s for s in scores if 0.05 < s < 0.85]
        assert middle == [], f"scores in the indeterminate band: {middle}"


# ---------------------------------------------------------------------------
# Claim 2: prompt-echo contamination
# ---------------------------------------------------------------------------

class TestPromptEchoClaim:
    """
    Claim: the extraction prompt embedded the evaluation paper's own answer for
    oos_start_date, and removing it changed the extracted value across every
    run of the next family.  This is the controlled demonstration that the
    earlier value was echo rather than extraction.

    Recomputed from the v31 (example present) and v32 (example removed)
    families.
    """

    V31 = ["v31", "v31b", "v31c", "v31d", "v31e"]
    V32 = ["v32", "v32b", "v32c", "v32d", "v32e"]

    def test_all_v31_runs_echoed_the_example(self):
        vals = {v: _spec_field(v, "evaluation_specification", "oos_start_date")
                for v in self.V31}
        assert set(vals.values()) == {"2004-07"}, vals

    def test_all_v32_runs_changed_after_removal(self):
        vals = {v: _spec_field(v, "evaluation_specification", "oos_start_date")
                for v in self.V32}
        assert set(vals.values()) == {"2002-01"}, vals

    def test_the_change_is_unanimous_not_marginal(self):
        """
        Five of five to five of five.  A split result would be consistent with
        sampling noise; unanimity on both sides is not, which is what makes
        this a demonstration rather than an observation.
        """
        before = {_spec_field(v, "evaluation_specification", "oos_start_date")
                  for v in self.V31}
        after = {_spec_field(v, "evaluation_specification", "oos_start_date")
                 for v in self.V32}
        assert len(before) == 1 and len(after) == 1
        assert before != after


# ---------------------------------------------------------------------------
# Claim 3: reported stability figures
# ---------------------------------------------------------------------------

class TestStabilityFiguresAreRecomputable:
    """
    Any agreement rate quoted in the write-up must be recomputable from its
    stability artifact, and its denominator must be stated.  These tests do not
    assert particular values; they assert that the artifacts support whatever
    is quoted.
    """

    FAMILIES = [
        "field_stability_v31_v31b_v31c_v31d_v31e.json",
        "field_stability_v32_v32b_v32c_v32d_v32e.json",
        "field_stability_v33_v33b_v33c_v33d_v33e.json",
        "field_stability_v34_v34b_v34c_v34d_v34e.json",
        "field_stability_v35_v35b_v35c_v35d_v35e.json",
    ]

    @pytest.mark.parametrize("name", FAMILIES)
    def test_agreement_rate_matches_its_own_counts(self, name):
        d = _load(name)
        scored = d["n_stable"] + d["n_unstable"]
        if scored == 0:
            pytest.skip("no scored fields")
        assert d["agreement_rate"] == pytest.approx(d["n_stable"] / scored, abs=1e-3)

    @pytest.mark.parametrize("name", FAMILIES)
    def test_missing_field_count_is_recorded(self, name):
        """
        The count excluded from the historical denominator must be present, or
        the quoted rate cannot be reinterpreted.  Reports written before the
        inclusive rate existed are still usable because this number is stored.
        """
        d = _load(name)
        assert "n_missing_somewhere" in d

    @pytest.mark.parametrize("name", FAMILIES)
    def test_inclusive_rate_is_derivable_from_stored_counts(self, name):
        d = _load(name)
        total = d["n_stable"] + d["n_unstable"] + d["n_missing_somewhere"]
        if total == 0:
            pytest.skip("empty family")
        inclusive = d["n_stable"] / total
        # Tolerance covers the stored rate being rounded to four decimals.
        assert 0.0 <= inclusive <= d["agreement_rate"] + 1e-3

    def test_a_family_with_missing_fields_shows_the_two_rates_differ(self):
        """
        The v35 family has fields absent from some runs, so its two rates must
        differ.  This is the concrete case that motivated reporting both.
        """
        d = _load("field_stability_v35_v35b_v35c_v35d_v35e.json")
        if d["n_missing_somewhere"] == 0:
            pytest.skip("no structural instability in this family")
        total = d["n_stable"] + d["n_unstable"] + d["n_missing_somewhere"]
        assert d["n_stable"] / total < d["agreement_rate"]


# ---------------------------------------------------------------------------
# Claim 4: the withdrawn non-determinism claim must not return
# ---------------------------------------------------------------------------

class TestWithdrawnClaimStaysWithdrawn:
    """
    The assertion that Docling produced 263 and 207 chunks from the same PDF is
    withdrawn: the 207-chunk parse came from a different document.  A
    docstring is not verified by anything, so a test is the only thing that stops it being reinstated.
    """

    SOURCE = Path(__file__).resolve().parents[1] / "llm_pipeline" / "stage1_extraction"

    def test_no_module_claims_same_input_parse_variance(self):
        pattern = re.compile(r"same PDF (?:has )?yielded 263", re.IGNORECASE)
        offenders = [p.name for p in self.SOURCE.glob("*.py")
                     if pattern.search(p.read_text(encoding="utf-8"))]
        assert not offenders, (
            f"withdrawn non-determinism claim present in {offenders}; "
            "the 207-chunk parse was of a different document"
        )

    def test_the_withdrawal_is_recorded_not_merely_deleted(self):
        """
        A retraction that leaves no trace invites the same claim being made
        again from memory.  chunking.py must state that it was withdrawn.
        """
        text = (self.SOURCE / "chunking.py").read_text(encoding="utf-8")
        assert "withdrawn" in text.lower()
