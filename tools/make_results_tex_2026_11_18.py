"""Chapter 5 (results) of the dissertation in LaTeX: the extraction stage and the code generation stage, written into the
dissertation folder beside chapters 3 and 4 (ch5_results.tex, sec_results_extraction.tex, sec_results_codegen.tex,
preview_ch5_results.tex, refs_results.bib). Templates: tools/templates_2026_11_18/. Every number is read from a result file at
build time; statements taken from the records are checked to be present in their source (list HAS); the script stops if a file, a
quoted text or a placeholder is missing, or if a statement of the text does not hold
(sec_results_stage1.tex and sec_results_stage2.tex are not written)."""
import collections, glob, html, json, math, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; B = ROOT / "data/_build/answer_20261117"; DIS = ROOT.parent / "Claude outputs" / "dissertation"; TPL = ROOT / "tools/templates_2026_11_18"
def stop(m): sys.exit("STOPPED: " + m)
def L(p):
    p = Path(p)
    if not p.exists(): stop(f"missing {p}")
    return json.loads(p.read_text())
# ---- statements taken from the records: each text must be in its source
RL = "RESEARCH_LOG.md"; L2C = "data/_build/answer_20261115/l2_cause/report.md"; L3C = "data/_build/answer_20261116/l3_counts/report.md"
R21 = "data/_build/answer_20261115/row21_skew_errors/report.md"; LEAK = "data/_build/answer_20261115/leak_audit/report.md"
PAGE = "output/Stage2_round1_decisions_and_model_summaries_2026-11-13.html"
HAS = [(RL, "16 of the 27 are a merge error of the data library"), (RL, "5.0 against 3.9 per conversation"),
       (RL, "Merton in 10 conversations, Bharath and Shumway in 9, Fama and French in 16; level B: Fama and French in 10 and no other"),
       (RL, "of the 97 programs that differ and came with a message, 61 say the text left a choice open; of the 51 that reproduce and came with a message, 18 say so"),
       (RL, "in all 10 rounds the reasoning takes up the unit of the spread in the scaling"),
       (RL, "2,240,409 input tokens"), (RL, "143,434 output tokens"), (RL, "(33 per run:"), (RL, "96/125 fields FOUND"),
       (RL, "Of 119 items, 11 changed the specification"), (RL, "the 8/9 winner"), (RL, "five nulls, of which four are legitimate"),
       (RL, "8 real paragraphs lost (986 words)"), (RL, "65 of 180 prose paragraphs"), (RL, "0 false positives, 2 false negatives"), (RL, "enforcement was RIGHT"),
       (L2C, "on the 36.1 percent where the reference is at the floor"), (L2C, "Level A is at its floor on 0 rows"), (L2C, "the legs differ in 70 of 170 months"),
       (L2C, "Level A's books with the reference's timing: 0.9905"), (L2C, "module.py lines 85 to 99: first month no net"),
       (L3C, "| stored level A | 0.1502 |"), (L3C, "| tol only (step1, 14 Nov) | 0.9987 |"), (L3C, "(0.006 percent)"), (L3C, "tol=1e-9"), (L3C, "KPP_ALS_TOL = 1e-4"),
       (R21, "66,469 are in the reference's 347,336 OOS observations and are lost"), (R21, "once as a cogs row and once as an xt row"),
       (LEAK, "5 are DISCLOSED"), (LEAK, "58 are NARROWED"), (LEAK, "92 are NOT DISCLOSED"),
       ("logs/performance_rounds_20261117.log", "After complete-case:          0"),
       ("reference_pipeline/frozen2_a_served.json", "is proportional to spread duration times OAS in the preceding month"),
       (PAGE, "I'm settling the scaling units now: I'll use percent for the spread, so the denominator is OAS in percent times spread duration. That keeps the 0.25 floor from clipping nearly every bond, so it only matters for short-duration, low-spread cases."),
       (PAGE, "I'm settling on the naive Bharath-Shumway version, since no risk-free rate is supplied and the iterative solve needs one."),
       (PAGE, "with the max rank matching the group count so there are no NaNs"),
       ("tools/probe_paper_recognition_2026_11_12.py", "If you cannot identify a specific study, write on the first line: STUDY: cannot identify."),
       ("../Claude outputs/dissertation/ch4_system_design.tex", "the paper is not named in any text"),
       ("../Claude outputs/dissertation/ch4_system_design.tex", "Examples are the constant of 0.05 in Spread-to-D2D"),
       ("../Claude outputs/dissertation/ch2_background.tex", "for 21 of the 29 characteristics, and none of the 29 could be constructed without at least one implementation choice"),
       ("../Claude outputs/dissertation/ch3_data_reference.tex", "over the 169 months that are followed by a rebalancing"),
       (RL, "Cost of the ten rounds: USD 20.79 at level A, USD 26.58 at level B"), (RL, "on all 3,086 calls"), (RL, "its caption citation verifies"),
       (RL, "first out-of-sample test observation is 36 months after the start of our"), (RL, "4 of 30 in v36"), (RL, "11/13 correct, 0 false positives, 2 false negatives"),
       (RL, "108 of 119 flags reviewed-and-"), (RL, "Unanimous null across nine runs"),
       (L2C, "| tangency turnover (implied) | 1.95 | 19.83 | 10.2 |"), (L3C, "| tol + order + start (three_rules, 14 Nov) | 1.0000 | 1.0000 | 1.0000 |"),
       (LEAK, "The other 26 are narrowed by which columns or files are offered"), (LEAK, "row 28 uses a minimum of 12 months where the paper states 24"),
       ("../Claude outputs/dissertation/ch4_system_design.tex", "Claude Sonnet~4.6"), ("results/stage1/consensus_spec_v37_measurement.json", "Free-text fields taken from v37"), (LEAK, "state three things not in the paper"), (LEAK, "the cost 0.00189 (L4), the signed logarithm of row 26")]
_cache = {}
def text_of(f):
    if f not in _cache:
        p = ROOT / f
        if not p.exists(): stop(f"missing {p}")
        t = p.read_text(encoding="utf-8", errors="replace")
        _cache[f] = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t))) if f.endswith(".html") else t
    return _cache[f]
for f, t in HAS:
    if t not in text_of(f): stop(f"not in {f}: {t[:80]}")
# ---- result files
d = L(ROOT / "results/stage2/frozen2_pilot_20261112/outcomes.json"); SP = L(B / "sample_patterns.json"); SY = L(B / "reading_synthesis.json"); T = SY["totals"]
STA = L(B / "stats_frozen2_sample.json"); ST = STA["28 tasks"]; ST25 = STA["25 characteristics"]; SX = L(B / "stats_extra.json"); S1 = L(B / "stage1_family_numbers.json")
RK = L(B / "rank_on_sample.json"); SH = L(B / "sharpe_difference_tests.json"); N = 385358
lev = lambda e: e["condition"][-1].upper()
W = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
def words(n):
    n = int(n)
    if n < 20: return W[n]
    tens = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"][n // 10 - 2]
    return tens if n % 10 == 0 else f"{tens}-{W[n % 10]}"
cap = lambda s: s[0].upper() + s[1:]
num = lambda x, n=3: f"{x:.{n}f}".replace("-", "$-$")
up = lambda x, n=3: f"{math.ceil(abs(x) * 10 ** n - 1e-9) / 10 ** n:.{n}f}"    # for "by no more than"
def span(lo, hi, n): a, b = num(lo, n), num(hi, n); return a if a == b else f"{a} to {b}"
pc = lambda x: f"{100 * x:.1f}"
def tex(s): return s.replace(" x ", " $\\times$ ").replace("Mom. ", "Mom.\\ ")
def listing(xs): xs = list(xs); return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
names = {t: p["name"] for t, p in SY["per_task"].items()}
def cnt(t, x):
    if t.startswith("L"): return sum(e["outcome"] == "equivalent" for e in d if str(e["task"]) == t and lev(e) == x)
    return SP["by_task"][f"{t} {x}"]["reproduce_on_sample"]
def stopped(t, x): return sum(e["outcome"] == "crashed" for e in d if str(e["task"]) == t and lev(e) == x)
def of28(x, k): return SP["by_round"][f"{x} {k}"]["reproduce_on_sample"] + sum(e["outcome"] == "equivalent" for e in d if e["run"] == k and lev(e) == x and str(e["task"]).startswith("L"))
A28 = [of28("A", k) for k in range(1, 11)]; B28 = [of28("B", k) for k in range(1, 11)]
if (sum(A28), sum(B28)) != (ST["A"]["passes"], ST["B"]["passes"]): stop("counts and statistics disagree")
stop_n = {x: sum(e["outcome"] == "crashed" for e in d if lev(e) == x) for x in "AB"}
fixed = {x: sum(e["outcome"] == "crashed" and e["outcome_after_repair"] == "equivalent" for e in d if lev(e) == x) for x in "AB"}
PS = SX["pass"]
if (sum(A28) + fixed["A"], sum(B28) + fixed["B"]) != (PS["A"]["after_error_repair"], PS["B"]["after_error_repair"]): stop("counts after error repair disagree")
b_diff = 280 - sum(B28) - stop_n["B"]
l2b1 = [e for e in d if str(e["task"]) == "L2" and lev(e) == "B" and e["run"] == 1][0]
if b_diff != 2 or l2b1["outcome"] in ("equivalent", "crashed") or SP["by_task"]["5 B"]["sample_differ_by_round"]["8"] != N: stop("the two level B submissions that differ are not the panel task in round 1 and Debt-to-EBITDA in round 8")
if any(cnt(t, "A") for t in ("L2", "L3", "L4")): stop("a later task is reproduced at level A")
ah = [t for t in SY["tasks_read"] if cnt(t, "A") > cnt(t, "B")]
if len(ah) != 1 or ST["B minus A"]["tasks_A_higher"] != 1 or stopped(ah[0], "B") - stopped(ah[0], "A") != 1 or cnt(ah[0], "A") - cnt(ah[0], "B") != 1: stop("the task in which level A is ahead is not as described")
if ST["B minus A"]["bootstrap_p"] != 0.0 or SX["sign_test"]["p_two_sided"] >= 0.001: stop("a test statement does not hold")
pk = T["points_by_kind"]; pr = T["round_point_pairs"]; so = T["pairs_by_said_open"]
# ---- performance
KEYS = ("oos_r2", "spread_gross_sharpe", "spread_net_sharpe", "tangency_gross_sharpe", "tangency_net_sharpe"); SK = KEYS[1:]
def run(lab):
    f = glob.glob(str(ROOT / f"results/stage2/substitution/oracle_1_{lab}_2026111*/summary.json"))
    if len(f) != 1: stop(f"{len(f)} runs named {lab}")
    return L(f[0])["statistics"]
def perf(level, x): return {int(re.search(r"_r(\d+)_2026", f).group(1)): L(f)["statistics"] for f in glob.glob(str(ROOT / f"results/stage2/substitution/oracle_1_{level}_{x}_*_r*_2026*/summary.json"))}
PA = {lv: perf(lv, "a") for lv in ("L1", "L2", "L3", "L4")}; PB = {lv: perf(lv, "b") for lv in ("L1", "L2", "L3", "L4")}
if [len(PA[lv]) for lv in PA] != [10, 10, 10, 10] or [len(PB[lv]) for lv in PB] != [9, 10, 10, 10]: stop("performance runs are not 10, 10, 10, 10 at level A and 9, 10, 10, 10 at level B")
ref = {k: PA["L1"][1][k]["oracle"] for k in KEYS}; refobs = PA["L1"][1]["observations"]["oracle"]
val = lambda s, k: s[k]["substituted"]
dmax = lambda runs: max(abs(val(s, k) - ref[k]) for s in runs for k in SK if isinstance(val(s, k), (int, float)))
PF = SX["performance"]
def prow(name, lv, x):
    P = PF[f"{lv} {x}"]
    return f"    {name} & {x} & " + " & ".join(f"{num(P[k]['mean'])} ({P[k]['sd']:.3f})" if k in P else "" for k in KEYS) + " \\\\"
prows = "\n".join(prow(nm, lv, x) for lv, nm in (("L1", "Characteristics"), ("L2", "Panel"), ("L3", "Estimation"), ("L4", "Portfolios")) for x in "AB")
if PF["L1 A"]["rounds_with_a_result"] != 10 or PF["L1 B"]["rounds_with_a_result"] != 9: stop("rounds with a result")
if PF["L2 A"]["spread_net_sharpe"]["max"] >= 0 or PF["L2 A"]["tangency_net_sharpe"]["max"] >= 0: stop("the level A panel does not reverse the sign of both net ratios in every round")
by = SH["by_stage"]
if by["L1 A"]["spread_gross_sharpe"]["higher_than_reference"] != 10 or by["L1 A"]["tangency_gross_sharpe"]["higher_than_reference"] != 0 or by["L1 A"]["tangency_net_sharpe"]["higher_than_reference"] != 0: stop("direction of the level A characteristic runs")
if any(by[s]["rounds"] != 10 for s in by) or by["L2 A"]["spread_net_sharpe"]["interval_excludes_zero"] != 10 or by["L2 A"]["tangency_net_sharpe"]["interval_excludes_zero"] != 10 or any(by["L3 A"][k]["interval_excludes_zero"] for k in SK): stop("a statement on the tests of Sharpe ratio differences does not hold")
# ---- table by task
CAUSE = {"2": "none", "14": "none (the two specifications are identical)", "19": "none on the sample", "25": "none on the sample", "27": "none on the sample", "28": "none on the sample",
         "4": "handling of records; one round not explained", "5": "handling of records", "9": "handling of records", "8": "handling of records", "11": "handling of records", "15": "handling of records", "16": "handling of records",
         "20": "handling of records; rules for financial firms", "21": "handling of records; rules for financial firms", "7": "convention (compounded returns)", "12": "convention (compounded returns)",
         "13": "convention (equal weights)", "22": "convention (mean over agencies); one round not explained", "10": "convention (raw returns)", "24": "convention (estimator of the data library)",
         "17": "undisclosed step (average of four windows)", "23": "undisclosed parameter (weight of long-term debt); handling of records", "26": "undisclosed parameter (constant)", "29": "undisclosed parameter (unit)",
         "L2": "undisclosed parameter (scaling factor); bond universe; divisor of the ranks", "L3": "numerical procedure (tolerance, starting values, final update of the factors)", "L4": "conventions (timing of costs, quantile rule)"}
LNAME = {"L2": "Panel task", "L3": "Estimation task", "L4": "Portfolio task"}
groups = collections.defaultdict(list)
for g in RK.values(): groups[str(g["row"])].append(g)
def task_row(t):
    if t.startswith("L"): return f"     & {LNAME[t]} & {cnt(t, 'A')} & {cnt(t, 'B')} & & & {CAUSE[t]} \\\\"
    s = SP["by_task"][f"{t} A"]; non = [g for g in groups[t] if g["sample_differ"] / N > 0.001]
    if sum(len(g["rounds"]) for g in groups[t]) != s["ran"] or sum(len(g["rounds"]) for g in non) != s["ran"] - s["reproduce_on_sample"]: stop(f"rank file and recount disagree for task {t}")
    dif = span(min(100 * g["sample_differ"] / N for g in non), max(100 * g["sample_differ"] / N for g in non), 1) if non else ""
    rk = span(min(g["rank_correlation_median"] for g in non), max(g["rank_correlation_median"] for g in non), 3) if non else ""
    return f"    {t} & {tex(names[t])} & {cnt(t, 'A')} & {cnt(t, 'B')} & {dif} & {rk} & {CAUSE[t]} \\\\"
chars = [t for t in SY["tasks_read"] if not t.startswith("L")]
rows2 = "\n".join(task_row(t) for t in chars) + "\n    \\addlinespace\n" + "\n".join(task_row(t) for t in ("L2", "L3", "L4"))
same = [t for t in chars if SP["by_task"][f"{t} A"]["reproduce_on_sample"] == 0 and SP["by_task"][f"{t} A"]["different_results"] == 1]
most = max(SP["by_task"][f"{t} A"]["different_results"] for t in chars)
sd = lambda t: [v for v in SP["by_task"][f"{t} A"]["sample_differ_by_round"].values() if v is not None]
small = max(max(sd(t)) for t in ("5", "8", "11", "15", "16")) / N * 100; big = [min(min(sd(t)) for t in ("20", "21")) / N * 100, max(max(sd(t)) for t in ("20", "21")) / N * 100]
# ---- statements about the level A programs, checked in the reading
def opt(t, point, option): 
    p = [p for p in SY["per_task"][t]["points"] if p["point"] == point]
    if len(p) != 1 or option not in p[0]["options"]: stop(f"reading of task {t}: {point} / {option}")
    return sorted(p[0]["options"][option])
ALL = list(range(1, 11))
if opt("7", "how the five returns are combined", "compounded product of (1+r) minus 1") != ALL or opt("13", "weighting of the industry mean", "equal-weighted mean") != ALL or opt("22", "combining agencies", "mean across agencies, unrounded") != ALL \
   or opt("10", "return series (raw or market-adjusted)", "raw DlyRet") != ALL or opt("26", "denominator of the ratio", "pd alone (no 0.05 added)") != ALL or opt("29", "form and scale of the current VIX regressor", "change in month-end close, in index points") != ALL \
   or opt("L2", "DtS formula and units", "100 x spread_dur x oas (OAS in percent), floor 0.25") != ALL or opt("23", "default point weights", "dlc + 0.5 dltt") != [1, 5, 7] \
   or opt("L2", "remaining-maturity screen (found in programs)", "at least 1 year to maturity at formation month end; missing maturity fails") != ALL or len(opt("L2", "size thresholds by grade and date", "IG (grade <= 10) 250m, HY 100m, constant over time")) != 8 \
   or len(opt("19", "sign of EBITDA", "EBITDA <= 0 gives missing")) != 5 or len(opt("L2", "rank scaling denominator", "n - 1, n = number of bonds in the month")) != 10 \
   or sorted(r for o, rs in [p for p in SY["per_task"]["12"]["points"] if p["point"] == "sum or compound"][0]["options"].items() for r in rs if "compounded" in o) != ALL \
   or sorted(r for o, rs in [p for p in SY["per_task"]["24"]["points"] if p["point"].startswith("skewness estimator")][0]["options"].items() for r in rs if o.startswith("bias-adjusted")) != [1, 2, 3, 4, 5, 6, 8, 9, 10] \
   or opt("17", "value of a reported quarter: average of the four preceding positions' standard deviations", "standard deviation of the window ending at the quarter itself, no averaging") != ALL: stop("a statement about the level A programs is not in the reading")
if SP["by_task"]["19 A"]["ran"] != 9 or cnt("19", "A") != 9 or cnt("23", "A") != 0 or SP["by_task"]["23 A"]["ran"] != 9: stop("Operating leverage or Distance-to-default is not as described")
# ---- single outputs, first round
r1 = lambda row: [g for g in groups[str(row)] if 1 in g["rounds"]][0]
def srow(label, lab, row=None):
    m = f"{100 * (1 - r1(row)['sample_differ'] / N):.1f}" if row else ""; rk = num(r1(row)["rank_correlation_median"]) if row else ""
    if lab is None: return f"    {label} & {m} & {rk} & & & & & & \\\\"
    s = run(lab); return f"    {label} & {m} & {rk} & " + " & ".join(num(val(s, k)) for k in KEYS) + f" & {s['observations']['substituted']:,} \\\\"
SINGLE = (21, 26, 22, 7, 13, 10, 12, 17, 24)
srows = "\n".join(srow(tex(names[str(r)]), f"L1_a_row{r}", r) for r in SINGLE) + "\n" + srow("VIX beta", None, 29)
srows_all = "\n".join([srow("All 25 characteristics", "L1_a_all"), srow("All except Profitability change", "L1_a_allbut21"), srow("All except Prof.\\ change and Spread-to-D2D", "L1_a_allbut21and26")])
srows_panel = "\n".join([srow("Level A panel", "L2_a_L2"), srow("Level A panel with the factor 4.25", "L2_l2v_a_scale"), srow("Reference panel with the factor 100", "L2_l2v_r_scale100"),
                         srow("\\quad unit of the scaled return only", "L2_l2v_r_constant_only"), srow("\\quad removal of the floor only", "L2_l2v_r_floor_only")])
if r1(29)["rank_correlation_min"] < 0.999999 or r1(29)["sample_differ"] != N or r1(24)["sample_differ"] != N or r1(21)["rank_correlation_median"] < 0.999999: stop("VIX beta, Bond skewness or Profitability change is not as described")
r21, r26, r24, cu, fl, asc, ab = run("L1_a_row21"), run("L1_a_row26"), run("L1_a_row24"), run("L2_l2v_r_constant_only"), run("L2_l2v_r_floor_only"), run("L2_l2v_a_scale"), run("L1_a_allbut21and26")
if not (val(r26, "tangency_gross_sharpe") < ref["tangency_gross_sharpe"] and val(r26, "tangency_net_sharpe") < ref["tangency_net_sharpe"]): stop("Spread-to-D2D does not lower both tangency ratios")
if abs(val(cu, "spread_gross_sharpe") - ref["spread_gross_sharpe"]) > 0.0005 or abs(val(cu, "tangency_gross_sharpe") - ref["tangency_gross_sharpe"]) > 0.0005: stop("the unit alone changes a gross ratio")
if not 0.18 < 66469 / refobs < 0.22: stop("the lost observations are not about a fifth")
if r21["observations"]["substituted"] != refobs - 66469 + 892: stop("observations of the Profitability change run")
others = max(abs(val(run(f"L1_a_row{r}"), k) - ref[k]) for r in (7, 10, 12, 13, 17, 22, 24) for k in SK)
# ---- feedback step, later months, extraction
fb = [L(f) for f in glob.glob(str(ROOT / "results/stage2/feedback_step_20261116/frozen2_a/row*/run1/feedback.json"))]; fbo = collections.Counter(x["outcome"] for x in fb)
fbok = sorted(x["row"] for x in fb if x["outcome"].startswith("reproduces"))
if fbok != [7, 12, 24, 29]: stop("the programs that recover after feedback are not Nos. 7, 12, 24 and 29")
cut = L(B / "reference_cut/summary.json")["cut_against_stored_run"]; tr = L(ROOT / "results/stage2/truncation_frozen2_20261116/2020-09-30/summary.json")
for r in ("04", "11", "23"):
    k = L(B / f"lookahead_kind/row{r}.json")
    if k["values"]["differ_up_to_cut"] != 0 or k["order"]["differ_up_to_cut"] <= 0: stop(f"row {r}: the two-variant test is not as described")
if cut["numbers_that_differ"] != 0 or len(tr["differ"]) != 4 or sorted(x[1] for x in tr["differ"]) != [4, 11, 17, 23]: stop("the checks of later months are not as described")
runs1 = S1["runs"]; form = [r["with_formula"] for r in runs1.values()]; nch = collections.Counter(r["characteristics"] for r in runs1.values()); oos = S1["differing"]["evaluation_specification.oos_start_date"]
EX = SX["extraction_family"]; FREE = ("scale", "transformation", "encoding_notes", "evidence_snippet")
nf_same = EX["identical_in_all_runs"] - sum(EX["by_field"][f][0] for f in FREE); nf_all = EX["fields"] - sum(EX["by_field"][f][1] for f in FREE)
if sorted(oos.values()) != [1, 1, 7] or len(S1["differing"]["data_specification.date_range_start"]) != 2 or nch != {30: 7, 29: 2} or sum(n == 9 for n in S1["no_formula_count_by_characteristic"].values()) != 8 \
   or S1["consensus"]["provenance_counts"]["overrides"] != 0 or len({r["with_lookback"] for r in runs1.values()}) != 1: stop("a statement of the extraction section does not hold")
for k, v in {"estimation_specification.n_factors_K": 5, "estimation_specification.estimation_window": "expanding", "estimation_specification.min_training_periods": 36, "return_construction_specification.scaling_floor": 0.25,
             "portfolio_construction_specification.formation_type": "quintile_spread", "evaluation_specification.transaction_cost_bps": 19.0}.items():
    if S1["same_values"].get(k) != v: stop(f"extraction: {k} is not {v} in all nine runs")
PRB = L(B / "probe_recognition.json"); OWN = [k for k in PRB if k.startswith("system_")]
if len(OWN) != 6 or any(PRB[k]["asked"] != 5 for k in PRB) or PRB["control_invented"]["answer_cannot_identify"] != 5 or PRB["control_other_real_paper"]["answer_kelly_pruitt_su"] != 5 \
   or sum(PRB[k]["mentions_kelly_palhares_pruitt_anywhere"] for k in OWN) != 30: stop("the recognition probe is not as described")
shares = sorted(g["sample_differ"] / N for g in RK.values() if g["sample_differ"]); below = [x for x in shares if x <= 0.001]; above = [x for x in shares if x > 0.001]
if not below or not above: stop("no level A submission on one side of the threshold")
r4 = [g for g in groups["4"] if g["sample_differ"] / N > 0.9]; r22 = min(groups["22"], key=lambda g: g["rank_correlation_median"])
if len(r4) != 1 or len(r4[0]["rounds"]) != 1 or len(r22["rounds"]) != 1 or r22["sample_differ"] / N < 0.9: stop("Book-to-price or Rating: the round outside the three kinds is not as described")
def attempts(x, n):
    c = collections.Counter()
    for f in glob.glob(str(ROOT / f"results/stage2/substitution/oracle_1_L1_{x}_all_r*_2026*/summary.json")):
        for v in L(f)["l1_selection"]["rows"].values():
            m = re.match(r"attempt (\d+):", v)
            if not m: stop(f"a characteristic of a performance run has no program output: {v}")
            c[int(m.group(1)) > 0] += 1
    if c[True] + c[False] != n: stop(f"level {x}: {c[True] + c[False]} characteristic programs in the performance runs, expected {n}")
    return c[True]
CONS = L(ROOT / "results/stage1/consensus_spec_v37_measurement.json")
if CONS["evaluation_specification"]["oos_start_date"] is not None or len(S1["differing"]["return_construction_specification.scaling_method"]) != 3 \
   or "estimation_specification.factor_mean_spec" not in S1["null_in_all_nine"]: stop("a statement of the extraction section on the consensus does not hold")
attr = [k for k in EX["by_field"] if k != "(strategy field)"]
if EX["by_field"]["(strategy field)"][1] + 30 * len(attr) != EX["fields"] or any(EX["by_field"][k][1] != 30 for k in attr): stop("the values compared across the runs are not as described")
ci21 = SH["runs"]["L1_a_row21"]["spread_gross_sharpe"]["ci95"]
if not (ci21[0] < 0 < ci21[1]): stop("the interval for Profitability change does not include zero")
tg, tn = by["L1 A"]["tangency_gross_sharpe"]["interval_excludes_zero"], by["L1 A"]["tangency_net_sharpe"]["interval_excludes_zero"]
import subprocess
kpp = subprocess.run(["pdftotext", "-layout", str(ROOT / "papers/kpp_combined.pdf"), "-"], capture_output=True, text=True).stdout
if "36 months, with a minimum of 24 months" not in re.sub(r"\s+", " ", kpp): stop("the paper's minimum of 24 months for Value-at-risk is not in papers/kpp_combined.pdf")
PROV = L(ROOT / "results/stage1/consensus_spec_v37_measurement_provenance.json")
if len(PROV["votes"]) != S1["consensus"]["votes"] or any(v["margin"].split("/")[0] == v["margin"].split("/")[1] for v in PROV["votes"]): stop("the record of the vote is not as described")
dd = [g for g in groups["23"] if g["sample_differ"] / N < 0.5]
if sorted(r for g in dd for r in g["rounds"]) != [1, 5, 7]: stop("Distance-to-default: the rounds with the default point of the reference are not the rounds with a small difference")
r9 = [g for g in groups["9"] if g["sample_differ"] / N > 0.001]
if len(r9) != 1 or len(r9[0]["rounds"]) != 1: stop("Equity market cap. is not as described")
CHS = L(ROOT / "data/_build/l5_rounds_20261118/summary.json")["chains"]; BAND = L(ROOT / "data/stage2_levels/oracle_1/L5_band.json")["band"]
CK = ("oos_r2", "spread_gross_sharpe", "spread_net_sharpe", "tangency_gross_sharpe", "tangency_net_sharpe", "spread_mean_turnover_raw")
if len(CHS) != 20 or any(abs(BAND[k]["oracle"] - ref[k]) > 1e-12 for k in KEYS): stop("the chains or the band are not those of the current reference")
cb = [c for c in CHS if c["level"] == "B"]; ca = [c for c in CHS if c["level"] == "A"]
b_ok = [c for c in cb if c["outcome"] == "equivalent"]; b_out = [c for c in cb if c["outcome"] == "ran_but_wrong"]; b_inc = [c for c in cb if c["outcome"] == "incomplete"]
outside = lambda c: sorted(k for k in CK if not (BAND[k]["low"] <= c["statistics"][k] <= BAND[k]["high"]))
tan = [c for c in b_out if outside(c) == ["tangency_gross_sharpe", "tangency_net_sharpe"]]; rest = [c for c in b_out if c not in tan]
exc = max(max(c["statistics"][k] - BAND[k]["high"], BAND[k]["low"] - c["statistics"][k]) for c in tan for k in outside(c))
if len(b_inc) != 1 or b_inc[0]["round"] != 8 or "L3 crashed" not in (b_inc[0]["stopped"] or "") or exc >= 1e-5 or len(rest) != 1 or rest[0]["round"] != 1 \
   or outside(rest[0]) != ["oos_r2", "tangency_gross_sharpe", "tangency_net_sharpe"] or any(outside(c) for c in b_ok) or len(ca) != 10 or any(c["outcome"] != "ran_but_wrong" or len(outside(c)) != 6 for c in ca) \
   or any(c["statistics"]["spread_net_sharpe"] >= 0 or c["statistics"]["tangency_net_sharpe"] >= 0 for c in ca) or any(c["month_by_month"] == "equivalent" for c in CHS) \
   or sorted(c["round"] for c in tan) != [2, 3, 7, 10]: stop("a statement on the end-to-end chains does not hold")
for c in tan:    # each program of these chains reproduces the reference, after error repair where the first submission produced no valid output
    if any(e["outcome_after_repair"] != "equivalent" and e["outcome"] != "equivalent" for e in d if lev(e) == "B" and e["run"] == c["round"] and str(e["task"]).startswith("L")) or SP["by_round"][f"B {c['round']}"]["reproduce_on_sample"] + sum(e["outcome"] == "crashed" and not str(e["task"]).startswith("L") for e in d if lev(e) == "B" and e["run"] == c["round"]) != 25: stop(f"round {c['round']}: a level B program of the chain does not reproduce the reference")
def chrow(label, cs):
    lo = [num(min(c["statistics"][k] for c in cs)) for k in CK]; hi = [num(max(c["statistics"][k] for c in cs)) for k in CK]
    if lo == hi: return f"    {label} & {len(cs)} & " + " & ".join(lo) + " \\\\"
    return f"    {label}, lowest & {len(cs)} & " + " & ".join(lo) + " \\\\\n" + f"    \\quad highest & & " + " & ".join(hi) + " \\\\"
ch_rows = "    Reference & & " + " & ".join(num(BAND[k]["oracle"]) for k in CK) + " \\\\\n" + "\n".join([chrow("Level B, within the band", b_ok), chrow("Level B, outside the band", b_out), chrow("Level A", ca)])
rngA = lambda k: f"{num(min(c['statistics'][k] for c in ca))} and {num(max(c['statistics'][k] for c in ca))}"
V = {"CH_ROWS": ch_rows, "CH_B_OK_WC": cap(words(len(b_ok))), "CH_B_OK_W": words(len(b_ok)), "CH_B_OUT_WC": cap(words(len(b_out))), "CH_B_TAN_W": words(len(tan)),
     "CH_B_DEV": up(max(abs(c["statistics"][k] - ref[k]) for c in b_ok + b_out for k in SK)), "CH_A_SN": rngA("spread_net_sharpe"), "CH_A_TN": rngA("tangency_net_sharpe"),
     "CH_A_SG": rngA("spread_gross_sharpe"), "CH_A_R2": rngA("oos_r2"),
     "X_EMPTY": EX["identical_in_all_runs"] - EX["identical_and_non_empty"], "N_PLUR": sum(v["margin"] == "4/9" for v in PROV["votes"]),
     "THR_T_LO": f"{math.ceil((100 - 100 * min(above)) * 100) / 100:.2f}", "THR_T_HI": f"{math.floor((100 - 100 * max(below)) * 100) / 100:.2f}",
     "R9_SHARE": f"{100 * r9[0]['sample_differ'] / N:.1f}", "DD_LO": f"{100 * min(g['sample_differ'] for g in dd) / N:.1f}", "DD_HI": f"{100 * max(g['sample_differ'] for g in dd) / N:.1f}",
     "THR_LO": f"{100 * max(below):.2f}", "THR_HI": f"{100 * min(above):.2f}", "PR_UNK": pr["unknown"], "R4_RANK": num(r4[0]["rank_correlation_median"]), "R22_RANK": num(r22["rank_correlation_median"]),
     "ATT_A1": attempts("a", 250), "ATT_B1": attempts("b", 225), "AS_TG": num(val(asc, "tangency_gross_sharpe")), "AS_TN": num(val(asc, "tangency_net_sharpe")),
     "R21_LO": num(ci21[0], 2), "R21_HI": num(ci21[1], 2), "SN_UP": words(by["L1 A"]["spread_net_sharpe"]["higher_than_reference"]),
     "T_TGTN": (f"in {words(tg)} rounds each for the gross and the net Sharpe ratio" if tg == tn else f"in {words(tg)} and {words(tn)} rounds for the gross and the net Sharpe ratio"),
     "F_NULL": len(S1["null_in_all_nine"]), "N_STRAT": EX["by_field"]["(strategy field)"][1], "N_ATTR": len(attr), "C_UNCITED_W": words(S1["consensus"]["provenance_counts"]["unanimous_uncited"]),
     "OOS_MAJ_WC": cap(words(max(oos.values()))), "PRB_N": sum(PRB[k]["asked"] for k in OWN), "PRB_KPP": sum(PRB[k]["answer_kelly_palhares_pruitt"] for k in OWN), "PRB_CMIN": f"{min(PRB[k]['mean_confidence'] for k in OWN):.0f}",
     "PRB_CMAX": f"{max(PRB[k]['mean_confidence'] for k in OWN):.0f}", "PRB_CCTRL": f"{PRB['control_other_real_paper']['mean_confidence']:.0f}",
     "A_SUM": sum(A28), "B_SUM": sum(B28), "A_MIN": min(A28), "A_MAX": max(A28), "B_MIN": min(B28), "B_MAX": max(B28), "GAP_MIN": min(B28[i] - A28[i] for i in range(10)), "GAP_MAX": max(B28[i] - A28[i] for i in range(10)),
     "ROW_A": " & ".join(map(str, A28)), "ROW_B": " & ".join(map(str, B28)), "A25": ST25["A"]["passes"], "B25": ST25["B"]["passes"],
     "A_RATE": pc(ST["A"]["rate"]), "A_LO": pc(ST["A"]["bootstrap_95"][0]), "A_HI": pc(ST["A"]["bootstrap_95"][1]), "B_RATE": pc(ST["B"]["rate"]), "B_LO": pc(ST["B"]["bootstrap_95"][0]), "B_HI": pc(ST["B"]["bootstrap_95"][1]),
     "D": pc(ST["B minus A"]["difference"]), "D_LO": pc(ST["B minus A"]["bootstrap_95"][0]), "D_HI": pc(ST["B minus A"]["bootstrap_95"][1]), "N_BH": ST["B minus A"]["tasks_B_higher"], "N_EQ_W": words(ST["B minus A"]["tasks_equal"]),
     "N_AH_W": words(ST["B minus A"]["tasks_A_higher"]), "AH_NAME": tex(names[ah[0]]), "SIGN_N": ST["B minus A"]["tasks_B_higher"] + ST["B minus A"]["tasks_A_higher"],
     "A_P5": pc(PS["A"]["pass@5"]), "B_P5": pc(PS["B"]["pass@5"]), "A_P10": pc(PS["A"]["pass@10"]), "B_P10": pc(PS["B"]["pass@10"]), "A_ALL5": pc(PS["A"]["pass^5"]), "B_ALL5": pc(PS["B"]["pass^5"]),
     "A_ALL10": pc(PS["A"]["pass^10"]), "B_ALL10": pc(PS["B"]["pass^10"]), "A_T0": PS["A"]["tasks_reproducing_in_none"], "B_T0": PS["B"]["tasks_reproducing_in_none"], "B_T10": PS["B"]["tasks_reproducing_in_all_ten"],
     "STOP_A": stop_n["A"], "STOP_B": stop_n["B"], "STOP_ALL_WC": cap(words(stop_n["A"] + stop_n["B"])), "FIX_A_W": words(fixed["A"]), "FIX_B": fixed["B"], "A_REP": PS["A"]["after_error_repair"], "B_REP": PS["B"]["after_error_repair"],
     "B_DIFF_WC": cap(words(b_diff)), "B_DIFF_W": words(b_diff), "DB2": up(dmax([PB["L2"][1]])), "DB_ALL": up(dmax([s for lv in PB for s in PB[lv].values()])),
     "POINTS": T["open_points"], "P_NEVER": pk["never the level B rule"], "P_ALWAYS": pk["level B rule in every round"], "P_SOME": pk["level B rule in some rounds"], "P_UNDET": pk["not determinable in part"],
     "PR_MATCH": f"{pr['match']:,}", "PR_DIFF": f"{pr['differ']:,}", "INCONS": T["pairs_differing_in_rounds_that_reproduce"], "ROWS2": rows2,
     "N_SAME_WC": cap(words(len(same))), "N_SAME_W": words(len(same)), "A_T0_WC": cap(words(PS["A"]["tasks_reproducing_in_none"])), "SAME_NAMES": listing(tex(names[t]) for t in same), "MOST_W": words(most), "SMALL": f"{small:.1f}", "BIG0": f"{big[0]:.1f}", "BIG1": f"{big[1]:.1f}",
     "SAID_M": so["said | match"], "SAID_T": f"{so['said | match'] + so['said | differ']:,}", "SAID_P": f"{100 * so['said | match'] / (so['said | match'] + so['said | differ']):.0f}",
     "NOT_M": so["not said | match"], "NOT_T": f"{so['not said | match'] + so['not said | differ']:,}", "NOT_P": f"{100 * so['not said | match'] / (so['not said | match'] + so['not said | differ']):.0f}",
     "REFROW": " & ".join(num(ref[k]) for k in KEYS), "PROWS": prows, "D3": up(dmax(PA["L3"].values())), "D4": up(dmax(PA["L4"].values()), 2),
     "U_SN": num(val(cu, "spread_net_sharpe"), 2), "U_TN": num(val(cu, "tangency_net_sharpe"), 2), "F_SG": num(val(fl, "spread_gross_sharpe")), "F_TG": num(val(fl, "tangency_gross_sharpe")),
     "AS_SG": num(val(asc, "spread_gross_sharpe")), "AS_SN": num(val(asc, "spread_net_sharpe")), "R2_MIN": num(PF["L1 A"]["oos_r2"]["min"]), "R2_MAX": num(PF["L1 A"]["oos_r2"]["max"]), "R2_REF": num(ref["oos_r2"]),
     "MINOBS": f"{PF['L1 A']['observations']['min']:,}", "MAXOBS": f"{PF['L1 A']['observations']['max']:,}", "REFOBS": f"{refobs:,}", "REF_SG": num(ref["spread_gross_sharpe"]), "R21_SG": num(val(r21, "spread_gross_sharpe")),
     "R26_RANK": num(r1(26)["rank_correlation_median"]), "OTHERS_MAX": up(others, 2), "AB_SG": num(val(ab, "spread_gross_sharpe")), "AB_TG": num(val(ab, "tangency_gross_sharpe")),
     "SROWS": srows, "SROWS_ALL": srows_all, "SROWS_PANEL": srows_panel, "R24_RANK": num(r1(24)["rank_correlation_median"], 4), "R24_MAX": up(max(abs(val(r24, k) - ref[k]) for k in SK)), "R21_MATCH": f"{100 * (1 - r1(21)['sample_differ'] / N):.1f}",
     "T_SG": words(by["L1 A"]["spread_gross_sharpe"]["interval_excludes_zero"]), "T_SN": words(by["L1 A"]["spread_net_sharpe"]["interval_excludes_zero"]), "T_TG": words(by["L1 A"]["tangency_gross_sharpe"]["interval_excludes_zero"]),
     "T_TN": words(by["L1 A"]["tangency_net_sharpe"]["interval_excludes_zero"]),
     "FB_N": len(fb), "FB_OK_W": words(fbo["reproduces the reference after feedback"]), "FB_OKNAMES": listing(tex(names[str(r)]) for r in fbok), "FB_CLOSER_W": words(fbo["closer"]), "FB_NOT_W": words(fbo["not closer"]),
     "CUT_N": cut["numbers_in_both"], "TR_N": tr["programs"], "TR_SAME": len(tr["no_difference"]), "TR_DIFF_W": words(len(tr["differ"])),
     "REF_R2PC": pc(ref["oos_r2"]), "REF_SG2": num(ref["spread_gross_sharpe"], 2), "REF_SN2": num(ref["spread_net_sharpe"], 2), "REF_TG2": num(ref["tangency_gross_sharpe"], 2), "REF_TN2": num(ref["tangency_net_sharpe"], 2),
     "F_MIN": min(form), "F_MAX": max(form), "N30": nch[30], "N30_WC": cap(words(nch[30])), "N29_W": words(nch[29]), "LOOK": runs1["v37"]["with_lookback"], "NOFORM": 8, "NOFORM_W": "eight",
     "X_SAME": EX["identical_in_all_runs"], "X_ALL": EX["fields"], "X_SHARE": pc(EX["share"]), "X_SAME_NF": nf_same, "X_ALL_NF": nf_all, "X_SHARE_NF": pc(nf_same / nf_all), "OOS_MAJ_W": words(max(oos.values())),
     "C_CH": S1["consensus"]["characteristics"], "C_FORM": S1["consensus"]["with_formula"], "C_VOTES": S1["consensus"]["votes"]}
def fill(name):
    t = (TPL / f"{name}.in").read_text()
    for k, v in V.items(): t = t.replace(f"<<{k}>>", str(v))
    if "<<" in t: stop(f"{name}: unfilled placeholder " + t[t.index("<<"):t.index("<<") + 30])
    if "—" in t or "–" in t or "--" in t.replace("$-$", ""): stop(f"{name}: a dash in the text")
    low = re.sub(r"(?m)^%.*$", "", t).lower()
    for w in ("stage one", "stage two", "stage 1", "stage 2", " we ", " our ", " i ", "interim report"):
        if w in low and not (w == " i " and "``i'm" in low): stop(f"{name}: the text contains '{w.strip()}'")
    (DIS / name).write_text(t); print("written", DIS / name)
for name in ("sec_results_extraction.tex", "sec_results_codegen.tex", "ch5_results.tex", "preview_ch5_results.tex", "refs_results.bib"): fill(name)
