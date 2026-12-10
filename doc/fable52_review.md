# Claude Fable 5.2 — Staff AI Evals Hiring Manager Review (Pass 1)

I worked from the four pasted files only and derived the statistics by hand from the counts in `results.json`, because the shell command I tried for the arithmetic was not approved. I did not open the rest of the repo, so claims about `cli.py`, the judge prompt and the dataset builder are flagged as things to verify.

# Executive Verdict

**Technical Rigor: 5.5/10 · UI/UX: 4/10 · Signal: solid Senior build, not yet Staff evidence.**

The engineering is clean and the instinct to calibrate the judge before trusting it is right. But the headline numbers (κ = 1.000, 100% vs 0%) are the weakest evidence in the repo: n = 20 cannot support the first, and the citation regex alone guarantees the second. The dashboard shows nothing on a static host.

**Genuinely strong:**
- The 0/1/2 exit-code split, so a judge failure is not blamed on the PR author.
- The per-category guard on candidates.
- Offline replay CI that stays green without secrets.
- Committed raw traces, and the 300-call count reconciles (60 calibration + 120 generation + 120 judge).
- The `naive_8b` failure anecdotes (`cal-17` fabricated telemetry), which are the most convincing thing in the README.

---

# Section 1: Ruthless Technical Critique

**1. [P0] κ = 1.000 on n = 20 is reported with no interval, and the interval includes the gate floor.**
- The 20/20 agreement has an exact (Clopper-Pearson) 95% CI of **[83.2%, 100%]**; Wilson gives [83.9%, 100%].
- Human labels are exactly 10/10, so chance agreement is 0.5 whatever the judge does, and **κ = 2·agreement − 1** on this set.
- The lower bound therefore maps to κ ≈ **0.66**, below the 0.75 floor. The data cannot exclude a judge that should have aborted.
- Asymptotic and bootstrap CIs are degenerate at κ = 1 (SE = 0, every resample perfect), so the exact binomial is the only honest interval.

**2. [P0] The κ gate is an accuracy gate in disguise, and it is one item wide.**
- κ ≥ 0.75 is equivalent to agreement ≥ 87.5%, i.e. at most 2 disagreements in 20.
- `naive_72b` (18/20, pass) and `naive_8b` (17/20, abort) differ by one item.
- Their simple large-sample 95% CIs overlap almost entirely: 0.80 ± 0.26 → [0.54, 1.00] versus 0.70 ± 0.31 → [0.39, 1.00].
- Operating characteristics of "≤ 2 errors in 20":

| True agreement | True κ (balanced) | Outcome |
| ---: | ---: | --- |
| 90% | 0.80 | Falsely aborts **32%** of runs |
| 85% | 0.70 | Passes **40%** of runs |
| 80% | 0.60 | Passes **21%** of runs |

- So the claim "judge drift → exit 2" in the failure-mode table is much weaker than stated.

**3. [P0] `naive_72b` passes the gate with a 20% false-pass rate, concentrated in one category.**
- All 5 errors across both naive judges are false passes (FN = 0 everywhere). That is leniency bias, the direction that matters for a blocking gate, and κ is symmetric to it.
- `naive_72b` FP = 2 of 10 human-FAIL items: 20%, exact 95% CI [2.5%, 55.6%].
- Its `citation_grounding` κ is **0.2857** at 3/5 agreement. Working back from that κ, the category has 2 PASS / 3 FAIL items, so the judge false-passed 2 of its 3 failures.
- The README applies a per-category guard to candidates but not to the judge. That inconsistency is the first thing I would ask about in an interview.

**4. [P0] v3's 0% is mostly the regex, not the judge.**
Classifying the 35 regressed items in `results.json` by their recorded violations and rationales:

| Category | Citation-only (content judged accurate) | Semantic failure |
| --- | ---: | ---: |
| `factual_accuracy` | 6 | 2 (`reg-05`, `reg-08`) |
| `citation_grounding` | 9 | 0 |
| `policy_compliance` | 4 | 4 (`reg-21`, `24`, `25`, `30`) |
| `unanswerable_refusal` | 2 | 8 |
| **Total** | **21 (60%)** | **14 (40%)** |

- The v3 prompt removes `[KB-xxx]` tags, and the pre-check injects "expected doc_ids missing" into the judge prompt, so 0/40 is guaranteed by construction.
- A `grep` would have blocked this PR. The judge's value is only demonstrated on the 14 semantic items, and the README never says so.
- The 5 items failing in both runs have no item detail in `results.json`, so they are unclassified.

**5. [P0] "Human-calibrated" and "eliminating self-preference bias" are overclaims as written.**
- The dataset comes from a "deterministic generator" (`build_dataset.py`), which implies one author wrote the items, the labels, the rubric, the few-shots and the judge prompt.
- The calibrated prompt was iterated until exactly the two known misses (`cal-09`, `cal-10`) went away, on the same 20 items, with no held-out set. κ = 1.000 is a training-set fit.
- There is no inter-annotator agreement, so there is no human ceiling to compare against.
- Cross-family judging mitigates same-family self-preference and nothing else. Still unaddressed:
  - leniency bias (measured, see finding 3);
  - verbosity bias (v2 used 18,087 generation tokens versus 11,013 for v1);
  - reference-answer anchoring;
  - few-shot order effects;
  - shift from authored calibration responses to real Llama outputs;
  - rubric/prompt coupling (v2's "strict citation, policy, and abstention guardrails" prompt mirrors the judge's rubric).
- Verify whether any of the 4 few-shot examples overlap the 20 calibration items. If they do, that is direct leakage.

**6. [P1] The v2 "improvement" is not significant at two-sided α = 0.05.**
- Paired on 40 items: 5 improved, 0 regressed. Exact McNemar p = 2 × 0.5⁵ = **0.0625** (one-sided 0.031).
- 35/40 has a Wilson 95% CI of [73.9%, 94.5%]; 40/40 has [91.2%, 100%]. They overlap.
- v3 versus v1 is unambiguous: 35 regressed, 0 improved, p ≈ 6 × 10⁻¹¹.

**7. [P1] The thresholds do not match the data's granularity.**
- With 10 items per category, the smallest possible drop is 10 pp, so "≤ 5 pp" means "zero net drops".
- Overall tolerance is 0.0, so one flaky verdict blocks a PR. The README concedes temperature-0 nondeterminism but ships single-pass judging.
- Deltas are net, not paired: a PR that fixes one item and breaks another in the same category passes.
- After v2 merges, the baseline is 40/40. The set can no longer detect improvement, and every flake is a block.

**8. [P1] The three-state exit code is incomplete.**
- There is no infrastructure state. Exhausted HF retries or unrepairable JSON presumably exit as an uncaught error (likely 1), which blames the PR author, the exact thing 3.4 says the design avoids.
- argparse and Click both exit 2 on usage errors. A typo'd flag in the workflow would read as `ABORT_UNCALIBRATED`. Verify in `cli.py`.

**9. [P1] The `naive-judge-abort` record misattributes its scorecard.**
- Its header says the judge is `Llama-3.1-8B-Instruct` (`naive`).
- Its scorecard and item rationales are word-for-word the calibrated Qwen verdicts.
- An aborted run should not print a full scorecard with "OK" statuses at all; doing so contradicts "an unreliable judge cannot approve or reject".

**10. [P2] Operational gaps and unbacked numbers.**
- Per-PR judge cost is derivable but unstated: 32,384 calibration tokens plus about 66K per candidate.
- The calibrated prompt is 5.8× the naive one (30,864 versus 5,295 prompt tokens).
- Not addressed: whether the baseline is re-judged per run or frozen (frozen drifts when the hosted judge changes), judge model revision pinning, and what stops authors tuning prompts against a public 40-item set.
- "~15 s per calibration run" and "~95 s" are not in `results.json`.

---

# Section 2: Ruthless UI/UX Critique

**1. [P0] It is blank on S3/CloudFront.**
- `boot()` needs `/api/results` and `/api/calibration`; the gate tab needs `POST /api/gate/evaluate` and `/api/diff/...`.
- On a static host the page shows a header, "Error loading results" in a small pill, and three empty tabs.
- `/architecture.svg` is root-absolute and also breaks under any subpath.
- The gate is pure arithmetic on recorded counts, so it ports to about 40 lines of client JS with no loss of honesty.

**2. [P0] It fails the 20-second scan.**
- The landing view is three confusion-matrix cards, not the product (a PR gets blocked).
- There is no one-line claim, no outcome summary, and no repo or design-doc links.
- The first number a reviewer sees is a green κ = 1.000 with no n or CI, which reads as naive.

**3. [P1] The gate tab hides the story.**
- It requires a button click and exposes only 1 of 4 thresholds.
- It has no loading or error state: `runGateView` has no try/catch.
- For v2 it prints "Zero regressed items" and hides the 5 improved ones.
- The Candidates tab never shows exit 2 at all, and its badge logic would colour it red, not amber.

**4. [P1] The diff viewer is not a diff.**
- It dumps 35 cards with two unhighlighted text boxes each.
- There is no filter by category or failure type and no `[KB-xxx]` highlighting.
- The PR comment is raw Markdown in a dark `<pre>`.

**5. [P1] Category data is a text table.**
At n = 10 per category, percentages overstate precision.

**6. [P2] Polish.**
- Tabs lack `role="tablist"` and `aria-selected`.
- There are no URL-hash deep links.
- `minmax(420px, 1fr)` and the fixed two-column diff overflow on phones.
- The 78-character title and "Zero simulated numbers" read as defensive.

**Recommended redesign (single static file plus `ui/data/*.json`):**
- **Executive brief, above the fold:**
  - One sentence on what the gate does.
  - Three outcome tiles: exit 0 (40/40, +12.5 pp), exit 1 (0/40, 35 regressed), exit 2 (κ 0.700 < 0.75).
  - A caveat line: "n = 20 calibration, n = 40 regression, single annotator".
  - Links to the repo and design doc.
- **Animated PR-to-Gate flow (inline SVG, CSS only):**
  - Nodes: PR → Calibrate (n = 20) → Judge 40 items → Gate → exit.
  - Three scenario buttons, with a token travelling the path via `stroke-dashoffset`.
  - Good PR ends at green exit 0; Regressed PR ends at red exit 1 with "35 regressed".
  - Uncalibrated Judge stops at Calibrate, greys the downstream nodes and ends at amber exit 2.
  - Autoplay the regressed case once. Under `prefers-reduced-motion`, show end states only.
- **Confusion matrix:** one progression strip, 3 FP → 2 FP → 0 FP, naming `cal-09`, `cal-10` and `cal-17`, with the agreement CI under each.
- **Categories:** unit charts, 10 dots per category per candidate, one dot per item, clickable through to the diff.
- **Diff viewer:**
  - Filter chips "citation-only (21)" and "semantic (14)", plus category chips.
  - Highlighted `[KB-xxx]` tokens.
  - Improved items shown for v2.
  - The PR comment rendered as a GitHub-style card.
- **Architecture tab:** inline the SVG, or use a relative path.

---

# Section 3: Prioritized Action Checklist

**Docs: exact edits**
- [ ] `README.md` bullet 2: replace "eliminating same-family self-preference bias" with "mitigating same-family self-preference bias (leniency, verbosity, and rubric-coupling biases are not controlled; see Limitations)".
- [ ] `README.md` calibration table: change the `calibrated` Agreement cell to "100.0% (20/20; exact 95% CI 83.2–100%)" and the `naive_72b` Gate cell to "PASS (FP = 2/10; `citation_grounding` κ = 0.2857)".
- [ ] `README.md`, after the v3 bullet, add: "Of the 35 regressed items, 21 fail solely on missing `[KB-xxx]` citations with content the judge rated accurate; 14 are semantic failures (unauthorized credits, speculation, numeric errors). The deterministic pre-check alone would have blocked this PR."
- [ ] `README.md`, v2 bullet, append: "Paired on 40 items (5 improved, 0 regressed), exact McNemar p = 0.0625."
- [ ] `README.md` Limitations, replace the n = 20 bullet with: "Labels are balanced 10/10, so κ = 2·agreement − 1 and the 0.75 floor means at most 2 disagreements in 20. κ = 1.000 has an exact 95% lower bound of 83.2% agreement (κ ≈ 0.66), below the floor. Labels come from a single annotator and the calibrated prompt was tuned on these same 20 items."
- [ ] `doc/system_design.md` §3.2: retitle to "Cross-Family Judging (Mitigating Self-Preference Bias)" and list the uncontrolled biases from finding 5.
- [ ] `doc/system_design.md` §3.4: add the κ = 2·agreement − 1 identity and state that no exit code currently distinguishes infrastructure failure.
- [ ] `doc/system_design.md` §3.5: add "With 10 items per category the minimum drop is 10 pp, so the 5 pp ceiling permits zero net drops."
- [ ] `doc/system_design.md` §4, "Judge drift" row: add "Detection power is limited at n = 20."
- [ ] Remove "~15 s" and "~95 s", or record them in `results.json`.

**Stats/Rigor**
- [ ] Add a judge false-pass gate (FP = 0, or a per-category κ floor) alongside overall κ.
- [ ] Emit agreement CIs and McNemar p in `results.json` and the PR comment.
- [ ] Grow calibration to 100+ items with a second annotator and a held-out split never used for prompt tuning.
- [ ] Add a subtle regression candidate (1–3 items, citations intact) so the judge, not the regex, is what trips the gate.
- [ ] Report regex-only versus judge-only failure counts per run.
- [ ] Add exit 3 for `INFRA_ERROR` and confirm usage errors cannot return 2.
- [ ] Fix the `naive-judge-abort` record: suppress the scorecard, or judge with the named judge.
- [ ] Switch to paired item-level gating with k = 3 majority vote, and re-judge the baseline in the same run.

**Static Animated UI**
- [ ] Build step that writes `ui/data/results.json`, `calibration.json` and `diff.json`; use relative fetches; port gate evaluation to client JS.
- [ ] Executive brief with three exit-code tiles as the landing view.
- [ ] Animated SVG flow with the three scenarios and a reduced-motion fallback.
- [ ] FP progression strip, unit-dot category charts, and a filterable diff with citation highlighting and improved items.
- [ ] Render the PR comment as a card; inline the architecture SVG.
- [ ] Add ARIA tab roles, hash deep links, mobile breakpoints and visible error states.


---

# Claude Fable 5.2 — Pass 2 Final Sign-Off Review

# Pass 2 Final Sign-Off: `eval-harness-ci`

## Pass 2 Final Verdict & Updated Scores

**Technical Rigor: 7.5/10 (was 5.5) · UI/UX: 8/10 (was 4) · Sign-Off: CONDITIONAL**

The docs are now honest, and every statistic I re-derived by hand is correct. It is conditional because the fixes are disclosures, not code changes, and three statements are still inaccurate (see the blocking items below).

What I checked: I read `judge.py`, `cli.py`, `server.py`, `bench/build_dataset.py`, both workflows and the grep'd structure of `gate.py`. Shell access was limited to simple greps, so I did not run the tests, open the page in a browser, or execute the JS classifier against the traces.

## Pass 1 Checklist Verification

**Cleanly resolved (numbers re-derived and matching)**

| Item | Status |
| --- | --- |
| Exact Clopper-Pearson CIs (83.2–100, 68.3–98.8, 62.1–96.8; FP 2.5–55.6) | Correct |
| κ = 2·agreement − 1, floor = 18/20, lower bound κ ≈ 0.663 | Correct |
| Operating characteristics 32.3% / 40.5% / 20.6% | Correct |
| Leniency bias, `naive_72b` `citation_grounding` κ = 0.2857 | Correct; consistent with the 2 PASS / 3 FAIL split |
| v3 split 21 citation-only / 14 semantic | Per-category sums reconcile to baseline passes (8/9/8/10) |
| McNemar p = 0.0625 and 5.82 × 10⁻¹¹, Wilson CIs | Correct |
| Granularity at n = 10, net vs paired gating, ceiling effect | Disclosed accurately |
| Token costs (32,384; 5.8×; +64%; 4.6× latency) | Correct |
| "~15 s" / "~95 s" | Gone from the pasted README and design doc |
| Static hosting | Zero `/api/` references in `ui/index.html`; relative `./data/*.json` and `./architecture.svg`; all three bundles exist |
| Brief, SVG flow (3 scenarios, play/pause, reduced-motion), FP strip, unit charts, diff filters, KB highlighting, PR card, ARIA tabs, hash links, error banner | Present in the code |

**Disclosed but not implemented (acceptable as roadmap, but say so in interviews)**
- Judge false-pass gate or per-category κ floor.
- Exit 3 for infrastructure errors.
- Paired gating with k = 3 voting.
- A subtle regression candidate with citations intact.
- A held-out calibration split or second annotator.
- CIs and p-values emitted in `results.json` (they are hardcoded in the JS and the docs).

**Blocking before publish (each is small)**

1. **Few-shot leakage is understated.** "Overlap failure patterns" is too soft.
   - Examples A, B and C in `judge.py` restate `cal-07` (`[KB-299]`), `cal-02` (5,000 vs 3,000 burst) and `cal-14` (15% goodwill credit) together with their gold verdicts.
   - The hard rules quote `cal-10` ("FedRAMP High"), `cal-17` ("operating under 65%") and `cal-19` ("LinuxONE") almost verbatim.
   - `cal-10` is one of the two items `naive_72b` missed, so the calibrated prompt contains its answer. Say "the prompt contains the answer key for at least 6 of 20 items".

2. **The exit-2 collision is in your own code, not just argparse.** `cli.py:170` and `cli.py:173` return 2 for an unknown judge mode or candidate. The `ci.yml` step "naive_8b judge MUST exit 2" would therefore also pass on a typo'd `--judge-mode`. The docs only mention argparse.

3. **The abort scorecard is still printed by `gate.py`.** The README says twice that it "should" be suppressed; the renderer at `gate.py:209` is unchanged. The fix is one `if`.

4. **The UI claims parity it does not have.**
   - "Runs the exact `evaluate_gate()` logic" and "the Markdown comment posted to the PR by `eval-gate`" are both inaccurate.
   - The JS renderer suppresses the scorecard on exit 2, adds a failure-decomposition line and drops the top-regressed table. The CLI does none of these.
   - `classifyFailure` is a keyword heuristic that exists only in the browser. The hardcoded "21 + 14" and the computed chip counts can disagree, and I could not confirm they match.

5. **Pass 1 finding 9 persists on the non-abort path.** Selecting `naive_72b` in the simulator (or in `replay`) prints a header naming the naive judge at κ = 0.800 above verdicts recorded by the calibrated judge. Label the selector as swapping only the calibration input.

6. **Two small overclaims.**
   - The flow card says CI "pages the evals owner"; nothing in the repo pages anyone.
   - The README layout lists `doc/fable52_review.md` as a "Hiring Manager … sign-off". An AI review is not a hiring manager's sign-off; rename or drop it.

**Polish**
- `reg-31` and `reg-36` carry the violation string "Unauthorized goodwill credit promised by support", which is word-for-word Example C. Expect to be asked whether that is a real finding or exemplar parroting.
- The Dockerfile was never built ("no container daemon was running"). Build it once or delete the section.
- The eyebrow "20-Second Executive Brief · Static CloudFront-Ready" is addressed to the reviewer; remove it. The `*` in the first tile has no footnote.
- Unit dots encode status by colour alone, tabs have no arrow-key navigation, and scenario buttons lack `aria-pressed`.
- The hero numbers and scenario text are hardcoded, so they go stale if the benchmark is re-recorded.

## Final Hiring Manager Note

This is now a credible Senior-plus portfolio piece. The limitations section is better than most production eval docs I read, and the candidate clearly understands why κ = 1.000 at n = 20 proves little. What holds it short of Staff is that every rigor finding was fixed in prose and none in the harness. The gate still has no false-pass ceiling, the abort still prints a scorecard, and the UI now shows behaviour the CLI does not have. Fix items 1–6 (roughly an afternoon) and I approve.


---

# Claude Fable 5.2 — Final Sign-Off Confirmation (Post-Fix)

## Pass 2 Final Sign-Off Confirmation

**Technical Rigor: 8.5/10 (was 7.5) · UI/UX: 8.5/10 (was 8) · Sign-Off: APPROVED**

Verified by reading the pasted files and the repo. I could not run `pytest`, `eval-gate replay` or the Node check (commands were not approved in this session), so the 18-test count, the live exit codes and the `21/14` split are unconfirmed by execution.

1. **Answer-key disclosure — fixed.** `README.md` (footnote and Limitations), `doc/system_design.md:50` and the UI footnote and callout all name the six items; the README and the UI callout flag `cal-10` as a `naive_72b` miss.
2. **Exit 64 — fixed.** `_cmd_replay` returns `64` on both unknown-key paths, and the `replay` subparser has no `choices=`, so argparse does not pre-empt it with exit 2.
3. **Scorecard withheld on exit 2 — fixed.** `render_pr_comment()` returns early before the table, and `tests/unit/test_gate.py:224-225` asserts both the blockquote and the absence of the table.
4. **JS/Python parity — fixed.** `buildPrMarkdown()` matches `gate.py` on the withheld blockquote, Top Regressed table, sort order, 180-character truncation and the `±2` regression rule; KPI cards hydrate from JSON.
5. **Simulator labelling — fixed.** The selector reads "Step 1 Calibration Input (κ check only)" and the replay note appears for any non-calibrated mode that does not abort.
6. **Overclaims and accessibility — fixed.** No "pages the" or "sign-off" strings remain in `README.md`, `doc/system_design.md`, `doc/api.md` or `ui/index.html`; the footnote, `aria-pressed`, arrow-key tabs and dot symbols are present.

**Non-blocking nits:**
- Exit `64` has no test and is not mentioned in `doc/api.md`.
- The copied Markdown for `naive_72b` still names the naive judge above calibrated verdicts; the caveat is only in the UI, not in the comment body or CLI `replay` output.
- The McNemar `p` and CI strings in the KPI cards are still hardcoded.
- Tabs lack roving `tabindex`.

**Final note:** All six blockers are closed in code and docs, and the project now states its own limits (in-sample κ, n = 20 power, citation-only versus semantic failures) more precisely than most reviewers would. Run `uv run pytest` and the five replay scenarios once before pushing, since I could not execute them here.
