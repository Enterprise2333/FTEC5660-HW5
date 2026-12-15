# FTEC5660 Homework 5

This analyst learns how a research desk interprets financial questions from its past answers. Each run starts with generic instructions. It uses the desk supplied on the command line and builds its instructions in memory.

## Reproduce the run

Clone the repository and enter its directory. Use Python 3.10 or later.

~~~sh
git clone https://github.com/Enterprise2333/FTEC5660-HW5.git
cd FTEC5660-HW5
python -m venv .venv
~~~

Activate the environment with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS or Linux. Set `DEEPSEEK_API_KEY` in the environment or in a local UTF-8 `.env` file. Obtain a key from the [DeepSeek platform](https://platform.deepseek.com/).

~~~sh
python -m pip install -r requirements.txt
python hw5.py --desk public_desk
~~~

The course runner overwrites [best_instructions.txt](best_instructions.txt), [history.csv](history.csv) and [results.csv](results.csv). Each live run uses API credit. The creative model samples at temperature 0.8, so repeated runs can learn different wording and take different numbers of rounds.

## Homework 5 solution

### The learning loop

~~~mermaid
flowchart TD
    A[Baseline on Check] --> B[Answer Learn and locate unique cells]
    B --> C[Split by question type into discovery and validation]
    C --> D[Creative model proposes competing symbolic formulas]
    D --> E[Check syntax and replay against both partitions]
    E --> F[Compile surviving rules and replay the serialized instructions]
    F --> G[Score changed instructions on Check]
    G --> H{Gain at least two points or reach 100?}
    H -->|Yes| I[Adopt candidate]
    H -->|No| J[Keep incumbent]
    J --> K{Continue?}
    I --> K
    K -->|Yes| B
    K -->|No| L[Run Test once]
~~~

The question grammar identifies row names and years. Each cell must have a unique matching row and year column. Repeated reports within a category count once. A category needs at least four usable reports. The last third rounded down, with a minimum of two, stays out of the discovery examples. The split stays fixed across rounds. The optimizer receives predictions and targets for discovery only, plus the incumbent rules. Prior selections can indirectly reflect earlier validation outcomes.

The creative model proposes up to four expressions per category. An arithmetic allowlist checks variables, constants and operators. The course calculator evaluates each expression on every eligible example using the course tolerance. One contradiction disqualifies a formula. The first surviving proposal is primary. Other supported formulas remain in the instructions. For expressions containing division and an internal absolute value, the verifier also tests an outer absolute value against the same labels. If supported formulas disagree beyond the scoring tolerance on a new input, the analyst reviews the alternatives against the wording. This is an inference with residual uncertainty. Multiple formulas can fit the same observations. Agreement does not establish uniqueness.

The program writes the validated expressions directly into JSON, reads them back and repeats the calculations. A failed replay blocks the candidate. At inference it evaluates a verified formula on unambiguous cells. Otherwise the analyst model reads the full report and returns a numeric expression for the calculator. Check scores decide acceptance. At least one learning round runs even on a perfect baseline when the budget permits. If both versions score 100%, both are rescored on Check with year columns reversed where the extracted values remain identical. Other tables keep their original layout. Selection uses the mean over the two passes and ties keep the incumbent. The loop then stops at 100% Check, two stalls at 90% or above, or its budget. With 80 Learn and 100 Check items, five rounds cost at most 1,205 model calls including a possible paired recheck.

### Public results

The initial Check score was 55/100 and the analyst answered 46/80 Learn questions correctly. The first candidate reached **100/100 on Check**. Optimization used 184 calls and 116,875 input and 35,272 output tokens. The complete run took about 0.8 minutes. **Test accuracy was 100/100**, compared with 55/100 for the [starter](experiments/starter.csv). The earlier optimizer also reached 100/100. This run demonstrates verification and lower observed call count, with no measurable public accuracy gain.

![Check accuracy](figures/verified_check.svg)

| Question type | Discovery | Held out | Accepted formula |
| --- | ---: | ---: | --- |
| Change | 14 | 6 | 100 × (b − a) / a |
| Growth | 10 | 5 | 100 × ((b / a)^(1/n) − 1) |
| Share | 10 | 5 | 100 × (b/d − a/c) |
| By how much | 8 | 3 | abs(b − a) |
| Average | 6 | 2 | (a + b) / 2 |
| Ratio | 6 | 2 | a / c |

All 54 discovery and 23 validation cases agreed with the selected rules. L022, L034 and L078 had footnote suffixes on the table labels and were excluded from inference. The model handled 3 Check and 6 Test questions without exact cell matches.

**A rejected inference in the [earlier run](experiments/prior_evidence.csv).** The fixed two-year growth formula matched all ten discovery cases. Held-out L068 asks about income tax provision rising from 152 in 2015 to 2,001 in 2019. The square root gives 262.8288%. Using four elapsed years gives 90.4807%, matching the desk. The validation step rejected the fixed exponent before Check.

Run `python -m unittest -v test_hw5` for offline tests. Run `python audit_hw5.py` with assertions enabled to regenerate the [case-level calculations](experiments/evidence.csv) from the public files and [history](history.csv). The audit also rescores saved Test answers. Test data never enters rule discovery.

| Test question type | Starter correct | Final correct |
| --- | ---: | ---: |
| Change | 0/25 | 25/25 |
| Growth | 0/20 | 20/20 |
| Share | 20/20 | 20/20 |
| By how much | 15/15 | 15/15 |
| Average | 10/10 | 10/10 |
| Ratio | 10/10 | 10/10 |

An [earlier run](experiments/first_history.csv) improved from 55% to 91% and then 100% on Check. Its first rewrite described the amount of a decrease as later minus earlier. The second explicitly reversed the subtraction for decreases. The [earlier test results](experiments/first_results.csv) also reached 100%. The two trajectories illustrate why the loop evaluates every rewrite.

### What the final instructions learned

The [complete learned instructions](best_instructions.txt) distinguish six readings. With earlier value a, later value b and n elapsed years, change is 100 × (b/a − 1), while growth is 100 × ((b/a)^(1/n) − 1). A share change subtracts the earlier percentage share from the later one, using the named denominator each year. An increase or decrease asked as “by how much” uses the magnitude in table units. Averages use the requested periods and ratios remain decimals. No premature rounding rule appears.

All six conventions agreed with public Test. Percentage change retains its sign. Applying it to a stated decrease in table units would reverse the intended magnitude. The rules leave zero denominators and non-real fractional powers unresolved. The calculator rejects invalid expressions, which can leave a question unanswered.

### Error analysis

There is no incorrect answer in the submitted Test run. A real failure on **T005** in the starter illustrates the distinction that mattered. Operating cash flow rose from 210,027 in 2017 to 339,096 in 2019. The starter's 61.4535 is the cumulative percentage increase. The desk requested annualized growth over two intervals. Evaluating `((339096 / 210027) ** (1 / 2) - 1) * 100` produces 27.0644 to four decimals, matching the reference. Correct arithmetic alone would have left this error intact.

### Validation after the fixes

The [latest transfer results](experiments/guarded_transfer.csv) reached 24/24 on each desk. All 96 predictions were reproduced from saved formulas. B through D used the original first pass of this experiment. A was rerun after adding the column-order check. Its baseline reached 17/18 and the candidate reached 18/18, so that run did not exercise the perfect-tie branch.

In the [earlier A trial](experiments/repeat_A_summary.csv) both versions scored 18/18 twice with unchanged column order. Learning ran and the incumbent won the tie. It answered 22/24 correctly. Counting both A runs gives 118/120 across five trials, including repeated questions. The revised tie procedure has offline regression coverage. A perfect tie can still preserve a weaker analyst.

The [direction test](experiments/direction_live.csv) reached 8/8. The four positive starts used arithmetic directly. All four negative starts triggered model review and matched the synthetic convention. Both nonconsecutive-year average probes also needed review and returned the expected values. The [growth probes](experiments/growth_stress.csv) passed 60/60. Run `python audit_transfer.py` for offline checks and add `--live` for metered fallback evaluation. These controlled examples do not estimate private accuracy.

### Earlier transfer validation of the staged optimizer

The [earlier run](experiments/verified_transfer.csv) scored 95/96 across the same four synthetic desks. The previous run scored 94/96. A single extra correct answer cannot establish that the optimizer improved. The only change in Test score came from Desk A, which skipped learning this time.

| Desk | Initial Check | Final Check | Test | Answers from verified formulas |
| --- | ---: | ---: | ---: | ---: |
| [A](experiments/verified_A.csv) | 18/18 | 18/18 | 23/24 | 0/24 |
| [B](experiments/verified_B.csv) | 5/18 | 18/18 | 24/24 | 24/24 |
| [C](experiments/verified_C.csv) | 12/18 | 18/18 | 24/24 | 24/24 |
| [D](experiments/verified_D.csv) | 9/18 | 18/18 | 24/24 | 24/24 |

A perfect baseline ended Desk A before discovery. For S33-0-1 the model returned 15, the difference between 206 and 191. The desk expected 7.8534% cumulative growth. A perfect small Check set can leave an inconsistent interpretation undetected.

The [earlier growth probes](experiments/prior_growth_stress.csv) passed 60/60 across the public desk and B through D, using one to five years, reversed columns and similar row names. Desk A had no learned formula. These probes assess arithmetic and extraction separately from learning.

The [direction probes](experiments/direction_stress.csv) exposed a limitation. Desk B learned abs(b − a) / a × 100. All four positive starting values passed and all four negative starts failed. For −100 to −80 the model rule gives −20% while the fixture convention abs(b/a − 1) × 100 gives 20%. All discovery and validation inputs were positive, so both expressions agreed there. These additional probes are excluded from the 96-question comparison.

### Earlier experiments with the original optimizer

Run `python run_experiments.py ablation` or `python run_experiments.py transfer` from the repository root. The transfer command now evaluates the staged optimizer. The historical numbers below predate this change. Both commands use metered calls and overwrite the corresponding summary in `experiments/`.

The [one-round ablation](experiments/ablation.csv) uses Learn and Check only. Each row starts from the same generic prompt and adds one component to the preceding configuration.

| Variant | Change | Initial Check | Candidate Check |
| --- | --- | ---: | ---: |
| V1 | Direct numeric answer and first 18 usable mistakes | 56% | 70% |
| V2 | Stratify mistakes by wording and table | 56% | 85% |
| V3 | Request a formula and evaluate it with calc | 56% | 65% |
| V4 | Add successful examples and preservation instructions | 56% | 84% |

Broader error sampling coincided with a 15-point gain. V3 fell by 20 points and V4 recovered 19. Each configuration sampled a fresh rewrite, so these single observations cannot isolate calculator performance from prompt variation. The full loop adds the two-point selection margin and adaptive stopping. Both public runs accepted all scored candidates, so the effect of rejecting a weaker candidate was checked separately with simulated scores.

The [transfer experiment](experiments/transfer.csv) starts each desk from scratch with 30 Learn, 18 Check and 24 Test questions, separate numeric draws and up to three rounds. The fixture generator selects conventions only to construct the labels. The analyst sees the table and question. All desks share an arithmetic mean rule.

| Desk | Change / growth / share change / by how much / ratio | Initial Check | Best Check | Test |
| --- | --- | ---: | ---: | ---: |
| A | Amount / cumulative / points / amount / decimal | 94.44% | 94.44% | 22/24 |
| B | Percent / cumulative / relative / percent / percent | 27.78% | 100% | 24/24 |
| C | Amount / compound annual / points / amount / percent | 66.67% | 100% | 24/24 |
| D | Percent / compound annual / relative / amount / decimal | 50% | 100% | 24/24 |

The combined result is 94/96. These small fixtures share a simple two-row layout. They exercise changing conventions and offer limited evidence about extraction from unfamiliar real tables.

## Reflection

[How I want to work with AI](output/pdf/HW5_Reflection.pdf)

## Data source

The public tables and notes come from [TAT-QA](https://github.com/NExTplusplus/TAT-QA), Zhu et al., ACL 2021, under CC BY 4.0. The course supplied the questions and desk answers.
