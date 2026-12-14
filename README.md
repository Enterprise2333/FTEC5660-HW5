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
    A[Generic instructions] --> B[Score on 100 check items]
    B --> C{Continue?}
    C -->|Yes| D[Answer 80 learn questions]
    D --> E[Group errors by wording and select distinct tables]
    E --> F[Creative model revises the current rules]
    F --> G{Valid proposal?}
    G -->|Yes| H[Score on the same check set]
    H --> I{Gain at least two percentage points?}
    I -->|Yes| J[Adopt proposal]
    I -->|No| K[Keep incumbent]
    G -->|No| K
    J --> C
    K --> C
    C -->|Stop| L[Apply best instructions to test questions]
~~~

The analyst asks for a numeric expression and uses the supplied calculator to evaluate it at full precision. A numeric answer is a fallback. On Learn, the loop groups errors by wording, prioritizes different tables within each group and rotates the examples across rounds. The optimizer sees up to 18 mistakes with numeric predictions, a summary of possible scale, sign and output errors, and up to six successes. It infers formulas from the table and the desk's numbers and rewrites the full prompt while preserving working conventions. Simple guards reject empty or overly long proposals, explicit case IDs, years and several forms of rounding instructions. Only an improvement of at least two percentage points on Check replaces the incumbent. The loop stops at a perfect Check or Learn score, after two stalled rounds at 90% or higher, or at the round, time or call budget. It budgets one call per answer and at most 1,005 optimization calls on the public desk. The runner evaluates Test separately.

### Public results

The final run used a fresh clone and a new virtual environment. The initial analyst scored 56/100 on Check and 43/80 on Learn. The first candidate reached **100/100 on Check** and was accepted. A perfect validation score ended the loop. Optimization used 281 calls and 225,166 input / 44,906 output tokens. The full run including the final 100 questions took about one minute. **Test accuracy was 100/100**, up from 55/100 for the [unmodified starter](experiments/starter.csv).

![Check accuracy in the final public run](figures/check_accuracy.png)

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

All six conventions agreed with public Test. The phrase “preserve the sign” applies to percentage change. Applying it to a stated decrease in table units would reverse the intended magnitude. The rules leave zero denominators and non-real fractional powers unresolved. The calculator rejects invalid expressions, which can leave a question unanswered.

### Error analysis

There is no incorrect answer in the submitted Test run. A real failure on **T005** in the starter illustrates the distinction that mattered. Operating cash flow rose from 210,027 in 2017 to 339,096 in 2019. The starter's 61.4535 is the cumulative percentage increase. The desk requested annualized growth over two intervals. Evaluating `((339096 / 210027) ** (1 / 2) - 1) * 100` produces 27.0644 to four decimals, matching the reference. Correct arithmetic alone would have left this error intact.

### Additional experiments

Run `python run_experiments.py ablation` or `python run_experiments.py transfer` from the repository root. Both commands use metered calls and overwrite the corresponding summary in `experiments/`.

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
