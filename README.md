# multi-agent-scaling-benchmark

A small, budget-matched study of when splitting a task across more agents helps or hurts a
3B local model, measured in accuracy, calls and tokens against one agent and against
self-consistency voting.

## What I found

On this partial run of llama3.2 3B (125 of 280 planned rows: 9 items per family, 8 for
`chain` N=8), splitting a task across more agents helped on the decomposable task and hurt
on the sequential one:

- **Decomposable task (`split`, 16 depot records).** One greedy agent scored 44%
  [11%, 78%] (342 tokens/item). Self-consistency voting at T = 0.7 stayed at 44% for
  k = 1, 2, 3 (up to 1,032 tokens/item; +0 pts vs one agent). Leader + workers reached
  67% at N = 2 (602 tokens) and N = 4 (855 tokens), and 89% [67%, 100%] at N = 8 (1,336
  tokens, 9 calls). That is +44 pts [+11, +78] over one agent (3.9x tokens) and +44 pts
  [+11, +78] over vote@3 (1.3x tokens). Giving each worker 2 records removed the crowding
  that tripped up one agent.
- **Sequential task (`chain`, 8 dependent state updates).** One greedy agent was both the
  most accurate and the cheapest at 89% [67%, 100%] (425 tokens/item, 2.09 accuracy per 1k
  tokens). Self-consistency vote@3 dropped to 63% [33%, 89%] (1,199 tokens/item, -26 pts
  [-52, +0] vs one agent) because sampling at T = 0.7 added tracking errors. A handoff
  pipeline scored 56% at N = 2 (-33 pts [-67, -11]), 78% at N = 4 (-11 pts [-33, +0]),
  and collapsed to 25% [0%, 62%] at N = 8 (1,442 tokens/item, -62 pts [-88, -25] vs one
  agent at 3.4x tokens).
- **How errors spread.** On `chain`, once an agent handed over a wrong state, later agents
  did not recover; at N = 8 only 2 of 8 episodes kept all handoffs right. On `split`, 6 of
  7 wrong episodes across N = 2, 4, 8 came from a worker miscounting its shard while the
  leader summed the reported subtotals faithfully. Unreadable final replies were 0% across
  all 14 configurations.

A captured transcript of `make demo` (replaying `chain-007` and printing the summary table)
is in [docs/demo.txt](docs/demo.txt).

The generated table below is rebuilt by `make report` from `results/raw/llama3.2.jsonl`.
Each cell is accuracy and mean tokens per item. Full tables with intervals, paired
differences and error spread are in [results/RESULTS.md](results/RESULTS.md).

<!-- results:start -->

- llama3.2:latest: partial run, rows done per family: split 63/140, chain 62/140

| model | family | topology | N=1 | N=2 | N=3 | N=4 | N=8 | items |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| llama3.2:latest | split | single agent | 44% (342 tok) |  |  |  |  | 9 |
| llama3.2:latest | split | self-consistency vote | 44% (344 tok) | 44% (688 tok) | 44% (1032 tok) |  |  | 9 |
| llama3.2:latest | split | leader + workers |  | 67% (602 tok) |  | 67% (855 tok) | 89% (1336 tok) | 9 |
| llama3.2:latest | chain | single agent | 89% (425 tok) |  |  |  |  | 9 |
| llama3.2:latest | chain | self-consistency vote | 56% (400 tok) | 56% (799 tok) | 63% (1199 tok) |  |  | 9 |
| llama3.2:latest | chain | handoff pipeline |  | 56% (563 tok) |  | 78% (836 tok) | 25% (1442 tok) | 9 |

<!-- results:end -->

## Quick start

```sh
make setup     # uv sync
make check     # ruff, format check, mypy --strict, pytest
make demo      # offline: replays recorded episodes, calls no model
```

To rerun the study you need a local Ollama server with `llama3.2:latest`:

```sh
make results                       # runs unfinished chunks through ../build-queue/heavy.py
make results MODEL=qwen2.5-coder:latest
uv run agentscale run --model llama3.2:latest --families arith,tool --n 20
```

Every chunk appends raw rows to `results/raw/<model>.jsonl` and skips work already on disk,
so a run can stop and resume at any point. Without the queue script, `scripts/run_study.py`
runs the chunks directly.

## How it works

```mermaid
flowchart LR
  G[task generator<br/>labels by construction] --> P[job plan<br/>item-major, frozen]
  P --> R[runner<br/>chunks under 8 min]
  R -->|one call at a time| O[Ollama<br/>llama3.2 3B]
  R --> W[(results/raw/*.jsonl<br/>one row per episode)]
  W --> A[analysis<br/>bootstrap, paired diffs,<br/>error spread]
  A --> M[RESULTS.md, summary.json,<br/>README table]
```

- `tasks.py` builds two families from a seed. In `split`, 5 of 16 depot records matter
  and the answer is their sum. In `chain`, 8 steps update three fruit counts, and some
  steps double a count, so the order matters.
- `topologies.py` wires agents: a single agent; a self-consistency vote; a leader with N
  workers, each reading one shard of the records; and a handoff pipeline, where N agents
  each apply a segment of the steps and pass the state on. Debate, a review pipeline and a
  planner with tool-using workers are also implemented for the `arith` and `tool` families.
- `runner.py` turns the plan into jobs, runs them in time-boxed chunks and writes every
  call's reply and token counts.
- `analysis.py` and `report.py` compute every number from the raw rows.

DESIGN.md explains the choices, including why "independent agents with a vote" and
"self-consistency" are one configuration here, and why two of the four planned families
were run.

## How it was tested

- 57 unit and end-to-end tests (`make check`). A rule-based agent reads the same prompts the
  models read and solves them by parsing. With no injected errors it scores 100% on all
  four families, which checks the labels and the wiring. With a 30% error rate it drives the
  full pipeline: runner, resume after a cut-off, report on a partial and on a complete
  run, and the demo.
- The study: llama3.2 3B (Q4_K_M) through Ollama 0.11.5 on an Apple M3 with 16 GB that
  other builds were using at the same time. 1-minute load average ranged from 3.1 to 161.6 while rows were written, so all
  comparisons use calls and tokens reported by Ollama rather than wall-clock seconds.
  125 of 280 planned rows are on disk (63/140 for `split`, 62/140 for `chain`).
- Test items (seed 2026) were generated once. Two development items per family (seed 7)
  were used to check the prompts and are excluded from every table.

## Limits and failures seen

- **Partial run and wide intervals.** Only 125 of 280 planned rows for `llama3.2:latest`
  are recorded so far (9 items per family; 8 for `chain` N = 8). Completing the remaining
  155 rows takes about 40 more minutes of heavy queue time (`make results` resumes from
  disk). With 9 items per cell, 95% bootstrap intervals are 30 to 65 points wide; only
  large effects (such as `split` N = 8 vs one agent, and `chain` N = 8 vs one agent) clear
  zero.
- **Not yet run.** The `arith` family (debate and review pipeline), the `tool` family
  (planner + tool-using workers), and `qwen2.5-coder:latest` (7B) are implemented and
  covered by unit tests, but not yet measured on the test set. Running `qwen2.5-coder:latest`
  on the same plan needs roughly six times the call time of llama3.2 3B.
- **Observed failure: handoff error propagation (`chain-007`, N = 4).** One greedy agent
  solved `chain-007` (right answer: 1). In the 4-agent handoff pipeline, agent A1 handed
  over the right state (`apples=2, pears=5, plums=18`), A2 miscomputed apples as 8 instead
  of 5, and A3 and A4 carried the wrong count to a final answer of -1 (see
  [docs/demo.txt](docs/demo.txt)).
- **Observed failure: worker miscount passed through (`split-003`, N = 2).** Two workers
  each read 8 records and reported subtotals of 18 and 15. The leader summed them
  faithfully to 33, missing the right answer (37) by 4 because a worker miscounted its
  shard.
- **Observed failure: sampling hurt sequential state tracking.** On `chain`, greedy
  decoding scored 89% while T = 0.7 single samples averaged 56%, so vote@3 (63%) stayed
  below a single greedy call at 2.8x the tokens.
- **Synthetic test material.** The task generators, labels, prompts and the rule-based
  test agent were written by the coding assistant that built this repository, and no person
  has checked them. The tasks are synthetic and short, so the numbers do not generalize to
  open-ended coding or long-horizon tool use.

## Credits

- Kim et al., "Towards a Science of Scaling Agent Systems", arXiv:2512.08296 (2025).
  Its finding that decomposable tasks gain from coordination and sequential ones lose is
  the hypothesis this study checks at a much smaller scale.
- Wang et al., "Self-Consistency Improves Chain of Thought Reasoning in Language Models",
  arXiv:2203.11171 (2022).
- Li et al., "More Agents Is All You Need", arXiv:2402.05120 (TMLR 2024): sampling and
  voting as the simplest multi-agent baseline.
- Du et al., "Improving Factuality and Reasoning in Language Models through Multiagent
  Debate", arXiv:2305.14325 (2023). The debate prompt follows its pattern.
- Smit et al., "Should we be going MAD? A Look at Multi-Agent Debate Strategies for LLMs",
  ICML 2024, arXiv:2311.17371, and Choi et al., "Debate or Vote", arXiv:2508.17536
  (NeurIPS 2025). Both find that voting accounts for most of debate's gains.
- Huang et al., "Large Language Models Cannot Self-Correct Reasoning Yet",
  arXiv:2310.01798 (2023), relevant to the review pipeline.

This study is not the first to compare agent topologies or to match token budgets. It
repeats a few of those comparisons with a 3B model on a laptop and publishes every raw
row. The task generators, labels, prompts and the rule-based test agent were written by
the coding assistant that built this repository, and no person has checked them.
The repository layout follows the author's sibling project `data-analyst-agent` (MIT).
