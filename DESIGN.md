# Design

## The question

With a small local model, when does splitting a task across more agents help, and when does
it hurt? Each multi-agent setup is compared with one agent, and with one agent given about
the same token budget through self-consistency voting. Two things vary: the number of agents
(N = 1, 2, 4, 8) and how they are connected.

## What was built and what was run

| part | built and tested | run on the test set |
| --- | --- | --- |
| `split` family: facts spread over 16 records | yes | yes, llama3.2 3B |
| `chain` family: 8 dependent state updates | yes | yes, llama3.2 3B |
| `arith` family: word problems, debate and review pipeline | yes | no (2 development items only) |
| `tool` family: prices behind a tool, planner and workers | yes | no |
| qwen2.5-coder 7B | yes (same commands) | no |

The suggested design had four task families, six topologies, two models and N up to 8. The
heavy budget was 45 minutes of model time on a shared Mac. The measurements below decided
what fitted.

- A probe (`scripts/probe.py`, raw rows in `results/probe.jsonl`) measured about 1.5 s per
  short call for llama3.2 3B and about 9 s for qwen2.5-coder 7B at a load average near 7.
  Four concurrent requests were no faster than four in a row, so the server runs one
  request at a time and parallel calls do not buy anything.
- A pilot on two development items per family (`results/raw/llama3.2.dev.jsonl`, kept out
  of every table) ran while the load average climbed from 36 to 150 because other builds
  were running. Calls took 3 to 13 s. One item of the full matrix cost about 50 s in each
  family.
- That left room for roughly 40 items in total with the full matrix. Four families at 10
  items each would give intervals near plus or minus 30 points and answer nothing. Two
  families at 20 items each, with paired comparisons, can show a large effect.

So the run keeps the two families that carry the main contrast in the literature: a task
that decomposes (`split`) and a task that is strictly sequential (`chain`). Kim et al.
(2025) report that this property, more than the agent count, decides whether coordination
helps. The `arith` family (self-consistency, debate, review pipeline) and the `tool` family
are kept in the code with tests, so `agentscale run --families arith,tool` runs them, but
their numbers are "not yet run". The 7B model would need about six times the call time.

## Topologies

| name in tables | wiring | where |
| --- | --- | --- |
| single agent | one greedy call with the whole task | all |
| self-consistency vote | k sampled calls (T = 0.7), majority vote | all |
| leader + workers | N workers each read one shard of the records; an LLM leader adds their subtotals | split |
| handoff pipeline | the 8 steps are cut into N segments; agent i gets only the state agent i-1 handed over | chain |
| debate, 2 rounds | round 1 from the vote pool; each agent then sees all peers' replies and answers again; majority of round 2 | arith |
| review pipeline | agent 1 solves; each later agent sees only the previous reply and keeps or fixes it | arith |
| planner + workers | planner splits the order into lines; one worker per line uses the price tool; planner adds | tool |

Choices that differ from the suggestion, and why:

- **"One agent with self-consistency" and "independent agents with a vote" are one
  configuration here.** With one model and one prompt, N independent agents that vote are
  the same computation as N samples from one agent. Li et al. (2024) call this
  sampling-and-voting. Running both would spend budget measuring the same thing twice. One
  pool of samples serves as both, and as the budget-matched baseline.
- **vote@k is averaged over every k-subset of the pool**, which is unbiased for vote@k and
  less noisy than using the first k samples. Ties count as a coin flip, so an item's credit
  can be 0.5. With 3 samples per item the vote covers k = 1, 2, 3. vote@2 equals vote@1 in
  expectation, because a split vote is a coin flip, so k = 3 is the first point where
  voting can help.
- **The leader is a model, not code.** Adding the workers' subtotals in Python would hide
  the aggregation step, and that step is one of the costs of more agents.
- **Handoffs carry the parsed value when there is one, and the raw tail otherwise.** If an
  agent writes a readable `STATE:` or `SUBTOTAL:` line, the next agent gets that value. If
  not, it gets the last 200 characters of the reply, as a real message would arrive. The
  transcript shows which happened.
- **Greedy decoding for the single agent and every structured topology**, sampling only for
  the vote pool. The structured topologies are judged as one deterministic system each,
  like the single agent.
- **Shards are contiguous slices of the shuffled records.** The five target records fall
  wherever the shuffle put them, so some workers have none.

## Task families

All items are generated from a seed, so the labels are known by construction. The
rule-based agent in `src/agentscale/scripted.py` re-derives every label by parsing the same
prompt text the models see, and scores 100% on all four families
(`tests/test_tasks.py`). That checks the generators, not the models.

- **split**: 16 records `Depot X holds n crates of M.`, 5 of them about the target
  material. The answer is their sum. Workers see 8, 4 or 2 records each.
- **chain**: three fruit counts and 8 steps (buy, eat, trade, and "her aunt gives her as
  many as she already has", which doubles a count). Because doubling depends on the current
  value, the steps cannot be computed in parallel. The answer is the asked fruit's final
  count, read from the final `STATE:` line.
- **arith**: four operations on one quantity, including a multiplication and sometimes a
  halving.
- **tool**: three order lines; unit prices exist only behind `CALL price(product)`.

Test items use seed 2026; development items use seed 7 and carry `-dev-` in their ids. The
prompts and plan were frozen after the two-item pilot and before the first test row.

## Measures

- Accuracy per configuration with a 95% percentile bootstrap interval over items (2,000
  resamples). Credit can be fractional, so a binomial interval would not fit.
- Calls and tokens per item, from the counts Ollama reports (`prompt_eval_count`,
  `eval_count`). Seconds are not used to compare topologies, because the machine was
  shared. Repeated identical prompts reported the full prompt count each time in the pilot
  rows, so Ollama's prefix cache does not make the vote pool look cheaper than it is.
- Accuracy per 1,000 tokens.
- Paired differences on shared items: against the single agent, and against the vote whose
  token cost is closest.
- Error spread from the transcripts: for leader + workers, whether a wrong answer came from
  a worker's subtotal or from the leader's addition; for the handoff pipeline, which agent
  first handed over a wrong state and whether anyone recovered.
- No scaling curve is fitted. Four values of N, 20 items and intervals of about plus or
  minus 20 points do not support a functional form.

## Alternatives considered

- Persona prompts to make independent agents differ. This would need a second sample pool
  and it changes the prompt, so it would not isolate the effect of the agent count.
- More debate rounds, or debate on the chain task. Debate prompts carry every peer's reply,
  so they cost several times a single call. At this budget they would replace the
  structured topologies, which are the subject of the question.
- A decentralised relay over shards (`run_split_relay`, each agent adds to a running total).
  It is implemented and tested but not in the frozen plan, to keep 20 items per cell.
- Strict parsing. The parser takes the tagged answer and falls back to the last number. The
  rate of fallbacks is reported per configuration.

## What would change with more time

- Run the frozen plan on qwen2.5-coder 7B to see whether a stronger single agent gains less
  from coordination, which is the capability effect Kim et al. describe.
- Run `arith` (debate and review pipeline) and `tool` with 30 or more items each.
- More items for split and chain, so that differences of 10 points become visible.
- Several greedy seeds or small temperature for the structured topologies, to separate
  topology effects from one lucky or unlucky decode.
