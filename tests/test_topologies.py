from __future__ import annotations

from collections.abc import Sequence

from agentscale.llm import Message, ScriptedModel
from agentscale.parse import format_state
from agentscale.scripted import scripted_agent
from agentscale.tasks import build_suite
from agentscale.topologies import (
    run_chain_pipeline,
    run_debate,
    run_review,
    run_single,
    run_split_leader,
    run_split_relay,
    run_tool_single,
    run_tool_team,
    vote_credit,
)

ARITH = build_suite("arith", 1, 0)[0]
SPLIT = build_suite("split", 1, 0)[0]
CHAIN = build_suite("chain", 1, 0)[0]
TOOL = build_suite("tool", 1, 0)[0]


def fixed(*replies: str) -> ScriptedModel:
    it = iter(replies)
    return ScriptedModel(lambda _m, _t, _s: next(it))


def test_vote_credit_majority_ties_and_abstentions() -> None:
    assert vote_credit([3, 3, 4], 3) == 1.0
    assert vote_credit([3, 4], 3) == 0.5
    assert vote_credit([3, 4, 5], 6) == 0.0
    assert vote_credit([None, None, 3], 3) == 1.0
    assert vote_credit([None, None], 3) == 0.0


def test_single_agent_counts_tokens_and_parses() -> None:
    ep = run_single(scripted_agent(0.0), ARITH)
    assert ep.answer == ARITH.answer
    assert len(ep.calls) == 1
    assert ep.calls[0].prompt_tokens > 0 and ep.calls[0].output_tokens > 0


def test_debate_shows_every_agent_its_peers() -> None:
    model = scripted_agent(0.0)
    ep = run_debate(model, ARITH, ["ANSWER: 1", "ANSWER: 2", "ANSWER: 3"])
    assert len(ep.calls) == 3
    first_prompt = model.calls[0][-1].content
    assert "ANSWER: 1" in first_prompt and "Agent 2 wrote:\nANSWER: 2" in first_prompt
    assert ep.answer == ARITH.answer


def test_review_keeps_every_stage_answer() -> None:
    model = fixed("ANSWER: 5", "ANSWER: 6")
    ep = run_review(model, ARITH, "ANSWER: 4", stages=2)
    assert ep.extra["stage_answers"] == [5, 6]
    assert "ANSWER: 5" in model.calls[1][-1].content


def test_chain_pipeline_hands_over_parsed_state() -> None:
    model = scripted_agent(0.0)
    ep = run_chain_pipeline(model, CHAIN, 4)
    assert ep.answer == CHAIN.answer and len(ep.calls) == 4
    assert format_state(CHAIN.checkpoints[1]) in model.calls[1][-1].content
    assert "3. " in model.calls[1][-1].content


def test_chain_pipeline_passes_an_unreadable_reply_on_raw() -> None:
    model = fixed("I am not sure what happens", "STATE: apples=1, pears=1, plums=1")
    ep = run_chain_pipeline(model, CHAIN, 2)
    assert "(unclear)" in model.calls[1][-1].content
    assert ep.calls[0].state is None


def test_split_leader_gets_worker_subtotals() -> None:
    model = scripted_agent(0.0)
    ep = run_split_leader(model, SPLIT, 4)
    assert ep.answer == SPLIT.answer and len(ep.calls) == 5
    assert model.calls[-1][-1].content.count("SUBTOTAL:") == 4


def test_split_relay_accumulates() -> None:
    ep = run_split_relay(scripted_agent(0.0), SPLIT, 4)
    assert ep.answer == SPLIT.answer


def test_tool_loop_executes_calls_before_accepting_an_answer() -> None:
    model = fixed(f"CALL price({TOOL.order[0][0]})\nANSWER: 1", "ANSWER: 99")
    ep = run_tool_single(model, TOOL)
    assert ep.answer == 99 and len(ep.calls) == 2
    assert "Shop replies" in model.calls[1][-1].content


def test_tool_unknown_product_is_reported_not_raised() -> None:
    model = fixed("CALL price(spaceship)", "ANSWER: 0")
    run_tool_single(model, TOOL)
    assert "unknown product" in model.calls[1][-1].content


def test_tool_team_and_single_solve_with_scripted_agent() -> None:
    assert run_tool_single(scripted_agent(0.0), TOOL).answer == TOOL.answer
    team = run_tool_team(scripted_agent(0.0), TOOL)
    assert team.answer == TOOL.answer
    assert len(team.extra["tasks"]) == 3  # type: ignore[arg-type]


def test_failed_call_is_recorded_as_data() -> None:
    class Broken:
        name = "broken"

        def complete(self, messages: Sequence[Message], **_: object) -> object:
            from agentscale.llm import Completion

            return Completion("", 0, 0, error="connection refused")

    ep = run_single(Broken(), ARITH)  # type: ignore[arg-type]
    assert ep.answer is None and ep.calls[0].error == "connection refused"
