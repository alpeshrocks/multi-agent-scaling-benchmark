from __future__ import annotations

from agentscale.parse import format_state, parse_answer, parse_calls, parse_state, parse_tagged


def test_answer_tag_wins_over_other_numbers() -> None:
    assert parse_answer("3 + 4 = 7\nANSWER: 7 crates, not 9") == (7, "tag")
    assert parse_answer("ANSWER: 5 ... wait ANSWER: 6") == (6, "tag")


def test_answer_handles_commas_dollars_bold_and_negatives() -> None:
    assert parse_answer("**ANSWER:** $1,204") == (1204, "tag")
    assert parse_answer("answer = -3") == (-3, "tag")


def test_lenient_fallback_and_strict_mode() -> None:
    assert parse_answer("so the total is 42.") == (42, "last-number")
    assert parse_answer("so the total is 42.", lenient=False) == (None, "none")
    assert parse_answer("no digits here") == (None, "none")
    assert parse_answer("") == (None, "none")


def test_tagged_values() -> None:
    assert parse_tagged("records: none\nSUBTOTAL: 0", "SUBTOTAL") == 0
    assert parse_tagged("COST: $24", "COST") == 24
    assert parse_tagged("nothing", "SUBTOTAL") is None


def test_state_prefers_the_last_state_line() -> None:
    text = "1. apples=1, pears=2, plums=3\nSTATE: apples=4, pears=5, plums=6"
    assert parse_state(text) == {"apples": 4, "pears": 5, "plums": 6}


def test_state_falls_back_to_mentions_and_rejects_partial_states() -> None:
    assert parse_state("apples: 2 then pears = 3, plums=9") == {"apples": 2, "pears": 3, "plums": 9}
    assert parse_state("STATE: apples=4, pears=5") is None
    assert parse_state("") is None


def test_format_state_round_trips() -> None:
    s = {"apples": 1, "pears": 0, "plums": 12}
    assert parse_state("STATE: " + format_state(s)) == s


def test_calls_fold_plurals_and_quotes() -> None:
    text = "CALL price(lamp)\nCALL price('kettles')\nI think price is high\nCALL PRICE( mug )"
    assert parse_calls(text) == ["lamp", "kettle", "mug"]
    assert parse_calls("ANSWER: 12") == []
