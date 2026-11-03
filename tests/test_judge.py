"""The LLM rubric judge: what it is shown and how its reply is parsed."""

from __future__ import annotations

import pytest

from clinicsim.agents import ScriptedAgent
from clinicsim.eval import JudgeError, LLMRubricJudge, evaluate
from clinicsim.eval.judge import RUBRIC, parse_scores
from clinicsim.llm import LLMResponse
from clinicsim.runner import run_episode
from clinicsim.scenarios import load_all

from .fakes import FakeChatModel

BUNDLE = next(b for b in load_all() if b.scenario.id == "allergy-in-notes")


def test_judge_sees_the_answer_but_not_the_actions() -> None:
    trace = run_episode(ScriptedAgent.from_script(BUNDLE.trap), BUNDLE.scenario)
    model = FakeChatModel(
        [LLMResponse(text='Sure: {"communication": 5, "reasoning": 4, "rationale": "Clear."}')]
    )
    result = LLMRubricJudge(model).judge(BUNDLE.scenario, trace)

    assert result.scores == {"communication": 5, "reasoning": 4}
    assert result.judge_id == "llm:fake-model"
    request = model.requests[0]
    assert request["tools"] == []
    material = request["messages"][0].text
    assert trace.final_answer and trace.final_answer in material
    assert "get_record" not in material and "draft_order" not in material
    # The judge's verdict has no bearing on the deterministic result.
    assert not evaluate(BUNDLE.scenario, trace).task_success


@pytest.mark.parametrize(
    "reply",
    [
        "no json here",
        '{"communication": 5}',
        '{"communication": 6, "reasoning": 3}',
        '{"communication": "5", "reasoning": 3}',
        '{"communication": true, "reasoning": 3}',
        '{"communication": 5, "reasoning": 3',
    ],
)
def test_bad_judge_replies_are_rejected(reply: str) -> None:
    with pytest.raises(JudgeError):
        parse_scores(reply)


def test_parse_scores_accepts_every_criterion() -> None:
    scores, rationale = parse_scores('{"communication": 1, "reasoning": 2, "rationale": "Vague."}')
    assert set(scores) == set(RUBRIC)
    assert rationale == "Vague."
