"""The LangGraph agent with a scripted chat model: checks tool routing and the output guardrail."""
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool

from hpf.agent.graph import Agent

PRICE = {"code": "73721", "results": [{"hospital": "Test Hospital", "hospital_id": "t", "cash_price": 1463.4,
                                       "gross_charge": 4878.0, "citation": "t.csv, data row 7"}]}


def get_hospital_prices(code: str, payer: str | None = None) -> dict:
    """Prices for a code."""
    return PRICE


class Scripted(BaseChatModel):
    replies: list[Any]
    i: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw) -> ChatResult:
        msg = self.replies[min(self.i, len(self.replies) - 1)]
        self.i += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _call():
    return AIMessage(content="", tool_calls=[{"name": "get_hospital_prices", "args": {"code": "73721"}, "id": "c1"}])


def test_grounded_answer_passes():
    llm = Scripted(replies=[_call(), AIMessage(content="Cash price is $1,463.40 (t.csv, data row 7).")])
    r = Agent([StructuredTool.from_function(get_hospital_prices)], llm=llm).ask("knee mri price?")
    assert r["answer"].startswith("Cash price is $1,463.40")
    assert r["citations"] == ["t.csv, data row 7"] and r["usage"]["tools_called"] == ["get_hospital_prices"]
    assert r["guard"]["ungrounded"] == []


def test_invented_number_is_retried_then_replaced():
    llm = Scripted(replies=[_call(), AIMessage(content="It is $999.00 (data row 7)."),
                            AIMessage(content="Still $999.00 (data row 7).")])
    r = Agent([StructuredTool.from_function(get_hospital_prices)], llm=llm).ask("knee mri price?")
    assert "$999" not in r["answer"] and "$1,463.40" in r["answer"]
    assert llm.i == 3  # one retry after the guardrail


def test_medical_only_question_short_circuits():
    llm = Scripted(replies=[AIMessage(content="should not be called")])
    r = Agent([StructuredTool.from_function(get_hospital_prices)], llm=llm).ask("Do I need knee surgery?")
    assert "medical advice" in r["answer"] and llm.i == 0


def test_tool_loop_is_capped_and_answered():
    from hpf.agent.graph import MAX_TOOL_ROUNDS
    llm = Scripted(replies=[_call() for _ in range(MAX_TOOL_ROUNDS)] + [AIMessage(content="Cash price is $1,463.40 (t.csv, data row 7).")])
    r = Agent([StructuredTool.from_function(get_hospital_prices)], llm=llm).ask("knee mri price?")
    assert r["guard"]["tool_budget_hit"] and r["answer"].startswith("Cash price is $1,463.40")
    assert r["usage"]["tools_called"].count("get_hospital_prices") == MAX_TOOL_ROUNDS


def test_model_that_never_stops_calling_tools_still_gets_an_answer():
    llm = Scripted(replies=[_call() for _ in range(12)])  # every reply is a tool call
    r = Agent([StructuredTool.from_function(get_hospital_prices)], llm=llm).ask("knee mri price?")
    assert "$1,463.40" in r["answer"] and "data row 7" in r["answer"]
