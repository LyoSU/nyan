import json
import time
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from nyan.daemon import Daemon
from nyan.decision import (
    DEFAULT_MODEL,
    DecisionRelationShadow,
    DecisionShadow,
    answer_record,
    relation_input,
)
from nyan.document import Document
from nyan.jev import load_questions
from nyan.relation import Relation


QUESTIONS_PATH = "configs/decision_questions.json"
RELATION_QUESTIONS = "configs/decision_relation_questions.json"
STRIKE = "Вночі росія атакувала Київ дронами, є постраждалі."
CATEGORY = {
    "type": "choice",
    "choice": "war",
    "confidence": 0.97,
    "probabilities": {"war": 0.98, "politics": 0.015, "incident": 0.005},
}


def make_doc(text: str | None = STRIKE, **kwargs: Any) -> Document:
    fields = {
        "url": "https://t.me/a/1",
        "channel_id": "a",
        "post_id": 1,
        "views": 1,
        "pub_time": 100,
        "patched_text": text,
        "issue": "main",
        "groups": {"main": "grey"},
    }
    return Document(**(fields | kwargs))  # type: ignore[arg-type]


def answered(answers: dict[str, Any], tokens: int = 400) -> httpx.Response:
    return httpx.Response(200, json={"answers": answers, "usage": {"total_input_tokens": tokens}})


def mocked(shadow: Any, handler: Any) -> list[dict[str, Any]]:
    """Send `shadow`'s requests to `handler` through the real SDK; record their bodies."""
    sent: list[dict[str, Any]] = []

    def recording(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        response: httpx.Response = handler(request)
        return response

    assert shadow.api is not None
    configuration = shadow.api.client.decisions.sdk_configuration
    configuration.client = httpx.Client(transport=httpx.MockTransport(recording))
    return sent


def category_shadow(handler: Any, **config: Any) -> tuple[DecisionShadow, list[dict[str, Any]]]:
    shadow = DecisionShadow({"questions_path": QUESTIONS_PATH, **config}, api_key="test-key")
    return shadow, mocked(shadow, handler)


# ---------------------------------------------------------------- client


def test_the_questions_files_are_what_was_measured() -> None:
    category = load_questions(QUESTIONS_PATH)
    relation = load_questions(RELATION_QUESTIONS)

    assert set(category) == {"category"} and category["category"]["type"] == "choice"
    assert set(category["category"]["criteria"]) == {
        "war", "politics", "economy", "incident", "tech", "science",
        "sports", "entertainment", "other", "not_news",
    }  # fmt: skip
    assert set(relation) == {"relation"}
    assert set(relation["relation"]["criteria"]) == {"same", "follow_up", "unrelated"}
    assert "_note" not in json.dumps([category, relation])


def test_the_post_goes_in_the_input_and_never_in_the_instructions() -> None:
    shadow, sent = category_shadow(lambda request: answered({"category": CATEGORY}))
    doc = make_doc()

    shadow.finish(shadow.start([doc]), [doc])

    body = sent[0]
    assert body["model"] == DEFAULT_MODEL
    assert body["input"] == [{"type": "text", "text": STRIKE}]
    assert STRIKE not in json.dumps(body["questions"], ensure_ascii=False)
    assert doc.decision["category"] == {
        "choice": "war",
        "confidence": 0.97,
        "probabilities": {"war": 0.98, "politics": 0.015, "incident": 0.005},
    }
    assert doc.decision["model"] == DEFAULT_MODEL
    assert doc.decision["input_tokens"] == 400


def test_the_model_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_DECISION_MODEL", "gemini-decision-3")
    shadow, sent = category_shadow(lambda request: answered({"category": CATEGORY}))
    doc = make_doc()

    shadow.finish(shadow.start([doc]), [doc])

    assert sent[0]["model"] == "gemini-decision-3"


def test_answers_keep_every_probability() -> None:
    probabilities = {"same": 0.18, "unrelated": 0.81, "follow_up": 0.01}
    record = answer_record(
        {"choice": "same", "confidence": 0.51234, "probabilities": probabilities}
    )

    assert record["confidence"] == 0.512
    assert set(record["probabilities"]) == {"same", "unrelated", "follow_up"}


def test_without_a_key_nothing_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    shadow = DecisionShadow({"questions_path": QUESTIONS_PATH})
    relation = DecisionRelationShadow({"questions_path": RELATION_QUESTIONS})
    doc = make_doc()

    assert not shadow.enabled and not relation.enabled
    shadow.finish(shadow.start([doc]), [doc])
    assert doc.decision == {}
    assert relation.collect(relation.start(story(None, 2), [story(1, 1)])) is None


def test_the_key_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")

    assert DecisionShadow({"questions_path": QUESTIONS_PATH}).enabled


def test_posts_that_can_never_be_published_are_not_asked_about() -> None:
    shadow, sent = category_shadow(lambda request: answered({"category": CATEGORY}))
    docs = [make_doc(issue=None), make_doc(groups={}), make_doc("коротко")]

    shadow.finish(shadow.start(docs), docs)

    assert sent == []
    assert all(doc.decision == {} for doc in docs)


@pytest.mark.parametrize("status", [400, 403, 500])
def test_a_refused_request_leaves_the_field_empty_and_raises_nothing(status: int) -> None:
    shadow, _ = category_shadow(lambda request: httpx.Response(status, json={}))
    doc = make_doc()

    shadow.finish(shadow.start([doc]), [doc])

    assert doc.decision == {}


def test_a_rate_limited_request_is_asked_once_more() -> None:
    replies = iter([httpx.Response(429, json={}), answered({"category": CATEGORY})])
    shadow, sent = category_shadow(lambda request: next(replies))
    doc = make_doc()

    shadow.finish(shadow.start([doc]), [doc])

    assert len(sent) == 2
    assert doc.decision["category"]["choice"] == "war"


def test_a_slow_api_cannot_hold_the_pipeline_past_the_wait() -> None:
    def slow(request: httpx.Request) -> httpx.Response:
        time.sleep(2.0)
        return answered({"category": CATEGORY})

    shadow, _ = category_shadow(slow, workers=2, wait_seconds=0.3)
    docs = [make_doc(url=f"https://t.me/a/{i}", post_id=i) for i in range(6)]

    started = time.monotonic()
    pending = shadow.start(docs)
    assert time.monotonic() - started < 0.2  # sending does not wait
    shadow.finish(pending, docs)

    assert time.monotonic() - started < 0.9
    assert all(doc.decision == {} for doc in docs)


def test_answers_find_their_posts_by_url() -> None:
    def by_text(request: httpx.Request) -> httpx.Response:
        text = json.loads(request.content)["input"][0]["text"]
        choice = "war" if "дрон" in text else "sports"
        return answered({"category": CATEGORY | {"choice": choice}})

    shadow, _ = category_shadow(by_text)
    war = make_doc()
    sport = make_doc("Динамо виграло у Шахтаря з рахунком 2:1.", url="https://t.me/a/2")

    pending = shadow.start([war, sport])
    shadow.finish(pending, [sport, war])  # the order the pipeline hands back is its own

    assert war.decision["category"]["choice"] == "war"
    assert sport.decision["category"]["choice"] == "sports"


# ---------------------------------------------------------------- relation


def story(clid: int | None, hours: float, text: str = "текст") -> SimpleNamespace:
    doc = SimpleNamespace(patched_text=text, url=f"https://t.me/a/{clid}")
    return SimpleNamespace(
        clid=clid,
        cropped_title=f"story {clid}",
        pub_time_percentile=int(hours * 3600),
        annotation_doc=doc,
        docs=[doc],
        stored_headline=None,
        stored_summary=SimpleNamespace(as_text=lambda: ""),
    )


def relation_answer(same: float) -> dict[str, Any]:
    rest = round(1 - same, 4)
    return {
        "relation": {
            "type": "choice",
            "choice": "same" if same > 0.5 else "unrelated",
            "confidence": max(same, rest),
            "probabilities": {"same": same, "follow_up": 0.0, "unrelated": rest},
        }
    }


def relation_shadow(handler: Any) -> tuple[DecisionRelationShadow, list[dict[str, Any]]]:
    shadow = DecisionRelationShadow({"questions_path": RELATION_QUESTIONS}, api_key="test-key")
    return shadow, mocked(shadow, handler)


def test_the_published_post_comes_before_the_new_one() -> None:
    text = relation_input("опублікована", "нова", 3.5)

    assert text.index("опублікована") < text.index("нова")
    assert text.startswith("Опублікована раніше (B):\nопублікована")
    assert text.endswith("A вийшла через 3.5 год після B.")


def test_every_pair_is_asked_b_first_and_probabilities_are_kept() -> None:
    shadow, sent = relation_shadow(lambda request: answered(relation_answer(0.18)))
    new = story(None, 30, "НОВА")
    candidates = [story(1, 26, "СТАРА-1"), story(2, 29, "СТАРА-2")]

    record = shadow.collect(shadow.start(new, candidates))

    assert record is not None and record["complete"] is True
    assert [pair["clid"] for pair in record["candidates"]] == [1, 2]
    assert [pair["hours"] for pair in record["candidates"]] == [4.0, 1.0]
    assert record["candidates"][0]["probabilities"]["same"] == 0.18
    assert record["candidates"][0]["choice"] == "unrelated"  # logged, not decided on
    for body in sent:
        text = body["input"][0]["text"]
        assert text.index("СТАРА") < text.index("НОВА")
        assert "НОВА" not in json.dumps(body["questions"], ensure_ascii=False)


class FakeCollection:
    def __init__(self) -> None:
        self.inserted: list[dict[str, Any]] = []

    def insert_one(self, record: dict[str, Any]) -> None:
        self.inserted.append(record)


def daemon_with(
    decision: Any, monkeypatch: pytest.MonkeyPatch, jev: Any = None
) -> tuple[Daemon, FakeCollection]:
    daemon = object.__new__(Daemon)
    daemon.relation_shadow = jev
    daemon.decision_relation_shadow = decision
    daemon.mongo_config_path = "configs/mongo_config.json"
    collection = FakeCollection()
    monkeypatch.setattr("nyan.daemon.get_relation_shadow_collection", lambda path: collection)
    return daemon, collection


def test_the_daemon_acts_on_the_llm_and_files_decision_beside_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shadow, _ = relation_shadow(lambda request: answered(relation_answer(0.9)))
    daemon, collection = daemon_with(shadow, monkeypatch)
    candidate = story(7, 1)
    llm = Relation("unrelated")
    monkeypatch.setattr("nyan.daemon.judge_relation", lambda story, candidates: llm)

    relation = daemon.judge(story(None, 2), [candidate], "publish")  # type: ignore[list-item]

    assert relation is llm
    record = collection.inserted[0]
    assert record["llm_verdict"] == "unrelated" and record["site"] == "publish"
    assert record["decision_relation"]["candidates"][0]["probabilities"]["same"] == 0.9


def test_decision_joins_jevs_record_when_there_is_one(monkeypatch: pytest.MonkeyPatch) -> None:
    class Jev:
        enabled = True

        def __call__(self, *args: Any) -> dict[str, Any]:
            return {"llm_verdict": "same", "jev_verdict": "same", "agree": True}

    shadow, _ = relation_shadow(lambda request: answered(relation_answer(0.3)))
    daemon, collection = daemon_with(shadow, monkeypatch, jev=Jev())
    monkeypatch.setattr("nyan.daemon.judge_relation", lambda story, candidates: Relation("same"))

    daemon.judge(story(None, 2), [story(7, 1)], "late")  # type: ignore[list-item]

    assert len(collection.inserted) == 1
    record = collection.inserted[0]
    assert record["jev_verdict"] == "same"
    assert record["decision_relation"]["candidates"][0]["clid"] == 7


def test_the_question_is_asked_while_the_judge_thinks(monkeypatch: pytest.MonkeyPatch) -> None:
    def slow(request: httpx.Request) -> httpx.Response:
        time.sleep(0.5)
        return answered(relation_answer(0.2))

    shadow, _ = relation_shadow(slow)
    daemon, collection = daemon_with(shadow, monkeypatch)

    def thinking_judge(story: Any, candidates: Any) -> Relation:
        time.sleep(0.6)
        return Relation("unrelated")

    monkeypatch.setattr("nyan.daemon.judge_relation", thinking_judge)

    started = time.monotonic()
    daemon.judge(story(None, 2), [story(7, 1)], "publish")  # type: ignore[list-item]

    assert time.monotonic() - started < 0.9  # not 0.6 + 0.5
    assert collection.inserted[0]["decision_relation"]["complete"] is True


def test_a_failing_decision_never_reaches_the_daemon(monkeypatch: pytest.MonkeyPatch) -> None:
    shadow, _ = relation_shadow(lambda request: httpx.Response(500, json={}))
    daemon, collection = daemon_with(shadow, monkeypatch)
    llm = Relation("unrelated")
    monkeypatch.setattr("nyan.daemon.judge_relation", lambda story, candidates: llm)

    assert daemon.judge(story(None, 2), [story(7, 1)], "late") is llm  # type: ignore[list-item]
    assert collection.inserted == []
