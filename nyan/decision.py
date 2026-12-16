"""Gemini Decision, asked what Jev is asked and trusted with nothing yet.

Measured offline on the labelled sample in `data/jev_eval`: the category at
95.4% on 500 posts against the student's 70-76%, and the relation judge's three
verdicts at 98.8% on 160 pairs, with no confident false "same". Before any of
it decides what a reader sees, its answers are collected beside production's,
the way Jev's are (`nyan/jev.py`): the category under `Document.decision`, the
relation as `decision_relation` in the record the relation shadow already files
for every pair the LLM judge is asked about. `scripts/eval_decision.py` reads
both; nothing else does.

Two things differ from Jev, both because of how this one has to run:

- It is started before the slow part and collected after it. The annotator
  sends the posts off once their text is clean and picks the answers up after
  the embeddings; the daemon asks about a pair while the LLM judge is thinking.
  What has not come back by then is waited for briefly and then dropped, so the
  pipeline is never slower than its own work by more than `wait_seconds`.
- The post goes in the input and only there. The instructions are fixed text
  from a config file; a hostile channel can write into the input, never into
  what the model is told to do. With an order appended to the post
  (`scripts/eval_decision.py probes`) the category changed on 7% of posts,
  where Jev's changed on 54%. The relation's argmax held too, but P(same) did
  not: 13 of 149 different-event pairs crossed 0.2 under the order, against 1
  without it — a threshold that low is not safe to act on as it stands.
"""

import logging
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

from nyan.document import Document
from nyan.jev import Batch, load_questions
from nyan.util import get_current_ts


API_KEY_ENV = "GEMINI_API_KEY"
MODEL_ENV = "GEMINI_DECISION_MODEL"
DEFAULT_MODEL = "gemini-decision-2"


def answer_record(answer: dict[str, Any]) -> dict[str, Any]:
    """One choice answer as it is stored: the pick, its confidence, every probability.

    Every probability rather than the top three Jev keeps: there are ten
    categories and three relations, and the relation in particular is read by
    threshold on P(same), which argmax hides — "same" is under-confident, and
    the measurement put a usable cut at 0.15-0.2.
    """
    return {
        "choice": answer.get("choice"),
        "confidence": round(float(answer.get("confidence") or 0.0), 3),
        "probabilities": {
            key: round(float(value), 4)
            for key, value in (answer.get("probabilities") or {}).items()
        },
    }


class DecisionClient:
    """The SDK, with a short timeout and one retry, which it does itself.

    One retry on overload and rate limits, the same policy as Jev's: anything
    more patient belongs to a pipeline that waits for the answer.
    """

    def __init__(self, api_key: str, model: str, timeout: float) -> None:
        from google import genai

        self.model = model
        self.client = genai.Client(
            api_key=api_key,
            http_options={
                "api_version": "v1beta",
                "timeout": int(timeout * 1000),
                "retry_options": {"attempts": 2, "initial_delay": 1.0, "max_delay": 2.0},
            },
        )

    def ask(self, text: str, questions: dict[str, Any]) -> dict[str, Any]:
        """The answers as plain dicts, and the input tokens paid for them."""
        # One text part, as measured; the SDK's own TypedDicts for it are deep
        # in a private module.
        content: Any = [{"type": "text", "text": text}]
        response = self.client.decisions.create(
            model=self.model,
            input=content,
            questions=questions,
        )
        answers = {
            name: answer.model_dump(exclude_none=True)
            for name, answer in (response.answers or {}).items()
        }
        usage = response.usage
        tokens = getattr(usage, "total_input_tokens", None) if usage is not None else None
        return {"answers": answers, "input_tokens": tokens}


def connect(timeout: float, api_key: str | None, what: str) -> DecisionClient | None:
    """A client when the deployment has a key; otherwise a warning and None."""
    key = api_key if api_key is not None else os.getenv(API_KEY_ENV, "")
    if not key:
        logging.warning("%s configured but %s is not set: skipping it", what, API_KEY_ENV)
        return None
    model = os.getenv(MODEL_ENV) or DEFAULT_MODEL
    try:
        return DecisionClient(key, model, timeout)
    except Exception:
        # A missing or broken SDK must not stop the daemon from starting.
        logging.exception("%s: could not create the client, skipping it", what)
        return None


# ---------------------------------------------------------------- category


@dataclass(frozen=True)
class DecisionConfig:
    #: Parallel requests. At 0.16 s each, eight clear a few hundred posts in
    #: seconds, well under the rate limit of a paid key.
    workers: int = 8
    #: Per request; the SDK's retry gets a second one.
    timeout: float = 5.0
    #: How long the annotator waits, after its own work, for answers still out.
    wait_seconds: float = 3.0
    max_text: int = 1500
    min_text: int = 12
    questions_path: str = "configs/decision_questions.json"


class PendingCategories:
    """Questions about one batch of posts, in flight while the annotator works."""

    def __init__(self, batch: Batch, urls: list[str], started: float) -> None:
        self.batch = batch
        self.urls = urls
        self.started = started

    def finish(self, docs: Sequence[Document], wait_seconds: float) -> None:
        """File what came back under `doc.decision`; drop what did not in time."""
        results, failed, late = self.batch.collect(wait_seconds)
        by_url = {self.urls[index]: record for index, record in results.items()}
        for doc in docs:
            record = by_url.get(doc.url)
            if record is not None:
                doc.decision = record
        logging.info(
            "Decision shadow: %d of %d answered, %d failed, %d late, %.1fs",
            len(results),
            len(self.urls),
            failed,
            late,
            time.monotonic() - self.started,
        )


class DecisionShadow:
    """Asks Gemini Decision the category of each post; files it under `doc.decision`."""

    def __init__(self, config: dict[str, Any], api_key: str | None = None) -> None:
        self.config = DecisionConfig(**config)
        self.questions = load_questions(self.config.questions_path)
        self.api = connect(self.config.timeout, api_key, "Decision shadow")

    @property
    def enabled(self) -> bool:
        return self.api is not None

    def wants(self, doc: Document) -> bool:
        """Only posts that could reach a feed, as for Jev."""
        if doc.issue is None or not doc.groups:
            return False
        return bool(doc.patched_text and len(doc.patched_text) >= self.config.min_text)

    def ask(self, text: str) -> dict[str, Any]:
        assert self.api is not None
        started = time.monotonic()
        reply = self.api.ask(text[: self.config.max_text], self.questions)
        record: dict[str, Any] = {
            name: answer_record(answer) for name, answer in reply["answers"].items()
        }
        record["model"] = self.api.model
        record["input_tokens"] = reply["input_tokens"]
        record["latency"] = round(time.monotonic() - started, 3)
        return record

    def start(self, docs: Sequence[Document]) -> PendingCategories | None:
        """Send every post worth asking about; never raises, never waits."""
        if not self.enabled:
            return None
        try:
            wanted = [doc for doc in docs if self.wants(doc)]
            if not wanted:
                return None
            jobs: dict[Any, Callable[[], Any]] = {
                index: partial(self.ask, doc.patched_text or "")
                for index, doc in enumerate(wanted)
            }
            batch = Batch(jobs, self.config.workers, "Decision")
            return PendingCategories(batch, [doc.url for doc in wanted], time.monotonic())
        except Exception:
            logging.exception("Decision shadow could not start")
            return None

    def finish(self, pending: PendingCategories | None, docs: Sequence[Document]) -> None:
        if pending is None:
            return
        try:
            pending.finish(docs, self.config.wait_seconds)
        except Exception:
            logging.exception("Decision shadow could not file its answers")


# ---------------------------------------------------------------- relation


@dataclass(frozen=True)
class RelationConfig:
    questions_path: str = "configs/decision_relation_questions.json"
    #: The judge sees at most three candidates; three workers ask them at once.
    workers: int = 3
    timeout: float = 5.0
    #: How long the daemon waits after the LLM judge has answered. The judge
    #: takes seconds and this a fraction of one, so it is nearly always done.
    wait_seconds: float = 1.0
    max_text: int = 1500


def relation_input(published: str, new: str, hours: float) -> str:
    """The pair as it was measured: B, the published post, before A, the new one.

    The order is fixed because it matters: on the labelled pairs, B first is
    the order that never once called a different event the same. The texts are
    the only thing a channel controls here, and they go nowhere but this input.
    """
    return (
        f"Опублікована раніше (B):\n{published}\n\n"
        f"Нова новина (A):\n{new}\n\n"
        f"A вийшла через {hours} год після B."
    )


class PendingRelation:
    """Decision's view of one pair set, in flight while the LLM judge thinks."""

    def __init__(self, batch: Batch, started: float) -> None:
        self.batch = batch
        self.started = started

    def collect(self, wait_seconds: float) -> dict[str, Any] | None:
        results, failed, late = self.batch.collect(wait_seconds)
        if not results:
            return None
        return {
            "candidates": [results[index] for index in sorted(results)],
            "complete": not failed and not late,
            "latency": round(time.monotonic() - self.started, 3),
        }


class DecisionRelationShadow:
    """Asks Gemini Decision what each candidate is to the story.

    Logs the raw probabilities and decides nothing — not even a verdict of its
    own: the threshold on P(same) is exactly what a week of production has to
    settle, so `scripts/eval_decision.py relation_shadow` applies it, not this.
    """

    def __init__(self, config: dict[str, Any], api_key: str | None = None) -> None:
        self.config = RelationConfig(**config)
        self.questions = load_questions(self.config.questions_path)
        self.api = connect(self.config.timeout, api_key, "Decision relation shadow")

    @property
    def enabled(self) -> bool:
        return self.api is not None

    def ask(self, story: Any, candidate: Any) -> dict[str, Any]:
        assert self.api is not None
        hours = round((story.pub_time_percentile - candidate.pub_time_percentile) / 3600, 1)
        text = relation_input(
            (candidate.annotation_doc.patched_text or "")[: self.config.max_text],
            (story.annotation_doc.patched_text or "")[: self.config.max_text],
            hours,
        )
        reply = self.api.ask(text, self.questions)
        return {
            "clid": candidate.clid,
            "hours": hours,
            **answer_record(reply["answers"]["relation"]),
            "input_tokens": reply["input_tokens"],
        }

    def start(self, story: Any, candidates: Sequence[Any]) -> PendingRelation | None:
        """Send the pairs off; never raises, never waits."""
        if not self.enabled or not candidates:
            return None
        try:
            jobs: dict[Any, Callable[[], Any]] = {
                index: partial(self.ask, story, candidate)
                for index, candidate in enumerate(candidates)
            }
            batch = Batch(jobs, self.config.workers, "Decision relation")
            return PendingRelation(batch, time.monotonic())
        except Exception:
            logging.exception("Decision relation shadow could not start")
            return None

    def collect(self, pending: PendingRelation | None) -> dict[str, Any] | None:
        if pending is None:
            return None
        try:
            record = pending.collect(self.config.wait_seconds)
        except Exception:
            logging.exception("Decision relation shadow could not collect")
            return None
        if record is not None and self.api is not None:
            record["model"] = self.api.model
        return record


def base_relation_record(story: Any, llm: Any, site: str) -> dict[str, Any]:
    """The production half of a relation record, for when Jev filed none.

    The same fields Jev's record opens with, so a report can read either.
    """
    return {
        "time": get_current_ts(),
        "site": site,
        "story": story.cropped_title,
        "story_url": story.annotation_doc.url,
        "llm_verdict": llm.verdict,
        "llm_clid": llm.cluster.clid if llm.cluster is not None else None,
    }
