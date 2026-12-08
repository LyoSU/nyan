"""The second text vector, the one the clusterer groups posts by.

Everything here runs on fake encoders: the real one is BGE-M3, 2.3 GB to
download, and none of these checks are about what it computes — only about
where its vectors go, where they do not, and that they never meet e5's.
"""

import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from nyan.annotator import Annotator
from nyan.clusterer import Clusterer
from nyan.clusters import Cluster
from nyan.daemon import Daemon
from nyan.document import Document
from nyan import embedder as embedder_module
from nyan.embedder import Embedder


BGE = "bge_m3"


def make_doc(
    channel_id: str,
    pub_time: int = 1000,
    embedding: list[float] | None = None,
    clustering: list[float] | None = None,
    key: str | None = BGE,
    category: str | None = "politics",
) -> Document:
    return Document(
        url=f"https://t.me/{channel_id}/{pub_time}",
        channel_id=channel_id,
        post_id=pub_time,
        views=10,
        pub_time=pub_time,
        issue="main",
        groups={"main": "blue"},
        patched_text=f"Достатньо довгий текст новини від {channel_id}",
        category=category,
        embedding=embedding or [1.0, 0.0, 0.0, 0.0],
        clustering_embedding=clustering,
        clustering_embedding_key=key if clustering else None,
    )


# Embedder


class FakeTokenizer:
    def __call__(self, batch: list[str], **kwargs: Any) -> Any:
        ids = torch.ones((len(batch), 3), dtype=torch.long)
        inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        return SimpleNamespace(to=lambda device: inputs, **inputs)


class FakeModel(torch.nn.Module):
    """Hidden states where the first token and the rest point different ways."""

    config = SimpleNamespace(hidden_size=2)
    device = torch.device("cpu")

    def forward(self, **inputs: Any) -> Any:
        count = inputs["input_ids"].shape[0]
        hidden = torch.tensor([[3.0, 0.0], [0.0, 1.0], [0.0, 1.0]]).repeat(count, 1, 1)
        return SimpleNamespace(last_hidden_state=hidden, pooler_output=None)


@pytest.fixture
def fake_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        embedder_module.AutoModel, "from_pretrained", lambda name: FakeModel()
    )
    monkeypatch.setattr(
        embedder_module.AutoTokenizer, "from_pretrained", lambda name: FakeTokenizer()
    )


def test_cls_pooling_takes_the_first_token_normalised(fake_transformers: None) -> None:
    """BGE-M3's dense vector is its [CLS] state, L2-normalised."""
    embedder = Embedder("fake", pooling_method="cls", device="cpu")

    vectors = embedder(["перший", "другий"])

    assert vectors.shape == (2, 2)
    np.testing.assert_allclose(vectors.numpy(), [[1.0, 0.0], [1.0, 0.0]], atol=1e-6)


def test_mean_pooling_is_unchanged(fake_transformers: None) -> None:
    """e5 averages the tokens; the same states give a different vector."""
    embedder = Embedder("fake", pooling_method="mean", device="cpu")

    vector = embedder(["текст"]).numpy()[0]

    np.testing.assert_allclose(vector, np.array([1.0, 2.0 / 3.0]) / np.hypot(1.0, 2.0 / 3.0))


# Document


def test_the_clustering_vector_survives_a_round_trip_through_storage() -> None:
    doc = make_doc("a", clustering=[0.0, 1.0, 0.0])

    loaded = Document.deserialize(doc.serialize())

    assert loaded.clustering_embedding == [0.0, 1.0, 0.0]
    assert loaded.clustering_embedding_key == BGE
    assert loaded.embedding == doc.embedding


def test_an_annotation_stored_before_the_field_loads_without_it() -> None:
    record = make_doc("a").asdict()
    record.pop("clustering_embedding")
    record.pop("clustering_embedding_key")

    loaded = Document.fromdict(record)

    assert loaded.clustering_embedding is None
    assert loaded.clustering_embedding_key is None


def test_stored_clusters_carry_no_clustering_vectors() -> None:
    """Nothing after the clusterer reads them; e5's stays, since relations do."""
    cluster = Cluster()
    cluster.add(make_doc("a", clustering=[0.0, 1.0, 0.0]))

    record = cluster.asdict()

    assert all("clustering_embedding" not in doc for doc in record["docs"])
    assert "clustering_embedding" not in record["first_doc"]
    assert "clustering_embedding" not in record["annotation_doc"]
    assert record["annotation_doc"]["embedding"] == [1.0, 0.0, 0.0, 0.0]


# Clusterer


def make_clusterer(tmp_path: Any) -> Clusterer:
    config = {
        "clustering": {
            "n_clusters": None,
            "metric": "precomputed",
            "linkage": "average",
            "distance_threshold": 0.1,
        },
        "distance_thresholds": {BGE: 0.35, "multilingual_e5_base": 0.1},
        "distances": {},
    }
    path = tmp_path / "clusterer.json"
    path.write_text(json.dumps(config))
    return Clusterer(str(path))


# Two posts e5 sees as one template (cosine 1) while the clustering model sees
# two different events, and a third that both see as the first one's story.
SAME_TEMPLATE = [1.0, 0.0, 0.0, 0.0]
EVENT_A = [1.0, 0.0, 0.0]
EVENT_A_TOO = [0.9, 0.3, 0.0]  # cosine ≈ 0.95 with EVENT_A
EVENT_B = [0.0, 0.0, 1.0]


def test_the_clusterer_groups_by_the_clustering_vectors_at_their_threshold(
    tmp_path: Any,
) -> None:
    clusterer = make_clusterer(tmp_path)
    docs = [
        make_doc("a", embedding=SAME_TEMPLATE, clustering=EVENT_A),
        make_doc("b", embedding=SAME_TEMPLATE, clustering=EVENT_A_TOO),
        make_doc("c", embedding=SAME_TEMPLATE, clustering=EVENT_B),
    ]

    vectors, key = clusterer.select_vectors(docs)
    clusters = clusterer(docs)

    assert key == BGE
    assert vectors.shape == (3, 3)
    assert clusterer.threshold(key) == 0.35
    groups = sorted(sorted(doc.channel_id for doc in c.docs) for c in clusters)
    assert groups == [["a", "b"], ["c"]]


def test_one_document_without_the_vector_sends_the_window_back_to_e5(
    tmp_path: Any,
) -> None:
    """Never a matrix holding both models' vectors, and e5 at e5's threshold."""
    clusterer = make_clusterer(tmp_path)
    docs = [
        make_doc("a", embedding=SAME_TEMPLATE, clustering=EVENT_A),
        make_doc("b", embedding=SAME_TEMPLATE, clustering=EVENT_A_TOO),
        make_doc("c", embedding=SAME_TEMPLATE),
    ]

    vectors, key = clusterer.select_vectors(docs)

    assert key == "multilingual_e5_base"
    assert vectors.shape == (3, 4)
    np.testing.assert_array_equal(vectors, np.array([SAME_TEMPLATE] * 3))
    assert clusterer.threshold(key) == 0.1
    assert len(clusterer(docs)) == 1


def test_vectors_of_two_clustering_models_are_never_compared(tmp_path: Any) -> None:
    clusterer = make_clusterer(tmp_path)
    docs = [
        make_doc("a", clustering=EVENT_A),
        make_doc("b", clustering=EVENT_A_TOO, key="some_other_model"),
    ]

    _, key = clusterer.select_vectors(docs)

    assert key == "multilingual_e5_base"


def test_a_clustering_model_without_a_threshold_is_not_trusted(tmp_path: Any) -> None:
    clusterer = make_clusterer(tmp_path)
    docs = [
        make_doc("a", clustering=EVENT_A, key="untuned"),
        make_doc("b", clustering=EVENT_A_TOO, key="untuned"),
    ]

    _, key = clusterer.select_vectors(docs)

    assert key == "multilingual_e5_base"


def test_the_shipped_config_knows_both_spaces() -> None:
    clusterer = Clusterer("configs/clusterer_config.json")

    assert clusterer.threshold(BGE) == 0.35
    assert clusterer.threshold("multilingual_e5_base") == 0.1


# Annotator


class FakeEmbedder:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def __call__(self, texts: list[str]) -> torch.Tensor:
        self.seen += texts
        return torch.tensor([[0.0, 1.0, 0.0]] * len(texts))


def clustering_annotator() -> tuple[Annotator, FakeEmbedder]:
    """Only the clustering encoder, built without `__init__` like the others."""
    annotator = object.__new__(Annotator)
    fake = FakeEmbedder()
    annotator.clustering_embedder = fake  # type: ignore[assignment]
    annotator.clustering_embedding_key = BGE
    return annotator, fake


def test_missing_and_foreign_clustering_vectors_are_filled_in_one_batch() -> None:
    annotator, fake = clustering_annotator()
    missing = make_doc("a")
    foreign = make_doc("b", clustering=[1.0, 0.0], key="old_model")
    current = make_doc("c", clustering=[0.5, 0.5, 0.0])
    not_news = make_doc("d", category="not_news")

    filled = annotator.fill_clustering_embeddings([missing, foreign, current, not_news])

    assert filled == [missing, foreign]
    assert len(fake.seen) == 2
    assert fake.seen[0] == missing.patched_text
    for doc in (missing, foreign):
        assert doc.clustering_embedding == [0.0, 1.0, 0.0]
        assert doc.clustering_embedding_key == BGE
    assert current.clustering_embedding == [0.5, 0.5, 0.0]
    assert not_news.clustering_embedding is None
    # e5's vector is not touched.
    assert missing.embedding == [1.0, 0.0, 0.0, 0.0]


def test_without_a_clustering_encoder_nothing_is_filled() -> None:
    annotator = object.__new__(Annotator)
    annotator.clustering_embedder = None

    assert annotator.fill_clustering_embeddings([make_doc("a")]) == []


def test_the_daemon_fills_cached_annotations_and_writes_them_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Annotations from before the deploy are still in the window for a day."""
    cached = make_doc("a")
    fresh_input = make_doc("b")
    written: list[list[Document]] = []

    class FakeAnnotator:
        def __init__(self) -> None:
            self.inner, _ = clustering_annotator()

        def fill_clustering_embeddings(self, docs: list[Document]) -> list[Document]:
            return self.inner.fill_clustering_embeddings(docs)

        def __call__(self, docs: list[Document]) -> list[Document]:
            self.inner.fill_clustering_embeddings(docs)
            return docs

        def postprocess(self, docs: list[Document]) -> list[Document]:
            return docs

    monkeypatch.setattr(
        "nyan.daemon.read_annotated_documents_mongo",
        lambda path, docs, channels, cache: ([cached], [fresh_input]),
    )
    monkeypatch.setattr(
        "nyan.daemon.write_annotated_documents_mongo",
        lambda path, docs: written.append(list(docs)),
    )
    monkeypatch.setattr("nyan.daemon.prune_annotated_documents_mongo", lambda *a: 0)
    daemon = object.__new__(Daemon)
    daemon.annotator = FakeAnnotator()  # type: ignore[assignment]
    daemon.channels = None  # type: ignore[assignment]
    daemon.annotation_cache = {}

    docs = daemon.annotate_documents([cached, fresh_input], "mongo.json")

    assert all(doc.clustering_embedding_key == BGE for doc in docs)
    assert written[0] == [cached]
    assert written[1] == [fresh_input]
