import tempfile
import json
import os
from pathlib import Path

import pytest
import numpy as np
import pytest_check as check

from nyan.annotator import Annotator
from nyan.document import read_documents_file, Document
from nyan.clusterer import Clusterer
from nyan.ranker import Ranker
from nyan.lang_detector import LanguageDetector
from nyan.renderer import Renderer
from nyan.channels import Channels
from nyan.clusters import Clusters
from nyan.util import read_jsonl


@pytest.fixture(autouse=True)
def no_jev_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test reaches TypeSafe, even on a machine that has the key exported.

    The shipped annotator config turns the Jev shadow on, and the snapshot test
    builds the annotator from it: with a key in the shell it would spend money
    and make the snapshot depend on a remote model.
    """
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)


def get_channels_info_path() -> str:
    # Use test-specific channels.json (matches the snapshot test data)
    # if it exists, otherwise fall back to production channels.json
    test_path = "tests/channels.json"
    if os.path.exists(test_path):
        return test_path
    return "channels.json"


@pytest.fixture
def channels_info_path() -> str:
    return get_channels_info_path()


def get_annotator_config_path() -> str:
    return "configs/annotator_config.json"


@pytest.fixture
def annotator_config_path() -> str:
    return get_annotator_config_path()


def get_input_path() -> str:
    return "tests/data/input_docs.jsonl"


@pytest.fixture
def input_path() -> str:
    return get_input_path()


def get_annotator_output_path() -> str:
    return "tests/data/output_docs.jsonl"


@pytest.fixture
def annotator_output_path() -> str:
    return get_annotator_output_path()


@pytest.fixture
def lang_detector() -> LanguageDetector:
    return LanguageDetector("models/lid.176.bin")


def get_ranker_output_path() -> str:
    return "tests/data/output_clusters.jsonl"


@pytest.fixture
def ranker_output_path() -> str:
    return get_ranker_output_path()


def get_clusterer_config_path() -> str:
    return "configs/clusterer_config.json"


@pytest.fixture
def clusterer_config_path() -> str:
    return get_clusterer_config_path()


def get_ranker_config_path() -> str:
    return "configs/test_ranker_config.json"


@pytest.fixture
def ranker_config_path() -> str:
    return get_ranker_config_path()


def get_renderer_config_path() -> str:
    """The shipped renderer config with the presentation flags taken out.

    Production turns the presentation on in `configs/renderer_config.json`.
    The tests that use this path describe the post as it is without those
    flags, and the tests of the presentation set the flags they need
    themselves, so neither should change when the shipped config does.
    """
    with open("configs/renderer_config.json") as r:
        config = json.load(r)
    config.pop("presentation", None)
    handle, path = tempfile.mkstemp(prefix="renderer_config_", suffix=".json")
    with os.fdopen(handle, "w") as w:
        json.dump(config, w)
    return path


@pytest.fixture
def renderer_config_path() -> str:
    return get_renderer_config_path()


@pytest.fixture
def channels(channels_info_path) -> Channels:
    return Channels(channels_info_path)


def build_snapshot_annotator(config_path: str, channels: Channels, tmp_dir: Path) -> Annotator:
    """The shipped annotator, minus the student model and the clustering encoder.

    The snapshot was taken with the older category head, and CI has no student
    model to download, so there it falls back to that head anyway. Removing the
    section here makes a machine that does have the model take the same path,
    instead of the snapshot passing in CI and failing on every laptop.

    `scripts/refresh_snapshots.py` builds its annotator here too: a snapshot
    written with the student in and checked with the student out can never match.
    """
    with open(config_path) as r:
        config = json.load(r)
    config.pop("student", None)
    # Taken with e5 alone, like everything the snapshot clusters: BGE-M3 is
    # 2.3 GB to download, and the clusterer falls back to e5 at its own
    # threshold for documents that have no clustering vector.
    config.pop("clustering_embedder", None)
    path = tmp_dir / "annotator_config.json"
    path.write_text(json.dumps(config))
    return Annotator(str(path), channels)


@pytest.fixture
def annotator(annotator_config_path, channels, tmp_path) -> Annotator:
    return build_snapshot_annotator(annotator_config_path, channels, tmp_path)


@pytest.fixture
def clusterer(clusterer_config_path) -> Clusterer:
    return Clusterer(clusterer_config_path)


@pytest.fixture
def ranker(ranker_config_path) -> Ranker:
    return Ranker(ranker_config_path)


@pytest.fixture
def renderer(renderer_config_path, channels) -> Renderer:
    return Renderer(renderer_config_path, channels)


@pytest.fixture
def input_docs(input_path) -> list[Document]:
    return read_documents_file(input_path)


@pytest.fixture
def output_docs(annotator_output_path) -> list[Document]:
    return read_documents_file(annotator_output_path)


@pytest.fixture
def output_clusters(ranker_output_path) -> Clusters:
    return Clusters.load(ranker_output_path)


@pytest.fixture
def compare_docs():
    def _compare_docs(
        predicted_doc: Document,
        canonical_doc: Document,
        is_short: bool = False
    ):
        purl = predicted_doc.url
        curl = canonical_doc.url
        assert purl == curl, f"Different docs: {purl} vs {curl}"
        pred_dict = predicted_doc.asdict(is_short=is_short)
        canon_dict = canonical_doc.asdict(is_short=is_short)
        diff = {}
        for key, pred_value in pred_dict.items():
            canon_value = canon_dict[key]
            if key == "embedding":
                np.testing.assert_allclose(pred_value, canon_value, atol=0.0001)
                continue
            if key == "category_scores":
                for key, p in pred_value.items():
                    c = canon_value[key]
                    np.testing.assert_almost_equal(
                        actual=p,
                        desired=c,
                        decimal=3,
                        err_msg=f"{key}: {p} vs {c}"
                    )
                continue
            if (
                isinstance(pred_value, (list, tuple))
                and isinstance(canon_value, (list, tuple))
                and list(pred_value) == list(canon_value)
            ):
                # JSON has no tuples, so a field defaulting to () is written as
                # [] and read back as a list. That round trip is not a
                # difference between two documents — and treating it as one is
                # what kept this test red no matter which side was regenerated.
                continue
            if pred_value != canon_value:
                diff[key] = (pred_value, canon_value)
        check.is_false(diff, f"Diff in keys {','.join(diff.keys())} in doc '{curl}'")
        for key, (pv, cv) in diff.items():
            check.is_true(False, f"Diff in '{key}': '{pv}' vs canonical '{cv}'")
        return diff
    return _compare_docs


@pytest.fixture
def image_data() -> list[dict[str, str]]:
    """Pictures on the open web for the vision tests, where a list of them exists.

    The list is under the ignored `data/` and was never committed, so in CI the
    two tests that fetch real pictures errored on a missing file. They need the
    network and a picture host that answers, which a build should not hang on,
    so without the list they are skipped and say why.
    """
    path = "tests/data/images.jsonl"
    if not os.path.exists(path):
        pytest.skip(f"{path} is not in the repository: these tests fetch real pictures")
    return list(read_jsonl(path))
