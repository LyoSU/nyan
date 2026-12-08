from nyan.document import CURRENT_VERSION, Document, read_annotated_documents_mongo
from nyan.util import normalize_url


def make_doc(**kwargs) -> Document:
    fields = dict(
        url="https://t.me/uniannet/1",
        channel_id="uniannet",
        post_id=1,
        views=100,
        pub_time=1000,
        text="Якийсь достатньо довгий текст новини",
    )
    fields.update(kwargs)
    return Document(**fields)


def test_reannotation_not_needed_when_nothing_changed():
    stored = make_doc(issue="main", groups={"main": "blue"}, version=CURRENT_VERSION)
    assert not stored.is_reannotation_needed(make_doc(), is_known_channel=True)


def test_reannotation_needed_when_text_changed():
    stored = make_doc(issue="main", groups={"main": "blue"}, version=CURRENT_VERSION)
    assert stored.is_reannotation_needed(make_doc(text="Інший текст"), is_known_channel=True)


def test_reannotation_needed_when_annotation_lost_its_channel():
    """A stored annotation of a configured channel that carries no channel data.

    This is what the crawler wrote during the 2026-07-25 incident: the version
    and the text match, so the old check saw nothing wrong, and the document
    stayed unusable forever — `is_discarded()` drops anything without an issue.
    """
    stored = make_doc(issue=None, groups={}, version=CURRENT_VERSION)
    assert stored.is_reannotation_needed(make_doc(), is_known_channel=True)


def test_no_reannotation_loop_for_channels_absent_from_config():
    """The same empty annotation is correct when the channel is not configured.

    Re-annotating it would recompute an embedding on every iteration and still
    produce nothing, because there is no channel to take an issue from.
    """
    stored = make_doc(issue=None, groups={}, version=CURRENT_VERSION)
    assert not stored.is_reannotation_needed(make_doc(), is_known_channel=False)


class FakeAnnotatedCollection:
    """Answers `find({"url": {"$in": [...]}})` from a dict and records what was asked."""

    def __init__(self, records: list[dict]) -> None:
        self.records = {r["url"]: r for r in records}
        self.asked: list[str] = []

    def find(self, query: dict) -> list[dict]:
        urls = query["url"]["$in"]
        self.asked += urls
        return [dict(self.records[u]) for u in urls if u in self.records]


def stored_record(post_id: int) -> dict:
    doc = make_doc(
        url=f"https://t.me/uniannet/{post_id}",
        post_id=post_id,
        issue="main",
        groups={"main": "blue"},
        version=CURRENT_VERSION,
        embedding=[1.0, 0.0],
        patched_text="Якийсь достатньо довгий текст новини",
    )
    record = doc.asdict()
    record["url"] = normalize_url(doc.url)
    return record


def test_cached_annotations_are_not_read_from_mongo_again(monkeypatch):
    collection = FakeAnnotatedCollection([stored_record(1), stored_record(2)])
    monkeypatch.setattr("nyan.document.get_annotated_documents_collection", lambda path: collection)
    cache: dict = {}
    docs = [make_doc(url=f"https://t.me/uniannet/{i}", post_id=i) for i in (1, 2, 3)]

    done, todo = read_annotated_documents_mongo("mongo.json", docs, cache=cache)
    assert len(done) == 2 and len(todo) == 1
    assert len(collection.asked) == 3

    collection.asked.clear()
    done, todo = read_annotated_documents_mongo("mongo.json", docs[1:], cache=cache)
    assert len(done) == 1 and len(todo) == 1
    assert collection.asked == [normalize_url(docs[2].url)], "only the url never found is asked again"
    assert set(cache) == {normalize_url(docs[1].url)}, "the cache keeps this call's records only"


def test_a_document_does_not_share_lists_with_the_cached_record(monkeypatch):
    collection = FakeAnnotatedCollection([stored_record(1)])
    monkeypatch.setattr("nyan.document.get_annotated_documents_collection", lambda path: collection)
    cache: dict = {}
    docs = [make_doc()]

    done, _ = read_annotated_documents_mongo("mongo.json", docs, cache=cache)
    done[0].embedding.append(9.0)

    done, _ = read_annotated_documents_mongo("mongo.json", docs, cache=cache)
    assert done[0].embedding == [1.0, 0.0]


def test_a_video_without_a_still_does_not_ask_for_annotation_again():
    stored = make_doc(issue="main", groups={"main": "blue"}, version=CURRENT_VERSION)
    fresh = make_doc(videos=("a.mp4",), video_thumbs=("",))
    assert not stored.is_reannotation_needed(fresh, is_known_channel=True)


def test_a_video_whose_still_was_never_embedded_asks_for_annotation_again():
    stored = make_doc(issue="main", groups={"main": "blue"}, version=CURRENT_VERSION)
    fresh = make_doc(videos=("a.mp4",), video_thumbs=("thumb-a.jpg",))
    assert stored.is_reannotation_needed(fresh, is_known_channel=True)
