"""Clusters are stored by a pipeline update, so the oplog gets the difference."""

from typing import Any

from nyan import mongo
from nyan.clusters import Cluster, Clusters
from nyan.mongo import ensure_clusters_indexes, replace_cluster
from pymongo.errors import OperationFailure


class FakeCollection:
    def __init__(self, refuse: str = "") -> None:
        self.updates: list[tuple[Any, Any, bool]] = []
        self.indexes: list[Any] = []
        self.refuse = refuse

    def update_one(self, query: Any, update: Any, upsert: bool = False) -> None:
        self.updates.append((query, update, upsert))

    def create_index(self, keys: Any, **_kwargs: Any) -> None:
        if keys == self.refuse:
            raise OperationFailure("duplicate key")
        self.indexes.append(keys)


def test_the_whole_record_is_stored_as_a_literal() -> None:
    collection = FakeCollection()
    record = {"clid": 7, "headline": "$100 млн", "docs": [{"views": 1}]}
    replace_cluster(collection, record)  # type: ignore[arg-type]
    assert collection.updates == [
        ({"clid": 7}, [{"$replaceWith": {"$literal": record}}], True)
    ]


def test_saving_one_cluster_writes_that_cluster(monkeypatch: Any) -> None:
    collection = FakeCollection()
    monkeypatch.setattr("nyan.clusters.get_clusters_collection", lambda _path: collection)
    cluster = Cluster()
    cluster.clid = 7
    monkeypatch.setattr(cluster, "asdict", lambda: {"clid": 7, "docs": []})
    Clusters().save_one_to_mongo("config.json", cluster)
    assert [query for query, _, _ in collection.updates] == [{"clid": 7}]


def test_a_refused_index_does_not_stop_the_other(monkeypatch: Any) -> None:
    collection = FakeCollection(refuse="clid")
    monkeypatch.setattr(mongo, "get_clusters_collection", lambda _path: collection)
    monkeypatch.setattr(mongo, "_clusters_indexes_checked", set())
    ensure_clusters_indexes("config.json")
    ensure_clusters_indexes("config.json")
    assert collection.indexes == [[("reply_to_clid", 1), ("create_time", 1)]]
