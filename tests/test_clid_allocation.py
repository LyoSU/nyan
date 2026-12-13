"""Cluster ids are issued by the database, so two processes never share one."""

from typing import Any

from nyan.clusters import Cluster, Clusters
from nyan.mongo import next_clid


class FakeClusters:
    def __init__(self, clids: list[int]) -> None:
        self.clids = clids

    def find_one(self, _query: Any, _projection: Any, sort: Any) -> dict[str, Any] | None:
        assert sort == [("clid", -1)]
        return {"clid": max(self.clids)} if self.clids else None


class FakeCounters:
    """`find_one_and_update` with the one pipeline `next_clid` sends."""

    def __init__(self) -> None:
        self.seq: int | None = None

    def find_one_and_update(self, query: Any, pipeline: Any, **kwargs: Any) -> dict[str, Any]:
        assert query == {"_id": "clid"}
        assert kwargs["upsert"] is True
        add = pipeline[0]["$set"]["seq"]["$add"]
        floor = add[0]["$max"][1]
        self.seq = max(self.seq or 0, floor) + add[1]
        return {"_id": "clid", "seq": self.seq}


def test_the_first_id_follows_the_newest_stored_cluster() -> None:
    assert next_clid(FakeCounters(), FakeClusters([60001, 67592])) == 67593


def test_an_empty_database_starts_at_one() -> None:
    assert next_clid(FakeCounters(), FakeClusters([])) == 1


def test_two_processes_sharing_the_database_never_get_the_same_id() -> None:
    # Both load the same window, so both would have counted from 63647.
    counters, stored = FakeCounters(), FakeClusters([63647])
    daemon, worktree_run = Clusters(), Clusters()
    for clusters in (daemon, worktree_run):
        clusters.max_clid = 63647
        clusters.allocate_clid = lambda: next_clid(counters, stored)

    first, second = Cluster(), Cluster()
    daemon.add(first)
    worktree_run.add(second)

    assert (first.clid, second.clid) == (63648, 63649)


def test_a_counter_behind_the_stored_ids_catches_up() -> None:
    # Ids written by the old in-memory counter after the counter last moved.
    counters = FakeCounters()
    counters.seq = 63000
    assert next_clid(counters, FakeClusters([63647])) == 63648


def test_a_file_backed_collection_keeps_its_own_counter() -> None:
    clusters = Clusters()
    cluster = Cluster()
    clusters.add(cluster)
    assert cluster.clid == 60001
