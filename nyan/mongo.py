import json
import logging
from functools import cache
from typing import Any

from pymongo import MongoClient, ReturnDocument
from pymongo.errors import PyMongoError
from pymongo.database import Database
from pymongo.collection import Collection


def read_config(mongo_config_path: str) -> dict[str, Any]:
    with open(mongo_config_path) as r:
        mongo_config: dict[str, Any] = json.load(r)
    return mongo_config


@cache
def get_database(mongo_config_path: str) -> Database[dict[str, Any]]:
    """The database handle for a config file, built once per process.

    MongoClient owns a connection pool and is meant to be long-lived. Creating
    one per collection lookup — which the daemon did on every iteration —
    leaks pools and sockets, because nothing ever closes them.
    """
    mongo_config = read_config(mongo_config_path)
    client: MongoClient[dict[str, Any]] = MongoClient(**mongo_config["client"])
    database_name: str = mongo_config["database_name"]
    return client[database_name]


def get_collection(
    mongo_config_path: str, config_key: str, default: str
) -> Collection[dict[str, Any]]:
    collection_name: str = read_config(mongo_config_path).get(config_key, default)
    return get_database(mongo_config_path)[collection_name]


def get_documents_collection(mongo_config_path: str) -> Collection[dict[str, Any]]:
    return get_collection(mongo_config_path, "documents_collection_name", "documents")


def get_annotated_documents_collection(
    mongo_config_path: str,
) -> Collection[dict[str, Any]]:
    return get_collection(
        mongo_config_path,
        "annotated_documents_collection_name",
        "annotated_documents",
    )


def get_clusters_collection(mongo_config_path: str) -> Collection[dict[str, Any]]:
    return get_collection(mongo_config_path, "clusters_collection_name", "clusters")


def get_memes_collection(mongo_config_path: str) -> Collection[dict[str, Any]]:
    return get_collection(mongo_config_path, "memes_collection_name", "memes")


def get_topics_collection(mongo_config_path: str) -> Collection[dict[str, Any]]:
    return get_collection(mongo_config_path, "topics_collection_name", "topics")


def get_channel_graph_collection(mongo_config_path: str) -> Collection[dict[str, Any]]:
    """Which channels behave as one voice, one document per channel.

    Built by `scripts/build_channel_graph.py` over months of clusters, because
    the question it answers is invisible in any single one: two channels that
    always carry the same event within seconds of each other are one source
    whether or not a given post proves it. A story page reading «56 джерел» needs
    that to avoid presenting a clone network as fifty-six confirmations.

    Derived data, and rebuildable from `clusters` at any time — so it is written
    with plain upserts and nothing depends on it surviving.
    """
    return get_collection(
        mongo_config_path, "channel_graph_collection_name", "channel_graph"
    )


def get_post_history_collection(mongo_config_path: str) -> Collection[dict[str, Any]]:
    """View counts over time, one document per post per hour.

    `documents` keeps the newest measurement of a post and nothing else, because
    a crawl overwrites the fields it re-reads. That is enough to say how far a
    post travelled and useless for saying how fast: a story carried by fifty
    channels in ten minutes and one carried by fifty over two days are the same
    number there. The rate is the more honest figure of the two — views as
    crawled are a floor, sampled minutes after publication, while their
    *derivative* survives that bias because both samples are biased the same way.

    Bucketed to the hour, like `channel_stats`, so a post re-read every five
    minutes leaves one row an hour rather than twelve.
    """
    return get_collection(
        mongo_config_path, "post_history_collection_name", "post_history"
    )


def get_channel_stats_collection(mongo_config_path: str) -> Collection[dict[str, Any]]:
    """Subscriber counts over time, one document per channel per hour.

    Separate from `documents` because it answers a different kind of question:
    documents are what a channel said, this is how big its audience was while it
    said it. Together they give reach per subscriber, which is the only view
    figure that compares one channel to another.
    """
    return get_collection(
        mongo_config_path, "channel_stats_collection_name", "channel_stats"
    )


def get_relation_shadow_collection(mongo_config_path: str) -> Collection[dict[str, Any]]:
    """Jev's verdict beside the LLM judge's, one document per question asked.

    Written by `JevRelationShadow` and read by nothing that decides anything:
    it is the week of evidence for or against replacing the judge, and can be
    dropped once that is settled.
    """
    return get_collection(
        mongo_config_path, "relation_shadow_collection_name", "relation_shadow"
    )


def get_rank_shadow_collection(mongo_config_path: str) -> Collection[dict[str, Any]]:
    """Stories the student-aware ranker would have published or held, one per change.

    Written by `RankShadow` and read by `scripts/rank_shadow.py`; decides
    nothing, and can be dropped once the signals are either in the ranker or out.
    """
    return get_collection(mongo_config_path, "rank_shadow_collection_name", "rank_shadow")


CLID_COUNTER_ID = "clid"


def get_counters_collection(mongo_config_path: str) -> Collection[dict[str, Any]]:
    return get_collection(mongo_config_path, "counters_collection_name", "counters")


def next_clid(
    counters: Collection[dict[str, Any]], clusters: Collection[dict[str, Any]]
) -> int:
    """A cluster id no other process has been or will be given.

    The id used to come from `Clusters.max_clid`, a counter in the memory of
    whichever process held it, seeded from the clusters that process happened to
    load. Two processes writing to one database — a second daemon, a worktree run
    against production — each counted up from the same maximum and handed out
    the same ids. The clusters are written with `replace_one(upsert=True)` keyed
    on `clid`, so the later story silently replaced the earlier one: the
    channel's link to «Іспанія відповіла Трампу…» opened a story about a border
    checkpoint, and with both processes re-saving their own version the document
    flipped between the two, which the site's five-minute page cache turned into
    a redirect loop that Search Console reported on 202 URLs.

    One atomic update now issues every id. It also takes the largest `clid`
    already stored as a floor, so the counter needs no seeding, and a database
    whose ids were written by the old in-memory counter (or restored from a
    dump) can never be handed one of them again.
    """
    newest = clusters.find_one({}, {"clid": 1}, sort=[("clid", -1)])
    floor = int(newest["clid"]) if newest and newest.get("clid") is not None else 0
    doc = counters.find_one_and_update(
        {"_id": CLID_COUNTER_ID},
        [{"$set": {"seq": {"$add": [{"$max": [{"$ifNull": ["$seq", 0]}, floor]}, 1]}}}],
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )
    assert doc is not None
    return int(doc["seq"])


def replace_cluster(clusters: Collection[dict[str, Any]], record: dict[str, Any]) -> None:
    """Make the stored cluster equal to `record`, or insert it, keyed on `clid`.

    The same result as `replace_one(upsert=True)`, `_id` included, written as a
    pipeline because of what the oplog gets. A replacement logs the whole
    document, 400 KB of mostly unchanged vectors, for a view count that moved;
    for a pipeline the server compares the two versions and logs the difference.

    `$literal` keeps the record data: without it a headline starting with `$`
    would be read as a field path.
    """
    clusters.update_one(
        {"clid": record["clid"]}, [{"$replaceWith": {"$literal": record}}], upsert=True
    )


_clusters_indexes_checked: set[str] = set()


def ensure_clusters_indexes(mongo_config_path: str) -> None:
    """The indexes on `clusters` that code depends on, built once per process.

    The unique one on `clid` keeps two documents from sharing an id. It cannot
    stop a write from overwriting a story, which is why ids come from
    `next_clid`; it makes the lookup the site does on every story page a single
    document by construction.

    The one on `reply_to_clid` is for the site, which asks for the posts that
    answer a story on every story page. Without it that question reads every
    cluster of three days, vectors included, to find none or one.

    A refused index (duplicates already stored, say) is logged rather than
    allowed to stop the daemon.
    """
    if mongo_config_path in _clusters_indexes_checked:
        return
    _clusters_indexes_checked.add(mongo_config_path)
    collection = get_clusters_collection(mongo_config_path)
    try:
        collection.create_index("clid", unique=True, name="clid_unique")
    except PyMongoError:
        logging.exception("Could not create a unique index on clusters.clid")
    try:
        collection.create_index([("reply_to_clid", 1), ("create_time", 1)])
    except PyMongoError:
        logging.exception("Could not create an index on clusters.reply_to_clid")
