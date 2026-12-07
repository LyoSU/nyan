"""Pick the clusterer's distance threshold for a new clustering vector space.

The same window is clustered twice by the real `Clusterer` — once on the e5
vectors at their production threshold, once on the new vectors at each
candidate threshold — and the two are compared by what a reader would see: how
many stories several channels wrote, how big they get, and which ones the two
spaces cut differently.

Inputs are an export of one window of production: `meta.json`, a list of
documents (url, channel_id, channel_title, pub_time, patched_text, language,
category, issue, images), and two `.npy` matrices of L2-normalised vectors,
row-aligned with it. Image vectors are not part of the export, so the image
bonus is off on both sides alike.

    python scripts/calibrate_clustering_embedder.py meta.json e5.npy bge.npy \
        --thresholds 0.30,0.32,0.34,0.35,0.36,0.38,0.40 --spot-check 12

Calibrated on 2026-12-08 for BGE-M3 (see `Clusterer.select_vectors`).
"""

import argparse
import json
import os
import tempfile
from collections import Counter
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering  # type: ignore

from nyan.clusterer import Clusterer
from nyan.document import Document


def load_docs(meta_path: str) -> list[Document]:
    with open(meta_path) as r:
        records = json.load(r)
    docs = []
    for record in records:
        url = record["url"]
        docs.append(
            Document(
                url=url,
                channel_id=record["channel_id"],
                post_id=int(url.rsplit("/", 1)[-1]) if url.rsplit("/", 1)[-1].isdigit() else 0,
                views=0,
                pub_time=int(record["pub_time"]),
                channel_title=record.get("channel_title") or "",
                patched_text=record.get("patched_text"),
                language=record.get("language"),
                category=record.get("category"),
                issue=record.get("issue"),
            )
        )
    return docs


def make_clusterer(config_path: str) -> Clusterer:
    with open(config_path) as r:
        config = json.load(r)
    config["distances"]["image_bonus"] = 0.0
    handle, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(handle, "w") as w:
        json.dump(config, w)
    return Clusterer(path)


def cluster(distances: np.ndarray, config: dict[str, Any], threshold: float) -> list[int]:
    params = {**config["clustering"], "distance_threshold": threshold}
    return AgglomerativeClustering(**params).fit_predict(distances).tolist()


def groups(docs: list[Document], labels: list[int]) -> dict[int, list[int]]:
    by_label: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        by_label.setdefault(label, []).append(index)
    return by_label


def channels_of(docs: list[Document], indices: list[int]) -> int:
    return len({docs[i].channel_id for i in indices})


def stats(docs: list[Document], labels: list[int]) -> dict[str, Any]:
    multi = [g for g in groups(docs, labels).values() if channels_of(docs, g) >= 2]
    sizes = [channels_of(docs, g) for g in multi]
    buckets = Counter(
        "2" if s == 2 else "3-4" if s <= 4 else "5-9" if s <= 9 else "10-19" if s <= 19 else "20+"
        for s in sizes
    )
    return {
        "multi": len(multi),
        "docs_in_multi": sum(len(g) for g in multi),
        "3+": sum(1 for s in sizes if s >= 3),
        "max_channels": max(sizes, default=0),
        "max_docs": max((len(g) for g in multi), default=0),
        "buckets": {key: buckets.get(key, 0) for key in ("2", "3-4", "5-9", "10-19", "20+")},
    }


def co_clustered_pairs(docs: list[Document], labels: list[int]) -> set[tuple[int, int]]:
    """Cross-channel pairs that share a cluster."""
    pairs = set()
    for indices in groups(docs, labels).values():
        for a_pos, a in enumerate(indices):
            for b in indices[a_pos + 1 :]:
                if docs[a].channel_id != docs[b].channel_id:
                    pairs.add((a, b))
    return pairs


def show(docs: list[Document], indices: list[int], title: str, limit: int = 8) -> None:
    print(f"  {title}: {len(indices)} docs, {channels_of(docs, indices)} channels")
    for i in sorted(indices, key=lambda i: docs[i].pub_time)[:limit]:
        text = " ".join((docs[i].patched_text or "").split())[:110]
        print(f"    [{docs[i].channel_id[:18]:18}] {text}")
    if len(indices) > limit:
        print(f"    ... {len(indices) - limit} more")


def spot_check(
    docs: list[Document], old: list[int], new: list[int], count: int
) -> None:
    """The multi-channel clusters of either side that the other cuts most differently."""
    old_groups, new_groups = groups(docs, old), groups(docs, new)
    rows = []
    for side, mine, theirs, their_labels in (
        ("e5", old_groups, new_groups, new),
        ("new", new_groups, old_groups, old),
    ):
        for indices in mine.values():
            if channels_of(docs, indices) < 2:
                continue
            overlap = Counter(their_labels[i] for i in indices)
            best, shared = overlap.most_common(1)[0]
            union = len(set(indices) | set(theirs[best]))
            rows.append((shared / union, -len(indices), side, indices, theirs[best]))
    rows.sort(key=lambda row: (row[0], row[1]))
    for jaccard, _, side, indices, other in rows[:count]:
        other_side = "new" if side == "e5" else "e5"
        print(f"\n--- {side} cluster, best {other_side} match Jaccard {jaccard:.2f}")
        show(docs, indices, side)
        show(docs, other, f"its best {other_side} match")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("meta_path")
    parser.add_argument("baseline_vectors", help="e5, row-aligned with meta")
    parser.add_argument("new_vectors", help="the candidate space, row-aligned with meta")
    parser.add_argument("--config", default="configs/clusterer_config.json")
    parser.add_argument("--baseline-threshold", type=float, default=0.1)
    parser.add_argument("--thresholds", default="0.30,0.32,0.34,0.35,0.36,0.38,0.40")
    parser.add_argument("--spot-check", type=int, default=12)
    parser.add_argument(
        "--spot-threshold", type=float, default=None, help="defaults to the closest by count"
    )
    args = parser.parse_args()

    docs = load_docs(args.meta_path)
    baseline = np.load(args.baseline_vectors).astype(np.float32)
    candidate = np.load(args.new_vectors).astype(np.float32)
    assert len(docs) == len(baseline) == len(candidate)

    clusterer = make_clusterer(args.config)
    config = clusterer.config
    base_labels = cluster(
        clusterer.calc_distances(docs, baseline), config, args.baseline_threshold
    )
    base_stats = stats(docs, base_labels)
    base_pairs = co_clustered_pairs(docs, base_labels)
    print(f"{len(docs)} documents, {len({d.channel_id for d in docs})} channels")
    print(f"e5 @ {args.baseline_threshold}: {base_stats}, {len(base_pairs)} cross-channel pairs")

    candidate_distances = clusterer.calc_distances(docs, candidate)
    results = {}
    thresholds = [float(t) for t in args.thresholds.split(",")]
    if args.spot_threshold is not None and args.spot_threshold not in thresholds:
        thresholds.append(args.spot_threshold)
    for threshold in thresholds:
        labels = cluster(candidate_distances, config, threshold)
        result = stats(docs, labels)
        pairs = co_clustered_pairs(docs, labels)
        results[threshold] = (labels, result)
        print(
            f"new @ {threshold:.3f}: {result}, {len(pairs)} cross-channel pairs, "
            f"{len(pairs & base_pairs)} shared with e5"
        )

    if args.spot_check:
        spot = args.spot_threshold
        if spot is None:
            spot = min(
                results, key=lambda t: abs(results[t][1]["multi"] - base_stats["multi"])
            )
        print(f"\n=== Spot check: e5 @ {args.baseline_threshold} vs new @ {spot}")
        spot_check(docs, base_labels, results[spot][0], args.spot_check)


if __name__ == "__main__":
    main()
