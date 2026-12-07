import json
import logging
import os
from collections import Counter, defaultdict
from typing import Any, cast
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit  # type: ignore
from sklearn.cluster import AgglomerativeClustering  # type: ignore
from sklearn.metrics import pairwise_distances  # type: ignore

from nyan.clusters import Cluster
from nyan.document import Document
from nyan.util import normalize_url


MIN_DISTANCE = 0.0
MAX_DISTANCE = 1.0

# Images are only treated as evidence of the same story when both posts carry
# few enough of them that the match cannot be coincidental.
MAX_MATCHED_IMAGES = 2


class Clusterer:
    def __init__(self, config_path: str):
        assert os.path.exists(config_path)
        with open(config_path) as r:
            self.config: dict[str, Any] = json.load(r)

    def __call__(
        self, docs: list[Document], published: Mapping[str, int] | None = None
    ) -> list[Cluster]:
        assert docs, "No docs for clusterer"

        # AgglomerativeClustering requires at least two samples, and a lone
        # document has nothing to be grouped with anyway. Without this the whole
        # iteration fails whenever filtering leaves exactly one document.
        if len(docs) == 1:
            cluster = Cluster()
            cluster.add(docs[0])
            return [cluster]

        vectors, key = self.select_vectors(docs)
        distances = self.calc_distances(docs, vectors)

        clustering = AgglomerativeClustering(
            **{**self.config["clustering"], "distance_threshold": self.threshold(key)}
        )
        labels = clustering.fit_predict(distances).tolist()
        if published:
            labels = self.hold_published_together(docs, labels, published)

        indices: dict[int, list[int]] = defaultdict(list)
        for index, label in enumerate(labels):
            indices[label].append(index)

        clusters = []
        for doc_indices in indices.values():
            cluster = Cluster()
            for index in doc_indices:
                cluster.add(docs[index])
            clusters.append(cluster)
        return clusters

    @staticmethod
    def hold_published_together(
        docs: list[Document], labels: list[int], published: Mapping[str, int]
    ) -> list[int]:
        """Put every published post's documents back into one piece.

        The window is re-clustered from nothing on each iteration, and
        agglomerative clustering is not stable under new points: on production
        data, re-running it over the same 24 hours left 47% of already published
        clusters in more than one piece. A piece made mostly of documents the
        post never carried shares too few URLs with it for `find_similar` to
        recognize, so the same story is published again as its own.

        Documents are moved to where most of their post already is, rather than
        the pieces being merged into each other. Merging would chain: a piece
        holding documents from two different posts would join those posts, and
        through them anything else they touch. Moving only ever relocates
        documents that one post already published together.
        """
        by_post: dict[int, list[int]] = defaultdict(list)
        for index, doc in enumerate(docs):
            clid = published.get(normalize_url(doc.url))
            if clid is not None:
                by_post[clid].append(index)

        held = list(labels)
        for indices in by_post.values():
            if len(indices) < 2:
                continue
            counts = Counter(held[index] for index in indices)
            if len(counts) == 1:
                continue
            # Ties go to the label holding the earliest document, so the
            # decision does not depend on how the window happened to be ordered.
            most = max(counts.values())
            candidates = [label for label, count in counts.items() if count == most]
            home = min(
                candidates,
                key=lambda label: min(
                    docs[index].pub_time for index in indices if held[index] == label
                ),
            )
            for index in indices:
                held[index] = home
        return held

    def threshold(self, key: str) -> float:
        """The distance at which clusters stop merging, for vectors named `key`.

        Each vector space has its own: cosine scales differ between models, so a
        threshold is only meaningful next to the vectors it was tuned on. A key
        without an entry falls back to `clustering.distance_threshold`, which is
        what a config written before there was more than one space carries.
        """
        thresholds: dict[str, float] = self.config.get("distance_thresholds", {})
        if key in thresholds:
            return float(thresholds[key])
        return float(self.config["clustering"]["distance_threshold"])

    def select_vectors(self, docs: list[Document]) -> tuple[NDArray[Any], str]:
        """The text vectors the window is clustered by, and the key they carry.

        `clustering_embedding` (BGE-M3) when every document has one from the
        same model and the config knows its threshold; `embedding` (e5) for
        everyone otherwise. Never a mix of the two: cosine between vectors of
        two different models means nothing, and a matrix that holds both would
        cluster on noise for exactly the pairs that cross.

        Why a second model for this one step, and only for it: measured on
        24 hours of production (4 505 news posts, 9.37 M cross-channel pairs
        under 12 h apart), e5 at cosine ≥ 0.90 — the distance 0.1 this used to
        run at — and BGE-M3 at cosine ≥ 0.65 nominate the same 40 202 pairs.
        They agree on 33 223; each proposes 6 979 the other does not. A blind
        judge, asked only "the same specific event or not", found e5's extra
        pairs to be one event 11 % of the time (11/98) and BGE-M3's 64 %
        (63/98). e5's extras are mostly different events written to one
        template — alerts, strikes, statements — which is the failure mode that
        glues unrelated posts into one story. Everything else that reads text
        vectors (the category head, titles, the editor, relations, media,
        centroids, attaching late documents) stays on e5: its thresholds were
        tuned there and the category head was trained there.

        The threshold, 0.35 in `distance_thresholds`, is where the pairwise
        equivalence above puts it (cosine 0.65), and the clustering confirms it
        (`scripts/calibrate_clustering_embedder.py`, same window, image bonus
        off on both sides). e5 at 0.1 makes 595 stories of two or more channels
        holding 3 219 posts, by channel count 273 / 160 / 86 / 45 / 31 for
        2 / 3–4 / 5–9 / 10–19 / 20+; BGE-M3 at 0.35 makes 579 holding 3 316,
        255 / 158 / 86 / 49 / 31. Where they differ, BGE-M3 mostly folds an
        English or Russian report, or a casualty update, into the story e5 left
        it beside. Going from 0.32 to 0.35 only joined pieces of one event;
        going on to 0.38 starts joining different statements of one speaker
        and different strikes on one district.

        The fallback is what runs when the annotator has no clustering embedder
        configured, or when one document in the window somehow arrived without
        the vector — the daemon fills missing ones before this, so it is a
        warning, not a path the window should take.
        """
        assert docs[0].embedding
        keys = {doc.clustering_embedding_key for doc in docs if doc.clustering_embedding}
        thresholds: dict[str, float] = self.config.get("distance_thresholds", {})
        complete = all(doc.clustering_embedding for doc in docs)
        if complete and len(keys) == 1:
            key = keys.pop()
            if key in thresholds:
                return self.stack([doc.clustering_embedding for doc in docs]), key
            logging.warning("No distance threshold for %s vectors, clustering on e5", key)
        elif keys:
            missing = sum(1 for doc in docs if not doc.clustering_embedding)
            logging.warning(
                "%d of %d documents lack a clustering vector (keys %s), clustering on e5",
                missing,
                len(docs),
                sorted(str(key) for key in keys),
            )
        return self.stack([doc.embedding for doc in docs]), docs[0].embedding_key

    @staticmethod
    def stack(vectors: list[list[float] | None]) -> NDArray[Any]:
        assert vectors[0]
        matrix = np.zeros((len(vectors), len(vectors[0])), dtype=np.float32)
        for i, vector in enumerate(vectors):
            matrix[i, :] = vector
        return matrix

    def calc_distances(
        self, docs: list[Document], vectors: NDArray[Any] | None = None
    ) -> NDArray[Any]:
        """Pairwise cosine distances, adjusted by the configured penalties.

        `vectors` are row-aligned with `docs`; by default, whatever
        `select_vectors` picks.

        Written as whole-matrix numpy operations rather than a loop over pairs:
        a day of crawling is thousands of documents, and the pair count grows
        with the square of that, which the interpreter cannot keep up with.
        """
        config = self.config["distances"]
        same_channels_penalty = config.get("same_channels_penalty", 1.0)
        time_penalty_modifier = config.get("time_penalty_modifier", 1.0)
        time_shift_hours = config.get("time_shift_hours", 4)
        ntp_issues = set(config.get("no_time_penalty_issues", tuple()))
        image_bonus = config.get("image_bonus", 0.0)

        if vectors is None:
            vectors, _ = self.select_vectors(docs)
        embeddings = vectors
        try:
            distances = pairwise_distances(
                embeddings, metric="cosine", ensure_all_finite=False
            )
        except TypeError:
            # scikit-learn renamed this argument in 1.6.
            distances = pairwise_distances(
                embeddings, metric="cosine", force_all_finite=False
            )

        # Pairs on the diagonal are a document against itself: always zero, and
        # never a candidate for any penalty.
        off_diagonal = ~np.eye(len(docs), dtype=bool)

        same_channel = self.same_channel_mask(docs) & off_diagonal
        if same_channels_penalty > 1.0:
            distances[same_channel] = np.minimum(
                MAX_DISTANCE, distances[same_channel] * same_channels_penalty
            )

        # Documents from one channel are already resolved above; the remaining
        # rules only apply to pairs from different channels.
        other_channel = off_diagonal & ~same_channel

        if image_bonus > 0.0:
            shared_images = self.shared_images_mask(docs) & other_channel
            distances[shared_images] = np.maximum(
                MIN_DISTANCE, distances[shared_images] * (1.0 - image_bonus)
            )

        if time_penalty_modifier > 1.0:
            penalized = self.time_penalized_mask(docs, ntp_issues) & other_channel
            penalty = self.time_penalty(
                docs, time_shift_hours, time_penalty_modifier
            )
            distances[penalized] = np.minimum(
                MAX_DISTANCE, distances[penalized] * penalty[penalized]
            )

        return cast(NDArray[Any], distances)

    @staticmethod
    def same_channel_mask(docs: list[Document]) -> NDArray[np.bool_]:
        channel_ids = np.array([doc.channel_id for doc in docs])
        return cast(
            NDArray[np.bool_], np.equal(channel_ids[:, None], channel_ids[None, :])
        )

    @staticmethod
    def time_penalized_mask(
        docs: list[Document], ntp_issues: Any
    ) -> NDArray[np.bool_]:
        """Pairs the time penalty applies to.

        An issue in `no_time_penalty_issues` publishes stories that stay
        relevant for days, so the penalty is skipped only when *both* documents
        belong to such an issue.
        """
        exempt = np.array([doc.issue in ntp_issues for doc in docs])
        return cast(NDArray[np.bool_], ~(exempt[:, None] & exempt[None, :]))

    @staticmethod
    def time_penalty(
        docs: list[Document], time_shift_hours: float, time_penalty_modifier: float
    ) -> NDArray[Any]:
        """A multiplier that grows smoothly with the gap between publications."""
        pub_times = np.array([doc.pub_time for doc in docs], dtype=np.float64)
        time_diff = np.abs(pub_times[:, None] - pub_times[None, :])
        hours_shifted = (time_diff / 3600) - time_shift_hours
        penalty = 1.0 + expit(hours_shifted) * (time_penalty_modifier - 1.0)
        return cast(NDArray[Any], penalty)

    def shared_images_mask(self, docs: list[Document]) -> NDArray[np.bool_]:
        """Pairs whose images were recognized as the same picture."""
        image_labels = self.find_image_duplicates(docs)
        labels = np.array(
            [image_labels.get(i, -1) for i in range(len(docs))], dtype=np.int64
        )
        # -1 means "no matched image", which must never match another -1.
        same_image = (labels[:, None] == labels[None, :]) & (labels[:, None] >= 0)

        images_count = np.array(
            [len(doc.embedded_images) for doc in docs], dtype=np.int64
        )
        min_count = np.minimum(images_count[:, None], images_count[None, :])
        max_count = np.maximum(images_count[:, None], images_count[None, :])
        matched = same_image & (min_count >= 1) & (max_count <= MAX_MATCHED_IMAGES)
        return cast(NDArray[np.bool_], matched)

    def find_image_duplicates(self, docs: list[Document]) -> dict[int, int]:
        if len(docs) < 2:
            return dict()

        embeddings, image2doc = [], []
        for i, doc in enumerate(docs):
            for image in doc.embedded_images:
                embeddings.append(image["embedding"])
                image2doc.append(i)
        if len(embeddings) < 2:
            return dict()

        # Vectors of different widths can meet in one batch: annotations are
        # cached in Mongo, so for as long as documents from before an image
        # encoder swap are still in the window, what the old model wrote arrives
        # alongside what the new one produces. Comparing across widths is
        # meaningless, but each width is worth clustering on its own — while the
        # alternative, one ragged matrix, is a crash that takes the iteration
        # and the sender loop with it.
        by_width: dict[int, list[int]] = defaultdict(list)
        for i, embedding in enumerate(embeddings):
            by_width[len(embedding)].append(i)
        if len(by_width) > 1:
            logging.warning(
                "Image embeddings of several widths: %s", sorted(by_width)
            )

        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=0.02,
        )

        labels = [0] * len(embeddings)
        offset = 0
        for indices in by_width.values():
            # A width held by a single image has nothing to be a duplicate of,
            # but it still needs a label of its own so it matches nothing.
            if len(indices) < 2:
                labels[indices[0]] = offset
                offset += 1
                continue
            matrix = np.array([embeddings[i] for i in indices], dtype=np.float32)
            group = clustering.fit_predict(matrix).tolist()
            for i, label in zip(indices, group, strict=True):
                labels[i] = offset + label
            offset += max(group) + 1

        logging.info("%d images in %d groups", len(labels), len(set(labels)))
        return {image2doc[i]: label for i, label in enumerate(labels)}
