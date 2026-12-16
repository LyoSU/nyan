import json
import logging
import re
from collections import Counter, defaultdict
from typing import Any
from collections import Counter as CounterT
from urllib.parse import unquote, urlparse

from tqdm import tqdm

from nyan.channels import Channels
from nyan.document import Document
from nyan.lang_detector import LanguageDetector
from nyan.classifier import ClassifierHead
from nyan.embedder import Embedder
from nyan.text import TextProcessor
from nyan.image import ImageProcessor
from nyan.decision import DecisionShadow
from nyan.jev import JevShadow
from nyan.rubrics import count_own_posts, RubricDetector
from nyan.student import Student
from nyan.tokenizer import Tokenizer
from nyan.util import normalize_channel_id


# Defaults for repeated-line detection. A channel needs a few posts before its
# habits are visible, and a line has to appear in a substantial share of them
# before it counts as a template rather than a recurring topic.
DEFAULT_BOILERPLATE_MIN_DOCS = 5
DEFAULT_BOILERPLATE_MIN_RATIO = 0.5


def boilerplate_key(line: str) -> str:
    """Comparison key for a line, tolerating whitespace and case drift."""
    return " ".join(line.lower().split())


class Annotator:
    def __init__(self, config_path: str, channels: Channels):
        assert isinstance(channels, Channels), "Wrong channels argument in Annotator"
        with open(config_path) as r:
            config = json.load(r)

        self.embedder = Embedder(**config["embedder"])

        # A second text encoder, for the clusterer alone: see
        # `Clusterer.select_vectors` for why grouping posts needs a different
        # model from everything else that reads `embedding`. `key` names the
        # vectors it writes, so a later model swap is noticed rather than its
        # vectors being compared with the old ones.
        self.clustering_embedder: Embedder | None = None
        self.clustering_embedding_key: str | None = None
        if "clustering_embedder" in config:
            clustering_config = dict(config["clustering_embedder"])
            self.clustering_embedding_key = str(clustering_config.pop("key"))
            self.clustering_embedder = Embedder(**clustering_config)
        self.text_processor = TextProcessor(config["text_processor"])
        self.tokenizer = Tokenizer(**config.get("tokenizer", {}))

        self.image_processor = None
        if "image_processor" in config:
            self.image_processor = ImageProcessor(config["image_processor"])

        self.lang_detector = None
        if "lang_detector" in config:
            self.lang_detector = LanguageDetector(config["lang_detector"])

        self.cat_detector = None
        if "cat_detector" in config:
            self.cat_detector = ClassifierHead(config["cat_detector"])

        # Ahead of `cat_detector` when both are there, and the reason the older
        # head is still loaded: `Student.load` gives None on a host without the
        # model, and the category then comes from where it always did.
        self.student = None
        if "student" in config:
            self.student = Student.load(config["student"])

        # Built even when the section is absent, unlike the detectors above: a
        # missing model file cannot be worked around, but a missing rubric
        # section can be reported, and it is the case that needs reporting.
        self.rubric_detector = RubricDetector(config.get("rubric_detector", {}))

        self.jev_shadow = None
        if "jev_shadow" in config:
            self.jev_shadow = JevShadow(config["jev_shadow"])

        self.decision_shadow = None
        if "decision_shadow" in config:
            self.decision_shadow = DecisionShadow(config["decision_shadow"])

        boilerplate_config: dict[str, Any] = config.get("boilerplate", {})
        self.boilerplate_min_docs = boilerplate_config.get(
            "min_docs", DEFAULT_BOILERPLATE_MIN_DOCS
        )
        self.boilerplate_min_ratio = boilerplate_config.get(
            "min_ratio", DEFAULT_BOILERPLATE_MIN_RATIO
        )

        self.channels = channels

    def __call__(self, docs: list[Document]) -> list[Document]:
        logging.info("Annotating %d documents", len(docs))
        pre_pipeline = (
            self.process_channels_info,
            self.clean_text,
            self.tokenize,
            self.normalize_links,
            self.has_obscene,
            self.predict_language,
            self.process_images,
        )
        processed_docs = list()
        for doc in tqdm(docs, desc="Annotator pre-embeddings pipeline"):
            for step in pre_pipeline:
                doc = step(doc)
            processed_docs.append(doc)
        docs = processed_docs

        # Sent now, while the text is clean and the slow local work is still
        # ahead, and collected at the end: the answers come back while the
        # embeddings run, so the shadow costs the pipeline next to nothing.
        decision = self.decision_shadow.start(docs) if self.decision_shadow else None

        if self.embedder is not None:
            docs = self.calc_embeddings(docs)
            logging.info("Embeddings calculated for %d documents", len(docs))

        # Batched, like the embeddings, and before the rubric check for the same
        # reason the older head is: the rubric overrides whatever it picked.
        if self.student is not None:
            docs = self.student(docs)

        # The rubric check runs after the model, and overrides it: the model has
        # no way to know that a funeral notice is routine rather than news, so
        # whatever category it picked for one is wrong.
        post_pipeline = (self.predict_category, self.detect_rubrics)
        processed_docs = list()
        for doc in tqdm(docs, desc="Annotator post-embeddings pipeline"):
            for step in post_pipeline:
                doc = step(doc)
            processed_docs.append(doc)

        # After the category, so that posts about to be dropped as not news are
        # not encoded a second time for nothing.
        self.fill_clustering_embeddings(processed_docs)

        # Last, and batched rather than a step per document: it is the one
        # network call in the pipeline, and it runs its requests in parallel
        # under a time budget of its own. Its answers change nothing above.
        if self.jev_shadow is not None:
            processed_docs = self.jev_shadow(processed_docs)
        if self.decision_shadow is not None:
            self.decision_shadow.finish(decision, processed_docs)

        logging.info("Annotated %d documents", len(processed_docs))
        return processed_docs

    def postprocess(self, docs: list[Document]) -> list[Document]:
        docs = self.strip_boilerplate(docs)
        return [doc for doc in docs if not doc.is_discarded()]

    def find_boilerplate(self, docs: list[Document]) -> dict[str, set[str]]:
        """Lines each channel repeats across most of its posts.

        A subscribe footer says nothing about the story and is identical
        everywhere, so its own repetition gives it away. Deriving this from the
        documents needs no per-channel configuration to keep up to date, which
        a hand-written list of substrings across a hundred channels would.
        """
        line_counts: dict[str, CounterT[str]] = defaultdict(Counter)
        doc_counts: CounterT[str] = Counter()
        for doc in docs:
            if not doc.patched_text:
                continue
            doc_counts[doc.channel_id] += 1
            # Counted once per document: a line repeated inside a single post
            # says nothing about the channel's habits.
            for key in {boilerplate_key(line) for line in doc.patched_text.split("\n")}:
                line_counts[doc.channel_id][key] += 1

        boilerplate: dict[str, set[str]] = dict()
        for channel_id, counts in line_counts.items():
            doc_count = doc_counts[channel_id]
            if doc_count < self.boilerplate_min_docs:
                continue
            repeated = {
                key
                for key, count in counts.items()
                if key and count / doc_count >= self.boilerplate_min_ratio
            }
            if repeated:
                boilerplate[channel_id] = repeated
        return boilerplate

    def strip_boilerplate(self, docs: list[Document]) -> list[Document]:
        boilerplate = self.find_boilerplate(docs)
        if not boilerplate:
            return docs

        removed_lines = 0
        for doc in docs:
            channel_boilerplate = boilerplate.get(doc.channel_id)
            if not channel_boilerplate or not doc.patched_text:
                continue
            lines = doc.patched_text.split("\n")
            kept = [
                line for line in lines if boilerplate_key(line) not in channel_boilerplate
            ]
            if len(kept) == len(lines):
                continue
            removed_lines += len(lines) - len(kept)
            # A post that was nothing but boilerplate becomes empty here, and
            # is_discarded() drops it, which is the correct outcome.
            doc.patched_text = "\n".join(kept).strip()

        logging.info(
            "Removed %d repeated lines from %d channels",
            removed_lines,
            len(boilerplate),
        )
        return docs

    def process_channels_info(self, doc: Document) -> Document:
        channel_id = normalize_channel_id(doc.channel_id)
        doc.channel_id = channel_id
        if channel_id not in self.channels:
            return doc

        channel_info = self.channels[channel_id]
        doc.groups = channel_info.groups
        doc.badges = list(channel_info.badges)
        doc.monitor_only = channel_info.monitor_only
        doc.master = channel_info.master
        doc.issue = channel_info.issue

        channel_alias = channel_info.alias
        if channel_alias:
            doc.channel_title = channel_alias
        return doc

    def clean_text(self, doc: Document) -> Document:
        if not doc.text:
            return doc
        doc.patched_text = self.text_processor(doc.text)
        return doc

    def tokenize(self, doc: Document) -> Document:
        if not doc.patched_text:
            return doc
        tokens = self.tokenizer(doc.patched_text)
        tokens = [
            "{}_{}".format(t.lemma.lower().replace("_", ""), t.pos) for t in tokens
        ]
        doc.tokens = " ".join(tokens)
        return doc

    def normalize_links(self, doc: Document) -> Document:
        def has_cyrillic(text: str) -> bool:
            return bool(re.search("[а-яА-Я]", text))

        fixed_links = []
        for link in doc.links:
            decoded_link = unquote(link)
            parsed_link = urlparse(decoded_link)
            host = parsed_link.netloc
            if not host:
                continue
            if has_cyrillic(host) and host.split(".")[-1] != "рф":
                continue
            fixed_links.append(decoded_link)
        doc.links = fixed_links
        return doc

    def has_obscene(self, doc: Document) -> Document:
        if not doc.patched_text:
            return doc
        doc.has_obscene = self.text_processor.has_obscene(doc.patched_text)
        return doc

    def calc_embeddings(self, docs: list[Document]) -> list[Document]:
        ready_docs = [d for d in docs if d.patched_text is not None]
        texts = [d.patched_text for d in ready_docs if d.patched_text is not None]
        embeddings = self.embedder(texts)
        for d, embedding in zip(ready_docs, embeddings, strict=True):
            d.embedding = embedding.numpy().tolist()
        return ready_docs

    def fill_clustering_embeddings(self, docs: list[Document]) -> list[Document]:
        """Add the clustering vector where it is missing or from another model.

        Runs on fresh annotations and, from the daemon, on ones read back from
        Mongo: those written before the clustering embedder existed have no
        vector, and they stay in the window for as long as `documents_offset`.
        Filling them here, batched, is what keeps the clusterer from having to
        mix them with e5 vectors or fall back to e5 for the whole window.

        The same text as `embedding` gets — `patched_text` before boilerplate
        stripping — which is also what the threshold was calibrated on.
        Documents that will be discarded anyway are skipped; they never reach
        the clusterer. Returns the documents that were filled, so the caller
        can write exactly those back.
        """
        if self.clustering_embedder is None:
            return []
        key = self.clustering_embedding_key
        todo = [
            doc
            for doc in docs
            if doc.patched_text
            and not doc.is_discarded()
            and (not doc.clustering_embedding or doc.clustering_embedding_key != key)
        ]
        if not todo:
            return []
        texts = [doc.patched_text or "" for doc in todo]
        embeddings = self.clustering_embedder(texts)
        for doc, embedding in zip(todo, embeddings, strict=True):
            doc.clustering_embedding = embedding.numpy().tolist()
            doc.clustering_embedding_key = key
        logging.info("Clustering vectors calculated for %d documents", len(todo))
        return todo

    def predict_language(self, doc: Document) -> Document:
        if not self.lang_detector:
            return doc
        if not doc.patched_text:
            return doc
        language, _probability = self.lang_detector(doc.patched_text)
        doc.language = language
        return doc

    def predict_category(self, doc: Document) -> Document:
        if not self.cat_detector or self.student is not None:
            return doc
        if not doc.patched_text:
            return doc
        if not doc.embedding:
            return doc
        category, scores = self.cat_detector(doc.embedding, doc.embedding_key)
        doc.category_scores = scores
        doc.category = category
        return doc

    def detect_rubrics(self, doc: Document) -> Document:
        if not doc.patched_text:
            return doc
        if self.rubric_detector(doc.patched_text):
            doc.category = "not_news"
            return doc
        # The shape rule is asked separately, and asked about the raw text: the
        # marker that makes a headless digest a list is an emoji, and by
        # `patched_text` the emoji are gone. What it needs beyond the text is how
        # many of the links lead back into this same channel.
        own_posts = count_own_posts(list(doc.links), doc.channel_id)
        if self.rubric_detector.listing(doc.text or "", own_posts):
            doc.category = "not_news"
        return doc

    def process_images(self, doc: Document) -> Document:
        if not self.image_processor:
            return doc
        doc.embedded_images = self.image_processor(list(doc.images))
        doc.embedded_videos = self.process_video_thumbs(doc)
        return doc

    def process_video_thumbs(self, doc: Document) -> list[dict[str, Any]]:
        """Each video's still, embedded and filed under the video's own url.

        The still is what makes two copies of one clip recognizable as one: the
        mp4 itself is never downloaded, and the CDN url differs per channel. The
        encoder is the same one the photos go through, so the vectors land in the
        same space and the duplicate threshold that was calibrated for photos
        applies unchanged.

        Filed under the video url rather than the still's, because that is what
        `Cluster.media` has in hand. A still that failed to fetch gets an entry
        with no vector — readers take the fields with `.get`, so it counts as
        absent and the video is kept on url identity alone — and the entry is
        what records the attempt. Without it a post whose every still was
        unreadable had no `embedded_videos`, `is_reannotation_needed` asked for
        it again, and the whole post was re-annotated, both text encoders
        included, on every iteration for as long as it stayed in the window
        (Dec 2026: one dead telesco.pe still, retried each minute all morning).
        """
        assert self.image_processor
        thumbs = list(doc.video_thumbs)
        by_thumb = {
            thumb: video
            for video, thumb in zip(doc.videos, thumbs, strict=False)
            if thumb
        }
        if not by_thumb:
            return []
        embedded = self.image_processor(list(by_thumb))
        # Everything the processor read off the still, re-keyed to the video.
        # Listing the fields instead would drop whatever is added next — which
        # is what happened to the hashes, the quality and the signature: they
        # reached photos and silently never reached video.
        read = {
            item["url"]: {**item, "url": by_thumb[item["url"]], "thumb": item["url"]}
            for item in embedded
            if item["url"] in by_thumb
        }
        return [
            read.get(thumb) or {"url": video, "thumb": thumb}
            for thumb, video in by_thumb.items()
        ]
