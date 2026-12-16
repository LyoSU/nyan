"""Whether the dead and wounded in a post are the dead and wounded in its sources.

On 16 December the Interior Ministry wrote "Кількість потерпілих ... зросла до
18. Ще одна людина загинула", and the post that went out carried, under that
ministry's name, "кількість загиблих зросла до 18". Eighteen hurt became
eighteen dead, in a named source's mouth, and nothing noticed. A toll is the
one number in a post that must never drift, so every figure of killed, injured
or affected people the writer produces is held against the sources here before
it is published, and before a published post is rewritten.

Two things are caught:

- A category swap: the post counts N dead where the sources give N only as hurt,
  or N hurt where they give N only as dead, or it has dead where the sources
  speak of the hurt and of no death. This is the error the check exists for,
  and the one it can tell with confidence.
- A figure that appears nowhere in the sources, in any sense, or dead where the
  sources speak of no casualties at all. Weaker: a post may rightly add up
  figures, and a death may be named in words this does not know, so this is
  evidence, not proof.

"Hurt" is one side: "постраждалі" is used for the wounded every day, and writing
"поранені" for what a source called "постраждалі" or "потерпілі" is ordinary
news language, not an error. Only killed against either of the others is.

"Жертви" means the dead to most readers in both languages, but sources do use it
for everyone harmed. So it is read the way that costs least on each side: in the
post it counts as dead and has to be backed by a death toll, and in a source it
backs either reading, since the source may have meant either.

The reading is deliberately crude: a figure belongs to the nearest casualty word
within a few words of it in the same sentence, a comma or a conjunction in
between counting as distance. On the post's side the nearest word decides. On
the sources' side every casualty word near a figure backs it, and a swap is
called only on the nearest-word reading, so a source sentence the parser cannot
untangle can make a figure look supported but never swapped. When the check
cannot tell, the post goes out — a wrong alarm on a correct breaking post costs
as much as a missed one. Missing, trapped, rescued and evacuated people are
words of their own here, and claim the figures next to them, so "троє зникли
безвісти" is not read as three of anything this module counts.

What happens on an alarm is the caller's (`Cluster.analysis`): the writer is
asked once more with the mismatch spelled out, and what is still wrong after
that goes to `settle`.

Hand-written vocabulary rather than a morphological analyser: the one in the
dependencies (pymorphy2, through natasha) carries a Russian dictionary only and
reads "загиблих" as a noun "загиблихо" and "двоє" as unknown, and a Ukrainian
dictionary would be a new dependency for some forty stems. The words a toll is
written in are a small closed set, and their stems are listed below.
"""

import logging
import re
from collections.abc import Iterable, Sequence
from itertools import combinations
from dataclasses import dataclass, replace
from typing import Protocol

from nyan.markup import strip_markup
from nyan.summary import (
    ATTRIBUTED,
    DISPUTED,
    LIST,
    POST_LIMITS,
    TABLE,
    TEXT,
    Summary,
    SummaryBlock,
)


KILLED = "killed"
INJURED = "injured"
AFFECTED = "affected"
# "Жертви": the dead in a post, either kind in a source (see the module notes).
VICTIMS = "victims"
# Missing, trapped, rescued, evacuated, captured: not a toll, but a word that
# takes the figure next to it away from one.
OTHER = "other"

HURT = frozenset((INJURED, AFFECTED))
DEAD = frozenset((KILLED, VICTIMS))

# A figure that does not appear in the sources at all.
ABSENT = "absent"
# A figure the sources give, but for the other kind of casualty.
SWAPPED = "swapped"
# Dead, where the sources speak of people hurt and of no death at all: the
# confusion this module is for, so it holds a post like a swap.
NO_DEATHS = "no deaths"
# Dead, where the sources speak of no casualties of either kind. Weak: they may
# name the death in words this does not know.
NO_TOLL = "no toll"
# What keeps a post from going out with the figure in its headline or text.
HOLDING = frozenset((SWAPPED, NO_DEATHS))

# Whether a source speaks of a death at all, in any words. Wider than the
# figure reader on purpose, and Ukrainian, Russian and English: a match only
# ever turns an alarm off.
_DEATH_WORDS = re.compile(
    r"(?<!\w)(смерт|насмерть|загиб|загин|гибел|погиб|помер|умер|вбит|убит|вбив|убив|убил|убий"
    r"|тіл[оа]\b|тел[оа]\b|труп|страчен|стратил|казнен|казнил|казнь|не\s+вижи|жертв"
    r"|kill|dead|died|death|fatal)"
)
# Losses, eliminations and destruction are deaths only when said of people:
# "ліквідували трьох бойовиків", "втрати ворога: 1150 осіб". Alone they are as
# often "ліквідація наслідків", "знищено будинок" or "втратили світло", which
# stand in a third of the reports of the wounded here and would hide exactly
# the death this module looks for. "Потерпілі" and "потерпевшие" are the hurt.
_LOSS = r"(ліквідув|ліквідова|ликвидир|знищ|уничтож|втрат|потер(?!піл|пев))\w*"
_PEOPLE = r"(осіб|особ|люд|бойовик|боевик|окупант|оккупант|військовослужбов|солдат|человек)\w*"
# Within one clause, two words at most between: "ліквідував трьох бойовиків",
# "бойовиків знищено". The enemy only after the word: "втрати ворога", not
# "ворог ударив по Вінниці: знищено вантажівку".
_GAP = r"([^\w.!?:;\n]+\w+){0,2}?[^\w.!?:;\n]+"
_LOSS_OF_PEOPLE = re.compile(
    rf"(?<!\w){_LOSS}{_GAP}({_PEOPLE}|ворог\w*|врага)|(?<!\w){_PEOPLE}{_GAP}{_LOSS}"
)

# How far, in words, a figure may stand from the word that says whose figure it
# is: "кількість постраждалих зросла до 18" is four. Wider in a source, which
# is written by people with room for asides: "Кількість потерпілих внаслідок
# ударів КАБами по Запоріжжю зросла до 18" is eight.
WINDOW = 5
SOURCE_WINDOW = 10

# How many of its own figures a post may add up into a total (see `check`).
MAX_ADDENDS = 3

# How the post names each kind back to the writer.
SAY_KIND = {
    KILLED: "загиблі",
    INJURED: "поранені",
    AFFECTED: "постраждалі",
    VICTIMS: "жертви",
}

# Casualty words, by stem. The second pattern of each pair marks the singular
# forms, which carry a figure of one by themselves: "загинула жінка".
_KINDS: tuple[tuple[str, re.Pattern[str], re.Pattern[str] | None], ...] = (
    (KILLED, re.compile(r"^загин"), re.compile(r"^загину(в|ла|ло)$")),
    (KILLED, re.compile(r"^загибл"), re.compile(r"^загибл(ий|а|ого|ому|у|ої|ій)$")),
    (KILLED, re.compile(r"^(загибел|гибел)"), None),
    (KILLED, re.compile(r"^[ву]бит"), re.compile(r"^[ву]бит(ий|ый|а|ого|у|ої|ая|ую)?$")),
    (KILLED, re.compile(r"^(вбив|вбил|убил|убив)"), None),
    (KILLED, re.compile(r"^погиб"), re.compile(r"^погиб(ла|ло|ший|шая|шего|шую|шей)?$")),
    (KILLED, re.compile(r"^(помер|умер)"), re.compile(r"^(помер|померла|умер|умерла)$")),
    (KILLED, re.compile(r"^смерт"), None),
    (KILLED, re.compile(r"^(тіла|тіл|тілами|тела|тел)$"), None),
    (KILLED, re.compile(r"^(тіло|тело)$"), re.compile(r"^(тіло|тело)$")),
    (VICTIMS, re.compile(r"^жертв"), re.compile(r"^жертва$")),
    (INJURED, re.compile(r"^поранен"), re.compile(r"^поранен(ий|а|ого|ому|у|ої|ій)$")),
    (INJURED, re.compile(r"^поранил|^поранив"), None),
    (INJURED, re.compile(r"^травм"), re.compile(r"^травмован(ий|а|ого|у|ої)$")),
    (INJURED, re.compile(r"^ранен|^ранил|^ранени"), re.compile(r"^ранен(ый|ая|ого|ую|а)?$")),
    (INJURED, re.compile(r"^(госпіталіз|госпитализ|шпиталіз)"), None),
    (AFFECTED, re.compile(r"^постражд"), re.compile(r"^постражд(ав|ала|ало|алий|алого|алу|алої)$")),
    (AFFECTED, re.compile(r"^потерпіл"), re.compile(r"^потерпіл(ий|а|ого|у|ої)$")),
    (AFFECTED, re.compile(r"^пострада"), re.compile(r"^пострада(л|ла|вший|вшая|вшего|вшую)$")),
    (
        OTHER,
        re.compile(
            r"^(зникл|безвіст|безвест|пропал|завал|заблок|врят|рятув|спас|евакуй|евакуа"
            r"|эваку|полон|плен|звільн|освобо|повернул|вернул|затрим|задерж|ліквід|ликвид"
            r"|окупант|оккупант"
            # "Забрав 21 життя" is a toll, but "за її життя борються медики" is
            # said of the wounded every day; the word is kept from both.
            r"|житт|жизн)"
        ),
        None,
    ),
)

# Number words, Ukrainian and Russian, in the cases a toll is written in.
_WORD_VALUES: dict[str, int] = {}


def _words(value: int, *forms: str) -> None:
    for form in forms:
        _WORD_VALUES[form] = value


_words(1, "один", "одна", "одне", "одно", "одного", "одну", "одній", "одним", "одной", "одному")
_words(2, "два", "дві", "двох", "двом", "двома", "двоє", "двое", "двух", "две", "двоих", "двум")
_words(3, "три", "трьох", "трьом", "трьома", "троє", "трое", "трех", "трем", "тремя", "троих")
_words(4, "чотири", "чотирьох", "чотирьом", "чотирма", "четверо", "четыре", "четырех",
       "четверых")
_words(6, "шість", "шести", "шістьох", "шістьом", "шістьма", "шестеро", "шесть", "шестерых")
_words(7, "сім", "семи", "сімох", "сімом", "сімома", "семеро", "семь", "семерых")
_words(8, "вісім", "восьми", "вісьмох", "вісьмом", "восьмеро", "восемь", "восьмерых")
_words(40, "сорок", "сорока")
for _value, _stems in {
    5: ("п'ят", "пят"),
    9: ("дев'ят", "девят"),
    10: ("десят",),
    11: ("одинадцят", "одиннадцат"),
    12: ("дванадцят", "двенадцат"),
    13: ("тринадцят", "тринадцат"),
    14: ("чотирнадцят", "четырнадцат"),
    15: ("п'ятнадцят", "пятнадцат"),
    16: ("шістнадцят", "шестнадцат"),
    17: ("сімнадцят", "семнадцат"),
    18: ("вісімнадцят", "восемнадцат"),
    19: ("дев'ятнадцят", "девятнадцат"),
    20: ("двадцят", "двадцат"),
    30: ("тридцят", "тридцат"),
}.items():
    for _stem in _stems:
        _words(_value, *(_stem + ending for ending in ("ь", "и", "ьох", "ьом", "ьма", "ьома",
                                                       "еро", "ерых", "ерым", "ью")))

MONTHS = frozenset(
    (
        "січня", "лютого", "березня", "квітня", "травня", "червня",
        "липня", "серпня", "вересня", "жовтня", "листопада", "грудня",
        "января", "февраля", "марта", "апреля", "мая", "июня",
        "июля", "августа", "сентября", "октября", "ноября", "декабря",
    )
)
# What a number is when it is not a count of people: an age, a year, a share.
_NOT_A_COUNT = re.compile(
    r"^(річн|рок|рік|році|лет|год|відсот|процент|%|км|метр|тис|млн|млрд|грн|гривень|долар|євро"
    r"|евро|рубл|\$|удар|атак|ракет|дрон|бпла|будин|дом|раз)"
)
# Ordinal endings, which the tokens lose their hyphen before: "2022-го".
_ORDINAL = frozenset(("го", "му", "м", "ї", "ий"))
_PARTITIVE = frozenset(("із", "з", "зі", "из"))
_NEGATIONS = frozenset(("не", "ні", "немає", "нема", "нет"))
_AND = frozenset(("і", "й", "та", "и"))
_COUNT = frozenset(("кількість", "кількості", "число", "числа", "количество", "количества"))

_CLOCK = re.compile(r"\b\d{1,2}[:.]\d{2}(?:[.]\d{2,4})?\b")
_TOKEN = re.compile(
    r"\d+[.,]\d+|\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?!\d)|\d+|[%$,]"
    r"|[^\W\d_]+(?:['-][^\W\d_]+)*"
)
# Where one part of a toll ends and the next begins: "загинув чоловік, ще 33
# людини поранені", "убив 13 людей і поранив 32". A word across one of these is
# a worse match for a figure than a word on its own side, though it may still
# be the only one.
_BREAKS = frozenset((",", "ще", "еще", "і", "й", "та", "и", "а"))
BREAK_PENALTY = 3
_SENTENCE = re.compile(r"(?<=[.!?…;])\s+|\n+")
_APOSTROPHES = str.maketrans({"’": "'", "ʼ": "'", "`": "'", "′": "'", "ё": "е"})


class Source(Protocol):
    """What the check needs of a document: whose it is and what it says."""

    @property
    def channel_id(self) -> str: ...

    @property
    def patched_text(self) -> str | None: ...


@dataclass(frozen=True)
class Mention:
    """One figure of casualties: how many, of what kind."""

    figure: int
    kind: str


@dataclass(frozen=True)
class Mismatch:
    """A figure in the post its sources do not back.

    `block` is the index of the block it stands in, None for the headline;
    `part` the list item or claim inside that block, where there is one.
    """

    figure: int
    kind: str
    why: str
    where: str
    sentence: str
    channels: tuple[str, ...]
    block: int | None = None
    part: int | None = None

    @property
    def in_main_text(self) -> bool:
        """The headline or a paragraph: what the post cannot stand without."""
        return self.where in ("headline", TEXT)

    def describe(self) -> str:
        """The mismatch as the writer is told it, in the writer's language."""
        said = f"{self.figure} — {SAY_KIND[self.kind]}"
        place = self.where
        if self.where in (ATTRIBUTED, DISPUTED):
            place += f", канали {', '.join(self.channels)}"
        if self.why == SWAPPED:
            other = "поранені чи постраждалі" if self.kind in DEAD else "загиблі"
            reason = f"у джерелах {self.figure} — це {other}"
        elif self.why in (NO_DEATHS, NO_TOLL):
            reason = "джерела не пишуть про загиблих"
        else:
            reason = "такого числа в джерелах немає"
        return f"- {place}: «{self.sentence}» — {said}, але {reason}"


def mentions(text: str, window: int = WINDOW, every: bool = False) -> list[Mention]:
    """Every casualty figure `text` gives.

    `every` counts a figure for every casualty word within `window` of it
    instead of the nearest one: the reading most favourable to a post, for
    deciding whether its sources back it.
    """
    found: list[Mention] = []
    for sentence in sentences(text):
        found.extend(_sentence_mentions(sentence, window, every))
    return found


def sentences(text: str) -> list[str]:
    text = strip_markup(text)
    return [part.strip() for part in _SENTENCE.split(text) if part and part.strip()]


def _sentence_mentions(
    sentence: str, window: int = WINDOW, every: bool = False
) -> list[Mention]:
    tokens = _tokens(sentence)
    numbers = _numbers(tokens)
    kinds = _kinds(tokens)
    found: list[Mention] = []
    paired: set[int] = set()
    for position, value in numbers:
        near = [
            (_distance(tokens, position, at), at, kind)
            for at, kind, _ in kinds
            if abs(at - position) <= window
        ]
        counted = _counted(tokens, kinds, [at for at, _ in numbers], position)
        if counted is not None:
            # "Кількість постраждалих ... зросла до 47, восьмеро загинули": the
            # figure is what was counted, however far away it was named.
            chosen = [counted, *((at, kind) for _, at, kind in near)] if every else [counted]
        elif not near:
            continue
        elif every:
            chosen = [(at, kind) for _, at, kind in near]
        else:
            closest = min(distance for distance, _, _ in near)
            chosen = [(at, kind) for distance, at, kind in near if distance == closest]
        for at, kind in chosen:
            paired.add(at)
            if kind != OTHER:
                found.append(Mention(value, kind))
                # "Поранено двох жінок і чоловіка" is three; a post that says so
                # is right. Only as backing: it is a guess at a reading.
                if every and _and_one_more(tokens, position):
                    found.append(Mention(value + 1, kind))

    for at, kind, singular in kinds:
        # "Загинула жінка" is a figure of one with no digit in it. A singular
        # word that a figure already belongs to is part of that figure instead:
        # "одна людина загинула".
        if singular and kind != OTHER and (every or at not in paired):
            found.append(Mention(1, kind))
    return list(dict.fromkeys(found))


def _kinds(tokens: Sequence[str]) -> list[tuple[int, str, bool]]:
    """(position, kind, singular) of every casualty word that is not denied.

    "Загиблих немає", "погибших нет", "ніхто не постраждав" name a kind of
    casualty in order to say there is none, and a figure next to one of them
    is somebody else's.
    """
    found: list[tuple[int, str, bool]] = []
    for position, token in enumerate(tokens):
        kind = _kind(token)
        if kind is None:
            continue
        before = tokens[position - 1] if position else ""
        after = tokens[position + 1] if position + 1 < len(tokens) else ""
        if before in _NEGATIONS or after in _NEGATIONS:
            continue
        found.append((position, *kind))
    return found


def _counted(
    tokens: Sequence[str],
    kinds: Sequence[tuple[int, str, bool]],
    figures: Iterable[int],
    position: int,
) -> tuple[int, str] | None:
    """The kind named by "кількість <kind> ... до <figure>", if that is the shape.

    `figures` are the positions of every figure in the sentence: one standing
    in between belongs to the count instead.
    """
    if position == 0 or tokens[position - 1] not in ("до", "з"):
        return None
    for at, kind, _ in kinds:
        if (
            0 < at < position
            and tokens[at - 1] in _COUNT
            and not any(at < other < position for other in figures)
        ):
            return at, kind
    return None


def _and_one_more(tokens: Sequence[str], position: int) -> bool:
    """Whether a figure is followed by "<who> і <one more>": "двох жінок і чоловіка"."""
    following = tokens[position + 2 : position + 4]
    return (
        len(following) == 2
        and following[0] in _AND
        and following[1] not in _WORD_VALUES
        and _kind(following[1]) is None
        and not following[1][0].isdigit()
    )


def _distance(tokens: Sequence[str], start: int, end: int) -> int:
    """How far apart two words are as a match, clause breaks counting extra."""
    low, high = sorted((start, end))
    breaks = sum(1 for token in tokens[low + 1 : high] if token in _BREAKS)
    return high - low + BREAK_PENALTY * breaks


def _tokens(sentence: str) -> list[str]:
    text = _CLOCK.sub(" ", sentence.lower().translate(_APOSTROPHES))
    return _TOKEN.findall(text)


def _numbers(tokens: Sequence[str]) -> list[tuple[int, int]]:
    """(position, value) of every count of something in the sentence."""
    found: list[tuple[int, int]] = []
    skip = False
    for position, token in enumerate(tokens):
        if skip:
            skip = False
            continue
        following = tokens[position + 1] if position + 1 < len(tokens) else ""
        if token[0].isdigit():
            # "1,1 тисячі" is a magnitude, not a head count this reads.
            if (
                following in MONTHS
                or following in _ORDINAL
                or _NOT_A_COUNT.match(following)
                or "," in token
                or "." in token
            ):
                continue
            value = int(re.sub(r"\D", "", token))
        elif token in _WORD_VALUES:
            # "Один із загиблих" picks one out of a figure; it is not a figure.
            if following in _PARTITIVE:
                continue
            value = _WORD_VALUES[token]
            # "Двадцять п'ять".
            unit = _WORD_VALUES.get(following, 0)
            if value >= 20 and 0 < unit < 10:
                value += unit
                skip = True
        else:
            continue
        found.append((position, value))
    return found


def _kind(token: str) -> tuple[str, bool] | None:
    for kind, stem, singular in _KINDS:
        if stem.match(token):
            return kind, bool(singular and singular.match(token))
    return None


def check(
    headline: str | None,
    summary: Summary,
    sources: Sequence[Source],
) -> list[Mismatch]:
    """Every casualty figure of the post that `sources` do not back.

    Claims of `attributed` and `disputed` blocks are held against the channels
    they name, since "the ministry says eighteen died" is a statement about
    the ministry. Everything else is held against all sources.
    """
    everyone = _Evidence(sources)
    # (text, where, block, part, the sources it answers to)
    pieces: list[tuple[str, str, int | None, int | None, _Evidence]] = []
    if headline:
        pieces.append((headline, "headline", None, None, everyone))
    for index, block in enumerate(summary.blocks):
        if block.type in (ATTRIBUTED, DISPUTED):
            if block.text:
                pieces.append((block.text, block.type, index, None, everyone))
            for part, claim in enumerate(block.claims):
                named = [doc for doc in sources if doc.channel_id in claim["channels"]]
                # Nothing to hold a claim against means the check cannot tell.
                if named:
                    pieces.append((claim["text"], block.type, index, part, _Evidence(named)))
        elif block.type == LIST:
            pieces.extend((item, LIST, index, n, everyone) for n, item in enumerate(block.items))
        elif block.type == TABLE:
            for part, row in enumerate(block.rows):
                # A row means nothing without its column names: "Загиблі | 18".
                names = block.header or [""] * len(row)
                cells = zip(names, row, strict=False)
                line = " ".join(f"{name} {cell}".strip() for name, cell in cells)
                pieces.append((line, TABLE, index, part, everyone))
        else:
            pieces.extend(
                (text, block.type, index, None, everyone)
                for text in (block.text, block.summary)
                if text
            )

    # A post may add up what it says itself: a woman killed on a locomotive and
    # a man killed on the tracks are the headline's "загинули двоє" (Dnipro,
    # 14 December). Totals of the sources' own figures are not accepted the same
    # way: with a handful of them nearly every small number is some total.
    told = [mention for text, *_ in pieces for mention in mentions(text)]
    found: list[Mismatch] = []
    for text, where, at, inside, evidence in pieces:
        found.extend(evidence.check(text, where, at, inside, told))
    return found


class _Evidence:
    """What a set of sources says about casualties, read once."""

    def __init__(self, sources: Sequence[Source]) -> None:
        self.channels = tuple(dict.fromkeys(doc.channel_id for doc in sources))
        # Every figure any reading of the sources gives: a post figure found
        # here is backed.
        self.backing: set[Mention] = set()
        # The likeliest reading only: a figure is called swapped on this, so a
        # sentence that could be read either way cannot make an alarm.
        self.reading: set[Mention] = set()
        self.numbers: set[int] = set()
        self.deaths = False
        self.hurt = False
        for doc in sources:
            text = doc.patched_text or ""
            self.backing.update(mentions(text, SOURCE_WINDOW, every=True))
            self.reading.update(mentions(text, SOURCE_WINDOW))
            for sentence in sentences(text):
                tokens = _tokens(sentence)
                self.numbers.update(value for _, value in _numbers(tokens))
                self.hurt = self.hurt or any(kind in HURT for _, kind, _ in _kinds(tokens))
            lowered = text.lower()
            self.deaths = self.deaths or bool(
                _DEATH_WORDS.search(lowered) or _LOSS_OF_PEOPLE.search(lowered)
            )

    def check(
        self,
        text: str,
        where: str,
        block: int | None = None,
        part: int | None = None,
        told: Sequence[Mention] = (),
    ) -> list[Mismatch]:
        found: list[Mismatch] = []
        for sentence in sentences(text):
            for mention in _sentence_mentions(sentence):
                why = self.why_unsupported(mention, told)
                if why is None:
                    continue
                found.append(
                    Mismatch(
                        figure=mention.figure,
                        kind=mention.kind,
                        why=why,
                        where=where,
                        sentence=sentence,
                        channels=self.channels,
                        block=block,
                        part=part,
                    )
                )
        return found

    def why_unsupported(self, mention: Mention, told: Sequence[Mention] = ()) -> str | None:
        """Why the sources do not back `mention`, or None if they do or it cannot be told.

        `told` is every figure the post gives, for telling a total the post
        makes of its own figures from a swap.
        """
        dead = mention.kind in DEAD
        # A source's "жертви" backs either reading.
        backing = DEAD if dead else HURT | {VICTIMS}
        opposite = HURT if dead else frozenset((KILLED,))
        if any(Mention(mention.figure, kind) in self.backing for kind in backing):
            return None
        if dead and not self.deaths:
            return NO_DEATHS if self.hurt else NO_TOLL
        summed = _adds_up(mention, told)
        # One is no figure to call a swap on: "одна жінка — у тяжкому стані" and
        # "одна людина загинула" stand side by side in the same reports.
        if (
            mention.figure > 1
            and not summed
            and any(Mention(mention.figure, kind) in self.reading for kind in opposite)
        ):
            return SWAPPED
        # One is written in too many ways ("людина", "жінка", "ще одна") to
        # tell its absence from a failure to read it.
        if mention.figure > 1 and mention.figure not in self.numbers:
            return ABSENT
        return None


def _adds_up(total: Mention, told: Sequence[Mention]) -> bool:
    """Whether `total` is a sum of other figures of its side the post gives."""
    side = DEAD if total.kind in DEAD else HURT | {VICTIMS}
    parts = [mention.figure for mention in told if mention.kind in side and mention != total]
    return any(
        sum(addends) == total.figure
        for count in range(2, MAX_ADDENDS + 1)
        for addends in combinations(parts, count)
    )


def unsupported(text: str, sources: Sequence[Source], where: str = "update") -> list[Mismatch]:
    """The tolls of one loose line of text that `sources` do not back."""
    return _Evidence(sources).check(text, where) if text else []


def settle(summary: Summary, mismatches: Sequence[Mismatch], context: str) -> Summary | None:
    """What of the post may go out once the writer has been asked twice.

    None when nothing may: in the headline or the story text, a swapped toll,
    or dead where the sources speak only of the hurt, is the story told wrong.
    The weak reasons pass there with a warning — a post may rightly add up
    figures, or the sources name a death in words this does not know — since
    the alarm was worth a second question, not a lost story. Anything outside
    the headline and the paragraphs is dropped — a claim, a quote, a list item
    — and the post goes out without it.
    """
    held = [m for m in mismatches if m.in_main_text and m.why in HOLDING]
    if held:
        log(held, context, "not published")
        return None
    log([m for m in mismatches if m.in_main_text], context, "published with a warning")
    dropped = [m for m in mismatches if not m.in_main_text]
    if not dropped:
        return summary
    log(dropped, context, "dropped from the post")
    return without(summary, dropped)


def without(summary: Summary, mismatches: Iterable[Mismatch]) -> Summary | None:
    """The post with the blocks, claims and items of `mismatches` taken out.

    Only what the post stands without can be: a claim, a list item, a quote, a
    folded paragraph, a table. A figure in the headline or a paragraph is the
    story itself, and rewriting the number in code would put our guess where
    the writer's error was — so for one of those, or when nothing is left,
    the answer is None.
    """
    drop_blocks: set[int] = set()
    drop_parts: dict[int, set[int]] = {}
    for mismatch in mismatches:
        if mismatch.in_main_text or mismatch.block is None:
            return None
        if mismatch.part is not None and summary.blocks[mismatch.block].type in (
            LIST,
            ATTRIBUTED,
            DISPUTED,
        ):
            drop_parts.setdefault(mismatch.block, set()).add(mismatch.part)
        else:
            drop_blocks.add(mismatch.block)

    blocks: list[SummaryBlock] = []
    for index, block in enumerate(summary.blocks):
        if index in drop_blocks:
            continue
        gone = drop_parts.get(index, set())
        if block.type == LIST and gone:
            items = [item for part, item in enumerate(block.items) if part not in gone]
            # A one-item list is a paragraph wearing a bullet, as in parsing.
            if len(items) == 1:
                blocks.append(SummaryBlock(type=TEXT, text=items[0]))
            elif items:
                blocks.append(replace(block, items=items))
            continue
        if gone:
            claims = [claim for part, claim in enumerate(block.claims) if part not in gone]
            if claims:
                blocks.append(replace(block, claims=claims))
            continue
        blocks.append(block)

    while blocks and blocks[0].type not in POST_LIMITS.opening:
        blocks.pop(0)
    if not blocks:
        return None
    return Summary(headline=summary.headline, blocks=blocks)


def correction(mismatches: Sequence[Mismatch]) -> str:
    """The second request to the writer: what is wrong, and only that."""
    lines = "\n".join(dict.fromkeys(mismatch.describe() for mismatch in mismatches))
    return (
        "У пості є числа загиблих чи поранених, яких джерела не дають:\n"
        f"{lines}\n"
        "Виправ лише ці місця: скільки людей і ким вони були (загиблі, поранені, "
        "постраждалі) — так, як у джерелах, а в attributed і disputed — як у названих "
        "каналах. Якщо джерела цього не кажуть, прибери це твердження. Якщо число "
        "правильне — скажімо, це сума того, що джерела дають окремо, — залиш його. Решту "
        "поста не змінюй. Поверни весь пост тим самим JSON."
    )


def log(mismatches: Iterable[Mismatch], context: str, outcome: str) -> None:
    for mismatch in mismatches:
        logging.warning(
            "Casualty figure not in sources for '%s' (%s): %d %s, %s, in %s: %r;"
            " sources checked: %s",
            context,
            outcome,
            mismatch.figure,
            mismatch.kind,
            mismatch.why,
            mismatch.where,
            mismatch.sentence,
            ", ".join(mismatch.channels),
        )
