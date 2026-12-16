"""Tests for the casualty check: a toll in a post has to be a toll in its sources.

The wording here is the sources' own wherever a case came from a real story,
because the check reads wording and a tidied-up sentence would test something
the sources never say.
"""

import json
from dataclasses import dataclass
from typing import Any

from nyan import casualties
from nyan.casualties import ABSENT, NO_DEATHS, NO_TOLL, SWAPPED, Mention, check, mentions
from nyan.clusters import Cluster
from nyan.document import Document
from nyan.summary import Summary, SummaryBlock


@dataclass
class Source:
    channel_id: str
    patched_text: str


def post(headline: str, *blocks: dict[str, Any]) -> tuple[str, Summary]:
    return headline, Summary(headline, [SummaryBlock.fromdict(block) for block in blocks])


def text(value: str) -> dict[str, Any]:
    return {"type": "text", "text": value}


def claim(kind: str, value: str, *channels: str) -> dict[str, Any]:
    return {"type": kind, "claims": [{"text": value, "channels": list(channels)}]}


# Zaporizhzhia, 16 December: the sources of post 45150 as they were published.
ZAPORIZHZHIA = [
    Source(
        "dsns_telegram",
        "‼️ UPD: до 18 зросла кількість постраждалих внаслідок російських авіаударів по "
        "Запоріжжю 15 грудня. Серед них - двоє дітей.",
    ),
    Source(
        "ivan_fedorov_zp",
        "❗️Одна людина загинула,  23, зокрема й двоє дітей, – поранені внаслідок ворожих "
        "атак на Запоріжжя\n\nЗагалом упродовж доби окупанти завдали 615 ударів по 43 "
        "населених пунктах Запорізької області.",
    ),
    Source(
        "uaobozrevatel",
        "До 18 зросла кількість постраждалих внаслідок російських авіаударів по Запоріжжю "
        "15 грудня, — ДСНС\n\nСеред них - двоє дітей. Внаслідок удару одна людина загинула.",
    ),
    Source(
        "mvs_ukraine",
        "💔Кількість потерпілих внаслідок ударів КАБами по Запоріжжю зросла до 18. Ще одна "
        "людина загинула\n\nРятувальники обстежили територію для виявлення потерпілих та "
        "надання їм допомоги.",
    ),
]


def test_eighteen_hurt_written_as_eighteen_dead_is_caught() -> None:
    """Post 45150: the ministry's eighteen casualties became eighteen dead in its name."""
    headline, summary = post(
        "У Запоріжжі внаслідок авіаударів загинула людина",
        text("Ударів завдали 15 грудня. Кількість поранених зросла до 18, серед них двоє дітей."),
        claim(
            "disputed", "кількість загиблих зросла до 18, ще одна людина загинула", "mvs_ukraine"
        ),
    )

    found = check(headline, summary, ZAPORIZHZHIA)

    assert [(m.figure, m.kind, m.why, m.where) for m in found] == [
        (18, "killed", SWAPPED, "disputed")
    ]
    # Held against the channel the claim names, not against everyone.
    assert found[0].channels == ("mvs_ukraine",)
    assert found[0].block == 1 and found[0].part == 0


def test_the_same_post_with_the_ministry_quoted_right_passes() -> None:
    """Injured for what a source called affected is ordinary news language."""
    headline, summary = post(
        "У Запоріжжі внаслідок авіаударів загинула людина",
        text("Кількість поранених зросла до 18, серед них двоє дітей."),
        claim("attributed", "кількість потерпілих зросла до 18", "mvs_ukraine"),
    )

    assert check(headline, summary, ZAPORIZHZHIA) == []


def test_a_figure_credited_to_a_channel_that_never_gave_it_is_caught() -> None:
    headline, summary = post(
        "Удар по Запоріжжю",
        text("Одна людина загинула."),
        claim("attributed", "поранено 23 людини", "dsns_telegram"),
    )

    found = check(headline, summary, ZAPORIZHZHIA)

    assert [(m.figure, m.why) for m in found] == [(23, ABSENT)]


def test_dead_in_the_headline_where_the_sources_have_only_wounded() -> None:
    sources = [
        Source("a", "У Марганці через атаку постраждали двоє людей."),
        Source("b", "У Марганці поранень зазнали двоє людей."),
    ]
    headline, summary = post("У Марганці загинули двоє", text("Атакував FPV-дрон."))

    found = check(headline, summary, sources)

    assert [(m.figure, m.kind, m.why, m.where) for m in found] == [
        (2, "killed", NO_DEATHS, "headline")
    ]


def test_wounded_written_for_the_dead_is_caught() -> None:
    sources = [
        Source("a", "Внаслідок удару загинули троє людей. Ще одну людину поранено."),
        Source("b", "Троє загиблих — попередні дані ОВА."),
    ]
    headline, summary = post("Удар по Сумах", text("Троє людей дістали поранення."))

    found = check(headline, summary, sources)

    assert [(m.figure, m.kind, m.why) for m in found] == [(3, "injured", SWAPPED)]


def test_a_source_sentence_that_reads_either_way_backs_either_reading() -> None:
    """The price of never holding a correct post on a misread source.

    "Одна людина загинула, 23 ... поранені" (Zaporizhzhia ОВА) puts 23 nearer the
    dead than the wounded; read strictly, a post saying 23 wounded would be
    called swapped and held. So every casualty word near a source's figure
    backs it, and a swap inside one such sentence goes unseen.
    """
    zova = [ZAPORIZHZHIA[1]]
    assert check(*post("Поранено 23 людини", text("Атака.")), zova) == []
    mixed = [Source("a", "Внаслідок удару загинули троє людей, ще одну людину поранено.")]
    assert check(*post("Поранено трьох людей", text("Атака.")), mixed) == []


def test_russian_sources_back_a_ukrainian_post() -> None:
    sources = [
        Source("ru_a", "В результате атаки погибли пятеро, еще двое ранены."),
        Source("ru_b", "Число погибших выросло до пяти человек, пострадавших — двое."),
    ]
    headline, summary = post(
        "Удар по Бєлгороду: п'ятеро загиблих", text("Ще двоє людей поранені.")
    )

    assert check(headline, summary, sources) == []


def test_russian_sources_catch_a_swap() -> None:
    sources = [Source("ru", "В результате атаки погибли двое. Ранены пятеро человек.")]
    headline, summary = post("Внаслідок атаки загинули п'ятеро", text("Атакували дрони."))

    found = check(headline, summary, sources)

    assert [(m.figure, m.why) for m in found] == [(5, SWAPPED)]


def test_a_denied_casualty_is_no_casualty() -> None:
    sources = [Source("ru", "В результате атаки ранены пятеро человек, погибших нет.")]
    headline, summary = post("Внаслідок атаки загинули п'ятеро", text("Атакували дрони."))

    # "Погибших нет" is no toll of the dead, so the five are the wounded.
    assert [(m.figure, m.why) for m in check(headline, summary, sources)] == [(5, SWAPPED)]
    assert mentions("Загиблих і поранених немає.") == []


def test_a_death_named_in_other_words_is_still_a_death() -> None:
    """Each of these was called "deaths in no source" and would have held a true post."""
    cases = [
        ("Вбито 3 бойовиків ХАМАС", "ЦАХАЛ ліквідував трьох бойовиків ХАМАС"),
        (
            "Суд засудив водія, який збив на смерть двох дітей",
            "ДТП: водій насмерть збив двох дітей",
        ),
        ("Загинули щонайменше 27 людей, 108 поранені", "At least 27 killed, 108 injured"),
        (
            "За добу ворог втратив 1150 осіб убитими й пораненими",
            "Втрати ворога за добу: 1150 осіб",
        ),
    ]
    for written, source in cases:
        assert casualties.unsupported(written, [Source("a", source)]) == [], written


def test_dead_where_the_sources_speak_of_no_casualties_is_asked_about_not_held() -> None:
    sources = [Source("a", "Вночі дрони атакували Одесу, пошкоджено два будинки.")]
    headline, summary = post("В Одесі загинули двоє", text("Пошкоджено два будинки."))

    found = check(headline, summary, sources)

    assert [(m.figure, m.why) for m in found] == [(2, NO_TOLL)]
    assert casualties.settle(summary, found, "test") is summary


def test_number_words_are_read_as_numbers() -> None:
    assert mentions("загинули дев'ятеро людей") == [Mention(9, "killed")]
    assert mentions("семеро постраждалих") == [Mention(7, "affected")]
    assert mentions("Двадцять п'ять людей поранено") == [Mention(25, "injured")]
    assert mentions("погибли двое") == [Mention(2, "killed")]
    assert mentions("Кількість постраждалих зросла до восьми") == [Mention(8, "affected")]


def test_a_singular_casualty_is_a_figure_of_one() -> None:
    assert mentions("Загинула жінка.") == [Mention(1, "killed")]
    assert mentions("Внаслідок атаки загинула одна людина.") == [Mention(1, "killed")]
    assert mentions("Загибла — 58-річна мешканка.") == [Mention(1, "killed")]


def test_ages_dates_and_money_are_not_tolls() -> None:
    assert mentions("Загинула 58-річна жінка.") == [Mention(1, "killed")]
    assert mentions("Удару завдали 15 грудня, загиблих немає.") == []
    assert mentions("За вбивство їй обіцяли 6 000 доларів.") == []
    assert mentions("Постраждалих уже понад 1,1 тисячі.") == []


def test_missing_and_rescued_people_do_not_count_as_casualties() -> None:
    assert mentions("Троє людей зникли безвісти, ще двоє загинули.") == [
        Mention(2, "killed")
    ]
    assert mentions("З-під завалів врятували 12 людей.") == []


def test_a_count_belongs_to_what_was_counted() -> None:
    told = "Кількість постраждалих від атаки 2 грудня зросла до 47, восьмеро загинули."
    assert mentions(told) == [
        Mention(47, "affected"),
        Mention(8, "killed"),
    ]


def test_a_figure_belongs_to_its_own_clause() -> None:
    assert mentions("Загинув чоловік, ще 33 людини були поранені.") == [
        Mention(33, "injured"),
        Mention(1, "killed"),
    ]
    assert mentions("У 2009 році він убив 13 людей і поранив 32.") == [
        Mention(13, "killed"),
        Mention(32, "injured"),
    ]


def test_fighting_for_a_life_is_not_a_death() -> None:
    """Kharkiv bus station, 3 December: a post of five wounded was read as a swap."""
    sources = [
        Source(
            "interfax",
            "Одна жінка перебуває у вкрай важкому стані, за її життя борються медики.",
        ),
        Source(
            "suspilne",
            "Шестеро людей загинули, 13 постраждали. У лікарні перебувають п'ятеро людей.",
        ),
    ]
    headline, summary = post(
        "Удар по автовокзалу в Харкові: шестеро загиблих",
        text("У лікарнях залишаються п’ятеро постраждалих, одна жінка — у вкрай тяжкому стані."),
    )

    assert check(headline, summary, sources) == []


def test_a_year_is_not_a_figure() -> None:
    assert mentions("У 2022-го храм постраждав від артобстрілу.") == [Mention(1, "affected")]


def test_a_correct_strike_post_passes() -> None:
    sources = [
        Source(
            "dsns",
            "На Дніпропетровщині внаслідок російських атак загинули 4 людини, ще 21 "
            "постраждала!\n◾У Дніпрі загинули троє людей, ще 15 постраждали. Один із ударів "
            "прийшовся по електровозу в Новокодацькому районі. На місці загинула 56-річна "
            "жінка, ще п’ятеро людей постраждали.\nВнаслідок іншої атаки на залізничну "
            "інфраструктуру загинув 50-річний чоловік.",
        ),
        Source("adm_dp", "Четверо людей загинули, 21 постраждала."),
    ]
    headline, summary = post(
        # A woman and a man: a sum the post may make.
        "У Дніпрі під час атак на залізницю загинули двоє",
        text(
            "Один із ударів припав на електровоз у Новокодацькому районі: загинула 56-річна "
            "жінка, ще п’ятеро людей постраждали."
        ),
        {"type": "list", "items": ["Загалом в області загинули четверо", "21 людина постраждала"]},
    )

    found = check(headline, summary, sources)
    # No source writes "двоє" for the dead, so the writer is asked about it, but
    # a sum is never called a swap and the post goes out as written.
    assert [(m.figure, m.why) for m in found] == [(2, ABSENT)]
    assert casualties.settle(summary, found, "test") is summary


def test_a_figure_and_one_more_is_added_up() -> None:
    """Kamianske, 13 December: "двох поліцейських та військовослужбовця" is three."""
    sources = [
        Source("police", "Розшукували за вбивство двох поліцейських та військовослужбовця.")
    ]
    headline, summary = post(
        "Поліція ліквідувала підозрюваного у вбивстві трьох людей",
        text("Операція тривала дві доби."),
    )

    assert check(headline, summary, sources) == []


def test_a_post_that_adds_up_and_restates_passes() -> None:
    sources = [
        Source("a", "Загинули троє людей, серед них дитина."),
        Source("b", "Поранено двох жінок і чоловіка."),
    ]
    headline, summary = post(
        "Удар по Харкову: троє загиблих",
        text("Серед загиблих — дитина. Поранено трьох людей."),
    )

    assert check(headline, summary, sources) == []


def test_victims_count_as_the_dead_in_a_post_and_as_either_in_a_source() -> None:
    hurt = [Source("a", "Кількість постраждалих зросла до 12.")]
    either = [Source("a", "Кількість жертв зросла до 12.")]

    assert check(*post("Кількість жертв зросла до 12", text("Атакували дрони.")), hurt)
    assert check(*post("Кількість постраждалих зросла до 12", text("Атака.")), either) == []
    assert check(*post("Кількість загиблих зросла до 12", text("Атака.")), either) == []


def test_a_claim_naming_a_channel_we_do_not_have_is_let_through() -> None:
    """Nothing to hold it against means the check cannot tell."""
    headline, summary = post(
        "Удар", text("Атакували дрони."), claim("attributed", "загинули 40 людей", "elsewhere")
    )

    assert check(headline, summary, ZAPORIZHZHIA) == []


def test_a_swap_in_a_claim_drops_only_that_claim() -> None:
    headline, summary = post(
        "У Запоріжжі внаслідок авіаударів загинула людина",
        text("Кількість поранених зросла до 18."),
        {
            "type": "disputed",
            "claims": [
                {"text": "кількість загиблих зросла до 18", "channels": ["mvs_ukraine"]},
                {"text": "поранених 23", "channels": ["ivan_fedorov_zp"]},
            ],
        },
    )

    settled = casualties.settle(summary, check(headline, summary, ZAPORIZHZHIA), "test")

    assert settled is not None
    assert [block.type for block in settled.blocks] == ["text", "disputed"]
    assert settled.blocks[1].claims == [{"text": "поранених 23", "channels": ["ivan_fedorov_zp"]}]


def test_a_swap_in_the_story_text_cannot_be_settled() -> None:
    headline, summary = post(
        "У Запоріжжі загинули 18 людей", text("Серед них двоє дітей.")
    )

    assert casualties.settle(summary, check(headline, summary, ZAPORIZHZHIA), "test") is None


def test_an_absent_figure_in_the_story_text_goes_out() -> None:
    """It may be a sum the check cannot see; a story is not lost on a maybe."""
    sources = [Source("a", "Загинули поліцейський і військовий.")]
    headline, summary = post("Загинули двоє", text("Стріляв чоловік."))

    found = check(headline, summary, sources)
    assert found
    assert casualties.settle(summary, found, "test") is summary


def test_the_writer_is_told_what_is_wrong_and_by_whom() -> None:
    headline, summary = post(
        "Удар",
        text("Атака."),
        claim("disputed", "кількість загиблих зросла до 18", "mvs_ukraine"),
    )

    request = casualties.correction(check(headline, summary, ZAPORIZHZHIA))

    assert "«кількість загиблих зросла до 18»" in request
    assert "mvs_ukraine" in request
    assert "у джерелах 18 — це поранені чи постраждалі" in request


def test_an_update_line_is_held_to_the_sources() -> None:
    assert casualties.unsupported("загиблих 18", ZAPORIZHZHIA)
    assert casualties.unsupported("постраждалих 18", ZAPORIZHZHIA) == []


# The writer, through the cluster.


def _doc(channel: str, value: str) -> Document:
    return Document(
        url=f"https://t.me/{channel}/1",
        channel_id=channel,
        post_id=1,
        views=1,
        pub_time=1,
        text=value,
        patched_text=value,
    )


def _zaporizhzhia() -> Cluster:
    cluster = Cluster()
    for source in ZAPORIZHZHIA:
        cluster.add(_doc(source.channel_id, source.patched_text))
    cluster.saved_annotation_doc = cluster.docs[0]
    return cluster


WRONG = {
    "headline": "У Запоріжжі внаслідок авіаударів загинула людина",
    "blocks": [
        {"type": "text", "text": "Кількість поранених зросла до 18, серед них двоє дітей."},
        {
            "type": "disputed",
            "claims": [
                {"text": "кількість загиблих зросла до 18", "channels": ["mvs_ukraine"]}
            ],
        },
    ],
}
RIGHT = {"headline": WRONG["headline"], "blocks": WRONG["blocks"][:1]}
WRONG_HEADLINE = {
    "headline": "У Запоріжжі загинули 18 людей",
    "blocks": [{"type": "text", "text": "Серед них двоє дітей."}],
}


def _writer(monkeypatch, *answers: dict[str, Any]) -> list[dict[str, Any]]:  # type: ignore[no-untyped-def]
    calls: list[dict[str, Any]] = []

    def fake_openai_completion(**kwargs: Any) -> str:
        calls.append(kwargs)
        return json.dumps(answers[min(len(calls), len(answers)) - 1], ensure_ascii=False)

    monkeypatch.setattr("nyan.clusters.openai_completion", fake_openai_completion)
    monkeypatch.setattr("nyan.clusters._ANALYSIS_CACHE", {})
    return calls


def test_the_writer_is_asked_once_more_and_its_correction_is_used(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    cluster = _zaporizhzhia()
    calls = _writer(monkeypatch, WRONG, RIGHT)

    assert [block.type for block in cluster.summary.blocks] == ["text"]
    assert len(calls) == 2
    # The second request carries the first answer and the mismatch.
    retry = calls[1]["messages"]
    assert retry[-2]["role"] == "assistant"
    assert "кількість загиблих зросла до 18" in retry[-1]["content"]


def test_a_correct_post_costs_no_second_request(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    cluster = _zaporizhzhia()
    calls = _writer(monkeypatch, RIGHT)

    assert cluster.summary
    assert len(calls) == 1


def test_a_claim_still_wrong_after_the_second_request_is_dropped(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    cluster = _zaporizhzhia()
    calls = _writer(monkeypatch, WRONG, WRONG)

    assert cluster.headline == WRONG["headline"]
    assert [block.type for block in cluster.summary.blocks] == ["text"]
    assert len(calls) == 2


def test_a_new_story_with_a_wrong_toll_in_its_headline_is_held(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    cluster = _zaporizhzhia()
    _writer(monkeypatch, WRONG_HEADLINE, WRONG_HEADLINE)

    assert cluster.headline is None
    assert cluster.analysis_failed


def _failing_writer(monkeypatch, second: Any) -> None:  # type: ignore[no-untyped-def]
    """A writer whose first answer is `WRONG` and whose second is `second`,
    or raises it when it is an exception."""
    calls: list[int] = []

    def fake_openai_completion(**kwargs: Any) -> str:
        calls.append(1)
        if len(calls) == 1:
            return json.dumps(WRONG, ensure_ascii=False)
        if isinstance(second, Exception):
            raise second
        return str(second)

    monkeypatch.setattr("nyan.clusters.openai_completion", fake_openai_completion)
    monkeypatch.setattr("nyan.clusters._ANALYSIS_CACHE", {})


def test_a_second_request_that_fails_settles_the_first_answer(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """No worse off than without the check: the wrong claim goes, the post stays."""
    for second in (TimeoutError("gateway"), "not json at all", "", '{"headline": ""}'):
        cluster = _zaporizhzhia()
        _failing_writer(monkeypatch, second)

        assert cluster.headline == WRONG["headline"], second
        assert [block.type for block in cluster.summary.blocks] == ["text"], second


def test_a_failed_second_request_still_holds_a_swapped_headline(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    cluster = _zaporizhzhia()
    calls: list[int] = []

    def fake_openai_completion(**kwargs: Any) -> str:
        calls.append(1)
        if len(calls) > 1:
            raise TimeoutError("gateway")
        return json.dumps(WRONG_HEADLINE, ensure_ascii=False)

    monkeypatch.setattr("nyan.clusters.openai_completion", fake_openai_completion)
    monkeypatch.setattr("nyan.clusters._ANALYSIS_CACHE", {})

    assert cluster.headline is None
    assert cluster.analysis_failed


def test_a_published_story_keeps_its_text_when_the_rewrite_has_a_wrong_toll(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    cluster = _zaporizhzhia()
    _writer(monkeypatch, RIGHT)
    published = cluster.analysis
    assert published["headline"] == RIGHT["headline"]

    cluster.force_rewrite = True
    _writer(monkeypatch, WRONG_HEADLINE, WRONG_HEADLINE)

    assert cluster.headline == RIGHT["headline"]
    assert cluster.summary.blocks[0].text == RIGHT["blocks"][0]["text"]
    assert not cluster.analysis_failed
