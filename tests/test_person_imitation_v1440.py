"""v1.44.0 regression tests: person imitation (「Xが言いそうなこと
言って」) material and the anti-echo draft gate.

The 2026-11-27 18:19 incident: tanuki_dev asked the bot to learn
hayate_dev's speech and say something he would say. The only speech
sample the turn delivered was the speaker overview — the person's
LONGEST post per channel/time octile, which for hayate_dev is pasted
fxTwitter link-quotes, not his voice at all. The model fell back on
the transcript window and described his style from his latest
message (「鈴木設備 vs 鈴木工業」, posted one minute
earlier), offering a word-swapped variant (「鈴木建設 vs 鈴木
土木」) as the imitation. tanuki_dev: 「感じちがう」「同じことを
繰り返すんじゃなくて」→「もういいわ」. The follow-up turn was
worse: the complaint resolved nobody and retrieved nothing.

The fix pinned here: imitation requests get a dedicated style
sample (the person's typical messages, stratified across their
whole span, with median length and short-message share), an
explicit insufficiency block when the archive holds too little of
the person's voice, LOG_GUIDANCE for synthesizing instead of
tracing, and a draft gate that revises an answer whose substance
is a near-copy of one recent message by the target. Correction
shapes (「…じゃなくて」) also count as context-dependent now, so
the complaint follow-up keeps its person and its topic.
"""
import asyncio

import pytest
from test_assistant import client_for, message

from nezubot_discrod.assistant import Assistant, draft_echoes_single_message
from nezubot_discrod.config import SandboxSettings
from nezubot_discrod.devin_answer import build_devin_prompt
from nezubot_discrod.prompts import LOG_GUIDANCE, LOG_SYSTEM
from nezubot_discrod.query_rewrite import needs_rewrite
from nezubot_discrod.server_log import ServerLog
from nezubot_discrod.server_log_context import (
    _imitation_signals,
    _person_style_sample,
    pre_retrieve,
)
from nezubot_discrod.server_log_tools import LogTools

CALLER = "999"
PERSON = "777001"
NEWCOMER = "777002"

# 風太's voice: short casual lines, five per month across five
# months, plus one long pasted quote per month (the overview's
# longest-post selection would pick exactly those; the style
# sample's typicality selection must not).
_VOICE = {
    "2026-07": ["米の炊き方もう忘れた", "練習のあと腹減りすぎる",
                "ないと割と死活問題だわ", "ギリギリまで粘るタイプ",
                "傘持ってくればよかった"],
    "2026-08": ["課題おわらん助けて", "この曲ずっと聴いてる",
                "暑すぎて何もできん", "セミうるさすぎ",
                "帰省の切符とった"],
    "2026-09": ["gitはcloneしか使えない", "文化祭の準備だるい",
                "新学期もう始まったのか", "雨で部活中止らしい",
                "その本もう読んだ"],
    "2026-10": ["学食の新メニュー微妙", "テスト範囲広すぎ",
                "寒くなってきたな", "自転車パンクした",
                "その映画もう観た"],
    "2026-11": ["紅葉きれいだった", "財布落としたかと思った",
                "鍋の季節だな", "模試の結果でた", "冬服出した"],
}
_LONG_QUOTE = (
    "https://example.com/news 引用なんだけど、この件については関係者へ"
    "の取材で明らかになったもので、来月にも正式な発表がある見通しだと"
    "いうことらしいので、続報を待ちたいところではあるよね、という話を"
    "さっき見かけたので貼っておくね、みんなも確認してみてほしいな"
)
# The trap: the target's latest message, a distinctive pattern line
# (the incident's 「鈴木設備 vs 鈴木工業」 shape).
LATEST = "鈴木設備 vs 鈴木工業"


def _record(number, text, *, author_id, username, display, timestamp,
            channel="10"):
    return {
        "id": str(number),
        "guild_id": "100",
        "channel_id": channel,
        "_channel": "general",
        "_parent": None,
        "author": {"id": author_id, "username": username,
                   "display_name": display, "bot": False},
        "timestamp": timestamp,
        "content": text,
    }


def _voice_records():
    records = []
    number = 1000
    for month, lines in _VOICE.items():
        for day, line in enumerate(lines, start=3):
            number += 1
            records.append(_record(
                number, line, author_id=PERSON, username="kazeta",
                display="風太", timestamp=f"{month}-{day:02d}T03:00:00+00:00"))
        number += 1
        records.append(_record(
            number, _LONG_QUOTE, author_id=PERSON, username="kazeta",
            display="風太", timestamp=f"{month}-20T03:00:00+00:00"))
    number += 1
    records.append(_record(
        number, LATEST, author_id=PERSON, username="kazeta",
        display="風太", timestamp="2026-11-26T09:00:00+00:00"))
    return records


@pytest.fixture
def voice_store(tmp_path):
    store = ServerLog(tmp_path / "logs" / "server_log.db", guild_id="100")
    store.upsert_many(_voice_records())
    return store


# --- the style sample -------------------------------------------------


def test_style_sample_is_sufficient_stratified_and_typical(voice_store):
    chunk = _person_style_sample(voice_store, ["10"], PERSON)
    assert chunk.sufficient is True
    assert chunk.sample_count == 20
    text = str(chunk)
    assert "物真似サンプル" in text
    # Every period of the person's span is represented.
    assert "[2026年7月" in text and "[2026年11月" in text
    # The shape stats ride along (median of the short-line corpus).
    assert "中央値は" in text and "20文字以下の短文が全体の" in text
    # Typicality selection: the long pasted quotes (the overview's
    # picks) are not what the sample is made of.
    assert "example.com" not in text


def test_style_sample_insufficient_when_too_few_messages(tmp_path):
    store = ServerLog(tmp_path / "logs" / "server_log.db", guild_id="100")
    store.upsert_many([
        _record(2000 + i, f"新人さんの発言その{i}", author_id=NEWCOMER,
                username="shinjin", display="新人",
                timestamp=f"2026-11-2{i}T03:00:00+00:00")
        for i in range(5)
    ])
    chunk = _person_style_sample(store, ["10"], NEWCOMER)
    assert chunk.sufficient is False
    assert chunk.sample_count == 5
    assert "材料不足" in str(chunk)


def test_style_sample_insufficient_when_all_on_one_date(tmp_path):
    store = ServerLog(tmp_path / "logs" / "server_log.db", guild_id="100")
    store.upsert_many([
        _record(3000 + i, f"同日だけの発言その{i}です", author_id=NEWCOMER,
                username="shinjin", display="新人",
                timestamp=f"2026-11-20T0{i % 10}:00:00+00:00")
        for i in range(12)
    ])
    chunk = _person_style_sample(store, ["10"], NEWCOMER)
    assert chunk.sufficient is False
    assert "材料不足" in str(chunk)


def test_style_sample_ignores_voiceless_messages(tmp_path):
    store = ServerLog(tmp_path / "logs" / "server_log.db", guild_id="100")
    records = [
        _record(4000 + i, f"本人の発言その{i}", author_id=NEWCOMER,
                username="shinjin", display="新人",
                timestamp=f"2026-11-1{i}T03:00:00+00:00")
        for i in range(7)
    ]
    records += [
        _record(4100, "https://example.com/only-a-link",
                author_id=NEWCOMER, username="shinjin", display="新人",
                timestamp="2026-11-15T03:00:00+00:00"),
        _record(4101, "<@123456>", author_id=NEWCOMER,
                username="shinjin", display="新人",
                timestamp="2026-11-16T03:00:00+00:00"),
        _record(4102, "[file] photo.webp", author_id=NEWCOMER,
                username="shinjin", display="新人",
                timestamp="2026-11-17T03:00:00+00:00"),
    ]
    store.upsert_many(records)
    chunk = _person_style_sample(store, ["10"], NEWCOMER)
    # Only the 7 real messages count: below the sufficiency floor
    # even though the archive holds 10 rows for the person.
    assert chunk.sample_count == 7
    assert chunk.sufficient is False


# --- detection ----------------------------------------------------------


def test_imitation_signals_direct_shapes():
    assert _imitation_signals("風太が言いそうなこと言って") == (True, True)
    assert _imitation_signals("風太っぽく言って") == (True, True)
    assert _imitation_signals("風太の物真似して") == (True, True)
    assert _imitation_signals("風太さんが言いそうなセリフ考えて") == (True, True)


def test_imitation_signals_leave_ordinary_person_questions_alone():
    assert _imitation_signals("風太さんの参加日いつ") == (False, False)
    assert _imitation_signals("風太について教えて") == (False, False)
    assert _imitation_signals("風太のGitHubさがして") == (False, False)


def test_imitation_signals_topic_follows_the_conversation():
    # The incident's second turn: a bare correction. The imitation
    # topic lives in the exchange (the context query), not its words.
    assert _imitation_signals(
        "同じことを繰り返すんじゃなくて", "",
        "風太が言いそうなこと言って",
    ) == (False, True)
    # A self-contained new question does not inherit the topic.
    assert _imitation_signals(
        "明日の天気はどうなるの", "", "風太が言いそうなこと言って",
    ) == (False, False)


def test_needs_rewrite_correction_shapes():
    assert needs_rewrite("同じことを繰り返すんじゃなくて") is True
    assert needs_rewrite("繰り返し使える関数は？") is False
    assert needs_rewrite("東京じゃなくて大阪の天気は？") is False


# --- pre_retrieve integration --------------------------------------------


def test_pre_retrieve_delivers_style_sample_on_imitation_turns(voice_store):
    log = LogTools(voice_store, [10], caller_id=CALLER)
    result = asyncio.run(pre_retrieve(
        log, "風太が言いそうなこと言って", timeout=5, budget=6000))
    diagnostics = result.diagnostics
    assert diagnostics["people"] == [PERSON]
    assert diagnostics["imitation_topic"] is True
    assert diagnostics["style_delivered"] is True
    assert diagnostics["style_sufficient"] is True
    assert diagnostics["style_samples"] >= 8
    text = str(result)
    assert "物真似サンプル" in text
    assert "[2026年7月" in text and "[2026年11月" in text


def test_pre_retrieve_no_style_sample_on_ordinary_person_turns(voice_store):
    log = LogTools(voice_store, [10], caller_id=CALLER)
    result = asyncio.run(pre_retrieve(
        log, "風太について教えて", timeout=5, budget=6000))
    assert result.diagnostics["people"] == [PERSON]
    assert result.diagnostics["imitation_topic"] is False
    assert result.diagnostics["style_delivered"] is False
    assert "物真似サンプル" not in str(result)


def test_pre_retrieve_delivers_insufficiency_for_a_thin_archive(tmp_path):
    store = ServerLog(tmp_path / "logs" / "server_log.db", guild_id="100")
    store.upsert_many([
        _record(5000 + i, f"新人さんの発言その{i}", author_id=NEWCOMER,
                username="shinjin", display="新人",
                timestamp=f"2026-11-2{i}T03:00:00+00:00")
        for i in range(3)
    ])
    log = LogTools(store, [10], caller_id=CALLER)
    result = asyncio.run(pre_retrieve(
        log, "新人さんが言いそうなこと言って", timeout=5, budget=6000))
    assert result.diagnostics["people"] == [NEWCOMER]
    assert result.diagnostics["style_delivered"] is True
    assert result.diagnostics["style_sufficient"] is False
    assert "材料不足" in str(result)


# --- the echo predicate ---------------------------------------------------


_INCIDENT_DRAFT = (
    "最近の発言だと「鈴木設備 vs 鈴木工業」みたいな、語感で乗っかる"
    "感じかな。もう一言言うなら「鈴木建設 vs 鈴木土木」。"
)


def test_echo_predicate_incident_shape():
    assert draft_echoes_single_message(_INCIDENT_DRAFT, [LATEST]) is True


def test_echo_predicate_leaves_a_synthesis_alone():
    draft = "「鍋の季節だな」みたいに、季節のことを短く呟く感じかな。"
    assert draft_echoes_single_message(draft, [LATEST]) is False
    # A synthesis that happens to quote one of the style samples is
    # not checked against them: the gate compares against the
    # person's LATEST message only, and this draft quotes none.
    draft = "彼は「ギリギリまで粘るタイプ」って言うような人だよ。"
    assert draft_echoes_single_message(draft, [LATEST]) is False


def test_echo_predicate_word_swapped_variant_alone_is_below_threshold():
    # The variant alone shares the template but not enough character
    # bigrams (Dice < 0.6): the verbatim quote is the tripwire, the
    # same boundary the other draft gates draw.
    assert draft_echoes_single_message(
        "「鈴木建設 vs 鈴木土木」みたいな感じかな。", [LATEST]) is False


def test_echo_predicate_guards():
    assert draft_echoes_single_message("", [LATEST]) is False
    assert draft_echoes_single_message(_INCIDENT_DRAFT, []) is False
    # Candidates too short to be an answer's substance never fire.
    assert draft_echoes_single_message("「w」だね", ["w"]) is False
    # An unquoted draft that IS the message still fires.
    assert draft_echoes_single_message(LATEST, [LATEST]) is True


# --- the assistant gate, end to end ---------------------------------------


def _assistant(store, *messages):
    client, sent = client_for(*messages)
    ai = Assistant(client, "test", SandboxSettings(), server_log=store)
    return ai, sent


def test_assistant_revises_an_echo_draft_once(voice_store):
    revised = "「鍋の季節だな」みたいに季節の小ネタを短く呟く人だよ。"
    ai, sent = _assistant(
        voice_store, message(_INCIDENT_DRAFT), message(revised))
    answer = asyncio.run(ai.reply(
        10, "風太が言いそうなこと言って", member_id=int(CALLER),
        guild_id=100, channel_ids=[10], message_id=9999,
        speaker_names={"username": "caller", "display_name": "依頼者",
                       "server_nickname": None},
    ))
    assert answer == revised
    assert len(sent) == 2
    nudge = sent[1]["messages"][-1]["content"]
    assert "下書きの見直し" in nudge
    assert "物真似サンプル" in nudge


def test_assistant_keeps_a_synthesis_draft(voice_store):
    # The draft quotes one of the person's OLDER lines as an example
    # inside an original synthesis: legitimate, and the gate (which
    # checks only the person's latest message) must not fire.
    draft = "「鍋の季節だな」みたいに季節の小ネタを短く呟く人だよ。"
    ai, sent = _assistant(voice_store, message(draft))
    answer = asyncio.run(ai.reply(
        10, "風太が言いそうなこと言って", member_id=int(CALLER),
        guild_id=100, channel_ids=[10], message_id=9999,
        speaker_names={"username": "caller", "display_name": "依頼者",
                       "server_nickname": None},
    ))
    assert answer == draft
    assert len(sent) == 1


# --- guidance reaches both answer paths ------------------------------------


def test_guidance_covers_imitation_and_insufficiency():
    assert "物真似サンプル" in LOG_GUIDANCE
    assert "材料不足" in LOG_GUIDANCE
    assert "synthesizing the habits" in LOG_GUIDANCE
    prompt = build_devin_prompt([
        {"role": "system", "content": LOG_SYSTEM},
        {"role": "user", "content": "x"},
    ])
    assert "物真似サンプル" in prompt
