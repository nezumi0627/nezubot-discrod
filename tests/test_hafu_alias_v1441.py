"""v1.44.1: 「はやて」 is registered as an owner-confirmed appellation
of hayate_dev (123456789012345679, display name 疾風).

At v1.44.0 the name was judged a tanuki_dev coinage and deliberately not
registered: the whole archive holds three uses of it, all by tanuki_dev,
and mining never established it (its only mined row names hayate_dev's
previous account, at count 1). The owner corrected that judgement on
2026-11-27: はやて is the person's own name, not tanuki_dev's coinage, and
the in-channel statement 「はやては @hayate_dev ね」 backs the identity.
The registration lives in MANUAL_APPELLATIONS (code, merged into
every loaded index under a reserved caller id), so mining passes —
which only ever add rows of their own — cannot erase it.
"""

import sqlite3

from test_server_log import record

from nezubot_discrod.appellations import (
    GLOBAL_MIN_COUNT,
    MANUAL_APPELLATIONS,
    MANUAL_CALLER_ID,
    AppellationIndex,
    ensure_appellation_schema,
    manual_appellation_rows,
    mine_appellations,
)
from nezubot_discrod.server_log import ServerLog
from nezubot_discrod.server_log_context import resolve_people

HAFU_SUN = "123456789012345679"


def _empty_db():
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    ensure_appellation_schema(db)
    return db


def test_registry_names_hayate_dev_under_a_reserved_caller():
    assert MANUAL_APPELLATIONS == {"はやて": HAFU_SUN}
    rows = manual_appellation_rows()
    assert rows == [(HAFU_SUN, MANUAL_CALLER_ID, "はやて", GLOBAL_MIN_COUNT)]
    # Distinguishable from mined evidence: the caller id is the
    # reserved marker, never a real member id.
    assert not MANUAL_CALLER_ID.isdigit()


def test_manual_rows_filter_keeps_targeted_loads_targeted():
    assert manual_appellation_rows(only={"タヌキ"}) == []
    assert manual_appellation_rows(only={"はやて"}) == manual_appellation_rows()


def test_load_resolves_hafu_from_an_empty_table():
    index = AppellationIndex.load(_empty_db())
    # Any caller: the registration is caller-independent, like a
    # globally established appellation.
    assert index.match("はやてさんが言いそうなこと言って", 424242) == [HAFU_SUN]
    assert index.match("はやてって知ってる？", 123456789012345678) == [HAFU_SUN]
    assert index.by_appellation["はやて"] == {HAFU_SUN: GLOBAL_MIN_COUNT}


def test_registration_applies_before_mining_ever_ran():
    # A fresh archive has no appellations table at all (the miner
    # creates it). The registration is code, so it resolves anyway.
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    index = AppellationIndex.load(db)
    assert index.match("はやてさんが言いそうなこと言って", 424242) == [HAFU_SUN]
    targeted = AppellationIndex.load_for_text(
        db, "はやてさんが言いそうなこと言って")
    assert targeted.match("はやてさんが言いそうなこと言って", 424242) == [HAFU_SUN]


def test_load_for_text_resolves_and_stays_targeted():
    targeted = AppellationIndex.load_for_text(
        _empty_db(), "はやてさんが言いそうなこと言って")
    assert targeted is not None
    assert targeted.match("はやてさんが言いそうなこと言って", 424242) == [HAFU_SUN]
    other = AppellationIndex.load_for_text(_empty_db(), "タヌキさん来た")
    assert other is not None
    assert "はやて" not in other.by_appellation


def test_mining_pass_does_not_erase_the_registration(tmp_path):
    store = ServerLog(tmp_path / "logs" / "server_log.db", guild_id="100")
    mine_appellations(store)
    with store.connect() as db:
        # Nothing was mined into the table; the registration is not
        # a table row at all, yet resolution still sees it.
        assert db.execute("SELECT count(*) FROM appellations").fetchone()[0] == 0
        index = AppellationIndex.load(db)
    assert index.match("はやてさんが言いそうなこと言って", 424242) == [HAFU_SUN]


def test_resolve_people_hafu_for_handleless_imitation_request(tmp_path):
    store = ServerLog(tmp_path / "logs" / "server_log.db", guild_id="100")
    rows = []
    for index in range(10):
        value = record(index + 1, channel="10", text=f"hafuの発言 {index}")
        value["id"] = str(100 + index)
        value["author"] = {"id": HAFU_SUN, "username": "hayate_dev",
                           "bot": False}
        rows.append(value)
    store.upsert_many(rows)
    # The v1.44.0 incident follow-up shape: no handle, no mention,
    # just the name the owner confirmed is the person's own.
    assert resolve_people(
        store, [10], "はやてさんが言いそうなこと言って", 999) == [HAFU_SUN]
    # An unrelated question still resolves to nobody.
    assert resolve_people(store, [10], "関係ない話", 999) == []
