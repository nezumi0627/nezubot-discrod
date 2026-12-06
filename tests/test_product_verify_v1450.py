"""v1.45.0: product spec verification must be able to complete.

Incident (2026-11-29, #雑談): asked for a Rakuten tablet with real
(non-virtual) memory >= 8GB and resolution >= 1920x1080, the bot
answered three turns in a row without a single product link. Two
mechanical causes, both pinned here:

- read_web_page fetched with the generic 10s budget while Rakuten
  item pages need ~12s through the egress proxy, so every item page
  timed out (the tool log showed exactly 10.0s per call);
- browse_page waited for domcontentloaded with a 15s budget, which
  heavy commerce pages hold open with tracker floods, so the goto
  timed out and the whole render was discarded even though the DOM
  was already usable.

And one guidance cause: WEB_GUIDANCE never said that a shop link
plus manufacturer-verified specs completes such a request, so the
model withheld the link whenever the shop page itself did not print
the specs.
"""

import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest

from nezubot_discrod.prompts import WEB_GUIDANCE
from nezubot_discrod.updates import UPDATES
from nezubot_discrod.web_browser import BROWSE_NAVIGATION_TIMEOUT_MS, BrowserSearch
from nezubot_discrod.web_tools import PAGE_FETCH_TIMEOUT, WebTools

ITEM_HTML = (
    "<html><body><p>ディスプレイ 8.8インチ WQXGA 2560×1600 "
    "RAM容量 12GB</p></body></html>"
)


def test_read_web_page_uses_the_page_fetch_timeout():
    web = WebTools()
    fetch = AsyncMock(
        return_value=(
            "https://example.org/item",
            "text/html",
            "<html><body><p>RAM 12GB</p></body></html>",
        )
    )
    with patch("nezubot_discrod.web_tools.fetch_text", fetch):
        result = json.loads(
            web.call("read_web_page", {"url": "https://example.org/item"})
        )
    assert "RAM 12GB" in result["text"]
    assert fetch.call_args.kwargs["timeout"] == PAGE_FETCH_TIMEOUT
    # The old fetch_text default that cut every Rakuten item page off.
    assert PAGE_FETCH_TIMEOUT > 10


def test_wikipedia_read_keeps_the_default_fetch_budget():
    web = WebTools()
    payload = json.dumps(
        {"query": {"pages": [{"title": "X", "extract": "body"}]}}
    )
    fetch = AsyncMock(
        return_value=(
            "https://ja.wikipedia.org/w/api.php",
            "application/json",
            payload,
        )
    )
    with patch("nezubot_discrod.web_tools.fetch_text", fetch):
        web.call("wikipedia_read", {"title": "X"})
    assert "timeout" not in fetch.call_args.kwargs


class _FakePage:
    def __init__(self, *, url, goto_error=None, html=ITEM_HTML):
        self.url = url
        self._goto_error = goto_error
        self._html = html
        self.goto_kwargs = None

    async def goto(self, url, **kwargs):
        self.goto_kwargs = kwargs
        if self._goto_error is not None:
            raise self._goto_error

    async def wait_for_timeout(self, ms):
        pass

    async def title(self):
        return "Item page"

    async def content(self):
        return self._html


class _FakeContext:
    def __init__(self, page):
        self._page = page

    async def route(self, pattern, handler):
        pass

    async def route_web_socket(self, pattern, handler):
        pass

    async def new_page(self):
        return self._page

    async def close(self):
        self.closed = True


class _FakeBrowser:
    def __init__(self, page):
        self._page = page

    def is_connected(self):
        return True

    async def new_context(self, **kwargs):
        return _FakeContext(self._page)


def _tier_with_page(monkeypatch, page):
    tier = BrowserSearch()

    async def fake_ensure():
        return _FakeBrowser(page)

    monkeypatch.setattr(tier, "_ensure_browser", fake_ensure)
    return tier


def test_browse_uses_the_browse_navigation_budget(monkeypatch):
    page = _FakePage(url="https://item.example.co.jp/shop/1/")
    tier = _tier_with_page(monkeypatch, page)
    result = asyncio.run(tier.browse("https://item.example.co.jp/shop/1/"))
    assert result is not None
    assert "2560×1600" in result["html"]
    assert page.goto_kwargs["wait_until"] == "domcontentloaded"
    assert page.goto_kwargs["timeout"] == BROWSE_NAVIGATION_TIMEOUT_MS
    # The old shared budget that Rakuten item pages blew through.
    assert BROWSE_NAVIGATION_TIMEOUT_MS > 15000


def test_browse_harvests_the_dom_after_a_navigation_timeout(monkeypatch):
    playwright = pytest.importorskip("playwright.async_api")
    page = _FakePage(
        url="https://item.example.co.jp/shop/1/",
        goto_error=playwright.TimeoutError("Page.goto: Timeout exceeded"),
    )
    tier = _tier_with_page(monkeypatch, page)
    result = asyncio.run(tier.browse("https://item.example.co.jp/shop/1/"))
    assert result is not None
    assert result["url"] == "https://item.example.co.jp/shop/1/"
    assert "RAM容量 12GB" in result["html"]


def test_browse_still_fails_when_navigation_never_committed(monkeypatch):
    playwright = pytest.importorskip("playwright.async_api")
    page = _FakePage(
        url="about:blank",
        goto_error=playwright.TimeoutError("Page.goto: Timeout exceeded"),
    )
    tier = _tier_with_page(monkeypatch, page)
    result = asyncio.run(tier.browse("https://item.example.co.jp/shop/1/"))
    assert result is None


def test_web_guidance_covers_product_spec_verification():
    assert "manufacturer's official spec page" in WEB_GUIDANCE
    assert (
        "A shop link plus manufacturer-verified specs is a complete answer"
        in WEB_GUIDANCE
    )
    assert "do not withhold the link" in WEB_GUIDANCE
    assert "virtual or swap memory" in WEB_GUIDANCE
    assert "name what was tried" in WEB_GUIDANCE
    assert "narrow to a few promising candidates" in WEB_GUIDANCE


def test_latest_update_is_v1460():
    assert UPDATES[0].version == "1.49.0"
