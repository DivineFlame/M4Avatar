"""Quick checks that need no video: python -m pytest tests"""
import time

import numpy as np
import pytest

from m4avatar import geometry as G, lipsync
from m4avatar.dograh import parse_embed
from m4avatar.live import NEED, PIC, RATE, Listener, Timeline
from m4avatar.process import find_nods


def test_embed_code_forms():
    s = "js.src = 'https://app.example.com/embed/dograh-widget.js?token=emb_abc12345&environment=production&apiEndpoint=api.example.com';"
    assert parse_embed(s) == ("emb_abc12345", "https://api.example.com")
    assert parse_embed("https://localhost:3010/embed/dograh-widget.js?token=emb_abc12345") == ("emb_abc12345", "http://localhost:8000")
    assert parse_embed(" emb_abc12345 ") == ("emb_abc12345", None)
    with pytest.raises(ValueError):
        parse_embed("<div>hello</div>")


def test_timeline_keeps_order_and_fills_gaps():
    tl = Timeline(); tl.t0 = time.monotonic()
    chunk = np.full(960, .5, np.float32)
    for _ in range(5):
        tl.push(chunk)
    end = tl.w; x = tl.read(end - 4800, end)
    assert end >= NEED and np.all(x == .5)
    assert not tl.read(end, end + 960).any()            # nothing beyond what arrived
    tl.t0 -= 30                                          # half a minute without sound, then more
    tl.push(chunk)
    assert tl.w - tl.now() >= NEED - RATE // 100
    assert not tl.read(tl.w - 2 * 960, tl.w - 960).any() and np.all(tl.read(tl.w - 960, tl.w) == .5)


def test_nods_are_found_and_turns_are_not():
    t = np.arange(500) / 25; p = np.random.default_rng(0).normal(0, .1, 500); yaw = np.zeros(500)
    for k in (4, 10):
        p += 7 * np.sin(np.pi * np.clip((t - k) / 1.0, 0, 1)) ** 2
    ok = np.ones(500, bool)
    assert [round((a + b) / 50) for a, b, _ in find_nods(p, yaw, ok)] in ([4, 10], [5, 11], [4, 11], [5, 10])
    assert find_nods(p, np.where(p > 2, 25, 0), ok) == []


def test_similarity_round_trip():
    p = np.random.default_rng(1).normal(size=(14, 2)) * 50
    M = np.array([[1.1, -.2, 30], [.2, 1.1, -5]])
    assert np.allclose(G.similarity(p, G.apply(M, p)), M) and np.allclose(G.apply(G.invert(M), G.apply(M, p)), p)


def test_model_window_is_long_enough():
    assert len(lipsync.mel(np.zeros(lipsync.BEFORE + lipsync.LOOKAHEAD, np.float32))) >= lipsync.BACK + lipsync.AHEAD
    assert PIC * 25 == RATE


def test_listener_nods_after_speech(monkeypatch):
    monkeypatch.setattr("m4avatar.live.random.random", lambda: 0)
    got = []; li = Listener(got.append, lambda: False); r = np.random.default_rng(2)
    for lv, secs in ((.0005, 1), (.1, 2), (.0005, 1)):
        for _ in range(int(secs * 50)):
            li.feed(r.normal(0, lv, 960), .02)
    assert len(got) == 1


def test_only_listed_sites_can_start_calls(monkeypatch, tmp_path):
    import asyncio
    from aiohttp.test_utils import TestClient, TestServer
    from m4avatar import server
    monkeypatch.setattr(server, "PAGES", {"https://page.example.com"}); monkeypatch.setattr(server, "DATA", tmp_path)
    allow = "Access-Control-Allow-Origin"

    async def go():
        async with TestClient(TestServer(server.make_app())) as c:
            good, bad = {"Origin": "https://page.example.com"}, {"Origin": "https://evil.example.com"}
            r = await c.post("/api/offer", headers=good, data='{"avatar": "000000000000"}')
            assert r.status == 404 and r.headers[allow] == good["Origin"]      # the page can read the reason too
            r = await c.post("/api/offer", headers=bad, data="{}")
            assert r.status == 403 and allow not in r.headers
            assert allow not in (await c.get("/web-ice", headers=bad)).headers
            assert allow not in (await c.get("/api/settings", headers=good)).headers
            assert (await c.put("/api/settings", headers=good, data="{}")).status == 403
    asyncio.run(go())


def test_visitor_page_has_the_same_talk_page():
    from pathlib import Path
    root = Path(__file__).parents[1]
    assert (root / "m4avatar/web/live.js").read_bytes() == (root / "visitor-page/src/live.js").read_bytes()


def test_video_arrives_in_pieces_and_resumes(monkeypatch, tmp_path):
    import asyncio
    from aiohttp.test_utils import TestClient, TestServer
    from m4avatar import server
    monkeypatch.setattr(server, "DATA", tmp_path); got = {}

    async def run_job(aid, d, src, name):
        got.update(video=src.read_bytes(), name=name, ext=src.suffix)
    monkeypatch.setattr(server, "run_job", run_job)

    async def go():
        async with TestClient(TestServer(server.make_app())) as c:
            start = {"name": "Maya", "consent": True, "filename": "me.MP4", "size": 10}
            assert (await c.post("/api/uploads", json={**start, "consent": False})).status == 400
            assert (await c.post("/api/uploads", json={**start, "filename": "me.exe"})).status == 400
            url = "/api/uploads/" + (await (await c.post("/api/uploads", json=start)).json())["id"]
            put = lambda at, b: c.put(f"{url}?at={at}", data=b)
            assert (await (await put(0, b"01234")).json())["received"] == 5
            assert (await (await put(0, b"01234")).json())["received"] == 5      # a repeated piece is not added twice
            assert (await put(5, b"567890")).status == 400                       # more than announced
            assert (await c.put("/api/uploads/..%2f..%2fx?at=0", data=b"x")).status == 404
    asyncio.run(go())

    async def whole():
        async with TestClient(TestServer(server.make_app())) as c:
            url = "/api/uploads/" + (await (await c.post("/api/uploads", json={"name": "", "consent": True, "filename": "a.mov", "size": 10})).json())["id"]
            await c.put(url + "?at=0", data=b"01234")
            for _ in range(2):                                                   # the last answer may get lost
                assert (await (await c.put(url + "?at=5", data=b"56789")).json())["received"] == 10
            await asyncio.sleep(0)
    asyncio.run(whole())
    assert got == {"video": b"0123456789", "name": "Avatar", "ext": ".mov"}
