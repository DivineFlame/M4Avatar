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


def test_shaky_camera_is_measured_on_the_background():
    import cv2
    from m4avatar import engine
    rng = np.random.default_rng(3); W, H = 320, 480
    wall = cv2.GaussianBlur(rng.uniform(0, 255, (H + 40, W + 40)).astype(np.float32), (0, 0), 2)
    shake = rng.normal(0, 1.5, (60, 2)); shake -= np.median(shake, 0)
    base, off = b"", [0]
    for i, (dx, dy) in enumerate(shake):
        f = cv2.warpAffine(wall, np.float32([[1, 0, dx - 20], [0, 1, dy - 20]]), (W, H), flags=cv2.INTER_CUBIC)
        cv2.circle(f, (160 + i % 7, 300), 90, 30, -1)            # the person moves on their own
        j = cv2.imencode(".jpg", np.dstack([f] * 3).clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        base += j; off.append(len(base))
    moved = engine._camera(base, np.array(off), (slice(0, 150), slice(0, W)), (W, H))
    assert np.abs(moved - shake).max() < .35


def test_head_and_chest_frame(monkeypatch):
    from m4avatar import engine
    nose = np.array([[240.0, 390.0], [244, 392], [236, 388]]); eye = np.full(3, 110.0)
    x0, y0, w, h = engine._box(nose, eye, (480, 864))
    assert y0 < 390 - 1.6 * 110 and y0 + h > 390 + 2.5 * 110 and y0 + h < 864 - 80   # crown and chest in, waist out
    assert x0 >= 0 and x0 + w <= 480 and w % 2 == h % 2 == 0 and abs(w / h - .8) < .02
    monkeypatch.setattr(engine, "FRAME", "full")
    assert engine._box(nose, eye, (480, 864)) == (0, 0, 480, 864)


def _syllables(per_second, n=120, sr=16000, seed=4):
    """Voiced bursts like syllables, in phrases of 8 with pauses between: n syllables at per_second while talking."""
    rng = np.random.default_rng(seed); out = []; t = np.arange(int(sr / per_second)) / sr
    for i in range(n):
        f0 = 120 + 30 * rng.random()
        tone = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 12))
        out.append((tone * np.sin(np.pi * t * per_second) ** 2 * (.25 + .1 * rng.random())).astype(np.float32))
        if i % 8 == 7:
            out.append(np.zeros(int(.6 * sr), np.float32))
    x = np.concatenate(out)
    return x + rng.normal(0, .002, len(x)).astype(np.float32)


def test_speech_pace_is_counted():
    from m4avatar import rate
    for per_second in (3.5, 5.0, 6.5):
        m = rate.measure(_syllables(per_second))
        assert abs(m["syllables"] - 120) <= 6 and abs(m["rate"] / per_second - 1) < .12, (per_second, m)
    assert rate.measure(np.zeros(16000 * 5, np.float32)) is None


def test_agent_speed_follows_the_person(tmp_path):
    from m4avatar import rate
    v = rate.Voice(tmp_path / "voice.json"); person = 5.0
    true = lambda speed: 4.0 * speed ** .9                     # this agent talks 4 syllables a second at speed 1
    assert v.speed("a", person) == 1.0                          # nothing learned yet
    assert not v.learn("a", dict(rate=4.0, talking=3.0), 1.0)   # too little speech to learn from
    speed = 1.0
    for _ in range(4):                                          # calls one after another
        assert v.learn("a", dict(rate=true(speed), talking=40.0), speed)
        speed = rate.Voice(tmp_path / "voice.json").speed("a", person)
    assert abs(true(speed) / person - 1) < .03
    assert v.speed("b", person) == 1.0                          # another agent starts fresh
    v.data["a"]["rate"] = 1.0
    assert v.speed("a", person) == rate.HIGH and v.speed("a", .1) == rate.LOW


def test_dograh_gets_the_voice_speed(monkeypatch, tmp_path):
    import asyncio, json
    from aiohttp.test_utils import TestClient, TestServer
    from m4avatar import server
    monkeypatch.setattr(server, "DATA", tmp_path); monkeypatch.setattr(server, "PASSWORD", "secret")
    d = tmp_path / "avatars" / "0123456789ab"; d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"state": "ready", "report": {"notes": []}}))
    (d / "speech.json").write_text(json.dumps({"rate": 4.8, "syllables": 900, "talking": 187.5}))
    (tmp_path / "settings.json").write_text(json.dumps({"dograh_url": "http://x", "agents_split": True}))
    (d / "agent.json").write_text(json.dumps({"dograh_token": "emb_test"}))
    key = server.agent_key(server.settings_for(d))
    (tmp_path / "agent-voice.json").write_text(json.dumps({key: {"rate": 4.0, "calls": 2}}))

    async def go():
        async with TestClient(TestServer(server.make_app())) as c:
            r = await c.get("/api/avatars/0123456789ab/voice")             # Dograh sends no password
            assert r.status == 200
            assert (await r.json())["model_overrides"] == {"tts": {"settings": {"speed": 1.2}}}
            assert server.asked["0123456789ab"][0] == 1.2
            assert (await (await c.get("/api/avatars/0123456789ab")).json())["report"]["speech_rate"] == 4.8
            (d / "speech.json").write_text("{}")
            assert await (await c.get("/api/avatars/0123456789ab/voice")).json() == {}   # unknown pace: no change
            assert (await c.get("/api/avatars/000000000000/voice")).status == 404
    asyncio.run(go())


def test_cuts_and_black_bars_are_found():
    from m4avatar import process
    n = 300; act = np.full(n, .4); act[150] = 20.0                  # a new shot at frame 150
    bars = np.tile([14, 14, 0, 0], (n, 1)); bars[:40, :2] = 50        # the first 40 frames zoom in from bigger bars
    eye = np.full(n, 100.0); nose = np.tile([640.0, 300.0], (n, 1)); ok = np.ones(n, bool)
    eye[220:] = 120                                                  # the face suddenly bigger: another cut, same background
    cut, bad, content = process.picture_changes(act, bars, eye, nose, ok, (1280, 720))
    assert sorted(np.flatnonzero(cut)) == [150, 220]
    assert bad[:40].all() and bad[148:152].all() and not bad[60:140].any()
    assert content == [0, 16, 1280, 704]
    f = np.full((72, 128, 3), 120, np.uint8); f[:5] = 10; f[-3:] = 0
    assert process._bars(f) == [5, 3, 0, 0]


def test_frame_stays_inside_the_picture(monkeypatch):
    from m4avatar import engine
    monkeypatch.setattr(engine, "FRAME", "chest")
    nose = np.tile([640.0, 260.0], (50, 1)); eye = np.full(50, 120.0)
    x0, y0, w, h = engine._box(nose, eye, (1280, 720), [0, 16, 1280, 704], inset=2)
    assert y0 >= 18 and y0 + h <= 702 and x0 >= 2 and x0 + w <= 1278


def test_each_avatar_has_its_own_dograh_agent(monkeypatch, tmp_path):
    import asyncio, base64, json
    from aiohttp.test_utils import TestClient, TestServer
    from m4avatar import server
    monkeypatch.setattr(server, "DATA", tmp_path); monkeypatch.setattr(server, "PASSWORD", "secret")
    monkeypatch.setattr(server, "INSIDE", ""); monkeypatch.delenv("DOGRAH_EMBED_TOKEN", raising=False)
    ids = ("aaaaaaaaaaaa", "bbbbbbbbbbbb", "cccccccccccc")
    for k, aid in enumerate(ids):
        d = tmp_path / "avatars" / aid; d.mkdir(parents=True)
        (d / "status.json").write_text(json.dumps({"state": "ready", "report": {"notes": []}}))
        (d / "info.json").write_text(json.dumps({"name": "ABC"[k], "created": k}))
    # before: one code shared by all avatars
    (tmp_path / "settings.json").write_text(json.dumps({"dograh_url": "http://dograh", "dograh_token": "emb_shared"}))
    checked = []

    async def check(req, s):
        checked.append(s["dograh_token"])
    monkeypatch.setattr(server, "check_dograh", check)
    auth = {"Authorization": "Basic " + base64.b64encode(b"m4:secret").decode()}
    snippet = '<script src="http://dograh:3010/embed/dograh-widget.js?token=emb_sales123&apiEndpoint=http://dograh:8000"></script>'
    A, B, C = (tmp_path / "avatars" / aid for aid in ids)

    async def go():
        async with TestClient(TestServer(server.make_app())) as c:
            # on start every avatar keeps the agent it used, now as its own copy, and the shared code is gone
            assert [server.settings_for(x)["dograh_token"] for x in (A, B, C)] == ["emb_shared"] * 3
            assert "emb_shared" not in (tmp_path / "settings.json").read_text()
            listed = {a["name"]: a["agent"] for a in await (await c.get("/api/avatars", headers=auth)).json()}
            assert sorted(listed["A"]["shared_with"]) == ["B", "C"]                           # the studio warns
            put = lambda aid, body, h=auth: c.put(f"/api/avatars/{aid}/agent", headers=h, data=json.dumps(body))
            assert (await put(ids[0], {"embed": snippet}, {})).status == 401                 # studio password needed
            r = await put(ids[0], {"embed": snippet, "label": "Sales"})
            assert r.status == 200 and (await r.json())["agent"] == {"own": True, "label": "Sales"}
            assert checked == ["emb_sales123"]
            listed = {a["name"]: a["agent"] for a in await (await c.get("/api/avatars", headers=auth)).json()}
            assert listed["A"]["shared_with"] == [] and listed["B"]["shared_with"] == ["C"]
            public = await (await c.get(f"/api/avatars/{ids[0]}")).text()
            assert "emb_sales123" not in public and "Sales" in public
            r = await put(ids[0], {"label": "Sales team"})                                    # rename only
            assert (await r.json())["agent"]["label"] == "Sales team" and checked == ["emb_sales123"]
            r = await put(ids[2], {"remove": True})
            assert (await r.json())["agent"]["own"] is False
            assert (await c.put("/api/settings", headers=auth, data=json.dumps({"embed": snippet}))).status == 400
    asyncio.run(go())
    assert server.settings_for(A)["dograh_url"] == "http://dograh:8000"
    assert server.settings_for(B)["dograh_token"] == "emb_shared"           # changing A did not change B
    assert server.settings_for(C)["dograh_token"] == ""                     # nothing shared to fall back to
    assert server.agent_key(server.settings_for(A)) != server.agent_key(server.settings_for(B))
    server.split_shared_agent()                                             # runs once only
    assert server.settings_for(C)["dograh_token"] == ""
    monkeypatch.setattr(server, "INSIDE", "http://api:8000")
    assert server.settings_for(A)["dograh_url"] == "http://api:8000"

def test_looped_clip_is_found():
    from m4avatar import lipsync
    rng = np.random.default_rng(5); sr = 16000
    env = np.repeat(rng.random(700) ** 2, 160)                       # 7 s of syllable-like loudness
    clip = (rng.normal(0, 1, len(env)) * env * .3).astype(np.float32)
    assert abs(lipsync.loop_period(np.tile(clip, 6)) - 7.0) < .05
    assert lipsync.loop_period(np.concatenate([clip, (rng.normal(0, 1, 5 * len(env)) * np.tile(env[::-1], 5) * .3).astype(np.float32)])) is None


def test_mouth_follows_loudness_when_lips_were_a_weak_guide():
    from m4avatar import lipsync
    w = {"W0": np.zeros((600, 4), np.float32), "b0": np.zeros(4, np.float32), "W1": np.zeros((4, 4), np.float32),
         "b1": np.zeros(4, np.float32), "W2": np.zeros((4, 3), np.float32), "b2": np.zeros(3, np.float32),
         "gain": np.ones(3, np.float32), "centre": np.zeros(3, np.float32), "mu": np.zeros(40, np.float32),
         "open_lo": np.float32(-1), "open_hi": np.float32(2)}
    n = lipsync.BEFORE + lipsync.LOOKAHEAD; t = np.arange(n) / 16000
    loud = (np.sin(2 * np.pi * 150 * t) * .3).astype(np.float32)
    for trust, expect in ((1.0, (0, 0)), (0.0, (-1, 2))):
        p = lipsync.Predictor(w | {"trust": np.float32(trust)})
        for _ in range(60):
            p(loud)                                                      # learns this voice's loudness
        quiet_y, _ = p(loud * .01); loud_y, gate = p(loud)
        assert gate > .9
        assert abs(quiet_y[0] - expect[0]) < .4 and abs(loud_y[0] - expect[1]) < .6, (trust, quiet_y[0], loud_y[0])


def test_camera_pan_is_not_used():
    from m4avatar import process
    n = 300; act = np.full(n, .4); bars = np.tile([0, 0, 0, 0], (n, 1)); eye = np.full(n, 90.0)
    nose = np.tile([400.0, 200.0], (n, 1)); ok = np.ones(n, bool); pan = np.full(n, .5)
    pan[100] = 23; pan[101:107] = 6                                       # jump, then the camera slides
    cut, bad, _ = process.picture_changes(act, bars, eye, nose, ok, (854, 480), pan)
    assert cut[100] and bad[99:108].all() and not bad[20:90].any() and not bad[120:].any()


def test_video_arrives_in_pieces_and_resumes(monkeypatch, tmp_path):
    import asyncio
    from aiohttp.test_utils import TestClient, TestServer
    from m4avatar import server
    monkeypatch.setattr(server, "DATA", tmp_path); monkeypatch.setattr(server, "jobs", {}); got = {}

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


def test_upload_in_pieces_keeps_its_own_agent(monkeypatch, tmp_path):
    import asyncio, json
    from aiohttp.test_utils import TestClient, TestServer
    from m4avatar import server
    monkeypatch.setattr(server, "DATA", tmp_path); monkeypatch.setattr(server, "INSIDE", ""); monkeypatch.setattr(server, "jobs", {})
    checked = []

    async def check(req, s):
        if s["dograh_token"] == "emb_bad":
            server.fail("Dograh did not accept this code.")
        checked.append(s["dograh_token"])

    async def run_job(aid, d, src, name):
        pass
    monkeypatch.setattr(server, "check_dograh", check); monkeypatch.setattr(server, "run_job", run_job)
    code = lambda t: f'<script src="http://dograh:3010/embed/dograh-widget.js?token={t}&apiEndpoint=http://dograh:8000"></script>'

    async def go():
        async with TestClient(TestServer(server.make_app())) as c:
            start = {"name": "Maya", "consent": True, "filename": "me.mp4", "size": 4}
            r = await c.post("/api/uploads", json={**start, "embed": code("emb_bad")})
            assert r.status == 400 and not (tmp_path / "uploads").exists()           # refused before any video is sent
            uid = (await (await c.post("/api/uploads", json={**start, "embed": code("emb_sales1"), "agent_label": "Sales"})).json())["id"]
            assert (await (await c.put(f"/api/uploads/{uid}?at=0", data=b"abcd")).json())["received"] == 4
            return uid
    uid = asyncio.run(go())
    d = tmp_path / "avatars" / uid
    assert json.loads((d / "agent.json").read_text()) == {"dograh_token": "emb_sales1", "label": "Sales", "dograh_url": "http://dograh:8000"}
    assert checked == ["emb_sales1"] and not (tmp_path / "uploads" / uid).exists()

