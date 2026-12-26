"""Web app: process videos, connect Dograh, talk to the avatar."""
import asyncio
import base64
import hmac
import json
import logging
import os
import re
import secrets
import shutil
import sys
import time
from pathlib import Path

import aiohttp
from aiohttp import web
from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription

from .dograh import DograhCall, DograhError, parse_embed
from .engine import Avatar
from .live import Conversation, Recording
from .process import write_status

log = logging.getLogger("m4avatar")
WEB = Path(__file__).parent / "web"
DATA = Path(os.environ.get("M4_DATA", "data")).resolve()
HOST, PORT = os.environ.get("M4_HOST", "127.0.0.1"), int(os.environ.get("M4_PORT", "8090"))
PASSWORD = os.environ.get("M4_PASSWORD", "")
PAGES = {o.strip().rstrip("/") for o in os.environ.get("M4_PAGE_ORIGINS", "").split(",") if o.strip()}  # other sites that may show the talk page
MAX_CALLS = int(os.environ.get("M4_MAX_CALLS", "2"))
MAX_MB = int(os.environ.get("M4_MAX_UPLOAD_MB", "3000"))
MAX_SIDE = os.environ.get("M4_MAX_SIDE", "1280")
VIDEO = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
SOUND = {".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac"}

PUBLIC_IP = os.environ.get("M4_PUBLIC_IP", "")              # this server's internet address, if it sits behind NAT
INSIDE = os.environ.get("DOGRAH_INTERNAL_URL", "").rstrip("/")   # a Dograh running next to this app
TURN_HOST, TURN_SECRET = os.environ.get("M4_TURN_HOST", ""), os.environ.get("M4_TURN_SECRET", "")

calls, loaded, jobs, queue_lock, upload_locks = set(), {}, {}, asyncio.Lock(), {}


def fail(msg, status=400):
    kinds = {400: web.HTTPBadRequest, 404: web.HTTPNotFound, 409: web.HTTPConflict, 429: web.HTTPTooManyRequests, 502: web.HTTPBadGateway}
    raise kinds[status](text=json.dumps({"error": msg}), content_type="application/json")


def settings():
    s = {"dograh_url": os.environ.get("DOGRAH_URL", ""), "dograh_token": os.environ.get("DOGRAH_EMBED_TOKEN", ""), "origin": os.environ.get("DOGRAH_ORIGIN", "")}
    try:
        s |= {k: v for k, v in json.loads((DATA / "settings.json").read_text()).items() if v}
    except FileNotFoundError:
        pass
    if INSIDE:
        s["dograh_url"] = INSIDE
        s["origin"] = os.environ.get("DOGRAH_ORIGIN", "") or s["origin"]  # follows the server when its domain changes
    return s


def folder(aid):
    if not re.fullmatch(r"[a-f0-9]{12}", aid) or not (DATA / "avatars" / aid).is_dir():
        fail("This avatar does not exist.", 404)
    return DATA / "avatars" / aid


def describe(d):
    try:
        s = json.loads((d / "status.json").read_text())
    except (FileNotFoundError, ValueError):
        s = {"state": "working", "progress": 0, "step": "Waiting"}
    if s["state"] == "working" and d.name not in jobs:
        s = {"state": "failed", "error": "Processing was interrupted because the app stopped. Please add the video again."}
    info = json.loads((d / "info.json").read_text()) if (d / "info.json").exists() else {}
    return {"id": d.name, "name": info.get("name", "Avatar"), "created": info.get("created", 0), **s}


@web.middleware
async def guard(req, handler):
    """Studio pages and changes need the password, when one is set. The talk page stays open to visitors."""
    p = req.path
    open_ = p.startswith(("/live/", "/web/")) or p in ("/api/offer", "/healthz", "/web-ice") or (req.method == "GET" and re.fullmatch(r"/api/avatars/\w+(/poster)?", p))
    if PASSWORD and not open_:
        try:
            given = base64.b64decode(req.headers.get("Authorization", "").removeprefix("Basic ")).decode().partition(":")[2]
        except ValueError:
            given = ""
        if not hmac.compare_digest(given.encode(), PASSWORD.encode()):
            return web.Response(status=401, text="Password needed", headers={"WWW-Authenticate": 'Basic realm="M4Avatar"'})
    # other websites must not be able to drive this app through the visitor's browser
    o = req.headers.get("Origin")
    if req.method not in ("GET", "HEAD") and o and o.split("://")[-1] != req.host and not (o in PAGES and p == "/api/offer"):
        return web.json_response({"error": "This request came from another website."}, status=403)
    return await handler(req)


async def share_with_pages(req, res):
    """Lets the listed sites read what their talk page needs, and nothing from the studio."""
    if req.headers.get("Origin") in PAGES and (req.path in ("/api/offer", "/web-ice") or re.fullmatch(r"/api/avatars/\w+", req.path)):
        res.headers["Access-Control-Allow-Origin"] = req.headers["Origin"]; res.headers["Vary"] = "Origin"


async def save_part(part, path):
    n = 0
    with open(path, "wb") as f:
        while chunk := await part.read_chunk(1 << 20):
            n += len(chunk)
            if n > MAX_MB << 20:
                fail(f"The file is larger than {MAX_MB} MB.")
            await asyncio.to_thread(f.write, chunk)
    return n


# A video arrives in short pieces, because web proxies such as Traefik (used by Dokploy) end any
# request that takes longer than a minute. A piece that fails is sent again from where it stopped.
async def upload_start(req):
    b = await req.json()
    if b.get("consent") is not True:
        fail("Please confirm that the person in the video agrees to this.")
    ext, size = Path(str(b.get("filename", ""))).suffix.lower(), b.get("size")
    if ext not in VIDEO:
        fail("Please choose a video file (MP4, MOV, WEBM, MKV or AVI).")
    if not isinstance(size, int) or not 0 < size <= MAX_MB << 20:
        fail("The file is empty." if size == 0 else f"The file is larger than {MAX_MB} MB.")
    root = DATA / "uploads"; root.mkdir(parents=True, exist_ok=True)
    for old in root.iterdir():                          # abandoned uploads
        if time.time() - max(f.stat().st_mtime for f in (old, *old.iterdir())) > 86400:
            await asyncio.to_thread(shutil.rmtree, old, True)
    uid = secrets.token_hex(6); d = root / uid; d.mkdir()
    (d / "upload.json").write_text(json.dumps({"name": str(b.get("name", "")).strip()[:60] or "Avatar", "ext": ext, "size": size}))
    (d / "video").touch()
    return web.json_response({"id": uid})


async def upload_piece(req):
    uid = req.match_info["id"]; d = DATA / "uploads" / uid
    if not re.fullmatch(r"[a-f0-9]{12}", uid):
        fail("This upload has expired. Please start again.", 404)
    if (DATA / "avatars" / uid).is_dir():                # complete, but the answer to the last piece got lost
        return web.json_response({"received": int(req.query["at"]) + (req.content_length or 0)})
    if not d.is_dir():
        fail("This upload has expired. Please start again.", 404)
    info = json.loads((d / "upload.json").read_text()); f = d / "video"
    async with upload_locks.setdefault(uid, asyncio.Lock()):
        if not f.exists():
            return web.json_response({"received": info["size"]})
        at = f.stat().st_size
        if req.query.get("at") == str(at):               # otherwise only report where to go on
            with open(f, "ab") as out:
                async for chunk in req.content.iter_chunked(1 << 20):
                    at += len(chunk)
                    if at > info["size"]:
                        fail("More data arrived than expected. Please start again.")
                    await asyncio.to_thread(out.write, chunk)
        if at == info["size"]:
            a = DATA / "avatars" / uid; a.mkdir(parents=True); src = a / f"source{info['ext']}"
            f.rename(src); await asyncio.to_thread(shutil.rmtree, d); upload_locks.pop(uid, None)
            (a / "info.json").write_text(json.dumps({"name": info["name"], "created": time.time(), "consent_confirmed": True}))
            write_status(a, state="working", progress=0, step="Waiting")
            jobs[uid] = asyncio.create_task(run_job(uid, a, src, info["name"]))
        return web.json_response({"received": at})


async def run_job(aid, d, src, name):
    try:
        async with queue_lock:                  # one video at a time: it uses every core
            with open(d / "process.log", "wb") as lf:
                p = await asyncio.create_subprocess_exec(sys.executable, "-m", "m4avatar.process", str(src), str(d), name, MAX_SIDE,
                                                         stdout=lf, stderr=lf, cwd=str(Path(__file__).parent.parent))
                try:
                    await p.wait()
                except asyncio.CancelledError:
                    p.kill(); await p.wait()
                    raise
        if json.loads((d / "status.json").read_text())["state"] == "working":
            write_status(d, state="failed", error="Processing stopped unexpectedly. The computer may have run out of memory.")
    finally:
        jobs.pop(aid, None)


async def listing(req):
    root = DATA / "avatars"
    return web.json_response(sorted((describe(d) for d in root.iterdir() if d.is_dir()), key=lambda a: -a["created"]) if root.exists() else [])


async def one(req):
    return web.json_response(describe(folder(req.match_info["id"])))


async def poster(req):
    p = folder(req.match_info["id"]) / "poster.jpg"
    return web.FileResponse(p) if p.exists() else web.Response(status=404)


async def remove(req):
    d = folder(req.match_info["id"])
    if job := jobs.get(d.name):
        job.cancel(); await asyncio.gather(job, return_exceptions=True)
    loaded.pop(d.name, None)
    await asyncio.to_thread(shutil.rmtree, d)
    return web.json_response({"ok": True})


async def get_settings(req):
    s = settings()
    return web.json_response({"dograh_url": s["dograh_url"], "origin": s["origin"], "inside": bool(INSIDE), "connected": bool(s["dograh_url"] and s["dograh_token"])})


async def put_settings(req):
    b = await req.json(); s = settings()
    if b.get("embed"):
        try:
            token, api = parse_embed(b["embed"])
        except ValueError as e:
            fail(str(e))
        s["dograh_token"] = token
        s["dograh_url"] = INSIDE or api or s["dograh_url"]
    if b.get("dograh_url") and not INSIDE:
        s["dograh_url"] = b["dograh_url"].strip().rstrip("/")
    if "origin" in b and not INSIDE:
        s["origin"] = b["origin"].strip().rstrip("/")
    if not s["dograh_token"]:
        fail("Paste the embed code from Dograh first.")
    if not re.match(r"https?://", s["dograh_url"]):
        fail("Enter the Dograh server address, starting with http:// or https://.")
    # look before saving, so a wrong code is noticed here and not in the first call
    origin = s["origin"] or str(req.url.origin())
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10), trust_env=True) as h:
            async with h.get(f"{s['dograh_url']}/api/v1/public/embed/config/{s['dograh_token']}", headers={"Origin": origin}) as r:
                body = await r.json(content_type=None)
                if r.status >= 400:
                    fail(f"Dograh answered: {(body or {}).get('detail', r.status)}", 502)
                if ((body or {}).get("settings") or {}).get("widgetType") == "chat":
                    fail("This Dograh embed is set to Chat. Change its Widget Type to Voice.")
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
        fail(f"Dograh could not be reached at {s['dograh_url']}. Check that it is running and the address is right.", 502)
    DATA.mkdir(parents=True, exist_ok=True)
    p = DATA / "settings.json"; p.touch(mode=0o600); p.write_text(json.dumps(s))
    return await get_settings(req)


async def test_audio(req):
    async for part in await req.multipart():
        if part.name == "audio":
            if Path(part.filename or "").suffix.lower() not in SOUND:
                fail("Please choose a sound file (WAV, MP3, M4A, OGG or FLAC).")
            DATA.mkdir(parents=True, exist_ok=True)
            await save_part(part, DATA / "test-audio.bin")
            return web.json_response({"ok": True})
    fail("No sound file was received.")


def ice_servers():
    """For the visitor's browser. The relay is for visitors whose network blocks direct video."""
    raw = os.environ.get("M4_ICE_SERVERS")
    if TURN_HOST and TURN_SECRET:
        user = f"{int(time.time()) + 3600}:avatar"
        key = base64.b64encode(hmac.digest(TURN_SECRET.encode(), user.encode(), "sha1")).decode()
        return [{"urls": [f"turn:{TURN_HOST}:3478", f"turn:{TURN_HOST}:3478?transport=tcp"], "username": user, "credential": key}]
    return json.loads(raw) if raw else [{"urls": "stun:stun.l.google.com:19302"}]


def add_public_route(sdp):
    """Behind NAT the server only knows its private address; tell browsers the public one too (same ports)."""
    out = []
    for line in sdp.splitlines():
        out.append(line)
        m = re.match(r"a=candidate:(\S+) (\d+) udp \d+ (\d+\.\d+\.\d+\.\d+) (\d+) typ host", line, re.I)
        if m:
            out.append(f"a=candidate:public{m[4]} {m[2]} udp 2130706175 {PUBLIC_IP} {m[4]} typ host")
    return "\r\n".join(out) + "\r\n"


async def offer(req):
    b = await req.json(); d = folder(str(b.get("avatar", ""))); mode = b.get("mode", "dograh")
    if describe(d)["state"] != "ready":
        fail("This avatar is not ready yet.", 409)
    if len(calls) >= MAX_CALLS:
        fail("The avatar is busy with other visitors. Please try again in a few minutes.", 429)
    s = settings(); make = None
    if mode == "dograh":
        if not (s["dograh_url"] and s["dograh_token"]):
            fail("The Dograh voice agent is not connected yet.", 409)
        make = lambda t, e: DograhCall(s["dograh_url"], s["dograh_token"], s["origin"] or str(req.url.origin()), t, e, same_host=bool(INSIDE))
    elif mode == "audio":
        if not (DATA / "test-audio.bin").exists():
            fail("Choose a sound file first.", 409)
        make = lambda t, e: Recording(DATA / "test-audio.bin", t, e)
    slot = object(); calls.add(slot); conv = None; pc = None
    try:
        if d.name not in loaded:
            fresh = await asyncio.to_thread(Avatar, d)
            while len(loaded) >= 2:             # each takes a few hundred MB of memory
                loaded.pop(next(iter(loaded)))
            loaded[d.name] = fresh
        local = req.remote in ("127.0.0.1", "::1") or PUBLIC_IP
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[] if local else [RTCIceServer(**i) for i in ice_servers()]))
        mic = []; pc.on("track", lambda t: t.kind == "audio" and mic.append(t))
        early = []
        pc.on("datachannel", lambda c: conv.attach(c) if conv else early.append(c))
        await pc.setRemoteDescription(RTCSessionDescription(b["sdp"], "offer"))
        if not mic:
            fail("No microphone was offered by the browser.")
        conv = Conversation(pc, loaded[d.name], mic[0], make)
        for c in early:
            conv.attach(c)

        @pc.on("connectionstatechange")
        async def _():
            if pc.connectionState in ("failed", "closed"):
                await end()

        async def end():
            calls.discard(slot); req.app["live"].discard(conv); await conv.close()

        async def run():
            try:
                await conv.start()
            except DograhError as e:
                conv.event("error", str(e))
            except Exception:
                log.exception("agent did not start"); conv.event("error", "The voice agent could not be started. The app's log has the details.")
            await asyncio.sleep(30)
            if pc.connectionState != "connected":
                await end()

        await pc.setLocalDescription(await pc.createAnswer())
        conv.tasks.append(asyncio.create_task(run())); req.app["live"].add(conv)
        return web.json_response({"sdp": add_public_route(pc.localDescription.sdp) if PUBLIC_IP else pc.localDescription.sdp, "type": "answer"})
    except BaseException as e:
        calls.discard(slot)
        if conv:
            await conv.close()
        elif pc:
            await pc.close()
        if isinstance(e, (ValueError, KeyError)):
            log.exception("bad offer"); fail("The browser's connection request could not be read.")
        raise


async def page(req):
    return web.FileResponse(WEB / ("live.html" if req.path.startswith("/live/") else "studio.html"), headers={"Cache-Control": "no-cache"})


async def ice(req):
    return web.json_response(ice_servers())


async def cleanup(app):
    for c in list(app["live"]):
        await c.close()
    for j in list(jobs.values()):
        j.cancel()
    await asyncio.gather(*jobs.values(), return_exceptions=True)


def make_app():
    app = web.Application(middlewares=[guard], client_max_size=4 << 20); app["live"] = set()
    app.on_response_prepare.append(share_with_pages)
    app.add_routes([web.get("/", page), web.get("/live/{id}", page), web.static("/web", WEB),
                    web.get("/healthz", lambda r: web.json_response({"ok": True, "calls": len(calls)})),
                    web.get("/api/avatars", listing), web.post("/api/uploads", upload_start), web.put("/api/uploads/{id}", upload_piece), web.get("/api/avatars/{id}", one),
                    web.delete("/api/avatars/{id}", remove), web.get("/api/avatars/{id}/poster", poster),
                    web.get("/api/settings", get_settings), web.put("/api/settings", put_settings),
                    web.post("/api/test-audio", test_audio), web.post("/api/offer", offer), web.get("/web-ice", ice)])
    app.on_cleanup.append(cleanup)
    return app


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("aioice").setLevel(logging.WARNING); logging.getLogger("aiohttp.access").setLevel(logging.WARNING)
    if HOST not in ("127.0.0.1", "localhost", "::1") and not PASSWORD:
        sys.exit("M4_HOST opens the app to other computers, so set M4_PASSWORD too. It protects uploads and settings; visitors can still open the talk page.")
    print(f"\n  M4Avatar is running. Open http://localhost:{PORT} in Chrome or Edge.\n", flush=True)
    web.run_app(make_app(), host=HOST, port=PORT, print=None)


if __name__ == "__main__":
    main()
