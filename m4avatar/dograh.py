"""Joins a Dograh voice agent as a visitor would, through its website-widget interface.

Works with Dograh's cloud and with a self-hosted copy, unmodified. The same
three steps the official widget takes: init -> signalling WebSocket -> WebRTC.
"""
import asyncio
import logging
import re
import secrets
from urllib.parse import parse_qs, urlparse

import aiohttp
from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
from aiortc.sdp import candidate_from_sdp

log = logging.getLogger("m4avatar.dograh")


class DograhError(Exception):
    """Shown to the visitor as is."""


def parse_embed(text):
    """Accept the whole 'Add to Website' snippet or a bare token. -> (token, api address or None)"""
    text = text.strip()
    m = re.search(r"https?://[^\s'\"<>]+dograh-widget\.js\?[^\s'\"<>]+", text)
    if not m:
        if not re.fullmatch(r"[\w\-.]{8,200}", text):
            raise ValueError("That does not look like a Dograh embed code. Copy the whole snippet from Settings, Add to Website.")
        return text, None
    u = urlparse(m[0].replace("&amp;", "&")); q = parse_qs(u.query)
    if not q.get("token"):
        raise ValueError("The Dograh snippet has no token in it. Copy it again from Settings, Add to Website.")
    api = (q.get("apiEndpoint") or [""])[0].rstrip("/")
    if api and not api.startswith(("http://", "https://")):
        api = "https://" + api
    if not api:
        api = "http://localhost:8000" if "localhost" in u.netloc else f"{u.scheme}://{u.hostname}:8000"
    return q["token"][0], api


def add_inside_route(sdp):
    """When Dograh runs next to this app, talk to it directly.

    A public Dograh leaves its private address out of its answer, except as the
    'related address' of the public one. Adding it back as an ordinary route
    keeps the call on this server instead of going out and back in.
    """
    out = []
    for line in sdp.splitlines():
        out.append(line)
        m = re.match(r"a=candidate:\S+ (\d+) udp \d+ \S+ \d+ typ srflx raddr (\S+) rport (\d+)", line, re.I)
        if m and m[2] not in ("0.0.0.0", "::"):
            out.append(f"a=candidate:inside{m[3]} {m[1]} udp 2130706431 {m[2]} {m[3]} typ host")
    return "\r\n".join(out) + "\r\n"


class DograhCall:
    """One conversation. Sends `mic` to the agent; gives the agent's audio track to on_track."""

    def __init__(self, api, token, origin, on_track, on_event, same_host=False, context=None):
        self.api, self.token, self.origin, self.same_host = api.rstrip("/") + "/api/v1", token, origin, same_host
        self.context = {"channel": "avatar", **(context or {})}
        self.on_track, self.on_event = on_track, on_event
        self.http = self.ws = self.pc = self.reader = None
        self.ended = False

    async def _json(self, method, path, **kw):
        try:
            async with self.http.request(method, self.api + path, **kw) as r:
                body = await r.json(content_type=None)
                if r.status >= 400:
                    raise DograhError(f"Dograh refused the call: {(body or {}).get('detail', r.status)}")
                return body
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
            raise DograhError(f"Dograh could not be reached at {self.api.removesuffix('/api/v1')}. Check that it is running and the address is right.") from e

    async def start(self, mic):
        self.http = aiohttp.ClientSession(headers={"Origin": self.origin}, timeout=aiohttp.ClientTimeout(total=20), trust_env=True)
        cfg = await self._json("GET", f"/public/embed/config/{self.token}")
        init = await self._json("POST", "/public/embed/init", json={"token": self.token, "context_variables": self.context})
        if init.get("widget_type", "voice") != "voice":
            raise DograhError("This Dograh embed is set to Chat. Change its Widget Type to Voice.")
        session, relay = init["session_token"], bool(cfg.get("force_turn_relay"))
        ice = [] if relay else [RTCIceServer(urls="stun:stun.l.google.com:19302")]
        if cfg.get("turn_enabled") is not False:
            try:
                t = await self._json("GET", f"/public/embed/turn-credentials/{session}")
                ice.append(RTCIceServer(urls=t["uris"], username=t["username"], credential=t["password"]))
            except DograhError:
                log.info("no TURN credentials from Dograh; continuing without")
        policy = {"iceTransportPolicy": "relay"} if relay else {}
        self.pc = pc = RTCPeerConnection(RTCConfiguration(iceServers=ice, **policy))
        pc.addTrack(mic)
        pc.on("track", lambda t: t.kind == "audio" and self.on_track(t))

        @pc.on("connectionstatechange")
        async def _():
            if pc.connectionState == "connected":
                self.on_event("connected", None)
            elif pc.connectionState == "failed":
                self._end("error", "The connection to the voice agent was lost.")

        try:
            self.ws = await self.http.ws_connect(self.api.replace("http", "ws", 1) + f"/ws/public/signaling/{session}", heartbeat=20, timeout=aiohttp.ClientWSTimeout(ws_close=5))
        except aiohttp.ClientError as e:
            raise DograhError("Dograh accepted the call but its live connection could not be opened.") from e
        self.pc_id = "PC-" + secrets.token_hex(16)
        await pc.setLocalDescription(await pc.createOffer())
        await self.ws.send_json({"type": "offer", "payload": {
            "sdp": pc.localDescription.sdp, "type": "offer", "pc_id": self.pc_id,
            "workflow_id": init["config"].get("workflow_id"), "workflow_run_id": init["workflow_run_id"]}})
        self.reader = asyncio.create_task(self._read())

    def _end(self, kind, detail):
        if not self.ended:
            self.ended = True
            self.on_event(kind, detail)

    async def _read(self):
        try:
            async for m in self.ws:
                if m.type != aiohttp.WSMsgType.TEXT:
                    continue
                d = m.json(); p = d.get("payload") or {}; kind = d.get("type")
                if kind == "answer":
                    await self.pc.setRemoteDescription(RTCSessionDescription(add_inside_route(p["sdp"]) if self.same_host else p["sdp"], "answer"))
                elif kind == "ice-candidate" and p.get("candidate"):
                    c = p["candidate"]; cand = candidate_from_sdp(c["candidate"].removeprefix("candidate:"))
                    cand.sdpMid, cand.sdpMLineIndex = c.get("sdpMid"), c.get("sdpMLineIndex")
                    await self.pc.addIceCandidate(cand)
                elif kind == "error":
                    self._end("error", p.get("message") or "The voice agent reported an error.")
                elif kind == "call-ended":
                    self._end("ended", None)
                elif kind == "rtf-bot-text" and p.get("text"):
                    self.on_event("agent_text", p["text"])
                elif kind == "rtf-user-transcription" and p.get("final") and p.get("text"):
                    self.on_event("visitor_text", p["text"])
            self._end("ended", None)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("Dograh signalling failed")
            self._end("error", "The connection to the voice agent was lost.")

    async def close(self):
        self.ended = True
        if self.reader:
            self.reader.cancel()
        if self.pc:
            await self.pc.close()
        if self.ws and not self.ws.closed:
            await self.ws.close()
        if self.http:
            await self.http.close()
