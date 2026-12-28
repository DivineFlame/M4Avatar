"""One live conversation: visitor's browser <-> avatar <-> voice agent.

Every sound is written on a short timeline a little ahead of the moment it is
heard. The picture for that moment is drawn from the same timeline, so lips and
voice cannot drift apart.
"""
import asyncio
import json
import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import av
import numpy as np
from aiortc import MediaStreamTrack
from aiortc.codecs import h264, vpx
from aiortc.contrib.media import MediaRelay
from aiortc.mediastreams import MediaStreamError

from .engine import Renderer
from .lipsync import BEFORE, LOOKAHEAD, Predictor

log = logging.getLogger("m4avatar.live")
vpx.DEFAULT_BITRATE, vpx.MAX_BITRATE = 2_000_000, 4_000_000        # the library's defaults blur a face
h264.DEFAULT_BITRATE, h264.MAX_BITRATE = 2_000_000, 4_000_000

RATE, FPS = 48000, 25
PIC = RATE // FPS
EARLY = .035                                    # start drawing this long before a picture is due
NEED = LOOKAHEAD * 3 + int((EARLY + .01) * RATE)    # sound must be on the timeline this far ahead
_h = np.arange(-24, 25)
_FIR = (np.sinc(_h / 3 * .92) * np.hamming(49)).astype(np.float32); _FIR /= _FIR.sum()


class Timeline:
    """Last ~20 s of the agent's voice, 48 kHz mono, addressed by the time it will be heard."""
    N = 1 << 20

    def __init__(self):
        self.buf, self.w, self.t0 = np.zeros(self.N, np.float32), 0, None
        self.margin, self.gaps = int(.06 * RATE), 0

    def start(self):
        if self.t0 is None:
            self.t0 = time.monotonic() + .05

    def now(self):
        return 0 if self.t0 is None else int((time.monotonic() - self.t0) * RATE)

    def _put(self, at, x):
        i = np.arange(at, at + len(x)) % self.N
        self.buf[i] = x

    def push(self, x):
        now = self.now(); ahead = self.w - now
        loud = float(np.sqrt(np.mean(x * x))) > .004 if len(x) else False
        if ahead < NEED:                        # nothing was arriving: leave a gap, then carry on
            if self.w and ahead > 0 and loud:
                self.gaps += 1
                self.margin = min(self.margin + int(.02 * RATE), int(.2 * RATE))     # a bumpy network gets more slack
            new = now + NEED + self.margin
            if new > self.w:
                self._put(max(self.w, new - self.N // 2), np.zeros(min(new - self.w, self.N // 2), np.float32))
                self.w = new
        elif ahead > NEED + self.margin + int(.12 * RATE) and not loud:
            return                              # running late: catch up by skipping silence
        elif ahead > NEED + RATE:
            return
        self._put(self.w, x); self.w += len(x)

    def read(self, a, b):
        i = np.arange(a, b); x = self.buf[i % self.N]
        x[(i < 0) | (i >= self.w)] = 0
        return x


class VoiceTrack(MediaStreamTrack):
    kind = "audio"

    def __init__(self, tl):
        super().__init__(); self.tl, self.k = tl, 0

    async def recv(self):
        if self.readyState != "live":
            raise MediaStreamError
        self.tl.start(); n = RATE // 50
        wait = self.tl.t0 + self.k / 50 - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        x = self.tl.read(self.k * n, (self.k + 1) * n)
        f = av.AudioFrame.from_ndarray((np.clip(x, -1, 1) * 32767).astype(np.int16)[None], format="s16", layout="mono")
        f.sample_rate, f.pts, f.time_base = RATE, self.k * n, Fraction(1, RATE)
        self.k += 1
        return f


class FaceTrack(MediaStreamTrack):
    kind = "video"

    def __init__(self, tl, avatar, pool):
        super().__init__()
        self.tl, self.pool, self.k = tl, pool, 0
        self.voice, self.face, self.quiet, self.phrase = Predictor(avatar.lipsync), Renderer(avatar), 99, 0
        self.want_nod, self.skipped, self.ms, self.last = 0.0, 0, 0.0, None
        self.next_accent = time.monotonic() + 4

    @property
    def talking(self):
        return self.quiet < 10

    def draw(self, k):
        t = time.perf_counter(); a = k * PIC
        x = self.tl.read(a - BEFORE * 3 - 24, a + LOOKAHEAD * 3 + 24)
        y, gate = self.voice(np.convolve(x, _FIR, "valid")[::3])
        was = self.quiet; self.quiet = 0 if gate > .3 else self.quiet + 1
        if self.quiet == 0 and was > 5 and time.monotonic() > self.next_accent:     # now and then, nod into a new phrase
            self.next_accent = time.monotonic() + random.uniform(6, 13)
            self.want_nod = max(self.want_nod, .6)
        if self.want_nod:
            self.face.director.nod(self.want_nod); self.want_nod = 0.0
        img = self.face.render(y, gate, self.talking)
        self.last = (k, gate)
        f = av.VideoFrame.from_ndarray(img, format="bgr24").reformat(format="yuv420p")
        self.ms += .05 * ((time.perf_counter() - t) * 1000 - self.ms)
        return f

    async def recv(self):
        if self.readyState != "live":
            raise MediaStreamError
        self.tl.start()
        wait = self.tl.t0 + self.k / FPS - EARLY - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        elif wait < -.08:                       # computer too slow for a moment: drop pictures, keep the sync
            n = int(-wait * FPS); self.k += n; self.skipped += n
        k = self.k; self.k += 1
        f = await asyncio.get_running_loop().run_in_executor(self.pool, self.draw, k)
        wait = self.tl.t0 + k / FPS - time.monotonic()      # hand it over on time, not early: browsers
        if wait > 0:                                        # line up sound and picture by when they were sent
            await asyncio.sleep(wait)
        f.pts, f.time_base = k * 90000 // FPS, Fraction(1, 90000)
        return f


class Listener:
    """Notices when the visitor speaks and pauses, so the avatar can nod while listening."""

    def __init__(self, nod, busy):
        self.nod, self.busy = nod, busy
        self.floor, self.spoke, self.pause, self.last = -60.0, 0.0, 0.0, 0.0

    def feed(self, x, dt):
        db = 20 * np.log10(np.sqrt(np.mean(x * x)) + 1e-6)
        self.floor = min(db, self.floor + 4 * dt) if db > self.floor else self.floor + .2 * (db - self.floor)
        if db > max(self.floor + 14, -48):
            self.spoke += dt; self.pause = 0.0
        elif self.spoke:
            before = self.pause; self.pause += dt
            if before < .35 <= self.pause and self.spoke > .8 and not self.busy() and time.monotonic() - self.last > 3 and random.random() < .75:
                self.nod(1.0); self.last = time.monotonic()
            if self.pause > 1.2:
                self.spoke = 0.0


class Conversation:
    """pc: connection to the visitor's browser. make_agent(on_track, on_event) -> an object with start(mic)/close(); None repeats the visitor's own voice."""

    def __init__(self, pc, avatar, mic, make_agent, meter=None):
        self.pc, self.relay, self.meter = pc, MediaRelay(), meter
        self.pool = ThreadPoolExecutor(1)       # one thread each: pictures stay in order
        self.tl = Timeline(); self.voice, self.face = VoiceTrack(self.tl), FaceTrack(self.tl, avatar, self.pool)
        self.mic, self.tasks, self.channel, self.closed, self.waiting = mic, [], None, False, []
        self.agent = make_agent(self.on_track, self.event) if make_agent else None
        self.listener = Listener(self._nod, lambda: self.face.talking)
        pc.addTrack(self.voice); pc.addTrack(self.face)

    def _nod(self, s):
        self.face.want_nod = s

    def event(self, kind, detail=None):
        m = json.dumps({"type": kind, "detail": detail})
        if self.channel and self.channel.readyState == "open":
            self.channel.send(m)
        else:
            self.waiting.append(m)

    def attach(self, channel):
        self.channel = channel
        for m in self.waiting:
            channel.send(m)
        self.waiting.clear()

        @channel.on("message")
        def _(m):
            if m == "nod":
                self._nod(1.0)

    def on_track(self, track):
        sink = self.tl.push
        if self.meter:                                   # the agent's voice is also measured, to match its pace next time
            sink = lambda x: (self.tl.push(x), self.meter.add(x))
        self.tasks.append(asyncio.ensure_future(self._pump(track, sink)))

    async def _pump(self, track, sink):
        rs = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        try:
            while True:
                for f in rs.resample(await track.recv()):
                    sink(f.to_ndarray().reshape(-1).astype(np.float32) / 32768)
        except MediaStreamError:
            pass
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("audio stopped")

    async def start(self):
        self.tasks.append(asyncio.ensure_future(self._pump(self.relay.subscribe(self.mic), lambda x: self.listener.feed(x, len(x) / RATE))))
        if self.agent:
            await self.agent.start(self.relay.subscribe(self.mic))
        else:
            self.on_track(self.relay.subscribe(self.mic)); self.event("connected")

    def stats(self):
        return dict(pictures=self.face.k, skipped=self.face.skipped, draw_ms=round(self.face.ms, 1), gaps=self.tl.gaps)

    async def close(self):
        if self.closed:
            return
        self.closed = True
        log.info("call finished %s", self.stats())
        for t in self.tasks:
            if t is not asyncio.current_task():
                t.cancel()
        self.voice.stop(); self.face.stop()
        if self.agent:
            await self.agent.close()
        await self.pc.close()
        self.pool.shutdown(wait=False)


class Recording:
    """Plays an audio file as if it were the agent, to check the lips without Dograh."""

    def __init__(self, path, on_track, on_event):
        self.path, self.on_track, self.on_event = path, on_track, on_event

    async def start(self, mic):
        from aiortc.contrib.media import MediaPlayer
        self.player = MediaPlayer(str(self.path)); self.on_event("connected", None)
        self.on_track(self.player.audio)

    async def close(self):
        self.player.audio.stop()
