"""Live picture maker: real frames for the head, real mouth pictures chosen by the voice."""
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np

from . import geometry as G
from .media import FPS

RBF = np.array(list(range(0, G.NO + G.NI)) + list(range(G.NO + G.NI, G.NO + G.NI + G.NJ, 2)))
FADE = 6
FRAME = os.environ.get("M4_FRAME", "chest")         # chest: show head and chest only; full: the whole filmed picture
STEADY = os.environ.get("M4_STEADY", "1") != "0"    # hold a hand-held camera still
VIEW = 3                                            # bump when view() changes, so saved views are worked out again


def _faces(base_M, crop, subnasal, fw):
    """Nose base and eye-corner distance of every base frame, in picture pixels."""
    inv = [G.invert(m) for m in base_M]
    c = np.array([[crop[0] / 2, subnasal]])
    return np.array([G.apply(a, c)[0] for a in inv]), np.array([fw * np.hypot(*a[:, 0]) for a in inv])


def _box(nose, eye, size, content=None, inset=0):
    """One fixed frame around head and chest: x0, y0, w, h. It never moves, or it would look like the camera moving.
    content: the part of the film without black bars; inset: how far the steadied picture moves, so its edge stays hidden."""
    W, H = size
    cx0, cy0, cx1, cy1 = content or (0, 0, W, H)
    if content and inset:
        k = min(int(np.ceil(inset)), (cx1 - cx0) // 10, (cy1 - cy0) // 10)
        cx0, cy0, cx1, cy1 = cx0 + k, cy0 + k, cx1 - k, cy1 - k
    if FRAME == "full":
        if content is None:
            return 0, 0, W, H
        return cx0, cy0, (cx1 - cx0) // 2 * 2, (cy1 - cy0) // 2 * 2
    E = float(np.median(eye))
    top = np.percentile(nose[:, 1], 2) - 2.0 * E                 # the crown is about 1.5 eye widths above the nose
    bottom = np.median(nose[:, 1]) + 3.1 * E                     # down to the middle of the chest
    h = bottom - top
    sway = np.ptp(np.percentile(nose[:, 0], [2, 98]))
    w = max(h * .8, sway + 3.6 * E)                              # 4:5, wider only if the head moves a lot sideways
    w, h = min(w, cx1 - cx0), min(h, cy1 - cy0)
    x0 = float(np.clip(np.median(nose[:, 0]) - w / 2, cx0, cx1 - w)); y0 = float(np.clip(top, cy0, cy1 - h))
    return int(round(x0)), int(round(y0)), int(w) // 2 * 2, int(h) // 2 * 2


def _region(nose, eye, size):
    """Background only: above the head, else beside it. None if the person fills the picture."""
    W, H = size; E = float(np.median(eye))
    above = int(np.percentile(nose[:, 1], 1) - 2.0 * E)
    if above >= max(24, .06 * H):
        return slice(0, above), slice(0, W)
    low = int(np.percentile(nose[:, 1], 1) - .5 * E)
    left, right = int(np.percentile(nose[:, 0], 1) - 1.8 * E), int(np.percentile(nose[:, 0], 99) + 1.8 * E)
    if low >= 48 and max(left, W - right) >= 32:
        return (slice(0, low), slice(0, left)) if left >= W - right else (slice(0, low), slice(right, W))
    return None


def _camera(base, base_off, region, size):
    """How far the camera had moved in each base frame (picture pixels), measured on the background."""
    n = len(base_off) - 1; W, H = size
    k = 2 if W * H > 700_000 else 1                              # half size is plenty for large videos
    flag = cv2.IMREAD_REDUCED_GRAYSCALE_2 if k == 2 else cv2.IMREAD_GRAYSCALE
    ys, xs = slice(region[0].start // k, region[0].stop // k), slice(region[1].start // k, region[1].stop // k)
    get = lambda i: cv2.imdecode(np.frombuffer(base, np.uint8, int(base_off[i + 1] - base_off[i]), int(base_off[i])), flag)[ys, xs].astype(np.float32)
    ref = get(n // 2); win = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
    moved = np.full((n, 2), np.nan)
    for i in range(n):
        (dx, dy), r = cv2.phaseCorrelate(ref, get(i), win)
        if r > .08:                                              # a clear match; otherwise leave it to the neighbours
            moved[i] = dx * k, dy * k
    ok = ~np.isnan(moved[:, 0])
    if ok.sum() < n * .5:
        return np.zeros((n, 2))
    for c in range(2):
        moved[~ok, c] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), moved[ok, c])
    # a plain wall gives the odd false match, far from its neighbours: a real camera does not jump and come back
    near = np.stack([np.median(moved[max(0, i - 7):i + 8], 0) for i in range(n)])
    wrong = np.hypot(*(moved - near).T) > max(2.0, .004 * max(W, H))
    if wrong.any() and (~wrong).sum() >= 2:
        for c in range(2):
            moved[wrong, c] = np.interp(np.flatnonzero(wrong), np.flatnonzero(~wrong), moved[~wrong, c])
    moved -= np.median(moved, 0)
    return np.clip(moved, -.05 * min(W, H), .05 * min(W, H))


def view(d, base=None, base_off=None, base_M=None, meta=None):
    """Steady camera and head-and-chest frame for one avatar, worked out once and saved as view.json."""
    d = Path(d); p = d / "view.json"
    try:
        v = json.loads(p.read_text())
        if (v["version"], v["frame"], v["steady"]) == (VIEW, FRAME, STEADY):
            return v
    except (FileNotFoundError, ValueError, KeyError):
        pass
    if meta is None:
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    if base_M is None or base_off is None:
        with np.load(d / "arrays.npz") as z:
            base_M, base_off = z["base_M"], z["base_off"]
    size = meta["width"], meta["height"]
    nose, eye = _faces(base_M, meta["crop"], meta["subnasal"], meta["face"])
    shift = np.zeros((len(base_M), 2)); region = _region(nose, eye, size) if STEADY else None
    if region is not None:
        shift = -_camera(base if base is not None else (d / "base.bin").read_bytes(), base_off, region, size)
    content = meta.get("content")                       # made by newer processing: without black bars
    inset = float(np.percentile(np.abs(shift), 99)) if content else 0
    v = dict(version=VIEW, frame=FRAME, steady=STEADY, box=list(_box(nose + shift, eye, size, content, inset)), shift=np.round(shift, 2).tolist())
    t = p.with_suffix(".tmp"); t.write_text(json.dumps(v)); os.replace(t, p)
    return v


def poster(d):
    """The poster picture in the same frame as the live picture, as JPEG bytes."""
    d = Path(d); x0, y0, w, h = view(d)["box"]
    img = cv2.imread(str(d / "poster.jpg"))
    return cv2.imencode(".jpg", img[y0:y0 + h, x0:x0 + w], [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


class Avatar:
    """Everything processing saved. Read-only, shared by all conversations."""

    def __init__(self, folder):
        d = Path(folder)
        self.meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        with np.load(d / "arrays.npz") as z:
            self.__dict__.update({k: z[k] for k in z.files})
        with np.load(d / "lipsync.npz") as z:
            self.lipsync = {k: z[k] for k in z.files}
        self.size = self.meta["width"], self.meta["height"]
        self.crop, self.fw = tuple(self.meta["crop"]), self.meta["face"]
        self.base = (d / "base.bin").read_bytes()
        # hold the camera still and show head and chest: each filmed frame is moved into the shown frame,
        # and the face positions are moved with it, so everything below works in the shown frame
        v = view(d, self.base, self.base_off, self.base_M, self.meta)
        x0, y0, w, h = v["box"]
        self.move = np.asarray(v["shift"], float) - (x0, y0)
        self.base_M = self.base_M.copy(); self.base_M[:, :, 2] -= np.einsum("nij,nj->ni", self.base_M[:, :, :2], self.move)
        self.plain = (w, h) == self.size and not np.any(self.move)
        self.size = w, h
        blob = (d / "bank.bin").read_bytes()
        self.bank = [cv2.imdecode(np.frombuffer(blob[a:b], np.uint8), 1) for a, b in zip(self.bank_off, self.bank_off[1:])]
        kinds = self.meta["clips"]
        self.clips = {k: [(int(self.clip_start[i]), int(self.clip_start[i + 1])) for i, c in enumerate(kinds) if c == k] for k in ("idle", "talk", "nod")}
        # where a clip can be joined without a visible jump: head place, angle, eyes
        c = np.array([[self.crop[0] / 2, self.crop[1] / 2]])
        place = np.stack([G.apply(G.invert(m), c)[0] for m in self.base_M]) / self.fw
        self.join = np.hstack([place * 12, self.base_pose / 2, self.base_eyes[:, None] * 12])

    def frame(self, i):
        img = cv2.imdecode(np.frombuffer(self.base, np.uint8, int(self.base_off[i + 1] - self.base_off[i]), int(self.base_off[i])), 1)
        if self.plain:
            return img
        dx, dy = self.move[i]
        return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), self.size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class Director:
    """Decides which filmed frame comes next: still, speaking or nodding."""

    def __init__(self, av, rng=None):
        self.av, self.rng = av, rng or random.Random()
        self.mode, self.clip, self.i, self.step = "idle", av.clips["idle"][0], av.clips["idle"][0][0], 1
        self.old, self.fade = None, 0
        self.nodding, self.since_nod, self.synth = False, 10 ** 6, None
        self.want, self.wait = "idle", 0

    def nod(self, strength=1.0):
        """Ask for a nod. Ignored while one is playing or just after one."""
        if self.nodding or self.synth is not None or self.since_nod < 2 * FPS:
            return False
        self.since_nod = 0
        if self.av.clips["nod"]:
            clips = self.av.clips["nod"]
            cost = [np.linalg.norm(self.av.join[a] - self.av.join[self.i]) + self.rng.random() * 1.5 for a, _ in clips]
            self._go(clips[int(np.argmin(cost))], first=True); self.nodding = True
        else:
            self.synth = (0, strength)
        return True

    def _go(self, clip, first=False):
        a, b = clip
        if first:
            j = a
        else:
            room = max(a + 1, b - FPS)
            d = np.linalg.norm(self.av.join[a:room] - self.av.join[self.i], axis=1)
            j = a + int(np.argmin(d))
        self.old, self.fade = (self.i, self.step, self.clip), FADE
        self.clip, self.i, self.step = clip, j, 1

    def next(self, talking):
        """-> [(frame number, share)], pixels to dip the head for a made nod"""
        self.since_nod += 1
        want = "talk" if talking and self.av.clips["talk"] else "idle"
        self.wait = self.wait + 1 if want != self.mode else 0
        if self.nodding:
            if self.i >= self.clip[1] - 1:
                self.nodding = False; self.mode = want; self._pick(want)
            else:
                self.i += 1
        else:
            if self.wait > (2 if want == "talk" else 12) and not self.fade:
                self.mode = want; self._pick(want)
            else:
                self._advance()
        if self.fade:                                   # keep the outgoing clip moving too
            i, st, (a, b) = self.old
            self.old = (min(max(i + st, a), b - 1), st, (a, b)); self.fade -= 1
        dip = 0.0
        if self.synth is not None:
            k, s = self.synth; T = 26
            u = k / T
            dip = s * .11 * self.av.fw * (np.sin(np.pi * min(1, u / .62)) ** 2 + .4 * np.sin(np.pi * np.clip((u - .55) / .45, 0, 1)) ** 2)
            self.synth = None if k >= T else (k + 1, s)
        if self.fade:
            q = self.fade / (FADE + 1)
            return [(self.i, 1 - q), (self.old[0], q)], dip
        return [(self.i, 1.0)], dip

    def _pick(self, mode):
        clips = self.av.clips[mode]
        cost = [np.linalg.norm(self.av.join[a:b] - self.av.join[self.i], axis=1).min() + self.rng.random() * 2 for a, b in clips]
        self._go(clips[int(np.argmin(cost))])

    def _advance(self):
        a, b = self.clip
        if not a <= self.i + self.step < b:            # play backwards from the end: no jump
            self.step = -self.step
        self.i = min(max(self.i + self.step, a), b - 1)


class Renderer:
    """One per conversation."""

    def __init__(self, av, rng=None):
        self.av, self.director = av, Director(av, rng)
        self.y, self.pick, self.prev, self.mix, self.alpha = av.closed.copy(), None, None, 0, 0.0
        w, h = av.crop
        gx, gy = np.meshgrid(np.linspace(0, w - 1, 20), np.linspace(0, h - 1, 14))
        self.grid = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32); self.gshape = gx.shape
        self.edge = np.array([(x, y) for x in np.linspace(0, w, 5) for y in (0, h)] + [(x, h / 2) for x in (0, w)])
        self.xx, self.yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        self.cost_pose = av.bank_pose[:, :2] / 9
        self.bank_feat = av.bank_Y[:, :4] * [1.0, .8, .6, .5]
        self.shown = None                              # mouth outline last drawn, for tests

    def _target(self, y, pose):
        av = self.av
        flat = np.concatenate([[1], pose - av.pose_centre]) @ av.B + np.concatenate([y, [1]]) @ av.U
        return (flat * av.fw).reshape(-1, 2)

    def _choose(self, y, pose):
        av = self.av
        c = np.linalg.norm(self.bank_feat - y[:4] * [1.0, .8, .6, .5], axis=1) + .9 * np.linalg.norm(self.cost_pose - pose[:2] / 9, axis=1)
        if self.pick is not None:
            c[self.pick] -= .28                        # stay unless something is clearly better
            if self.pick + 1 < len(c) and av.bank_frame[self.pick + 1] - av.bank_frame[self.pick] <= 2:
                c[self.pick + 1] -= .22                # or carry on as it was filmed
        k = int(np.argmin(c))
        if k != self.pick:
            self.prev, self.mix, self.pick = self.pick, 1 if self.pick is not None else 0, k
        elif self.mix:
            self.mix = 0

    def _warp(self, k, target):
        """Bend library picture k so its lips and jaw sit exactly on target."""
        src, dst = self.av.bank_shape[k][RBF], target[RBF]
        d = np.clip(src - dst, -.12 * self.av.fw, .12 * self.av.fw)
        c = np.vstack([dst, self.edge]); s = .22 * self.av.fw
        phi = lambda a: np.exp(-np.sqrt(((a[:, None] - c[None]) ** 2).sum(-1) + 4) / s)
        w = np.linalg.solve(phi(c) + .06 * np.eye(len(c)), np.vstack([d, np.zeros((len(self.edge), 2))]))
        f = (phi(self.grid) @ w).astype(np.float32).reshape(*self.gshape, 2)
        f = cv2.resize(f, self.av.crop, interpolation=cv2.INTER_LINEAR)
        return cv2.remap(self.av.bank[k], self.xx + f[..., 0], self.yy + f[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def _mask(self, target, base_shape):
        w, h = self.av.crop; fw = self.av.fw
        lips = target[:G.NO]; c = lips.mean(0)
        jaw = np.vstack([target[G.NO + G.NI + 2:-2], base_shape[G.NO + G.NI + 2:-2]])
        out = jaw - c; out /= np.linalg.norm(out, axis=1, keepdims=True)
        # cover past the chin, where the jaw drops, but stay inside the cheeks' outline at the sides
        jaw = jaw + out * fw * np.interp(np.abs(out[:, 0]), [.35, .75], [.06, -.12])[:, None]
        big = c + (lips - c) * [1.32, 1.45]
        big[:, 1] = np.maximum(big[:, 1], self.av.meta["subnasal"] + .055 * fw)
        m = np.zeros((h, w), np.float32)
        cv2.fillConvexPoly(m, cv2.convexHull(np.vstack([big, jaw]).astype(np.float32)).round().astype(np.int32), 1.0)
        m = cv2.GaussianBlur(m, (0, 0), .035 * fw)
        edge = max(2, int(.03 * fw)); r = np.minimum(np.minimum(self.xx, w - 1 - self.xx), np.minimum(self.yy, h - 1 - self.yy)) / edge
        return m * np.clip(r, 0, 1)

    def render(self, y=None, gate=0.0, talking=False):
        """y: mouth values from the voice; gate: 0 silent .. 1 sounding. -> BGR frame"""
        av = self.av
        want = av.closed if y is None else av.closed + gate * (np.clip(y, -4, 4) - av.closed)
        self.y = self.y + (.85 if gate > .5 else .6) * (want - self.y)
        parts, dip = self.director.next(talking)
        if len(parts) == 1:
            i = parts[0][0]; img, M, pose, shape, opened = av.frame(i), av.base_M[i], av.base_pose[i], av.base_shape[i], av.base_open[i]
        else:
            (i, p), (j, q) = parts
            # slide both heads to one shared place while blending, so there is no double face
            a, b = G.invert(av.base_M[i]), G.invert(av.base_M[j]); mid = a * p + b * q; M = G.invert(mid)
            c = np.array([[av.crop[0] / 2, 0.0]])
            to = G.apply(mid, c)[0]
            img = cv2.addWeighted(self._slide(av.frame(i), av.base_M[i], *(to - G.apply(a, c)[0])), p,
                                  self._slide(av.frame(j), av.base_M[j], *(to - G.apply(b, c)[0])), q, 0)
            pose, shape = av.base_pose[i] * p + av.base_pose[j] * q, av.base_shape[i] * p + av.base_shape[j] * q
            opened = max(av.base_open[i], av.base_open[j])
        resting = np.abs(self.y - av.closed)[:2].max() < .25 and not talking
        i = parts[0][0]
        opened = max(opened, av.base_open[max(0, i - 3):i + 4].max())       # be in place before a filmed mouth opens
        need = not resting or opened > .02 or not av.meta["idle_closed"]
        self.alpha = min(1.0, self.alpha + .5) if need else max(0.0, self.alpha - .2)
        if self.alpha > 0:
            img = self._mouth(img, M, pose, shape)
        else:
            self.pick, self.shown = None, None
        if dip > .3:
            img = self._slide(img, M, 0, dip * np.hypot(*G.invert(M)[:, 0]), tilt=.25)
        return img

    def _mouth(self, img, M, pose, shape):
        av = self.av; w, h = av.crop
        target = self._target(self.y, pose)
        gap = target[G.LOW_IN, 1] - target[G.UP_IN, 1]
        if gap < 0:                                    # lips may touch, never cross
            target[G.NO:G.NO + G.NI, 1] += np.where(target[G.NO:G.NO + G.NI, 1] > target[G.UP_IN, 1] + gap / 2, -gap / 2, gap / 2)
        self._choose(self.y, pose)
        new = self._warp(self.pick, target)
        if self.mix and self.prev is not None:
            new = cv2.addWeighted(new, .5, self._warp(self.prev, target), .5, 0)
        under = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mask = self._mask(target, shape)
        # match light and colour along the seam, on skin only (not across the chin edge)
        small = (max(8, w // 8), max(8, h // 8))
        ring = ((mask > .03) & (mask < .75)).astype(np.float32) * (self.yy < target[G.CHIN, 1] - .12 * av.fw)
        diff = under.astype(np.float32) - new
        ring *= (np.abs(diff).max(2) < 60)
        d = cv2.resize(diff * ring[..., None], small, interpolation=cv2.INTER_AREA); n = cv2.resize(ring, small, interpolation=cv2.INTER_AREA)
        d, n = cv2.GaussianBlur(d, (0, 0), 6), cv2.GaussianBlur(n, (0, 0), 6)
        new = np.clip(new + cv2.resize(d / (n[..., None] + 1e-3), (w, h)), 0, 255).astype(np.uint8)
        # back into the picture, only where the mouth is
        inv = G.invert(M); box = G.apply(inv, np.array([[0, 0], [w, 0], [0, h], [w, h]], float))
        x0, y0 = np.maximum(np.floor(box.min(0)).astype(int), 0); x1, y1 = np.minimum(np.ceil(box.max(0)).astype(int) + 1, av.size)
        if x1 <= x0 or y1 <= y0:
            return img
        A = inv.copy(); A[:, 2] -= (x0, y0); sz = int(x1 - x0), int(y1 - y0)
        patch = cv2.warpAffine(new, A, sz, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        a = cv2.warpAffine(mask, A, sz)[..., None] * self.alpha
        roi = img[y0:y1, x0:x1]
        img[y0:y1, x0:x1] = (roi + (patch.astype(np.float32) - roi) * a + .5).astype(np.uint8)
        self.shown = G.apply(inv, target)
        return img

    def _slide(self, img, M, dx, dy, tilt=0.0):
        """Move the head by a few pixels, fading out at the shoulders and beside the head."""
        if abs(dx) + abs(dy) < .3:
            return img
        av = self.av; W, H = av.size
        inv = G.invert(M); fw = av.fw * np.hypot(*inv[:, 0])
        cx, cy = G.apply(inv, np.array([[av.crop[0] / 2, av.meta["subnasal"]]]))[0]
        x0, x1 = max(0, int(cx - 2.6 * fw)), min(W, int(cx + 2.6 * fw)); y0, y1 = max(0, int(cy - 3.2 * fw)), min(H, int(cy + 2.4 * fw))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return img
        X, Y = np.meshgrid(np.linspace(x0, x1 - 1, 40), np.linspace(y0, y1 - 1, 40))
        fall = lambda v, a, b: .5 + .5 * np.cos(np.pi * np.clip((v - a) / (b - a), 0, 1))
        k = fall(np.abs(X - cx) / fw, 1.0, 2.5) * fall((Y - cy) / fw, .75, 2.2) * fall((cy - Y) / fw, 2.0, 3.1)
        # looking down: the lower face travels less than the brow, which reads as a tilt
        k *= 1 - tilt * np.clip((Y - cy) / fw + .3, 0, 1)
        sz = x1 - x0, y1 - y0; k = cv2.resize(k.astype(np.float32), sz)
        xx, yy = np.meshgrid(np.arange(sz[0], dtype=np.float32), np.arange(sz[1], dtype=np.float32))
        img[y0:y1, x0:x1] = cv2.remap(img[y0:y1, x0:x1].copy(), xx - k * float(dx), yy - k * float(dy), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return img


def lip_sync_offline(av, wave, nods=(), rng=None):
    """Yield frames for a whole recording (tests and previews)."""
    from .lipsync import BEFORE, LOOKAHEAD, Predictor
    r, p = Renderer(av, rng or random.Random(1)), Predictor(av.lipsync)
    x = np.concatenate([np.zeros(BEFORE, np.float32), wave, np.zeros(LOOKAHEAD + 640, np.float32)])
    quiet = 99
    for i in range(len(wave) * FPS // 16000):
        y, gate = p(x[i * 640:i * 640 + BEFORE + LOOKAHEAD])
        quiet = 0 if gate > .3 else quiet + 1
        if i in nods:
            r.director.nod()
        yield r.render(y, gate, quiet < 10), r
