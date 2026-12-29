"""Turn a 3-4 minute video of one person into a live avatar (runs once per video, CPU only).

1. Track 478 face points in every frame.   2. Find still, speaking and nodding stretches.
3. Keep those as the moving base.          4. Cut a library of real mouth pictures.
5. Learn which mouth shape goes with which sound.
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

from . import geometry as G, lipsync, media, rate
from .media import FPS

MODEL = Path(__file__).parent / "models" / "face_landmarker.task"
COEFS = 6


class Unusable(Exception):
    """The video can't be used; the message is shown to the person as is."""


def _landmarks(path, max_side, total, progress):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=MODEL.read_bytes()),
        running_mode=vision.RunningMode.VIDEO, output_facial_transformation_matrixes=True)
    L, R, ok, act, sharp, bars, pan, prev, size = [], [], [], [], [], [], [], None, None
    with vision.FaceLandmarker.create_from_options(opts) as det:
        for i, f in enumerate(media.frames(path, max_side)):
            size = f.shape[1], f.shape[0]
            r = det.detect_for_video(mp.Image(mp.ImageFormat.SRGB, cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), i * 1000 // FPS)
            small = cv2.cvtColor(cv2.resize(f, (160, 160 * size[1] // size[0]), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            act.append(0.0 if prev is None else float(cv2.absdiff(small, prev).mean()))
            # the whole picture sliding (a pan or a cut to a shifted shot), in picture pixels: a plain wall hides it from act
            pan.append(0.0 if prev is None else float(np.hypot(*cv2.phaseCorrelate(prev.astype(np.float32), small.astype(np.float32))[0])) * size[0] / 160)
            prev = small
            bars.append(_bars(f))
            if r.face_landmarks:
                p = np.array([(q.x * size[0], q.y * size[1]) for q in r.face_landmarks[0]])
                L.append(p); R.append(G.euler(np.array(r.facial_transformation_matrixes[0]))); ok.append(True)
                x0, y0 = np.maximum(p[G.LIP_OUT].min(0).astype(int), 0); x1, y1 = p[G.LIP_OUT].max(0).astype(int) + 1
                roi = f[y0:y1, x0:x1]
                sharp.append(float(cv2.Laplacian(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()) if roi.size else 0.0)
            else:
                L.append(L[-1] if L else np.zeros((478, 2))); R.append(R[-1] if R else np.zeros(3)); ok.append(False); sharp.append(0.0)
            if i % 25 == 0:
                progress(.02 + .5 * min(1, i / max(total, 1)), "Finding the face in every frame")
    if not L:
        raise Unusable("No pictures could be read from this file.")
    return np.array(L), np.array(R), np.array(ok), np.array(act), np.array(sharp), np.array(bars), np.array(pan), size


def _bars(f):
    """Black bars at the top, bottom, left and right of one frame, in pixels: rows or columns with nothing bright in them."""
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    out = []
    for line in (cv2.reduce(g, 1, cv2.REDUCE_MAX)[:, 0], cv2.reduce(g, 0, cv2.REDUCE_MAX)[0]):
        dark = line < 36
        for side in (dark, dark[::-1]):
            k = int(np.argmin(side)) if not side.all() else len(side)
            out.append(k)
    return out                                            # top, bottom, left, right


def picture_changes(act, bars, eye, nose, ok, size, pan=None):
    """Where the film itself jumps, so no clip is made across it.
    -> (cut: a new shot starts at this frame, bad: frames not to use for the moving head, content: x0, y0, x1, y1 without bars)"""
    n = len(act); W, H = size
    loc = np.array([np.median(act[max(0, i - 12):i + 13]) for i in range(n)])
    cut = (act > 5 * loc + 1) & (act > 4)                   # the whole picture changes at once
    e = np.where(ok, eye, np.nan)
    with np.errstate(invalid="ignore"):
        grow = np.abs(np.diff(np.log(e), prepend=np.nan)) > .08          # face suddenly bigger or smaller
        hop = np.hypot(*np.diff(nose, axis=0, prepend=nose[:1]).T) > .35 * np.nan_to_num(e, nan=np.inf)   # or somewhere else
    cut |= (grow | hop) & ok & np.roll(ok, 1)
    if pan is not None:
        E = np.nanmedian(e)
        cut |= pan > .15 * E                                 # the picture jumped sideways at once
    cut[0] = False
    edge = np.median(bars, 0)
    bad = np.abs(bars - edge).max(1) > max(3, .006 * max(W, H))           # bars growing or shrinking: a zoom or fade
    if pan is not None:                                                    # the camera turning, more than a hand-held wobble
        moving = _close_gaps(pan > max(3.0, .035 * np.nanmedian(e)), 3)
        bad |= moving | np.roll(moving, 1) | np.roll(moving, -1)
    for i in np.flatnonzero(cut):
        bad[max(0, i - 2):i + 2] = True
    t, b, l, r = (int(v) + (2 if v > 0 else 0) for v in edge)
    content = [l, t, W - r, H - b] if (W - r - l) > W * .5 and (H - b - t) > H * .5 else [0, 0, W, H]
    return cut, bad, content


def _runs(mask, least):
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return [(a, b) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a >= least]


def _close_gaps(mask, gap):
    out = mask.copy()
    for a, b in _runs(~mask, 1):
        if b - a <= gap and a > 0 and b < len(mask):
            out[a:b] = True
    return out


def find_nods(pitch, yaw, ok):
    """Head dips of 0.3-1.6 s that go down and come back. -> [(start, end, degrees)]"""
    n = len(pitch)
    base = np.array([np.median(pitch[max(0, i - 50):i + 51]) for i in range(n)])
    d = pitch - base
    noise = 1.4826 * np.median(np.abs(d - np.median(d)))
    thr = max(2.0, 3.0 * noise)
    found = []
    for a, b in _runs(d > thr * .35, 3):
        k = a + int(np.argmax(d[a:b])); amp = d[k]
        if amp < thr or b - a > 42:
            continue
        s, e = max(0, a - 6), min(n, b + 6)
        if not ok[s:e].all() or np.ptp(yaw[s:e]) > max(8, amp * 1.2):
            continue
        if found and s - found[-1][1] < 10:             # a double nod is one gesture
            found[-1] = (found[-1][0], e, max(amp, found[-1][2]))
        else:
            found.append((s, e, float(amp)))
    return [(s, e, a) for s, e, a in found if e - s <= 100]


def _steady_windows(mask, cost, length, count):
    """Pick the calmest windows of up to `length` frames inside mask."""
    out, mask = [], mask.copy()
    while len(out) < count:
        best = None
        for a, b in _runs(mask, 30):
            m = min(length, b - a); c = np.convolve(cost[a:b], np.ones(m) / m, "valid"); i = int(np.argmin(c))
            score = c[i] - .25 * np.median(cost) * m / length * 4      # longer is better than slightly calmer
            if best is None or score < best[0]:
                best = (score, a + i, a + i + m)
        if best is None:
            break
        out.append(best[1:]); mask[best[1]:best[2]] = False
    return out


def quiet_or(ok, speaking):
    """Frames for measuring the pure effect of head pose: silent ones, if there are enough."""
    q = ok & ~speaking
    return q if q.sum() > 250 else ok


def _spread(X, n, seed_idx):
    """Choose n rows that cover the whole variety of X."""
    pick = [seed_idx]; d = np.linalg.norm(X - X[seed_idx], axis=1)
    while len(pick) < min(n, len(X)):
        k = int(np.argmax(d))
        if d[k] < .12:
            break
        pick.append(k); d = np.minimum(d, np.linalg.norm(X - X[k], axis=1))
    return sorted(pick)


def _blob(path, images, quality):
    off = [0]
    with open(path, "wb") as f:
        for im in images:
            ok, b = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])
            f.write(b.tobytes()); off.append(off[-1] + len(b))
    return np.array(off, np.int64)


def build(video, out, name="Avatar", max_side=1280, progress=lambda p, s: None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    secs = media.duration(video)
    if secs and secs < 20:
        raise Unusable("The video is shorter than 20 seconds. Please use 3 to 4 minutes, with at least 1 minute of speech.")
    if secs > 900:
        raise Unusable("The video is longer than 15 minutes. Please trim it to about 4 minutes.")
    lm, rot, ok, act, sharp, bars, pan, size = _landmarks(video, max_side, secs * FPS, progress)
    n = len(lm)
    if ok.mean() < .6:
        raise Unusable(f"A face was found in only {ok.mean():.0%} of the video. The person should face the camera, well lit, the whole time.")
    cut, bad, content = picture_changes(act, bars, np.linalg.norm(lm[:, 33] - lm[:, 263], axis=1), lm[:, 1], ok, size, pan)
    use = ok & ~bad                                       # frames the moving head can be made of
    if use.sum() < .3 * n:
        use = ok
    same = np.r_[False, act[1:] == 0]                     # a frame shown twice to make 25 a second: skipped, or it stutters
    held = same & ~np.roll(same, 1) & ~np.roll(same, -1)  # (only lone repeats: a still picture is not one)
    progress(.54, "Listening to the speech")
    wave = media.audio(video)
    wave = np.pad(wave, (0, max(0, n * 640 + 1600 - len(wave))))[: n * 640 + 1600]
    db = lipsync.level(wave)
    lo, hi = np.percentile(db, 8), np.percentile(db, 97)
    if hi < -55 or hi - lo < 8:
        raise Unusable("No clear speech was found. The video needs sound, with the person talking for at least 1 minute.")
    voiced = db > max(lo + .4 * (hi - lo), hi - 32)
    vf = np.array([voiced[i * 4:i * 4 + 4].mean() >= .5 for i in range(n)])
    speaking = _close_gaps(vf, 14)
    for a, b in _runs(speaking, 1):                   # a cough or click is not speech
        if b - a < 8:
            speaking[a:b] = False
    # a short clip looped to look long: learn only from the first copy, or the check of the lips is a copy of the training
    period = lipsync.loop_period(wave)
    original = np.arange(n) < (int(period * FPS) if period else n)
    if speaking.sum() < 10 * FPS:
        raise Unusable(f"Only {speaking.sum() / FPS:.0f} seconds of speech were found. At least 1 minute is needed for good lip movement.")

    # --- one shared face coordinate system, at the video's own resolution ---
    width = np.linalg.norm(lm[:, 33] - lm[:, 263], axis=1)
    ref_i = int(np.flatnonzero(use)[np.argmin(np.abs(width[use] - np.median(width[use])) + np.abs(rot[use] - np.median(rot[use], 0)).sum(1))])
    eye = float(width[ref_i]); scale = min(1.0, 150 / eye); fw = eye * scale
    ref = lm[ref_i, G.STABLE] * scale
    M = np.stack([G.similarity(p[G.STABLE], ref) for p in lm])
    pose = G.smooth(rot, 5)
    for a, b in _runs(ok & ~cut, 5):                   # smoothing never mixes two shots
        M[a:b] = G.smooth(M[a:b], 5)
    shape = np.stack([G.apply(m, p[G.SHAPE]) for m, p in zip(M, lm)])
    lo_xy = np.percentile(shape[ok].min(1), 1, 0) - fw * np.array([.30, .22])
    hi_xy = np.percentile(shape[ok].max(1), 99, 0) + fw * np.array([.30, .22])
    origin = np.floor(lo_xy); cw, ch = np.ceil(hi_xy - lo_xy).astype(int)
    M[:, :, 2] -= origin; shape = shape - origin
    subnasal = float(np.median([G.apply(m, p[2:3])[0, 1] for m, p in zip(M[ok], lm[ok])]))

    # --- mouth shape = average + effect of head pose + a few speech values ---
    pc = np.median(pose[ok], 0)
    P = np.hstack([np.ones((n, 1)), pose - pc])
    flat = shape.reshape(n, -1) / fw
    B, *_ = np.linalg.lstsq(P[quiet_or(ok, speaking)], flat[quiet_or(ok, speaking)], rcond=None)
    w = np.repeat(np.where(np.arange(len(G.SHAPE)) < G.NO + G.NI, 1.0, .5), 2)
    res = (flat - P @ B) * w
    train_ok = ok & speaking
    opening = shape[:, G.LOW_IN, 1] - shape[:, G.UP_IN, 1]
    # the first two values are plain measures (open, wide), the rest cover what those leave unexplained
    base2 = np.stack([opening, shape[:, G.CORNERS[1], 0] - shape[:, G.CORNERS[0], 0]], 1) / fw
    base2 = base2 - P @ np.linalg.lstsq(P[quiet_or(ok, speaking)], base2[quiet_or(ok, speaking)], rcond=None)[0]
    first = (base2 - base2[train_ok].mean(0)) / (base2[train_ok].std(0) + 1e-6)
    res0 = res - res[train_ok].mean(0)
    rest = res0 - first @ np.linalg.lstsq(first[train_ok], res0[train_ok], rcond=None)[0]
    raw = rest @ np.linalg.svd(rest[train_ok], full_matrices=False)[2][:COEFS - 2].T
    Y = np.hstack([first, raw / (raw[train_ok].std(0) + 1e-6)])
    Y = np.clip(Y, -5, 5)
    U = np.linalg.lstsq(np.hstack([Y, np.ones((n, 1))])[train_ok], res[train_ok], rcond=None)[0]
    quiet = ok & ~speaking
    shut_thr = np.percentile(opening[ok], 10) + .015 * fw
    shut_pool = quiet & (opening <= shut_thr)
    if shut_pool.sum() < 10:
        shut_pool = ok & (opening <= np.percentile(opening[ok], 12))
    closed = np.median(Y[shut_pool], 0)

    progress(.6, "Learning how this mouth moves with sound")
    pace = rate.measure(wave) or {}                    # how fast this person speaks; the voice agent follows it
    (out / "speech.json").write_text(json.dumps(pace))
    ids = np.flatnonzero(ok & original & (_close_gaps(speaking, 25)))
    weights, score = lipsync.train(wave, voiced, ids, Y[ids])
    # little real speech: what was learned is a weak guide, so the voice's loudness leads the opening
    weights["trust"] = np.float32(min(float(weights["trust"]), (speaking & original).sum() / (60 * FPS)))
    np.savez(out / "lipsync.npz", **weights)

    # --- base clips ---
    progress(.82, "Choosing still, speaking and nodding clips")
    pitch, yaw = pose[:, 0], pose[:, 1]
    nods = find_nods(pitch, yaw, use)
    # ordinary swaying while talking is not a nod; and silent nods, if filmed, are all we need
    silent = [q for q in nods if speaking[q[0]:q[1]].mean() < .3]
    nods = silent if len(silent) >= 3 else silent + [q for q in nods if q not in silent and q[2] >= 3.5]
    in_nod = np.zeros(n, bool)
    for s, e, _ in nods:
        in_nod[s:e] = True
    speed = np.abs(np.gradient(pose, axis=0)).sum(1) + act * .5
    centred = np.abs(pose - pc).sum(1) * .05
    calm = use & ~speaking & ~in_nod
    clips = [("idle", a, b) for a, b in _steady_windows(calm, speed + centred, 10 * FPS, 3)]
    if sum(b - a for _, a, b in clips) < 2 * FPS:      # the person talks the whole time
        clips = [("idle", a, b) for a, b in _steady_windows(use & ~in_nod, speed * 2 + centred, 5 * FPS, 2)]
        idle_ok = False
    else:
        idle_ok = True
    if not clips:
        raise Unusable("The face keeps leaving the picture. Please film one steady take with the camera fixed.")
    # talking clips may hold short pauses: the mouth is drawn anyway, and longer clips turn round less often
    clips += [("talk", a, b) for a, b in _steady_windows(use & _close_gaps(speaking, 25) & ~in_nod, speed * .3 + centred, 14 * FPS, 3)]
    # quiet nods first, then clear but not extreme ones
    amp = np.median([a for *_, a in nods]) if nods else 0
    nods.sort(key=lambda q: (speaking[q[0]:q[1]].mean() > .3, abs(q[2] - amp)))
    clips += [("nod", s, e) for s, e, _ in nods[:8]]
    parts = [[i for i in range(a, b) if not held[i]] or [a] for _, a, b in clips]
    base_ids = np.concatenate(parts); starts = np.cumsum([0] + [len(p) for p in parts])

    # --- mouth library ---
    good = use & (np.abs(pose - pc)[:, :2].max(1) < 14)
    s_thr = np.percentile(sharp[good], 8)
    cand = np.flatnonzero(good & original & (sharp >= s_thr) & (speaking | shut_pool))
    feat = np.hstack([Y[:, :4] * [1.0, .8, .6, .5], (pose[:, :2] - pc[:2]) / 9])
    bank = [int(cand[k]) for k in _spread(feat[cand], 700, int(np.argmin(np.linalg.norm(Y[cand] - closed, axis=1))))]

    # second read of the video: keep only the pictures we chose
    need_base, need_bank = {}, set(bank)
    for j, i in enumerate(base_ids):
        need_base.setdefault(int(i), []).append(j)
    tmp = {}; crops = {}
    for i, f in enumerate(media.frames(video, max_side)):
        if i in need_base:
            tmp[i] = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        if i in need_bank:
            crops[i] = cv2.warpAffine(f, M[i], (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        if i == ref_i:
            (out / "poster.jpg").write_bytes(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
        if i % 50 == 0:
            progress(.84 + .14 * i / n, "Saving the pictures")
    off = [0]
    with open(out / "base.bin", "wb") as fh:
        for i in base_ids:
            fh.write(tmp[int(i)]); off.append(off[-1] + len(tmp[int(i)]))
    bank_off = _blob(out / "bank.bin", [crops[i] for i in bank], 95)
    eyes = np.stack([np.linalg.norm(lm[:, a] - lm[:, b], axis=1) / np.linalg.norm(lm[:, c] - lm[:, d], axis=1) for a, b, c, d in G.EYES], 1).mean(1)
    np.savez(out / "arrays.npz", base_off=np.array(off), base_M=M[base_ids], base_pose=pose[base_ids], base_eyes=eyes[base_ids],
             base_shape=shape[base_ids], base_open=(opening[base_ids] - shut_thr) / fw, base_Y=Y[base_ids],
             clip_start=starts, bank_off=bank_off, bank_Y=Y[bank], bank_pose=pose[bank], bank_shape=shape[bank], bank_frame=np.array(bank),
             B=B, U=U / w, closed=closed, pose_centre=pc)
    notes = []
    if not idle_ok:
        notes.append("No quiet stretch was found, so the avatar listens using a calm speaking clip with the mouth closed. Filming 15 seconds of silent stillness will look better.")
    if not nods:
        notes.append("No filmed head nods were found, so nods are made by gently moving the head. Filming about 6 silent nods will look better.")
    unique_speech = (speaking & original).sum()
    if unique_speech < 60 * FPS and not period:
        notes.append("There is less than 1 minute of speech. More speech gives better lip movement.")
    if fw < 60:
        notes.append("The face is small in the picture, so the mouth will look soft. Film closer, in 1080p.")
    if score < .45:
        notes.append("The lips and the sound match weakly in this video, so lip movement is led by the voice's loudness. "
                     "Check that its sound is in sync and has no music." if not period else
                     "The lips and the sound match weakly in this video.")
    if period:
        notes.insert(0, f"The video is one {period:.0f}-second clip repeated {n / FPS / period:.0f} times, so only {period:.0f} seconds of real "
                        "speech could be learned from. Lip movement is led by the voice's loudness instead. Film 2 to 3 minutes of real speech "
                        "for natural lips.")
    shots = int(cut.sum()) + 1
    if shots > 1:
        notes.append(f"The video is {shots} separate shots joined together. Clips were taken from inside each shot, so it plays without jumps, "
                     "but one uncut take gives the avatar more to work with.")
    if ok.mean() < .97:
        notes.append(f"The face was lost in {1 - ok.mean():.0%} of the frames; those were skipped.")
    meta = dict(version=3, name=name, width=size[0], height=size[1], crop=[int(cw), int(ch)], face=fw, subnasal=subnasal, content=content,
                clips=[k for k, *_ in clips], idle_closed=idle_ok,
                report=dict(seconds=round(n / FPS, 1), speech_seconds=round(float(unique_speech) / FPS, 1), nods=len(nods),
                            mouth_pictures=len(bank), lip_match=round(score, 2), speech_rate=pace.get("rate"), notes=notes))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    progress(1, "Ready")
    return meta


def write_status(out, **kw):
    p = Path(out) / "status.json"; t = p.with_suffix(".tmp")
    t.write_text(json.dumps(kw))
    for _ in range(20):                       # Windows refuses the swap while the page is reading it
        try:
            os.replace(t, p); return
        except PermissionError:
            time.sleep(.05)


def main(video, out, name, max_side="1280"):
    """Child process entry: reports through <out>/status.json."""
    if hasattr(os, "nice"):
        os.nice(10)                           # live calls on the same computer come first
    try:
        meta = build(video, out, name, int(max_side), lambda p, s: write_status(out, state="working", progress=round(p, 3), step=s))
        try:
            from .engine import view
            Path(out, "view.json").unlink(missing_ok=True)      # worked out again for the new clips
            view(out)                         # steady camera and framing, ready before the first visitor
        except Exception:
            traceback.print_exc()             # the first call works it out instead
        write_status(out, state="ready", progress=1, step="Ready", report=meta["report"])
    except Unusable as e:
        write_status(out, state="failed", error=str(e))
    except Exception:
        traceback.print_exc()
        write_status(out, state="failed", error="Something went wrong while reading this video. The details are in process.log.")


if __name__ == "__main__":
    main(*sys.argv[1:])
