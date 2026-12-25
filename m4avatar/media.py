"""Video and audio decoding through PyAV, so no separate ffmpeg install is needed."""
import av
import cv2
import numpy as np

FPS = 25
SR = 16000


def _fit(w, h, max_side):
    s = min(1.0, max_side / max(w, h))
    return int(round(w * s / 2) * 2), int(round(h * s / 2) * 2)


def frames(path, max_side=1280):
    """Yield BGR frames resampled to a steady 25 fps, upright, longest side <= max_side."""
    turn = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}
    with av.open(str(path)) as c:
        if not c.streams.video:
            raise ValueError("This file has no video in it.")
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        t0 = float(vs.start_time * vs.time_base) if vs.start_time is not None else 0.0
        if c.streams.audio and c.streams.audio[0].start_time is not None:
            a = c.streams.audio[0]
            t0 = min(t0, float(a.start_time * a.time_base))
        n, held = 0, None
        for f in c.decode(vs):
            t = (f.time if f.time is not None else t0 + n / FPS) - t0
            # everything due before this frame's time still shows the previous frame
            while held is not None and n / FPS < t - 1e-4:
                yield held
                n += 1
            rot = int(getattr(f, "rotation", 0) or 0) % 360
            img = f.to_ndarray(format="bgr24")
            if rot in turn:
                img = cv2.rotate(img, turn[rot])
            size = _fit(img.shape[1], img.shape[0], max_side)
            if size != (img.shape[1], img.shape[0]):
                img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            held = img
        if held is not None:
            yield held


def audio(path, sr=SR):
    """Whole audio track as mono float32 at sr, on the same clock as frames()."""
    with av.open(str(path)) as c:
        if not c.streams.audio:
            return np.zeros(0, np.float32)
        a = c.streams.audio[0]
        starts = [float(s.start_time * s.time_base) for s in (a, *c.streams.video[:1]) if s.start_time is not None]
        lead = (float(a.start_time * a.time_base) - min(starts)) if a.start_time is not None else 0.0
        rs = av.AudioResampler(format="s16", layout="mono", rate=sr)
        out = [np.zeros(int(max(0, lead) * sr), np.int16)]
        for f in c.decode(a):
            out += [g.to_ndarray().reshape(-1) for g in rs.resample(f)]
        out += [g.to_ndarray().reshape(-1) for g in rs.resample(None)]
    return np.concatenate(out).astype(np.float32) / 32768


def duration(path):
    with av.open(str(path)) as c:
        return float(c.duration or 0) / av.time_base
