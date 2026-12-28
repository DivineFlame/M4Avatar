"""How fast someone speaks: syllables per second while talking (pauses left out).

Each syllable has one loud, voiced centre, so the count is the number of
loudness peaks that stand out from the dips around them and are voiced. This
works the same for any language and needs no transcript. The person's video and
the voice agent are measured the same way, so their ratio is what matters.
"""
import numpy as np

SR, HOP, WIN = 16000, 160, 400          # 10 ms steps, 25 ms windows
DIP = 1.5                               # dB a peak must rise above the dips on both sides
GAP = 25                                # 250 ms of quiet counts as a pause
MIN_APART = 6                           # syllables at least 60 ms apart


def _frames(x):
    n = 1 + (len(x) - WIN) // HOP
    return np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP][:max(n, 0)]


def _loudness(f):
    """Speech-band loudness in dB per frame (300 to 3000 Hz, where vowels are)."""
    spec = np.abs(np.fft.rfft(f * np.hanning(WIN).astype(np.float32), 512)) ** 2
    hz = np.fft.rfftfreq(512, 1 / SR)
    db = 10 * np.log10(spec[:, (hz >= 300) & (hz <= 3000)].sum(1) + 1e-10)
    k = np.hanning(7); k /= k.sum()                  # ~30 ms smoothing joins one vowel's ripples
    return np.convolve(np.pad(db, 3, mode="edge"), k, "valid")


def _voiced(f):
    """Frames with a clear pitch between 70 and 400 Hz."""
    f = f - f.mean(1, keepdims=True)
    spec = np.fft.rfft(f, 1024)
    ac = np.fft.irfft(np.abs(spec) ** 2, 1024)[:, :WIN]
    lo, hi = SR // 400, SR // 70
    return ac[:, lo:hi].max(1) / (ac[:, 0] + 1e-9) > .4


def _runs(mask):
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def measure(x, sr=SR):
    """-> dict(rate=syllables per second of talking, syllables, talking=seconds), or None if too little speech."""
    x = np.asarray(x, np.float32)
    if sr != SR:
        x = np.interp(np.arange(0, len(x), sr / SR), np.arange(len(x)), x).astype(np.float32)
    f = _frames(x)
    if len(f) < 100:
        return None
    db, voiced = _loudness(f), np.zeros(len(f), bool)
    for a in range(0, len(f), 20000):
        voiced[a:a + 20000] = _voiced(f[a:a + 20000])
    loud = db.max() if len(db) else 0
    floor = np.percentile(db, 10)
    if loud - floor < 15:
        return None
    thr = max(np.percentile(db, 99) - 25, floor + 8)     # quieter than this is background
    active = db > thr
    for a, b in _runs(~active):                          # short dips inside speech are still speech
        if b - a < GAP and a > 0 and b < len(active):
            active[a:b] = True
    count, last = 0, -MIN_APART
    for a, b in _runs(active):
        seg = db[a:b]
        lo = seg[0]                                      # lowest point since the last peak
        peak_i, peak = None, -np.inf
        for i in range(len(seg)):
            v = seg[i]
            if peak_i is None:
                if v < lo:
                    lo = v
                elif v - lo >= DIP:
                    peak_i, peak = i, v
            elif v > peak:
                peak_i, peak = i, v
            elif peak - v >= DIP:                        # the peak has fallen away: it was a syllable
                j = a + peak_i
                if voiced[max(0, j - 2):j + 3].any() and db[j] > thr and j - last >= MIN_APART:
                    count += 1; last = j
                peak_i, lo = None, v
        if peak_i is not None:                           # the last syllable before a pause
            j = a + peak_i
            if voiced[max(0, j - 2):j + 3].any() and db[j] > thr and j - last >= MIN_APART:
                count += 1; last = j
    talking = active.sum() * HOP / SR
    if talking < 3 or count < 10:
        return None
    return dict(rate=round(float(count / talking), 2), syllables=int(count), talking=round(float(talking), 1))


# --- making the voice agent speak at the person's pace -------------------------------------------
#
# Dograh asks this app for the voice speed when each call starts (pre-call data fetch). The agent's
# own pace at speed 1.0 is learned from its calls here: each call measures how fast it actually spoke
# at the speed it was given, so the next call's speed is closer.

LOW, HIGH = .7, 1.5        # every Dograh voice that has a speed accepts this range
LEARN = 8                  # seconds of agent speech a call needs before it teaches anything


def person(d):
    """The filmed person's pace for avatar folder d, worked out once (from the video) and kept."""
    import json
    from pathlib import Path
    d = Path(d); p = d / "speech.json"
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, ValueError):
        pass
    src = next(iter(sorted(d.glob("source.*"))), None)
    if src is None:
        return None
    from . import media
    m = measure(media.audio(src)) or {}
    p.write_text(json.dumps(m))
    return m or None


class Voice:
    """What has been learned about the agent's voice, kept in one small file."""

    def __init__(self, path):
        import json
        self.path = path
        try:
            self.data = json.loads(path.read_text())
        except (FileNotFoundError, ValueError):
            self.data = {}

    def speed(self, agent, target):
        """Speed to ask for, so the agent talks at target syllables a second."""
        known = self.data.get(agent)
        if not target or not known:
            return 1.0
        return round(float(np.clip(target / known["rate"], LOW, HIGH)), 2)

    def learn(self, agent, heard, speed):
        """heard: measure() of the agent's speech in one call, spoken at this speed."""
        import json, os
        if not heard or heard["talking"] < LEARN or not speed:
            return False
        sample = heard["rate"] / speed                          # its pace at speed 1.0
        old = self.data.get(agent)
        w = 1.0 if not old else min(.6, heard["talking"] / 60)  # a long call counts for more
        rate = sample if not old else old["rate"] + w * (sample - old["rate"])
        self.data[agent] = dict(rate=round(rate, 3), calls=(old or {}).get("calls", 0) + 1)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        t = self.path.with_suffix(".tmp"); t.write_text(json.dumps(self.data)); os.replace(t, self.path)
        return True


class Meter:
    """Keeps up to 90 s of what the agent said in one call, at 16 kHz, to measure afterwards."""

    def __init__(self, rate=48000, keep=90):
        self.step, self.parts, self.n, self.max = rate // SR, [], 0, keep * SR

    def add(self, x):
        if self.n < self.max and len(x) >= self.step and float(np.mean(x * x)) > 4e-6:   # silence teaches nothing
            y = x[:len(x) // self.step * self.step].reshape(-1, self.step).mean(1).astype(np.float32)
            self.parts.append(y); self.n += len(y)

    def result(self):
        return measure(np.concatenate(self.parts)) if self.parts else None
