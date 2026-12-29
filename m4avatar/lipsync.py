"""Voice -> mouth shape. Learned from the person's own video, runs on a CPU.

The voice agent rarely sounds like the person who was filmed, so the model is
trained on the original speech plus copies shifted in pitch and vocal-tract
length, and every voice is normalised by its own average spectrum.
"""
import numpy as np

SR, HOP, WIN, NFFT, MELS = 16000, 160, 400, 512, 40
BACK, AHEAD = 18, 12            # 10 ms steps of sound used before / after each picture
LEAD = 480                      # 30 ms: makes up for smoothing in face tracking and drawing
BEFORE = BACK * HOP - LEAD      # samples needed before the picture's time...
LOOKAHEAD = AHEAD * HOP + WIN + LEAD    # ...and after it


def _filters():
    hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = hz(np.linspace(2595 * np.log10(1 + 80 / 700), 2595 * np.log10(1 + 7600 / 700), MELS + 2))
    f = np.fft.rfftfreq(NFFT, 1 / SR)
    up = (f - pts[:-2, None]) / (pts[1:-1] - pts[:-2])[:, None]
    dn = (pts[2:, None] - f) / (pts[2:] - pts[1:-1])[:, None]
    return np.maximum(0, np.minimum(up, dn)).astype(np.float32)


FB, HANN = _filters(), np.hanning(WIN).astype(np.float32)


def mel(x):
    """Log-mel, one row per 10 ms; row k covers samples [k*HOP, k*HOP+WIN)."""
    n = 1 + (len(x) - WIN) // HOP
    if n <= 0:
        return np.zeros((0, MELS), np.float32)
    f = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP][:n] * HANN
    out = np.empty((n, MELS), np.float32)
    for a in range(0, n, 4000):
        out[a:a + 4000] = np.log(np.abs(np.fft.rfft(f[a:a + 4000], NFFT)) ** 2 @ FB.T + 1e-6)
    return out


def level(x):
    """Loudness in dB per 10 ms row."""
    n = 1 + (len(x) - WIN) // HOP
    c = np.concatenate([[0], np.cumsum(np.float64(x) ** 2)])
    k = np.arange(max(n, 0)) * HOP
    return 10 * np.log10((c[k + WIN] - c[k]) / WIN + 1e-9)


def window(M, k):
    """Model input for pictures at rows k: averaged row pairs, so 15 x 40 values."""
    idx = np.clip(np.asarray(k)[:, None] + np.arange(-BACK, AHEAD), 0, len(M) - 1)
    W = M[idx].reshape(len(idx), (BACK + AHEAD) // 2, 2, MELS).mean(2)
    return W.reshape(len(idx), -1)


def normalise(M, voiced):
    mu = M[voiced].mean(0) if voiced.any() else M.mean(0)
    return np.maximum(M - mu, -8.0) / 3.0


def loop_period(wave):
    """Seconds after which the sound repeats itself exactly (a clip looped to look longer), or None."""
    E = mel(wave).mean(1)
    n = len(E)
    if n < 600:
        return None
    E = (E - E.mean()) / (E.std() + 1e-6)
    f = np.fft.rfft(np.pad(E, (0, n))); ac = np.fft.irfft(f * np.conj(f))[:n] / n
    ac = ac / np.maximum(1 - np.arange(n) / n, .05)          # fair to long lags too
    lo, hi = 300, n // 2                                      # 3 s up to half the video
    if hi <= lo:
        return None
    over = np.flatnonzero(ac[lo:hi] > .9)
    if not len(over):
        return None
    a = lo + over[0]                                          # the shortest repeat: longer ones are multiples of it
    k = a + int(np.argmax(ac[a:a + 50]))
    return k / 100


def train(wave, voiced, frame_ids, Y, fps=25, seed=0):
    """wave: 16 kHz speech; voiced: mask per 10 ms; Y: mouth values at frame_ids. -> (weights, holdout score)"""
    from sklearn.neural_network import MLPRegressor
    rng = np.random.default_rng(seed)
    cut = int(len(frame_ids) * .87)
    streams = []
    for speed, warp in ((1, 1), (.78, 1), (.88, 1.05), (1.14, .97), (1.3, 1), (1, .9), (1, 1.1), (1.12, 1.08)):
        t = np.arange(0, len(wave) - 1, speed)
        w = np.interp(t, np.arange(len(wave)), wave).astype(np.float32) if speed != 1 else wave
        M = mel(w)
        if warp != 1:
            b = np.clip(np.arange(MELS) * warp, 0, MELS - 1); lo = b.astype(int); hi = np.minimum(lo + 1, MELS - 1); a = (b - lo).astype(np.float32)
            M = M[:, lo] * (1 - a) + M[:, hi] * a
        v = voiced[np.clip((np.arange(len(M)) * speed).astype(int), 0, len(voiced) - 1)]
        k = np.round(frame_ids / fps * SR / HOP / speed).astype(int)
        streams.append(window(normalise(M, v), k))
    def fit(sel):
        X = np.concatenate([s[sel] for s in streams]); y = np.tile(Y[sel], (len(streams), 1))
        X = X + rng.normal(0, .08, X.shape).astype(np.float32)
        m = MLPRegressor(hidden_layer_sizes=(160, 80), alpha=.02, batch_size=256, learning_rate_init=1.5e-3, max_iter=22, random_state=seed)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X, y)
        return m
    def run(m, X):
        return m.predict(X).reshape(len(X), -1)
    m = fit(np.arange(cut)); P = run(m, streams[0][cut:]); T = Y[cut:]
    score = float(np.corrcoef(P[:, 0], T[:, 0])[0, 1]) if len(T) > 20 else 0.0
    m = fit(np.arange(len(Y))); P = run(m, streams[0])
    gain = np.clip(Y.std(0) / (P.std(0) + 1e-6), 1, 1.4)     # averages come out timid; restore the range
    w = {f"W{i}": c.astype(np.float32) for i, c in enumerate(m.coefs_)}
    w |= {f"b{i}": c.astype(np.float32) for i, c in enumerate(m.intercepts_)}
    w |= {"gain": gain.astype(np.float32), "centre": P.mean(0).astype(np.float32)}
    mu = mel(wave)[voiced[:len(mel(wave))]].mean(0) if voiced.any() else np.zeros(MELS)
    # how far to trust what was learned; the rest of the opening follows the voice's loudness
    trust = float(np.clip((score - .25) / .4, 0, 1))
    w |= {"trust": np.float32(trust), "open_hi": np.float32(np.percentile(Y[:, 0], 92)), "open_lo": np.float32(np.percentile(Y[:, 0], 8))}
    return w | {"mu": mu.astype(np.float32)}, score


class Predictor:
    """Streaming use: one per conversation. Learns the live voice's average as it goes."""

    def __init__(self, w):
        self.w, self.mu, self.seen, self.loud = w, w["mu"].copy(), 0, -24.0

    def __call__(self, x):
        """x: 16 kHz samples from BEFORE to LOOKAHEAD around the picture's time. -> (values, openness gate 0..1)"""
        M, db = mel(x), level(x)
        now = db[BACK - 5:BACK + 5].max()
        thr = max(-55.0, self.loud - 30)
        fresh = M[BACK:BACK + 4][db[BACK:BACK + 4] > max(thr, self.loud - 20)]
        if len(fresh):
            self.loud += .02 * (db[BACK:BACK + 4].max() - self.loud)
            if self.seen == 0:      # first sound: match overall loudness at once, spectrum gradually
                self.mu += (fresh.mean() - self.mu.mean())
            self.seen += len(fresh)
            self.mu += (fresh.mean(0) - self.mu) * max(.01, min(.05, 6 / (self.seen + 60)))
        z = window(np.maximum(M - self.mu, -8.0) / 3.0, [BACK])
        for i in range(3):
            z = z @ self.w[f"W{i}"] + self.w[f"b{i}"]
            if i < 2:
                z = np.maximum(z, 0)
        y = (z[0] - self.w["centre"]) * self.w["gain"] + self.w["centre"]
        trust = float(self.w.get("trust", 1.0))
        if trust < 1:                                   # filmed lips were a weak guide: open and close with each syllable
            k = BACK + 1                                # this picture's moment (LEAD already counted)
            o = float(np.clip((db[k - 1:k + 3].mean() - (self.loud - 22)) / 18, 0, 1))
            lo, hi = float(self.w["open_lo"]), float(self.w["open_hi"])
            y = y.copy(); y[0] = trust * y[0] + (1 - trust) * (lo + o * (hi - lo))
        return y, float(np.clip((now - thr) / 6, 0, 1))
