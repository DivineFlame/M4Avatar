"""Draw a talking cartoon-style presenter for tests (no real person involved).

Produces <out>/person.mp4 (stillness, filmed nods, speech, stillness), plus
<out>/agent.wav in a different voice with <out>/agent_truth.npy, the mouth
opening that a perfect lip sync would show for it.
Needs espeak-ng (libespeak-ng.so.1). Not needed to run the app itself.
"""
import ctypes, sys, wave, math
from fractions import Fraction
from pathlib import Path
import numpy as np, cv2, av

FPS = 25
W, H = 1280, 720

class Ev(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("uid", ctypes.c_uint), ("tp", ctypes.c_int), ("length", ctypes.c_int),
                ("ms", ctypes.c_int), ("sample", ctypes.c_int), ("user", ctypes.c_void_p), ("name", ctypes.c_char * 8)]

_lib = None
def speak(text, voice, rate, pitch):
    """-> int16 pcm, sample rate, [(seconds, phoneme)]"""
    global _lib, _sr, _cb, _buf, _ph
    if _lib is None:
        _lib = ctypes.CDLL("libespeak-ng.so.1")
        _sr = _lib.espeak_Initialize(2, 0, None, 1)  # synchronous, phoneme events
        T = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.POINTER(Ev))
        def cb(w, n, ev):
            if n > 0: _buf.append(np.ctypeslib.as_array(w, (n,)).copy())
            i = 0
            while ev[i].type != 0:
                if ev[i].type == 7: _ph.append((ev[i].ms / 1000, ev[i].name.decode("utf8", "ignore")))
                i += 1
            return 0
        _cb = T(cb); _lib.espeak_SetSynthCallback(_cb)
    _buf, _ph = [], []
    _lib.espeak_SetVoiceByName(voice.encode())
    _lib.espeak_SetParameter(1, rate, 0); _lib.espeak_SetParameter(3, pitch, 0)
    b = text.encode()
    _lib.espeak_Synth(b, len(b) + 1, 0, 0, 0, 1, None, None)
    return np.concatenate(_buf), _sr, _ph

def viseme(p):
    """phoneme name -> (open 0..1, width -1..1)"""
    p = p.strip("'ˈˌ,:%=_|;")
    if not p: return 0.0, 0.0
    c = p[0]
    if c in "pbm": return 0.0, 0.0
    if c in "fv": return 0.08, 0.1
    if c in "wʊuU": return 0.22, -0.8
    if c in "oO0ɔ": return 0.6, -0.6
    if c in "aA&@3VæɑʌEeɛəɐ": return {"a": 1, "A": 1, "æ": .95, "ɑ": 1, "&": .9, "V": .75, "ʌ": .75, "E": .65, "ɛ": .65, "e": .55}.get(c, .45), .15
    if c in "iIɪ": return 0.3, 0.8
    if c in "szʃʒSZtdnlɹrjTD": return 0.18, 0.2
    if c in "kghŋNx": return 0.3, 0.0
    return 0.2, 0.0

def track(ph, dur):
    t = np.arange(int(dur * 200)) / 200; o = np.zeros((len(t), 2))
    for (s, p), nx in zip(ph, [q[0] for q in ph[1:]] + [dur]):
        o[int(s * 200):int(nx * 200)] = viseme(p)
    k = np.hanning(17); k /= k.sum()            # ~85 ms coarticulation
    o = np.stack([np.convolve(o[:, i], k, "same") for i in range(2)], 1)
    return np.stack([np.interp(np.arange(int(dur * FPS)) / FPS, t, o[:, i]) for i in range(2)], 1)

SENT = """The birch canoe slid on the smooth planks. Glue the sheet to the dark blue background. It is easy to tell the depth of a well.
These days a chicken leg is a rare dish. Rice is often served in round bowls. The juice of lemons makes fine punch. The box was thrown beside the parked truck.
The hogs were fed chopped corn and garbage. Four hours of steady work faced us. A large size in stockings is hard to sell. The boy was there when the sun rose.
A rod is used to catch pink salmon. The source of the huge river is the clear spring. Kick the ball straight and follow through. Help the woman get back to her feet.
A pot of tea helps to pass the evening. Smoky fires lack flame and heat. The soft cushion broke the man's fall. The salt breeze came across from the sea.
The girl at the booth sold fifty bonds. The small pup gnawed a hole in the sock. The fish twisted and turned on the bent hook. Press the pants and sew a button on the vest.
The swan dive was far short of perfect. The beauty of the view stunned the young boy. Two blue fish swam in the tank. Her purse was full of useless trash.
The colt reared and threw the tall rider. It snowed, rained, and hailed the same morning. Read verse out loud for pleasure. Hoist the load to your left shoulder.
Take the winding path to reach the lake. Note closely the size of the gas tank. Wipe the grease off his dirty face. Mend the coat before you go out.
The wrist was badly strained and hung limp. The stray cat gave birth to kittens. The young girl gave no clear response. The meal was cooked before the bell rang.""".replace("\n", " ")
AGENT = """Hello, thanks for calling. My name is Maya, and I am happy to help you today. Would you like to book an appointment, or ask about our prices?
Wonderful. We have an opening on Monday at four, or Wednesday morning before noon. Which of those would be more suitable for you?"""

def rot(p, yaw, pitch):
    x, y, z = p
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    x, z = x * cy + z * sy, -x * sy + z * cy
    return x, y * cp + z * sp, -y * sp + z * cp

S = 16
def ell(img, c, ax, col, ang=0, a0=0, a1=360, th=-1):
    cv2.ellipse(img, (round(c[0] * S), round(c[1] * S)), (max(1, round(ax[0] * S)), max(1, round(ax[1] * S))), ang, a0, a1, col, th, cv2.LINE_AA, 4)
def poly(img, pts, col):
    cv2.fillPoly(img, [np.round(np.array(pts) * S).astype(np.int32)], col, cv2.LINE_AA, 4)
def line(img, pts, col, th):
    cv2.polylines(img, [np.round(np.array(pts) * S).astype(np.int32)], False, col, th, cv2.LINE_AA, 4)

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
BG = np.clip(np.stack([150 + 40 * (xx / W), 140 + 30 * (yy / H), 120 + 20 * (xx / W)], 2), 0, 255).astype(np.uint8)
SHX, SHY = np.meshgrid(np.linspace(-1, 1, 330), np.linspace(-1, 1, 470))
SHADE = np.clip(1.06 - .30 * (SHX * .8 + .15) ** 2 - .16 * SHY ** 2 + .05 * -SHX, .55, 1.1).astype(np.float32)[..., None]
SKIN, SKD = (150, 185, 228), (105, 140, 190)

def draw(yaw, pitch, sx, sy, op, wd, blink):
    """angles in degrees; pitch>0 looks down"""
    img = BG.copy(); cx, cy = W / 2 + sx, 330 + sy
    ell(img, (W / 2 + sx * .3, 760), (330, 190), (95, 60, 40)); ell(img, (W / 2 + sx * .3, 600), (95, 45), (225, 225, 225))
    poly(img, [(cx - 62, 460), (cx + 62, 460), (W / 2 + 72, 600), (W / 2 - 72, 600)], (125, 160, 205))
    y, p = math.radians(yaw), math.radians(pitch); p2 = p
    def P(x, yv, z): a = rot((x, yv, z), y, p2); return cx + a[0], cy + a[1] + 60 * math.sin(p2)
    jaw = 26 * op
    c = P(0, -55, -30); ell(img, c, (158, 178), (35, 40, 50))                      # hair
    # face outline, jaw drops with the mouth
    out = []
    for a in np.linspace(0, 2 * math.pi, 72, endpoint=False):
        x, v = math.cos(a), math.sin(a)
        r = 1 - .10 * max(0, v) ** 2
        out.append(P(138 * x * r, 182 * v + (jaw * max(0, v) ** 2), 15 * max(0, v)))
    face = np.zeros((H, W), np.uint8); poly(face, out, 255)
    layer = np.full((H, W, 3), SKIN, np.uint8)
    x0, y0 = int(P(0, 0, 0)[0]) - 165, int(P(0, 0, 0)[1]) - 225
    layer[y0:y0 + 470, x0:x0 + 330] = np.clip(np.float32(SKIN) * SHADE, 0, 255)
    for sgn in (-1, 1):
        e = P(sgn * 58, -35, 95); ell(layer, e, (34, 22), (128, 163, 208))
        ol = 13 * (1 - blink)
        if ol > 1.5:
            ell(layer, e, (27, ol), (245, 245, 245)); m = np.zeros((H, W), np.uint8); ell(m, e, (27, ol), 255)
            t = layer.copy(); g = P(sgn * 58, -35, 108); ell(t, g, (12, 12), (70, 90, 60)); ell(t, g, (5.5, 5.5), (15, 15, 15)); ell(t, (g[0] - 4, g[1] - 4), (2.5, 2.5), (255, 255, 255))
            r = np.s_[int(e[1]) - 25:int(e[1]) + 25, int(e[0]) - 40:int(e[0]) + 40]; layer[r][m[r] > 127] = t[r][m[r] > 127]
        ell(layer, e, (28, max(ol, 1)), (40, 45, 60), 0, 180, 360, 3); ell(layer, e, (28, max(ol, 1)), (90, 115, 160), 0, 0, 180, 1)
        line(layer, [P(sgn * x, v, 105) for x, v in ((28, -72), (50, -82), (75, -79), (92, -66))], (45, 50, 65), 8)
    line(layer, [P(-10, -25, 110), P(-13, 10, 125), P(-20, 32, 118)], SKD, 2)
    ell(layer, P(0, 32, 140), (22, 15), (140, 176, 220)); ell(layer, P(-13, 40, 128), (6, 3.5), (70, 90, 130)); ell(layer, P(13, 40, 128), (6, 3.5), (70, 90, 130))
    # mouth
    hw = 42 * (1 + .22 * wd) ; o = 21 * op; my = 88
    def curve(k_mid, k_z, n=17, w=hw):
        return [(x, my + k_mid(x / w), 112 - 25 * (x / w) ** 2 + k_z) for x in np.linspace(-w, w, n)]
    up = lambda u: (-9 - o * .35) * (1 - u * u) + 2.5 * math.exp(-(u * 5) ** 2)
    ui = lambda u: (-o * .35) * (1 - u ** 4)
    li = lambda u: (o * 1.15) * (1 - u * u)
    lo = lambda u: (11 + o * 1.15) * (1 - u * u)
    U, UI, LI, LO = [[P(*q) for q in curve(f, 0)] for f in (up, ui, li, lo)]
    poly(layer, U + LO[::-1], (95, 95, 190))
    if op > .03:
        inner = np.zeros((H, W), np.uint8); poly(inner, UI + LI[::-1], 255)
        t = np.full((90, 130, 3), (30, 25, 60), np.uint8); q = P(0, my, 100); ox, oy = int(q[0]) - 65, int(q[1]) - 40
        ell(t, (65, 40 - o * .35 + 1), (34, 7.5), (235, 240, 240)); ell(t, (65, 40 + o * 1.15 + 6), (20, 9), (75, 65, 140))
        r = np.s_[oy:oy + 90, ox:ox + 130]; a = inner[r][..., None] / 255.; layer[r] = (layer[r] * (1 - a) + t * a).astype(np.uint8)
    else: line(layer, UI, (55, 50, 110), 2)
    line(layer, [P(-20, 118 + jaw * .7, 95), P(0, 122 + jaw * .7, 97), P(20, 118 + jaw * .7, 95)], SKD, 2)
    ys = np.s_[60:640, 400:880]; a = face[ys][..., None].astype(np.float32) / 255
    img[ys] = (img[ys] * (1 - a) + layer[ys] * a).astype(np.uint8)
    ell(img, P(0, -165, 30), (128, 62), (35, 40, 50))
    return img

def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(3)
    a, sr, ph = speak(AGENT, "en+f3", 165, 62); np.save(out / "agent_truth.npy", track(ph, len(a) / sr))
    with wave.open(str(out / "agent.wav"), "wb") as w: w.setparams((1, 2, sr, 0, "NONE", "")); w.writeframes(a.tobytes())
    v, sr, ph = speak(SENT, "en-us", 150, 40)
    pre, post = 40.0, 15.0; dur = pre + len(v) / sr + post; n = int(dur * FPS)
    m = np.zeros((n, 2)); tr = track(ph, len(v) / sr); s = int(pre * FPS); m[s:s + len(tr)] = tr
    t = np.arange(n) / FPS
    talk = ((t > pre) & (t < dur - post)).astype(float); talk = np.convolve(talk, np.ones(25) / 25, "same")
    yaw = 2 * np.sin(t * .5) * (.4 + talk) + 2.0 * np.sin(t * 1.13) * talk
    pitch = .5 * np.sin(t * .7) + 1.5 * np.sin(t * 1.7) * talk
    nods = [16, 20, 24, 28, 32, 36]
    for k in nods:
        u = np.clip((t - k) / 1.0, 0, 1); pitch += 9 * np.sin(math.pi * u) ** 2 * (1 - .0 * u) + 4 * np.sin(math.pi * np.clip((t - k - 1) / .7, 0, 1)) ** 2
    blink = np.zeros(n); b = 2.0
    while b < dur: blink = np.maximum(blink, np.clip(1 - np.abs(t - b) / .1, 0, 1)); b += rng.uniform(2.5, 5)
    pcm = np.concatenate([np.zeros(int(pre * sr), np.int16), v, np.zeros(int(post * sr), np.int16)])
    pcm = np.clip(pcm + rng.normal(0, 12, len(pcm)), -32768, 32767).astype(np.int16)
    c = av.open(str(out / "person.mp4"), "w"); vs = c.add_stream("libx264", rate=FPS); x = vs.codec_context; x.width, x.height, x.pix_fmt = W, H, "yuv420p"
    vs.codec_context.options = {"crf": "17", "preset": "veryfast"}; as_ = c.add_stream("aac", rate=sr, layout="mono")
    for i in range(n):
        f = av.VideoFrame.from_ndarray(draw(yaw[i], pitch[i], 6 * math.sin(t[i] * .4) * (.3 + talk[i]), 2 * math.sin(t[i] * .9), m[i, 0], m[i, 1], blink[i]), format="bgr24")
        for p in vs.encode(f): c.mux(p)
        a0, a1 = i * sr // FPS, (i + 1) * sr // FPS; x = pcm[a0:a1]
        if len(x):
            g = av.AudioFrame.from_ndarray(x[None], format="s16", layout="mono"); g.sample_rate = sr; g.pts = a0; g.time_base = Fraction(1, sr)
            for p in as_.encode(g): c.mux(p)
    for st in (vs, as_):
        for p in st.encode(None): c.mux(p)
    c.close(); np.savez(out / "person_truth.npz", mouth=m, pitch=pitch, yaw=yaw, nods=nods); print("seconds", dur)

if __name__ == "__main__": main(sys.argv[1])
