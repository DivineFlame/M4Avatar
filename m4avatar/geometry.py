"""Face landmark groups (MediaPipe numbering) and small geometry helpers."""
import numpy as np

STABLE = [33, 133, 362, 263, 168, 6, 197, 195, 5, 4, 1, 98, 327, 2]   # do not move with speech
LIP_OUT = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
LIP_IN = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
JAW = [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397]
SHAPE = LIP_OUT + LIP_IN + JAW
NO, NI, NJ = len(LIP_OUT), len(LIP_IN), len(JAW)
UP_IN, LOW_IN = SHAPE.index(13), SHAPE.index(14)
CORNERS = SHAPE.index(61), SHAPE.index(291)
CHIN = SHAPE.index(152)
EYES = (159, 145, 33, 133), (386, 374, 362, 263)


def similarity(src, dst):
    """Least-squares rotation+scale+shift src -> dst as a 2x3 matrix."""
    a, b = src[:, 0] + 1j * src[:, 1], dst[:, 0] + 1j * dst[:, 1]
    ma, mb = a.mean(), b.mean()
    r = np.vdot(a - ma, b - mb) / np.vdot(a - ma, a - ma)
    t = mb - r * ma
    return np.array([[r.real, -r.imag, t.real], [r.imag, r.real, t.imag]])


def apply(M, p):
    return p @ M[:, :2].T + M[:, 2]


def invert(M):
    A = np.linalg.inv(M[:, :2])
    return np.hstack([A, -(A @ M[:, 2:])])


def smooth(x, win=5, order=2):
    """Savitzky-Golay along axis 0: removes tracking jitter without lagging behind nods."""
    h = win // 2
    if len(x) < win:
        return x
    k = np.linalg.pinv(np.vander(np.arange(-h, h + 1), order + 1))[-1]
    p = np.pad(x, [(h, h)] + [(0, 0)] * (x.ndim - 1), "edge")
    return sum(k[i] * p[i:len(p) - 2 * h + i] for i in range(win))


def euler(R):
    """MediaPipe pose matrix -> (pitch, yaw, roll) degrees; pitch > 0 looks down."""
    U, _, Vt = np.linalg.svd(R[:3, :3])
    R = U @ Vt
    return np.degrees([np.arctan2(R[2, 1], R[2, 2]), np.arcsin(np.clip(-R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])])
