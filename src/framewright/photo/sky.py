"""The sky: where it is, down to twigs and hair, and putting another one there."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..core.errors import UserError
from .base import Pic, gauss, lin, luma, oklab, scale_to, smooth, srgb
from .schema import E, N, T, step

NONE = "No sky found in this picture"
HINT = "Use a linear or a colour mask instead"


@dataclass
class Sky:
    alpha: np.ndarray  # [h, w], share of sky in every pixel
    far: np.ndarray  # [h, w], distance: 0 near, 1 at the horizon
    old: np.ndarray  # [h, w, 3] linear, the sky as it was, smooth, also behind things
    sure: str
    wood: np.ndarray  # [h, w, 3] linear, what thin things are made of
    thin: np.ndarray  # [h, w, 1], 1 where something is about as thin as a pixel
    weak: bool = False  # only patches, seen between other things


def _scene(p: Pic) -> tuple[np.ndarray, float]:
    """Raw relative depth (exactly 0 at infinity) and how firmly the scene classifier says there is a sky."""
    if "scene" not in p.memo:
        from ..ai._vision_apple import apple
        from ..ai._vision_depth import Depth

        a = (np.clip(p.small(1024), 0, 1) * 255 + 0.5).astype(np.uint8)
        b = np.ascontiguousarray(np.dstack([a[..., ::-1], np.full(a.shape[:2], 255, np.uint8)]))
        classes = apple().call("vision", img=b, do=["classify"]).get("classes", [])
        said = max((float(c) for n, c in classes if any(w in n for w in ("sky", "cloud", "sunset", "sunrise", "rainbow"))), default=0.0)
        net = Depth()
        d = net(b)
        d = np.minimum(d, cv2.flip(net(cv2.flip(b, 1)), 1))
        p.memo["scene"] = (d.astype(np.float32), said)
    return p.memo["scene"]


def _histogram(lab: np.ndarray, w: np.ndarray) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    n = (22, 30, 30)
    i = np.clip((lab * [1, 1 / 0.6, 1 / 0.6] + [0, 0.5, 0.5]) * n, 0, np.array(n) - 1).astype(int)
    flat = i[..., 0] * n[1] * n[2] + i[..., 1] * n[2] + i[..., 2]
    h = np.bincount(flat.ravel(), w.ravel(), n[0] * n[1] * n[2]).reshape(n)
    h = gaussian_filter(h, (1.0, 0.8, 0.8))
    return (h / max(h.sum(), 1e-6)).ravel()[flat].astype(np.float32)


def _region(p: Pic) -> tuple[np.ndarray, np.ndarray, str]:
    """Probable sky on a copy of 1100 px, and depth at the same size."""
    from .see import sky_like

    s = np.clip(p.small(1100), 0, 1).astype(np.float32)
    h, w = s.shape[:2]
    raw, said = _scene(p)
    d = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR)
    lab = oklab(s)
    far = d < 0.05
    if far.mean() < 0.006:
        raise UserError(NONE, f"{HINT}. Nothing in it is infinitely far away")
    hue, chroma = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360, np.hypot(lab[..., 1], lab[..., 2])
    leaves = smooth(hue, 92, 103) * (1 - smooth(hue, 165, 185)) * smooth(chroma, 0.03, 0.05)
    like, tint = sky_like(s) * (1 - leaves), sky_like(s, True) * (1 - leaves)
    soft = cv2.GaussianBlur(lab, (0, 0), 1.2)
    edge = sum(cv2.Sobel(soft[..., k], cv2.CV_32F, x, 1 - x, scale=0.125) ** 2 for k in range(3) for x in (0, 1)) ** 0.5 > 0.022

    def open_sky(m: np.ndarray, least: float) -> np.ndarray:
        """What belongs together with the upper border without crossing an outline."""
        n, lb, st, _ = cv2.connectedComponentsWithStats((m & ~edge).astype(np.uint8), connectivity=4)
        ok = [i for i in set(np.unique(lb[: max(2, h // 33)])) - {0} if st[i, cv2.CC_STAT_AREA] > h * w * least]
        return np.isin(lb, ok)

    known = True  # the seed holds all the colours of this sky, so a new colour is something else
    if said > 0:
        seed = open_sky(far & (like > 0.4), 0.004)
        if seed.any():  # clouds have outlines too: whatever is enclosed by sky is sky, and what stands on the ground is not
            n, lb, _, _ = cv2.connectedComponentsWithStats((~(seed | (cv2.dilate(seed.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & edge)).astype(np.uint8), connectivity=4)
            ground = (cv2.dilate((d > 0.1).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) | (np.arange(h)[:, None] >= h - 2)
            seed |= far & ~np.isin(lb, list(set(np.unique(lb[ground])) - {0}))
        if seed.sum() < 0.4 * far.sum():  # behind branches nothing is smooth
            seed, known = far & (tint > 0.4), False
        if seed.sum() < 0.15 * far.sum():  # storm, night: any colour
            seed = far.copy()
    else:  # the classifier is silent, as it is with a few patches between trees: only what also looks like sky and touches the top
        seed = open_sky(far & (like > 0.42), 0.002)
        if seed.mean() < 0.01:
            raise UserError(NONE, HINT)
    odd = far & ~seed & ~edge & (known | (tint < 0.12))  # as far away as the sky, and not part of it: hills, woods
    near = smooth(d, 0.10, 0.22) * (1 - 0.8 * tint * (1 - smooth(d, 0.35, 0.55) * known)) + 0.6 * odd
    prior = np.clip(1 - smooth(d, 0.03, 0.24), 0.06 if known else 0.25, 0.88 if known else 0.96) * (1 - 0.99 * (smooth(d, 0.42, 0.6) if known else smooth(d, 0.8, 0.97)))
    new = 0.015 if known else 0.5
    weight = seed.astype(np.float32)
    post = weight
    for _ in range(3):  # colours of the sky against colours of everything else, each round with a better idea of which is which
        a, b = _histogram(lab, weight), _histogram(lab, near + 1e-4)
        c = (a + new * 4e-6) / (a + b * 0.8 + 4e-6)
        odds = np.log(c / (1 - c + 1e-6) + 1e-6) + 0.9 * np.log(prior / (1 - prior))
        post = (1 / (1 + np.exp(-np.clip(odds, -12, 12)))).astype(np.float32)
        if said == 0:
            post *= smooth(gauss(seed.astype(np.float32), max(h, w) * 0.03), 0.002, 0.03)
        weight = post * (post > 0.6) * ~odd
    if known and said > 0:  # hills and woods stand on the ground: nothing below them is sky
        n, lb, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(odd.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)), connectivity=4)
        hills = np.isin(lb, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > h * w * 0.0015 and st[i, cv2.CC_STAT_WIDTH] > w * 0.05])
        post = post * (1 - np.maximum.accumulate(hills, 0))
    # Sky hangs together from the top, across branches and wires; loose pieces elsewhere are walls and windows.
    r = max(2, round(max(h, w) * (0.012 if known else 0.03)))
    n, lb, st, _ = cv2.connectedComponentsWithStats(cv2.dilate((post > 0.5).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)), connectivity=4)
    big = [i for i in range(1, n) if st[i, cv2.CC_STAT_TOP] == 0 or st[i, cv2.CC_STAT_AREA] > h * w * 0.05]
    post = post * np.isin(lb, big)
    n, lb, st, _ = cv2.connectedComponentsWithStats((post > 0.5).astype(np.uint8), connectivity=4)
    tiny = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] < 6]
    post[np.isin(lb, tiny)] *= 0.3
    share = float((post > 0.5).mean())
    if share < 0.008:
        raise UserError(NONE, HINT)
    return post, d, f"depth, colour{' and the scene classifier' if said > 0 else ''}"


def _spread(img: np.ndarray, w: np.ndarray, sigmas: tuple[float, ...]) -> np.ndarray:
    """The marked colours carried into the rest, from the nearest marked pixels that exist."""
    out = np.zeros_like(img)
    left = np.ones(w.shape, np.float32)
    for s in sigmas:
        k = gauss(w, s)
        have = np.clip(k * 12, 0, 1) * left
        out += gauss(img * w[..., None], s) / np.maximum(k, 1e-5)[..., None] * have[..., None]
        left -= have
    mean = (img * w[..., None]).sum((0, 1)) / max(float(w.sum()), 1e-3)
    return out + mean.astype(np.float32) * left[..., None]


def find(p: Pic) -> Sky:
    if "sky_alpha" in p.memo:
        return p.memo["sky_alpha"]
    post, d, how = _region(p)
    h, w = p.h, p.w
    I = lin(np.clip(p.a[..., :3], 0, None))
    side = max(h, w)
    # Smooth pictures of the pure sky and of the pure foreground, made small: they have no detail.
    small = cv2.resize(I, (post.shape[1], post.shape[0]), interpolation=cv2.INTER_AREA)
    z = max(post.shape)
    core = cv2.erode((post > 0.85).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    if core.sum() < 60:
        core = (post > 0.7).astype(np.float32)
    S = _spread(small, core, (z * 0.006, z * 0.02, z * 0.08))
    other = (post < 0.12).astype(np.float32)
    F = _spread(small, other, (z * 0.004, z * 0.012, z * 0.05))
    up = lambda x: cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR)
    S, F, m = up(S), up(F), np.clip(up(post), 0, 1)
    # A twig thinner than a pixel is never fully dark: it is itself a mixture. What it is made of shows in the thicker wood close by.
    L, ls = luma(I), np.maximum(luma(S), 0.02)
    disc = lambda q: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(q)) + 1,) * 2)
    filled = cv2.morphologyEx(L, cv2.MORPH_CLOSE, disc(max(2, side * 0.0024)))
    thin = smooth((filled - L) / ls, 0.05, 0.18) * smooth(filled / ls, 0.55, 0.8)
    thin = gauss(cv2.dilate(thin.astype(np.float32), np.ones((3, 3), np.uint8)), 0.7)[..., None]
    dark = gauss(cv2.erode(np.ascontiguousarray(I, np.float32), disc(max(4, side * 0.009))), max(2, side * 0.004))
    F = F + (np.minimum(F, dark) - F) * thin
    # Each pixel near the border is a mixture of the two: how much of the sky is in it?
    v = S - F
    vv = (v * v).sum(-1)
    mix = np.clip(((I - F) * v).sum(-1) / np.maximum(vv, 1e-5), 0, 1)
    trust = smooth(np.sqrt(vv) / np.maximum(luma(S), 0.02), 0.12, 0.4)  # sky and foreground of the same colour cannot be told apart this way
    mix = mix * trust + smooth(m, 0.25, 0.75) * (1 - trust)
    mix = smooth(mix, 0.06, 0.94) * (1 - thin[..., 0]) + mix * thin[..., 0]  # thin things: the exact share, not a tidied edge
    r = max(2.0, side * 0.0022)
    sure_sky = cv2.erode(smooth(m, 0.80, 0.97).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(r) + 1,) * 2))
    fine = np.abs(luma(I) - gauss(luma(I), r * 1.5)) / np.maximum(luma(S), 0.02)  # a wire or a twig in the middle of the sky
    sure_sky = sure_sky * (1 - smooth(cv2.dilate(fine.astype(np.float32), np.ones((3, 3), np.uint8)), 0.10, 0.25) * (1 - smooth(gauss(m, r * 6), 0.985, 0.999)))
    wide = round(max(r, side * 0.0055))  # soft hair and blurred outlines reach further than the small mask knows
    reach = cv2.dilate(smooth(m, 0.10, 0.45).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * wide + 1,) * 2))
    reach = np.minimum(reach, gauss(reach, wide * 0.5))
    alpha = np.clip(np.maximum(mix * reach, sure_sky), 0, 1).astype(np.float32)
    far = 1 - smooth(up(d), 0.0, 0.5)
    got = p.memo["sky_alpha"] = Sky(alpha, far.astype(np.float32), S, how, dark, thin, p.memo["scene"][1] == 0)
    return got


# --------------------------------------------------------------------------- another sky

MADE = {
    "clear": ("noon", 0.12), "blue": ("noon", 0.45), "cloudy": ("noon", 0.75), "golden": ("golden_hour", 0.5), "sunset": ("sunset", 0.55), "overcast": ("overcast", 0.7), "night": ("night", 0.15),
}  # fmt: skip


def _made(p: Pic, kind: str, clouds: float | None, w: int, h: int) -> np.ndarray:
    """A sky from the generator of the editor, as straight sRGB floats."""
    from .base import _ctx, download, gpu

    time, amount = MADE[kind]
    k = min(1.0, 4096 / max(w, h))
    W, H = max(8, round(w * k)), max(8, round(h * k))
    a = gpu(p.eng, lambda r: download(r, r.generate("sky", {"time_of_day": time, "clouds": amount if clouds is None else clouds, "speed": 0}, None, W, H, _ctx(W, H, min(W, H) / 1080), min(W, H) / 1080)))
    return scale_to(a, w, h)


def _taken(p: Pic, path: str) -> tuple[np.ndarray, str]:
    """The sky part of another photo: everything above its own horizon."""
    from .files import read

    q = read(p.eng, Path(path).expanduser(), space=p.space)
    a = q.a
    try:
        m = _region(q)[0]
    except UserError:
        return a, "the whole picture, no ground was found in it"
    full = np.nonzero(m.mean(1) > 0.97)[0]
    low = (int(full[-1]) + 1) / len(m) if len(full) else 0
    if low < 0.12:
        raise UserError(f"{q.path.name} has no free strip of sky: something stands in front of it everywhere", "Use a photo with open sky at the top")
    if low > 0.97:
        return a, "the whole picture"
    return a[: max(8, round(low * q.h) - round(q.h * 0.01))], f"its upper {low * 100:.0f}%"


@step("replace_sky", "background", "Another sky: finds the old one down to twigs and hair, puts the new one behind, and carries its light and haze into the scene. Says so when there is no sky", {
    "sky": T("any", "blue", desc=f"a photo of a sky (path), a made one: {', '.join(MADE)}; or a list of gradient colours from top to horizon"), "light": N(0.5, 0, 1, "how much the scene takes on the brightness and colour of the new sky"),
    "haze": N(0.5, 0, 1, "how much distant things fade into the new horizon"), "flip": T("bool", False, desc="mirror the new sky, when its sun is on the wrong side"), "height": N(0, -1, 1, "above 0 shows more of the top of the new sky, below 0 more of its horizon"),
    "scale": N(1, 1, 4, "enlarges the new sky"), "clouds": N(None, 0, 1, "for a made sky; a gradient has none"), "fit": E("horizon", ["horizon", "picture"], "horizon: its lower edge meets the end of the old sky"),
}, alias={"image": "sky", "path": "sky", "with": "sky"})  # fmt: skip
def replace_sky(p: Pic, o: dict[str, Any]) -> str:
    from .see import refine

    try:
        k = find(p)
    except UserError as e:
        raise UserError(f"replace_sky: {e.message[0].lower()}{e.message[1:]}, so nothing was replaced", "Put replace_sky before steps that change the colours: they can hide the sky from it. Or cut it out yourself: remove_background with a mask, or background with \"with\"") from None
    h, w = p.h, p.w
    rows = np.nonzero((k.alpha > 0.5).mean(1) > 0.01)[0]
    end = int(rows[-1]) + 1 if len(rows) else h
    H = h if o["fit"] == "picture" else min(h, max(end, round(h * 0.2)))
    what = o["sky"]
    if isinstance(what, (list, tuple, dict)):
        from .compose import backdrop

        new, name = backdrop(p, what, w, H)[..., :3], "a gradient" + (" (clouds belong to made skies and were left out)" if o["clouds"] else "")
    elif str(what).strip().lower() in MADE:
        kind = str(what).strip().lower()
        new, name = p.into(_made(p, kind, o["clouds"], w, H))[..., :3], f"a made {kind} sky"
    else:
        if not Path(str(what)).expanduser().is_file():
            raise UserError(f"replace_sky: {what!r} is neither a picture nor a made sky", f"Made skies: {', '.join(MADE)}")
        src, part = _taken(p, str(what))
        f = max(w / src.shape[1], H / src.shape[0])
        src = scale_to(src, max(w, round(src.shape[1] * f)), max(H, round(src.shape[0] * f)))
        x = (src.shape[1] - w) // 2
        new, name = src[src.shape[0] - H :, x : x + w, :3], f"{Path(str(what)).name} ({part})"
    if o["flip"]:
        new = new[:, ::-1]
    if o["scale"] > 1 or o["height"]:
        z = o["scale"] * (1 + abs(o["height"]))
        big = scale_to(np.ascontiguousarray(new, np.float32), round(w * z), round(H * z)) if z > 1 else new
        x, room = (big.shape[1] - w) // 2, big.shape[0] - H
        y = round(room * (0.5 - 0.5 * o["height"] / max(abs(o["height"]), 1e-6) if o["height"] else 1.0))
        new = big[y : y + H, x : x + w]
    N_ = lin(np.clip(new, 0, None))
    if h > H:  # below the horizon its lowest colour goes on, for gaps between things
        N_ = np.concatenate([N_, np.repeat(gauss(N_[-max(2, H // 40) :].mean(0, keepdims=True), w * 0.02), h - H, 0)])
    I = lin(np.clip(p.a[..., :3], 0, None))
    a = k.alpha[..., None]
    # The foreground without the old sky that shines through its edges.
    F = np.clip(I - a * k.old, 0, None) / np.maximum(1 - a, 0.08)
    solid = (k.alpha < 0.03).astype(np.float32)
    z2 = min(1.0, 900 / max(w, h))
    sm = lambda x: cv2.resize(x, (max(4, round(w * z2)), max(4, round(h * z2))), interpolation=cv2.INTER_AREA)
    near = cv2.resize(_spread(sm(I), sm(solid), (4.0, 14.0, 60.0)), (w, h), interpolation=cv2.INTER_LINEAR)
    cap = np.maximum(luma(near)[..., None] * 1.6, 0.01)
    F = F * np.minimum(1, cap / np.maximum(luma(F)[..., None], 1e-5))
    F = np.where(a < 0.02, I, F)
    F = F + (np.minimum(F, k.wood * 1.4 + 0.002) - F) * k.thin * smooth(a, 0.0, 0.03)
    # Light: the mean colour of the sky lights the scene; only part of the change is taken over.
    seen = k.alpha > 0.9
    was, now = (np.maximum((x[seen] * luma(x[seen])[:, None]).sum(0) / max(float(luma(x[seen]).sum()), 1e-3), 1e-3) for x in (I, N_))  # bright parts give most of the light
    ev = float(np.clip(np.log2(luma(now) / luma(was)), -2.5, 1.2))
    tint = (now / luma(now)) / (was / luma(was))
    gain = tint ** (0.45 * o["light"]) * 2 ** (ev * (0.55 if ev < 0 else 0.25) * o["light"])
    lit = F * gain.astype(np.float32)
    # Haze: air in front of distant things has the colour of the sky at the horizon.
    band = slice(max(0, end - max(4, H // 6)), end)
    edge_now = N_[band].mean((0, 1))
    dist = refine(k.far, p.a, max(w, h) * 0.012, 1e-3)[..., None]
    veil = (0.16 * smooth(dist, 0.75, 1.0) + 0.04 * smooth(dist, 0.4, 0.9)) * o["haze"]
    veil = veil * smooth(gauss(1 - k.alpha, max(w, h) * 0.008), 0.55, 0.95)[..., None]  # twigs and wires are close, whatever the depth says
    lit = lit + (edge_now - lit) * veil
    glow = gauss(sm(N_ * a), max(w, h) * z2 * 0.006)  # a little of the bright sky spills over the outlines
    lit = lit + cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR) * (1 - a) * 0.05 * o["light"]
    p.tone(srgb(lit * (1 - a) + N_ * a))
    share = float(k.alpha.mean())
    return f"{name} in {share * 100:.0f}% of the picture (sky found by {k.sure}); scene {'+' if ev >= 0 else ''}{ev * (0.55 if ev < 0 else 0.25) * o['light']:.1f} stops and tinted towards it" + (". The old sky shows only in patches here, so check the edges" if k.weak else "")
