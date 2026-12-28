#!/usr/bin/env python
"""
webcam_3d_app.py (v2) - real-time recognition of everyday objects with live 3D geometry.

Per frame:
  webcam -> centre ROI -> MiDaS_small depth -> nearest-object mask (face-suppressed, largest contour)
  -> pinhole back-projection -> 1,024-pt cloud -> unit sphere
  -> PointNet (1024-D global 3D embedding + 3D shape class) + PCA / aspect / thickness descriptors
  -> timm ImageNet-1K backbone on the masked object crop (1,000 classes, + few-shot "teach" classes)
  -> fusion with 3D shape priors -> EMA smoothing -> 3-panel OpenCV dashboard.

Libraries: torch, torchvision, timm, cv2, numpy + stdlib only. No open3d, no transformers, no regex/open_clip.

Keys: q/ESC quit | s save PNG + .ply | [ ] depth gain | t teach the current object a new name
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WIN = "Webcam -> 3D + Object Recognition"
PANEL_W, PANEL_H = 640, 480
SIDE_W, DEPTH_H, CLOUD_H, METRIC_H = 320, 200, 184, 96      # 200 + 184 + 96 = 480
BG_BGR = (104, 116, 124)                                     # ImageNet mean colour, used to blank the background
PROFILES = ["flat", "elongated", "cylindrical", "compact"]


# ======================================================================================
# PointNet (identical parameters to the training notebook; embed() exposes the 1024-D feature)
# ======================================================================================
class TNet(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k
        self.conv1, self.conv2, self.conv3 = nn.Conv1d(k, 64, 1), nn.Conv1d(64, 128, 1), nn.Conv1d(128, 1024, 1)
        self.fc1, self.fc2, self.fc3 = nn.Linear(1024, 512), nn.Linear(512, 256), nn.Linear(256, k * k)
        self.bn1, self.bn2, self.bn3 = nn.BatchNorm1d(64), nn.BatchNorm1d(128), nn.BatchNorm1d(1024)
        self.bn4, self.bn5 = nn.BatchNorm1d(512), nn.BatchNorm1d(256)

    def forward(self, x):
        B = x.size(0)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = x.max(2)[0]
        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)
        return x.view(B, self.k, self.k) + torch.eye(self.k, device=x.device)


class PointNet(nn.Module):
    def __init__(self, num_classes, use_tnet=True, dropout=0.3):
        super().__init__()
        self.use_tnet = use_tnet
        if use_tnet:
            self.input_tnet, self.feat_tnet = TNet(3), TNet(64)
        self.conv1, self.conv2 = nn.Conv1d(3, 64, 1), nn.Conv1d(64, 64, 1)
        self.conv3, self.conv4 = nn.Conv1d(64, 128, 1), nn.Conv1d(128, 1024, 1)
        self.bn1, self.bn2, self.bn3, self.bn4 = nn.BatchNorm1d(64), nn.BatchNorm1d(64), nn.BatchNorm1d(128), nn.BatchNorm1d(1024)
        self.fc1, self.fc2, self.fc3 = nn.Linear(1024, 512), nn.Linear(512, 256), nn.Linear(256, num_classes)
        self.bn5, self.bn6 = nn.BatchNorm1d(512), nn.BatchNorm1d(256)
        self.drop = nn.Dropout(dropout)

    def _encode(self, x):
        x = x.transpose(1, 2)
        t64 = None
        if self.use_tnet:
            x = torch.bmm(self.input_tnet(x), x)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        if self.use_tnet:
            t64 = self.feat_tnet(x)
            x = torch.bmm(t64, x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        return x.max(2)[0], t64                                   # (B,1024) global shape embedding

    def _head(self, g):
        h = F.relu(self.bn5(self.fc1(g)))
        h = self.drop(F.relu(self.bn6(self.fc2(h))))
        return self.fc3(h)

    def forward(self, x):
        g, t64 = self._encode(x)
        return self._head(g), t64

    def embed(self, x):
        g, _ = self._encode(x)
        return g, self._head(g)


def unit_sphere_normalize(pts: np.ndarray) -> np.ndarray:
    """Zero-mean, unit max-radius. Identical to the training notebook."""
    pts = pts - pts.mean(0, keepdims=True)
    r = np.linalg.norm(pts, axis=1).max()
    return (pts / max(r, 1e-8)).astype(np.float32)


class ShapeNet:
    """Wrapper around the trained PointNet: 3D shape-class probabilities + 1024-D global embedding."""

    def __init__(self, weights: Path, meta: dict):
        self.classes = meta["classes"]
        self.model = PointNet(len(self.classes), meta.get("use_tnet", True))
        try:
            sd = torch.load(weights, map_location="cpu", weights_only=True)
        except TypeError:
            sd = torch.load(weights, map_location="cpu")
        self.model.load_state_dict(sd)
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, pts_norm: np.ndarray):
        g, logits = self.model.embed(torch.from_numpy(pts_norm[None]))
        return F.softmax(logits, 1)[0].numpy(), g[0].numpy()


# ======================================================================================
# Monocular depth: MiDaS_small via torch.hub (relative inverse depth, bigger = closer)
# ======================================================================================
class MiDaSDepth:
    def __init__(self, size: int = 256):
        self.size = size
        print("Loading MiDaS_small (first run downloads weights from GitHub, then cached)...")
        self.model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True).eval()
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)

    @torch.inference_mode()
    def __call__(self, roi_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (self.size, self.size), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
        x = (x - self.mean) / self.std
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).unsqueeze(0)
        return self.model(x).reshape(self.size, self.size).cpu().numpy().astype(np.float32)


# ======================================================================================
# Face filter (Haar cascade shipped with opencv-python) - stops your face being "the object"
# ======================================================================================
class FaceFilter:
    def __init__(self, enabled=True, every=3):
        self.cc, self.enabled, self.every, self.i, self.boxes = None, False, every, 0, []
        if not enabled:
            return
        try:
            self.cc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            self.enabled = not self.cc.empty()
        except Exception:
            self.enabled = False
        if not self.enabled:
            print("Face filter unavailable (cascade file not found) - continuing without it.")

    def __call__(self, frame):
        if not self.enabled:
            return []
        if self.i % self.every == 0:
            gray = cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2GRAY)
            found = self.cc.detectMultiScale(gray, 1.2, 5, minSize=(24, 24))
            self.boxes = [(int(x) * 2, int(y) * 2, int(w) * 2, int(h) * 2) for x, y, w, h in found]
        self.i += 1
        return self.boxes


def faces_to_grid(boxes, roi_xy, side, grid):
    """Frame-space face boxes -> expanded boxes in ROI grid coordinates (x0, y0, x1, y1)."""
    out, (rx, ry), s = [], roi_xy, grid / side
    for x, y, w, h in boxes:
        a, b, c, d = x - 0.25 * w, y - 0.25 * h, x + 1.25 * w, y + 1.6 * h      # include hair + neck
        a, c = int(np.clip((a - rx) * s, 0, grid)), int(np.clip((c - rx) * s, 0, grid))
        b, d = int(np.clip((b - ry) * s, 0, grid)), int(np.clip((d - ry) * s, 0, grid))
        if c - a >= 4 and d - b >= 4:
            out.append((a, b, c, d))
    return out


# ======================================================================================
# Strict foreground isolation: nearest depth band -> face suppression -> largest contour
# ======================================================================================
_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def segment_foreground(inv, face_boxes_g=(), near_frac=0.55, min_contrast=0.15, min_area=0.03, max_area=0.90):
    """inv: (G,G) smoothed relative inverse depth. Returns dict(mask, contour, aspect, minor_px, major_px) or None."""
    g = inv.shape[0]
    lo, hi = np.percentile(inv, [5, 97])
    if hi - lo < 1e-6:
        return None
    fg = inv >= lo + near_frac * (hi - lo)                    # keep only the nearest depth band
    for a, b, c, d in face_boxes_g:                           # drop pixels that are as far as the face
        reg = inv[b:d, a:c]
        h, w = reg.shape
        ref = np.median(reg[int(0.25 * h):int(0.55 * h) + 1, int(0.3 * w):int(0.7 * w) + 1])   # forehead/eyes/nose depth
        fg[b:d, a:c] &= reg > ref + 0.15 * (hi - lo)          # ...unless clearly nearer than it (object held in front)
    fg = fg.astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, _K5)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, _K5)
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)                      # largest connected contour
    mask = np.zeros((g, g), np.uint8)
    cv2.drawContours(mask, [cnt], -1, 1, -1)
    mask &= fg
    area = float(mask.mean())
    if area < min_area or area > max_area:
        return None
    inside, outside = inv[mask > 0], inv[mask == 0]
    fgm = float(inside.mean())
    contrast = (fgm - (float(outside.mean()) if outside.size else 0.0)) / max(abs(fgm), 1e-6)
    if contrast < min_contrast:                               # nothing clearly in front of the background
        return None
    (_, _), (w, h), _ = cv2.minAreaRect(cnt)
    major, minor = max(w, h), max(min(w, h), 1.0)
    return dict(mask=mask, contour=cnt[:, 0, :], aspect=float(major / minor), minor_px=float(minor), major_px=float(major))


# ======================================================================================
# 2D -> 3D back-projection (same pinhole model as training) + thickness estimate
# ======================================================================================
class DepthToCloud:
    """Thickness comes from the object's depth spread relative to the object-vs-background depth gap, so a
    flat book facing the camera stays flat instead of being stretched to a fixed thickness."""

    def __init__(self, grid=128, focal=128.0, z0=2.8, n_points=1024, depth_gain=1.0):
        self.g, self.f, self.z0, self.n, self.gain = grid, focal, z0, n_points, depth_gain
        self.reset()

    def reset(self):
        self.lo = self.hi = self.t = None

    @staticmethod
    def _ema(old, new, a=0.3):
        return new if old is None else old + a * (new - old)

    def __call__(self, inv, fg, rgb):
        mask = fg["mask"]
        v, u = np.nonzero(mask)
        if len(v) < 300:
            return None, None, None
        vals = inv[v, u]
        p3, p10, p50, p90, p97 = np.percentile(vals, [3, 10, 50, 90, 97])
        out = inv[mask == 0]
        bg = np.percentile(out, 20) if out.size > 50 else vals.min()
        t = (p90 - p10) / max(p50 - bg, 1e-6)                 # relative depth spread (disparity units cancel out)
        self.t, self.lo, self.hi = self._ema(self.t, t), self._ema(self.lo, p3), self._ema(self.hi, p97)
        D = float(np.clip(self.gain * self.t * self.z0, 0.05, 2.5))        # object depth thickness (world units)
        near = np.clip((vals - self.lo) / max(self.hi - self.lo, 1e-6), 0.0, 1.0)       # 1 = closest
        z = self.z0 - D / 2 + (1.0 - near) * D
        c = self.g / 2
        pts = np.stack([(u - c) * z / self.f, (v - c) * z / self.f, z], 1).astype(np.float32)
        sel = np.linspace(0, len(z) - 1, self.n).astype(np.int64)                        # uniform stride sampling
        scale = self.z0 / self.f
        major_w, minor_w = fg["major_px"] * scale, fg["minor_px"] * scale
        info = dict(spread=D / max(major_w, 1e-6), tau=D / max(minor_w, 1e-6), t=float(self.t), D=D)
        return pts[sel], rgb[v[sel], u[sel]], info


def pca_descriptors(pts: np.ndarray):
    """Linearity / planarity / sphericity from the cloud covariance eigenvalues."""
    w = np.sort(np.linalg.eigvalsh(np.cov(pts.T)))[::-1]
    s = np.sqrt(np.maximum(w, 1e-12))
    return float((s[0] - s[1]) / s[0]), float((s[1] - s[2]) / s[0]), float(s[2] / s[0])


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def profile_memberships(aspect: float, tau: float) -> np.ndarray:
    """Soft membership (0..1) in [flat, elongated, cylindrical, compact]. tau = depth thickness / minor lateral size."""
    thick = _sig((tau - 0.45) / 0.12)
    f_flat = _sig((0.35 - tau) / 0.08)
    f_elong = _sig((aspect - 2.0) / 0.3)
    f_cyl = _sig((aspect - 1.3) / 0.15) * thick * (1.0 - f_elong)
    f_comp = _sig((1.5 - aspect) / 0.2) * thick
    return np.array([f_flat, f_elong, f_cyl, f_comp], np.float32)


# ======================================================================================
# 3D shape priors for the 1,000 ImageNet names (keyword heuristics - tunable, disable with --shape-weight 0)
# ======================================================================================
SHAPE_KEYWORDS = {
    "flat": ["laptop", "notebook", "keyboard", "envelope", "book jacket", "binder", "menu", "plate", "tray", "wallet",
             "cellular telephone", "ipod", "remote control", "hand-held computer", "comic book", "packet", "sunglass",
             "sunglasses", "street sign", "slide rule", "doormat", "jigsaw puzzle", "crossword puzzle"],
    "elongated": ["ballpoint", "fountain pen", "quill", "screwdriver", "hammer", "hatchet", "cleaver", "letter opener",
                  "paintbrush", "wooden spoon", "spatula", "ladle", "umbrella", "broom", "flute", "oboe", "bassoon",
                  "french loaf", "hot dog", "cucumber", "zucchini", "banana", "corn", "plunger", "drumstick"],
    "cylindrical": ["bottle", "mug", "cup", "vase", "jug", "pitcher", "beaker", "measuring cup", "teapot", "coffeepot",
                    "cocktail shaker", "bucket", "barrel", "candle", "soap dispenser", "lotion", "hair spray", "perfume",
                    "paper towel", "toilet tissue", "flowerpot", "pot", "oil filter", "ashcan"],
    "compact": ["orange", "lemon", "granny smith", "pomegranate", "strawberry", "fig", "pineapple", "bell pepper",
                "broccoli", "cauliflower", "head cabbage", "acorn", "ball", "tennis ball", "golf ball", "baseball",
                "basketball", "backpack", "running shoe", "loafer", "sandal", "boot", "cowboy boot", "clog", "bowl",
                "mixing bowl", "soup bowl", "helmet", "crash helmet", "teddy", "sombrero", "cowboy hat", "purse", "pouch",
                "mouse", "digital watch", "analog clock", "wall clock", "stopwatch", "mask"],
}
EXPECTED = {"flat": ["flat"], "elongated": ["elongated"],
            "cylindrical": ["cylindrical", "compact", "elongated"], "compact": ["compact", "cylindrical"]}
PN_ALIASES = {"sofa": ["couch"], "dresser": ["chiffonier", "wardrobe"], "night_stand": ["bedside"],
              "monitor": ["monitor", "screen", "desktop computer"], "plant": ["pot"], "flower_pot": ["pot"],
              "tv_stand": ["entertainment center"], "laptop": ["laptop", "notebook"]}


def _has(name: str, kw: str) -> bool:
    return re.search(r"\b" + re.escape(kw) + r"\b", name) is not None


def build_shape_table(categories) -> np.ndarray:
    table = np.zeros((len(categories), len(PROFILES)), bool)
    for i, name in enumerate(categories):
        n = name.lower()
        for kind, kws in SHAPE_KEYWORDS.items():
            if any(_has(n, k) for k in kws):
                for e in EXPECTED[kind]:
                    table[i, PROFILES.index(e)] = True
    return table


def build_alias_index(pn_classes, categories):
    out = []
    for c in pn_classes:
        kws = [c.replace("_", " ").lower()] + PN_ALIASES.get(c, [])
        out.append(np.array([i for i, n in enumerate(categories) if any(_has(n.lower(), k) for k in kws)], dtype=np.int64))
    return out


# ======================================================================================
# Visual backbone: timm ImageNet-1K (falls back to torchvision weights if timm can't download)
# ======================================================================================
TV_FALLBACK = {"mobilenetv3_large_100": ("mobilenet_v3_large", True), "convnext_small": ("convnext_small", False),
               "efficientnet_b0": ("efficientnet_b0", True)}


class Backbone:
    def __init__(self, name="mobilenetv3_large_100", backend="auto"):
        import torchvision
        self.name = name
        # 1,000 ImageNet class names ship inside torchvision (no download needed)
        self.categories = list(torchvision.models.MobileNet_V3_Large_Weights.DEFAULT.meta["categories"])
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)
        self.m, self.mode = None, None
        if backend in ("auto", "timm"):
            try:
                import timm
                print(f"Loading timm '{name}' (first run downloads ImageNet weights, then cached)...")
                self.m, self.mode = timm.create_model(name, pretrained=True).eval(), "timm"
            except Exception as e:
                print(f"timm backend failed ({type(e).__name__}: {e})")
                if backend == "timm":
                    raise
        if self.m is None:
            if name not in TV_FALLBACK:
                sys.exit(f"torchvision fallback supports {list(TV_FALLBACK)}; got '{name}'.")
            fn, self.tv_flatten = TV_FALLBACK[name]
            print(f"Loading torchvision '{fn}' ImageNet weights...")
            self.m, self.mode = getattr(torchvision.models, fn)(weights="DEFAULT").eval(), "torchvision"
        self.tag = f"{name}"

    @torch.inference_mode()
    def __call__(self, crop_bgr: np.ndarray):
        rgb = cv2.cvtColor(cv2.resize(crop_bgr, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255.0 - self.mean) / self.std
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).unsqueeze(0)
        if self.mode == "timm":
            f = self.m.forward_head(self.m.forward_features(x), pre_logits=True)
            logits = self.m.get_classifier()(f)
        else:
            h = self.m.avgpool(self.m.features(x))
            if self.tv_flatten:
                h = torch.flatten(h, 1)
            f = self.m.classifier[:-1](h)
            logits = self.m.classifier[-1](f)
        probs = F.softmax(logits, 1)[0].numpy()
        f = f.reshape(-1).numpy()
        return probs, f / max(np.linalg.norm(f), 1e-8)


def object_crop(roi_bgr, mask_g, pad=0.08, out=224):
    """Crop the object's bounding box from the full-res ROI and blank everything outside the mask."""
    s = roi_bgr.shape[0]
    m = cv2.resize(mask_g, (s, s), interpolation=cv2.INTER_NEAREST)
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    p = int(pad * max(x1 - x0, y1 - y0))
    x0, y0, x1, y1 = max(x0 - p, 0), max(y0 - p, 0), min(x1 + p, s), min(y1 + p, s)
    crop = roi_bgr[y0:y1, x0:x1].copy()
    crop[m[y0:y1, x0:x1] == 0] = BG_BGR
    h, w = crop.shape[:2]
    side = max(h, w)
    canvas = np.empty((side, side, 3), np.uint8)
    canvas[:] = BG_BGR
    canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = crop
    return cv2.resize(canvas, (out, out), interpolation=cv2.INTER_AREA)


# ======================================================================================
# Few-shot custom objects ("open vocabulary" by example) + fusion
# ======================================================================================
class CustomStore:
    def __init__(self, path: Path, tag: str):
        self.path, self.tag, self.samples, self._cache = path, tag, [], None
        if path.exists():
            try:
                self.samples = json.loads(path.read_text()).get("samples", [])
            except Exception as e:
                print(f"Could not read {path}: {e}")

    def add(self, name, vis, geo):
        self.samples.append(dict(name=name, backbone=self.tag, vis=[round(float(x), 5) for x in vis],
                                 geo=None if geo is None else [round(float(x), 5) for x in geo]))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"samples": self.samples}))
        self._cache = None

    def prototypes(self, dim_vis):
        if self._cache is None:
            groups = {}
            for s in self.samples:
                if s.get("backbone") == self.tag and len(s["vis"]) == dim_vis:
                    groups.setdefault(s["name"], []).append(s)
            if not groups:
                self._cache = ()
            else:
                names, V, G = [], [], []
                for n, ss in groups.items():
                    v = np.mean([x["vis"] for x in ss], 0)
                    names.append(n)
                    V.append(v / max(np.linalg.norm(v), 1e-8))
                    gs = [x["geo"] for x in ss if x.get("geo")]
                    if gs:
                        g = np.mean(gs, 0)
                        G.append(g / max(np.linalg.norm(g), 1e-8))
                    else:
                        G.append(None)
                Gm = np.stack(G).astype(np.float32) if all(g is not None for g in G) else None
                self._cache = (names, np.stack(V).astype(np.float32), Gm)
        return self._cache or None


class Recognizer:
    def __init__(self, categories, shape_table, alias_idx, store, shape_w, pn_boost, custom_thr):
        self.categories, self.table, self.alias = categories, shape_table, alias_idx
        self.matched = shape_table.any(1)
        self.store, self.lam, self.beta, self.thr = store, shape_w, pn_boost, custom_thr

    def fuse(self, p_vis, vis, pn_probs, geo, f):
        p = p_vis.astype(np.float64).copy()
        if pn_probs is not None and self.beta > 0 and self.alias is not None:     # PointNet 3D-class evidence
            b = np.ones_like(p)
            for j, idx in enumerate(self.alias):
                if len(idx):
                    b[idx] += self.beta * float(pn_probs[j])
            p *= b
        if self.lam > 0:                                                           # 3D geometric shape prior
            m = (self.table * f[None, :]).max(1)
            p *= np.where(self.matched, 1.0 - self.lam * (1.0 - m), 1.0 - 0.5 * self.lam)
        p /= max(p.sum(), 1e-12)
        names = self.categories
        protos = self.store.prototypes(len(vis))
        if protos is not None:                                                     # few-shot taught objects
            cn, V, Gm = protos
            s = V @ vis
            if Gm is not None and geo is not None:
                s = 0.9 * s + 0.1 * (Gm @ geo)
            conf = np.clip((s - self.thr) / (1.0 - self.thr), 0.0, 1.0)
            c = float(conf.max())
            e = np.exp(20.0 * (s - s.max()))
            e /= e.sum()
            p = np.concatenate([p * (1.0 - c), c * e])
            names = self.categories + list(cn)
        return names, p.astype(np.float32)


class EMA:
    def __init__(self, alpha):
        self.a, self.p = alpha, None

    def __call__(self, p):
        self.p = p if (self.p is None or len(self.p) != len(p)) else self.a * p + (1 - self.a) * self.p
        return self.p

    def reset(self):
        self.p = None


# ======================================================================================
# Drawing
# ======================================================================================
def put_text(img, text, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def webcam_panel(frame, box, fg, top3, fps, status, ui):
    out = frame.copy()
    x0, y0, x1, y1 = box
    side, G = x1 - x0, ui.get("grid", 128)
    if fg is not None:
        m = cv2.resize(fg["mask"], (side, side), interpolation=cv2.INTER_NEAREST) > 0
        roi = out[y0:y1, x0:x1]
        roi[m] = (0.8 * roi[m] + 0.2 * np.array([0, 255, 0])).astype(np.uint8)
        poly = (fg["contour"].astype(np.float32) * (side / G) + np.array([x0, y0], np.float32)).astype(np.int32)
        cv2.polylines(out, [poly], True, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 0) if fg is not None else (0, 165, 255), 2)
    put_text(out, f"FPS {fps:4.1f}", (10, 22), 0.6, (0, 255, 255))
    put_text(out, status, (10, 44), 0.45)
    if fg is None:
        msg = "Hold any object inside the box..."
        (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        put_text(out, msg, ((PANEL_W - tw) // 2, max(y0 - 12, 70)), 0.65, (0, 165, 255), 2)
    if top3:
        ov = out.copy()
        cv2.rectangle(ov, (0, PANEL_H - 116), (350, PANEL_H), (0, 0, 0), -1)
        out = cv2.addWeighted(ov, 0.55, out, 0.45, 0)
        for r, (name, p) in enumerate(top3):
            y = PANEL_H - 88 + r * 32
            p = float(np.clip(p, 0.0, 1.0))
            low = r == 0 and p < ui["min_conf"]
            put_text(out, f"{r + 1}. {('? ' if low else '') + name[:24]}  {p * 100:5.1f}%", (10, y), 0.55,
                     (0, 165, 255) if low else ((255, 255, 255) if r == 0 else (200, 200, 200)))
            cv2.rectangle(out, (10, y + 6), (310, y + 14), (60, 60, 60), -1)
            cv2.rectangle(out, (10, y + 6), (10 + int(300 * p), y + 14), (0, 220, 0) if r == 0 else (0, 160, 220), -1)
    put_text(out, "q quit | s save | [ ] depth gain | t teach", (PANEL_W - 300, PANEL_H - 10), 0.4)
    if ui.get("typing") is not None:
        cv2.rectangle(out, (60, 200), (PANEL_W - 60, 270), (0, 0, 0), -1)
        put_text(out, "Teach this object - type a name, Enter = save, Esc = cancel", (70, 222), 0.5, (0, 255, 255))
        put_text(out, ui["typing"] + "_", (70, 255), 0.8)
    elif ui.get("flash") and time.time() < ui["flash"][1]:
        put_text(out, ui["flash"][0], (10, 66), 0.5, (0, 255, 255))
    return out


def depth_panel(inv, fg, cmap):
    lo, hi = np.percentile(inv, [2, 98])
    n = np.clip((inv - lo) / max(hi - lo, 1e-6), 0, 1)
    vis = cv2.applyColorMap((n * 255).astype(np.uint8), cmap)
    if fg is not None:
        vis = np.where(fg["mask"][..., None] > 0, vis, (vis * 0.25).astype(np.uint8))
        cv2.polylines(vis, [fg["contour"].reshape(-1, 1, 2).astype(np.int32)], True, (255, 255, 255), 1, cv2.LINE_AA)
    vis = cv2.resize(vis, (DEPTH_H, DEPTH_H), interpolation=cv2.INTER_CUBIC)
    panel = np.full((DEPTH_H, SIDE_W, 3), 18, np.uint8)
    x0 = (SIDE_W - DEPTH_H) // 2
    panel[:, x0:x0 + DEPTH_H] = vis
    put_text(panel, "Depth: isolated object", (6, 16), 0.45)
    return panel


def cloud_panel(pts, angle_deg, tilt_deg=12.0):
    W, H = SIDE_W, CLOUD_H
    panel = np.full((H, W, 3), 18, np.uint8)
    put_text(panel, "3D point cloud (single view)", (6, 16), 0.45)
    if pts is None:
        return panel
    a, t = np.deg2rad(angle_deg), np.deg2rad(tilt_deg)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], np.float32)
    rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]], np.float32)
    p = pts @ (rx @ ry).T
    cd = 3.2
    depth = p[:, 2] + cd
    fs = 0.40 * H * cd
    u = np.clip((W / 2 + fs * p[:, 0] / depth).astype(np.int64), 0, W - 2)
    v = np.clip((H / 2 + 8 + fs * p[:, 1] / depth).astype(np.int64), 0, H - 2)
    col = cv2.applyColorMap(np.clip((p[:, 2] * 0.5 + 0.5) * 255, 0, 255).astype(np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0]
    order = np.argsort(-depth)
    u, v, col = u[order], v[order], col[order]
    for dv, du in ((0, 0), (0, 1), (1, 0), (1, 1)):
        panel[v + dv, u + du] = col
    return panel


def metrics_panel(stats):
    panel = np.full((METRIC_H, SIDE_W, 3), 26, np.uint8)
    if stats is None:
        put_text(panel, "Points: -- | Depth Spread: --", (6, 17), 0.4)
        put_text(panel, "Profile: --", (6, 34), 0.4)
        return panel
    prof = stats["profile"]
    lines = [f"Points: {stats['n']} | Depth Spread: {stats['spread']:.2f}",
             f"Profile: {PROFILES[int(np.argmax(prof))].capitalize()} ({prof.max():.2f})" if prof.max() > 0.35 else "Profile: Mixed",
             f"Aspect {stats['aspect']:.2f} | Thick/Minor {stats['tau']:.2f} | gain {stats['gain']:.2f}",
             f"Linear {stats['lin']:.2f}  Planar {stats['pla']:.2f}  Spherical {stats['sph']:.2f}"]
    if stats.get("pn_name"):
        lines.append(f"PointNet 1024-D |e|={stats['pn_norm']:.1f} | 3D: {stats['pn_name']} {stats['pn_p'] * 100:.0f}%")
    for i, l in enumerate(lines):
        put_text(panel, l, (6, 17 + 17 * i), 0.4, (255, 255, 255) if i < 2 else (210, 210, 210))
    return panel


def save_ply(path: Path, pts: np.ndarray, colors_bgr: np.ndarray):
    rgb = colors_bgr[:, ::-1]
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for (x, y, z), (r, g, b) in zip(pts, rgb):
            f.write(f"{x:.5f} {y:.5f} {z:.5f} {int(r)} {int(g)} {int(b)}\n")


def open_camera(index: int):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, PANEL_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, PANEL_H)
    return cap


# ======================================================================================
def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=here.parent / "models" / "pointnet_weights.pth")
    ap.add_argument("--labels", type=Path, default=here.parent / "models" / "labels.json")
    ap.add_argument("--custom", type=Path, default=here.parent / "models" / "custom_objects.json")
    ap.add_argument("--backbone", default="mobilenetv3_large_100", help="timm model: mobilenetv3_large_100 (fast), convnext_small (accurate, slower)")
    ap.add_argument("--backend", choices=["auto", "timm", "torchvision"], default="auto")
    ap.add_argument("--cls-every", type=int, default=2, help="run the visual backbone every N frames")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--roi", type=float, default=0.6, help="ROI box side as a fraction of frame height")
    ap.add_argument("--depth-size", type=int, default=256, help="MiDaS input size (multiple of 32; 192 = faster)")
    ap.add_argument("--depth-gain", type=float, default=1.0, help="3D thickness gain (tune live with [ ])")
    ap.add_argument("--near-frac", type=float, default=0.55, help="foreground = nearest depth band above this fraction")
    ap.add_argument("--min-contrast", type=float, default=0.15, help="min near/far depth contrast to accept an object")
    ap.add_argument("--shape-weight", type=float, default=0.5, help="strength of the 3D shape prior (0 = off, 1 = strong)")
    ap.add_argument("--pn-boost", type=float, default=0.25, help="boost for ImageNet classes matching PointNet's 3D class (0 = off)")
    ap.add_argument("--custom-thr", type=float, default=0.80, help="similarity needed to match a taught object")
    ap.add_argument("--min-conf", type=float, default=0.12, help="below this the top-1 label is marked '?'")
    ap.add_argument("--ema", type=float, default=0.3, help="EMA weight of the newest prediction (lower = smoother)")
    ap.add_argument("--no-face-filter", action="store_true")
    ap.add_argument("--cmap", choices=["turbo", "magma"], default="turbo")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", type=Path, default=here.parent / "snapshots")
    args = ap.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    backbone = Backbone(args.backbone, args.backend)
    categories = backbone.categories
    cam, n_points, shape_net, alias_idx, pn_classes = {"grid": 128, "focal": 128.0, "z0": 2.8}, 1024, None, None, []
    if args.weights.exists() and args.labels.exists():
        meta = json.loads(args.labels.read_text())
        cam, n_points = meta.get("camera", cam), int(meta.get("num_points", 1024))
        shape_net, pn_classes = ShapeNet(args.weights, meta), meta["classes"]
        alias_idx = build_alias_index(pn_classes, categories)
        print(f"PointNet loaded ({len(pn_classes)} 3D classes) - 1024-D embedding + 3D shape class enabled.")
    else:
        print("PointNet weights/labels not found in models/ - running with geometric descriptors only.")

    store = CustomStore(args.custom, backbone.tag)
    rec = Recognizer(categories, build_shape_table(categories), alias_idx, store, args.shape_weight, args.pn_boost, args.custom_thr)
    depth_net = MiDaSDepth(args.depth_size)
    cloud = DepthToCloud(cam["grid"], cam["focal"], cam["z0"], n_points, args.depth_gain)
    faces = FaceFilter(not args.no_face_filter)
    ema = EMA(args.ema)
    cmap = cv2.COLORMAP_TURBO if args.cmap == "turbo" else cv2.COLORMAP_MAGMA
    G = cam["grid"]

    cap = open_camera(args.camera)
    if not cap.isOpened():
        sys.exit("Could not open the webcam. Close other apps using it, or try --camera 1.")
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)

    ui = {"min_conf": args.min_conf, "typing": None, "flash": None, "grid": G}
    fps, lost, frame_i = 0.0, 99, 0
    pts = cols = stats = top3 = p_vis = vis = geo = pending = None
    t_prev = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Webcam read failed.")
            break
        if frame.shape[:2] != (PANEL_H, PANEL_W):
            frame = cv2.resize(frame, (PANEL_W, PANEL_H))
        if args.mirror:
            frame = cv2.flip(frame, 1)

        side = int(args.roi * PANEL_H)
        x0, y0 = (PANEL_W - side) // 2, (PANEL_H - side) // 2
        box = (x0, y0, x0 + side, y0 + side)
        roi = frame[y0:y0 + side, x0:x0 + side]

        inv = cv2.resize(depth_net(roi), (G, G), interpolation=cv2.INTER_AREA)
        inv = cv2.GaussianBlur(inv, (5, 5), 0)
        roi_g = cv2.resize(roi, (G, G), interpolation=cv2.INTER_AREA)
        fgb = faces_to_grid(faces(frame), (x0, y0), side, G)
        fg = segment_foreground(inv, fgb, args.near_frac, args.min_contrast)

        cloud.gain = args.depth_gain
        pts_raw = info = None
        if fg is not None:
            pts_raw, cols_new, info = cloud(inv, fg, roi_g)
            if pts_raw is None:
                fg = None
        if pts_raw is not None:
            lost = 0
            pts, cols = unit_sphere_normalize(pts_raw), cols_new
            lin, pla, sph = pca_descriptors(pts)
            prof = profile_memberships(fg["aspect"], info["tau"])
            pn_probs = geo_raw = geo = None
            stats = dict(n=len(pts), spread=info["spread"], tau=info["tau"], aspect=fg["aspect"], gain=args.depth_gain,
                         lin=lin, pla=pla, sph=sph, profile=prof)
            if shape_net is not None:
                pn_probs, geo_raw = shape_net(pts)
                geo = geo_raw / max(np.linalg.norm(geo_raw), 1e-8)
                j = int(np.argmax(pn_probs))
                stats.update(pn_name=pn_classes[j], pn_p=float(pn_probs[j]), pn_norm=float(np.linalg.norm(geo_raw)))
            if p_vis is None or frame_i % args.cls_every == 0:
                p_vis, vis = backbone(object_crop(roi, fg["mask"]))
            names, p = rec.fuse(p_vis, vis, pn_probs, geo, prof)
            p = ema(p)
            top = np.argsort(-p)[:3]
            top3 = [(names[i], float(p[i])) for i in top]
            status = f"object detected | depth gain {args.depth_gain:.2f} | {backbone.mode}:{backbone.name}"
        else:
            lost += 1
            status = "no object in box"
            if lost > 10:                                  # forget the old object, restart smoothing
                pts = cols = stats = top3 = p_vis = vis = geo = None
                ema.reset()
                cloud.reset()

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6) if fps else 1.0 / max(now - t_prev, 1e-6)
        t_prev, frame_i = now, frame_i + 1

        left = webcam_panel(frame, box, fg, top3, fps, status, ui)
        right = np.vstack([depth_panel(inv, fg, cmap), cloud_panel(pts, (time.time() * 40) % 360), metrics_panel(stats)])
        dash = np.hstack([left, right])
        cv2.imshow(WIN, dash)

        key = cv2.waitKey(1) & 0xFF
        if ui["typing"] is not None:                       # text-entry mode for teaching a new object
            if key == 13:
                name = ui["typing"].strip()
                if name and pending is not None:
                    store.add(name, pending[0], pending[1])
                    ema.reset()
                    ui["flash"] = (f"Learned '{name}' (saved to {args.custom.name})", time.time() + 3)
                ui["typing"] = None
            elif key == 27:
                ui["typing"] = None
            elif key in (8, 127):
                ui["typing"] = ui["typing"][:-1]
            elif 32 <= key < 127 and len(ui["typing"]) < 30:
                ui["typing"] += chr(key)
            continue
        if key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
        elif key == ord("s"):
            args.out.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(str(args.out / f"snap_{stamp}.png"), dash)
            if pts is not None:
                save_ply(args.out / f"snap_{stamp}.ply", pts, cols)
            print(f"Saved {args.out / ('snap_' + stamp)}.png" + (" + .ply" if pts is not None else " (no object -> no .ply)"))
        elif key == ord("["):
            args.depth_gain = max(0.25, args.depth_gain - 0.15)
        elif key == ord("]"):
            args.depth_gain = min(4.0, args.depth_gain + 0.15)
        elif key == ord("t"):
            if vis is not None and lost == 0:
                pending, ui["typing"] = (vis.copy(), None if geo is None else geo.copy()), ""
            else:
                ui["flash"] = ("Hold an object in the box first, then press t", time.time() + 2.5)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
