# -*- coding: utf-8 -*-
"""MMD干渉補正ツール v6.0 3Dビューア (Tkinter + numpy のみ / 追加依存なし)

全身スケルトン・衝突形状・補正前後の両腕と両脚(足IKを解いた膝・足首・つま先)・回転方向を3Dで表示する。
- 長尺VMDでも開くのが速い: 全フレームを一括計算せず、表示中のフレーム周辺(64フレーム単位)だけを
  その場で評価してキャッシュする。接触フレームの探索はバックグラウンドで少しずつ進める。
- 補正前/補正後はどちらも全ボーン(センター・上半身・肩など親ボーン含む)を同じ条件で計算するため、
  体と腕が乖離しない。
- シミュレーション: 現在のマージンで、表示フレームの腕をその場で接触回避させた姿(緑)を表示する。
使い方:  python MotionTuning_viewer_Beta_V1_1.py モデル.pmx 元.vmd [補正後.vmd]
"""
import sys
import threading
import time
import tkinter as tk
from collections import OrderedDict
from tkinter import messagebox, ttk

import numpy as np

import MotionTuning_Beta_V1_1 as core

PEN_TOL = 0.02
BLK = 64            # 遅延評価のブロックサイズ(フレーム)
SCAN_BLK = 512      # 接触スキャン専用の一括ブロックサイズ(必要ボーンのみ計算)
MAX_CACHE = 12      # キャッシュするブロック数

BODY_CHAINS = [
    ("体幹・頭", ["下半身", "上半身", "上半身2", "首", "頭"]),
]

# 部位クイック選択用のキーワード
BONE_GROUPS = {
    "両腕・手": ("肩", "腕", "ひじ", "手首", "手捩", "腕捩"),
    "指": ("親指", "人指", "中指", "薬指", "小指"),
    "体幹・脚": ("センター", "上半身", "下半身", "首", "頭", "足", "ひざ"),
    "スカート": ("スカート", "skirt", "Skirt"),
    "髪": ("髪", "ツインテ", "もみあげ", "前髪", "後髪", "hair", "Hair"),
}


class RangeTrack:
    """Track を [a, a+n) の区間だけ評価するラッパー (Context / arm_geometry からは Track と同じに見える)"""

    def __init__(self, tr, a):
        self.tr, self.a = tr, a

    def sample(self, n):
        return self.tr.sample_range(self.a, self.a + n)


def solve_leg(S, Tg, l1, l2, pole_w):
    """解析的2ボーンIK: 股関節S・足首目標Tg[n,3] から 膝K・足首A を返す"""
    v = Tg - S
    dist = np.linalg.norm(v, axis=1)
    dc = np.clip(dist, abs(l1 - l2) + 1e-3, l1 + l2 - 1e-4)
    u = v / np.maximum(dist, 1e-9)[:, None]
    pole = pole_w - u * np.sum(pole_w * u, axis=1)[:, None]
    pn = np.linalg.norm(pole, axis=1)
    alt = np.tile(np.array([0.0, 0.0, -1.0]), (len(S), 1))
    alt = alt - u * np.sum(alt * u, axis=1)[:, None]
    pole = np.where((pn < 1e-6)[:, None], alt, pole)
    pole = pole / np.maximum(np.linalg.norm(pole, axis=1), 1e-9)[:, None]
    a = (l1 * l1 - l2 * l2 + dc * dc) / (2 * dc)
    h = np.sqrt(np.maximum(l1 * l1 - a * a, 0.0))
    K = S + u * a[:, None] + pole * h[:, None]
    A = S + u * dc[:, None]
    return K, A


class Scene:
    """PMX + VMD から、表示フレームだけ遅延評価するシーン (開くのは即時)"""

    def __init__(self, pmx_path, orig_path, fixed_path=None, margin=0.05, log=print, offset=(0.0, 0.0, 0.0)):
        self.offset = np.asarray(offset, dtype=float)
        with open(pmx_path, "rb") as f:
            self.pmx = core.PMX(f.read())
        pmx = self.pmx
        vmds = {}
        with open(orig_path, "rb") as f:
            vmds["orig"] = core.VMD(f.read())
        if fixed_path:
            with open(fixed_path, "rb") as f:
                vmds["fixed"] = core.VMD(f.read())
        self.F = max(v.max_frame for v in vmds.values()) + 1
        self.caps = core.build_capsules(pmx)
        # 高速化: 実メッシュSDFはシーンで1回だけ構築し、全ブロック/スキャンで共有する。
        # (従来は 512fブロックごとに Context が再構築しており 3D表示・スキャンの主因だった)
        try:
            self._sdfs = core.build_bone_sdfs(pmx, self.caps)
        except Exception:  # noqa: BLE001
            self._sdfs = []
        names = {b["name"] for b in pmx.bones}
        self.keys = list(vmds.keys())
        self.tracks = {k: v.build_tracks(names) for k, v in vmds.items()}
        self.all_idx = list(range(len(pmx.bones)))
        self.cache = OrderedDict()
        self.sides = core.SIDES
        self.bone_names = [b["name"] for b in pmx.bones]
        self.name_to_i = {n: i for i, n in enumerate(self.bone_names)}
        # 描画・再生の高速化: 髪・スカート物理など200本超の装飾ボーンを除外し、主要スケルトンのみ評価
        core_kw = ("センター", "グルーブ", "腰", "上半身", "下半身", "首", "頭",
                   "肩", "腕", "ひじ", "手首", "手捩", "腕捩", "足", "ひざ", "つま先")
        eval_set = set()
        for c in self.caps:
            eval_set.add(c.bone)
        for i, nm in enumerate(self.bone_names):
            if any(k in nm for k in core_kw):
                eval_set.add(i)
        # 親・付与親チェーンをすべて含める
        stack = list(eval_set)
        while stack:
            cur = stack.pop()
            b = pmx.bones[cur]
            p = b["parent"]
            if p >= 0 and p not in eval_set:
                eval_set.add(p)
                stack.append(p)
            ap = b.get("app_par", -1)
            if ap >= 0 and (b.get("app_rot") or b.get("app_pos")) and ap not in eval_set:
                eval_set.add(ap)
                stack.append(ap)
        self.eval_idx = sorted(eval_set) if eval_set else self.all_idx
        self._eval_set = set(self.eval_idx)
        # 全身スケルトンの辺 (主要スケルトン内・親から極端に離れたダミーボーンは除外)
        ep, ec = [], []
        for i in self.eval_idx:
            b = pmx.bones[i]
            p = b["parent"]
            if p >= 0 and p in self._eval_set:
                d0 = float(np.linalg.norm(b["pos"] - pmx.bones[p]["pos"]))
                if 0.05 < d0 < 6.0:
                    ep.append(p)
                    ec.append(i)
        self.edge_p, self.edge_c = np.array(ep, dtype=int), np.array(ec, dtype=int)
        self.leg_info = self._leg_consts()
        self.r_leg = self._leg_radius()
        self.arm_K = {s: core.arm_consts(pmx, s) for s, _ in self.sides if pmx.idx(s + "腕") is not None}
        # スキャン専用の最小ボーン集合 (髪・指・スカート物理等の200本超を除外して高速化)
        self.scan_idx = [pmx.idx(s + b) for s, _ in self.sides for b in ("手首", "ひじ", "腕")
                         if pmx.idx(s + b) is not None]
        # 接触スキャン結果 (生の貫通量, マージン0基準。未計算は nan)
        self.scan = {k: {s: np.full(self.F, np.nan) for s, _ in self.sides} for k in self.keys}
        self.scan_next = 0
        self.scan_total = (self.F + SCAN_BLK - 1) // SCAN_BLK
        self.center_bone = pmx.idx("上半身") if pmx.idx("上半身") is not None else pmx.idx("センター")

    # ---- 事前計算(軽量)
    def _leg_consts(self):
        pmx = self.pmx
        info = {}
        for side, _ in self.sides:
            hip, kn, ank = pmx.idx(side + "足"), pmx.idx(side + "ひざ"), pmx.idx(side + "足首")
            if None in (hip, kn, ank):
                continue
            ik = pmx.idx(side + "足ＩＫ")
            toe = pmx.idx(side + "つま先ＩＫ")
            if toe is None:
                toe = pmx.idx(side + "つま先")
            P = lambda i: pmx.bones[i]["pos"]
            l1 = float(np.linalg.norm(P(kn) - P(hip)))
            l2 = float(np.linalg.norm(P(ank) - P(kn)))
            u0 = (P(ank) - P(hip)) / max(float(np.linalg.norm(P(ank) - P(hip))), 1e-9)
            pr = (P(kn) - P(hip)) - u0 * float(np.dot(P(kn) - P(hip), u0))
            if np.linalg.norm(pr) < 0.03 * l1:
                pr = np.array([0.0, 0.0, -1.0])
            pr = pr / np.linalg.norm(pr)
            toe_off = (P(toe) - P(ank)) if toe is not None else np.array([0.0, -0.2, -0.9])
            ank_off = (P(ank) - P(ik)) if ik is not None else np.zeros(3)
            info[side] = dict(hip=hip, kn=kn, ank=ank, ik=ik, l1=l1, l2=l2, pole=pr,
                              toe_off=toe_off, ank_off=ank_off)
        return info

    def _leg_radius(self):
        pmx = self.pmx
        il = pmx.idx("左足")
        if il is None:
            return 0.4
        ik = pmx.idx("左ひざ")
        sel = np.isin(pmx.vdom, [il, ik if ik is not None else -9])
        if sel.sum() < 20:
            return 0.4
        x0 = pmx.bones[il]["pos"][0]
        return float(np.percentile(np.abs(np.abs(pmx.vpos[sel][:, 0]) - abs(x0)), 90)) + 0.1

    # ---- ブロック評価
    def block(self, key, bi):
        ck = (key, bi)
        if ck in self.cache:
            self.cache.move_to_end(ck)
            return self.cache[ck]
        pmx = self.pmx
        a = bi * BLK
        b = min(self.F, a + BLK)
        n = b - a
        rt = {k: RangeTrack(v, a) for k, v in self.tracks[key].items()}
        ctx = core.Context(pmx, rt, n, self.caps, self.eval_idx, sdfs=self._sdfs)
        ctx.margin = 0.0   # スライダー値 m を後から加算できるよう 0 基準
        allf = np.arange(n)
        arms = {}
        for side, sign in self.sides:
            g = core.arm_geometry(pmx, side, rt, ctx, n)
            if not g:
                continue
            pts = np.stack([g["S"], g["E"], g["T"], g["T"] + g["tipv"]], axis=1)
            pen = np.full(n, -1e9)
            samples = [
                g["S"] + (g["E"] - g["S"]) * 0.5, g["E"],
                g["E"] + (g["T"] - g["E"]) * 0.5, g["T"],
                g["T"] + g["cenv"], g["T"] + g["tipv"],
            ]
            for p in samples:
                pp, _ = ctx.cap_query(p, allf, sign)
                pen = np.maximum(pen, pp)
            arms[side] = {"pts": pts, "pen": pen, "Ra": g["Ra"], "Rf": g["Rf"], "Rw": g["Rw"],
                          "tipv": g["tipv"], "g": g}
            self.scan[key][side][a:b] = pen
        legs = {}
        for side, L in self.leg_info.items():
            S = ctx.WP[L["hip"]]
            if L["ik"] is not None:
                ik = L["ik"]
                Tg = ctx.WP[ik] + np.einsum("fij,j->fi", ctx.WR[ik], L["ank_off"])
                Rf = ctx.WR[ik]
                par = pmx.bones[L["hip"]]["parent"]
                pole = np.einsum("fij,j->fi", ctx.WR[par], L["pole"]) if par in ctx.WR else np.tile(L["pole"], (n, 1))
                K, A = solve_leg(S, Tg, L["l1"], L["l2"], pole)
            else:
                K, A, Rf = ctx.WP[L["kn"]], ctx.WP[L["ank"]], ctx.WR[L["ank"]]
            toe = A + np.einsum("fij,j->fi", Rf, L["toe_off"])
            legs[side] = {"pts": np.stack([S, K, A, toe], axis=1), "R": Rf}
        pos = np.zeros((n, len(pmx.bones), 3), dtype=float)
        for bi_k, wp_arr in ctx.WP.items():
            pos[:, bi_k] = wp_arr
        for side, L in legs.items():   # 膝・足首は足IKを解いた位置で上書き
            li = self.leg_info[side]
            pos[:, li["kn"]] = L["pts"][:, 1]
            pos[:, li["ank"]] = L["pts"][:, 2]
        blk = {"a": a, "n": n, "ctx": ctx, "arms": arms, "legs": legs, "pos": pos}
        self.cache[ck] = blk
        while len(self.cache) > MAX_CACHE:
            self.cache.popitem(last=False)
        return blk

    def frame(self, f):
        """フレーム f の描画用データ (1フレーム分のスライス)"""
        bi, i = divmod(int(f), BLK)
        out = {"variants": {}, "pos": {}, "caps": []}
        for key in self.keys:
            blk = self.block(key, bi)
            arms = {}
            for side, a in blk["arms"].items():
                arms[side] = {"pts": a["pts"][i], "pen": float(a["pen"][i]), "Ra": a["Ra"][i],
                              "Rf": a["Rf"][i], "Rw": a["Rw"][i], "tipv": a["tipv"][i]}
            legs = {s: {"pts": L["pts"][i], "R": L["R"][i]} for s, L in blk["legs"].items()}
            out["variants"][key] = {"arms": arms, "legs": legs}
            out["pos"][key] = blk["pos"][i]
            if key == "orig":
                ctx = blk["ctx"]
                for c in self.caps:
                    R, O = ctx.WR[c.bone][i], ctx.WP[c.bone][i]
                    out["caps"].append((c.name, O + R @ c.a_l, O + R @ c.b_l, c.r))
        return out

    # ---- 足同士の接触量(正で接触)
    def foot_contact(self, legs):
        if "左" not in legs or "右" not in legs:
            return -1e9
        L, R = legs["左"]["pts"], legs["右"]["pts"]
        best = -1e9
        pts = []
        for a, b in ((0, 1), (1, 2), (2, 3)):
            for t in (0.0, 0.5, 1.0):
                pts.append(L[a] + (L[b] - L[a]) * t)
        P = np.array(pts)
        for a, b in ((1, 2), (2, 3)):
            pen, _ = core.seg_query(P, np.tile(R[a], (len(P), 1)), np.tile(R[b], (len(P), 1)),
                                    2 * self.r_leg * 0.9, 1.0)
            best = max(best, float(pen.max()))
        return best

    # ---- シミュレーション: 表示フレームの腕を現在マージンでその場で接触回避させる
    def simulate(self, f, side, sign, margin, other_pts=None, use_hand=True, iters=24):
        bi, i = divmod(int(f), BLK)
        blk = self.block("orig", bi)
        a = blk["arms"].get(side)
        if a is None:
            return None
        g, ctx, K = a["g"], blk["ctx"], a["g"]["K"]
        S, E, T = g["S"][i], g["E"][i].copy(), g["T"][i].copy()
        tipv, cenv = g["tipv"][i], g["cenv"][i]
        l1, l2 = float(np.linalg.norm(E - S)), float(np.linalg.norm(T - E))
        u = (T - S) / max(float(np.linalg.norm(T - S)), 1e-9)
        pr = (E - S) - u * float(np.dot(E - S, u))
        ge = np.array([1 / 0.45, 1 / 0.65, 1 / 0.85, 1.0, 1 / 0.75, 1 / 0.5, 1 / 0.25, 0.0, 0.0, 0.0])
        ge = np.minimum(ge, 3.0)
        gt = np.array([0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0])
        ctx.margin = margin
        tol = 0.02
        try:
            def query(Ec, Tc):
                pts = [S + (Ec - S) * k for k in (0.45, 0.65, 0.85)] + [Ec]
                pts += [Ec + (Tc - Ec) * k for k in (0.25, 0.5, 0.75)] + [Tc]
                P = np.array(pts)
                ph = np.array([Tc + cenv, Tc + tipv])
                fa = np.full(len(P), i)
                fh = np.full(2, i)
                pen, push = ctx.cap_query(P, fa, sign, 0.0)
                penh, pushh = ctx.cap_query(ph, fh, sign, K["r_hand"] if use_hand else -1e3)
                if not use_hand:
                    penh = np.full(2, -1e9)
                pen, push = np.concatenate([pen, penh]), np.concatenate([push, pushh])
                if other_pts is not None:      # 反対側の腕を動く障害物として扱う
                    allp = np.concatenate([P, ph])
                    ex = np.concatenate([np.zeros(len(P)), np.full(2, K["r_hand"] if use_hand else 0.0)])
                    for (A0, B0, r0) in other_pts:
                        pp, ps = core.seg_query(allp, np.tile(A0, (len(allp), 1)), np.tile(B0, (len(allp), 1)),
                                                r0 + margin + ex, sign)
                        upd = pp > pen
                        pen = np.where(upd, pp, pen)
                        push[upd] = ps[upd]
                return pen, push
            for it in range(iters * 2):
                pen, push = query(E, T)
                w = np.maximum(pen - tol * 0.5, 0.0) ** 2
                if w.sum() <= 1e-12:
                    break
                ws = max(float(w.sum()), 1e-12)
                dE = (push * (w * ge)[:, None]).sum(axis=0) / ws
                gt_u = np.maximum(gt, ge) if it >= iters else gt   # 収束しない時は腕全体で押し出す
                dT = (push * (w * gt_u)[:, None]).sum(axis=0) / ws
                E2, T2 = core._reproject(S[None], (E + dE * 0.85)[None], (T + dT * 0.85)[None], l1, l2, pr[None])
                E, T = E2[0], T2[0]
            pen, _ = query(E, T)
        finally:
            ctx.margin = 0.0
        d0 = (g["E"][i] - S) / l1
        d1 = (E - S) / l1
        dev = float(np.degrees(np.arccos(np.clip(np.dot(d0, d1), -1, 1))))
        return {"pts": np.stack([S, E, T, T + tipv]), "pen": float(pen.max()), "dev": dev,
                "Rw": a["Rw"][i], "tipv": tipv}

    # ---- 接触スキャン (必要ボーンのみ・512f一括で高速計算)
    def scan_step(self):
        if self.scan_next >= self.scan_total:
            return False
        pmx = self.pmx
        a = self.scan_next * SCAN_BLK
        b = min(self.F, a + SCAN_BLK)
        n = b - a
        allf = np.arange(n)
        for key in self.keys:
            rt = {k: RangeTrack(v, a) for k, v in self.tracks[key].items()}
            ctx = core.Context(pmx, rt, n, self.caps, self.scan_idx, sdfs=self._sdfs)
            ctx.margin = 0.0
            for side, sign in self.sides:
                g = core.arm_geometry(pmx, side, rt, ctx, n)
                if not g:
                    continue
                pen = np.full(n, -1e9)
                for p in (
                    g["S"] + (g["E"] - g["S"]) * 0.5, g["E"],
                    g["E"] + (g["T"] - g["E"]) * 0.5, g["T"],
                    g["T"] + g["cenv"], g["T"] + g["tipv"],
                ):
                    pp, _ = ctx.cap_query(p, allf, sign)
                    pen = np.maximum(pen, pp)
                self.scan[key][side][a:b] = pen
        self.scan_next += 1
        return self.scan_next < self.scan_total

    def contact_frames(self, key, margin):
        m = np.zeros(self.F, dtype=bool)
        for s in self.scan[key].values():
            m |= np.nan_to_num(s, nan=-1e9) + margin > PEN_TOL
        return m

    def variant_frame(self, key, f):
        """OpenGL/複数モデル描画用: 指定バリエーションの指定フレームの WP と arms を返す"""
        fd = self.frame(min(max(int(f), 0), self.F - 1))
        k = key if key in fd["variants"] else "orig"
        v = fd["variants"][k]
        return {"WP": fd["pos"][k], "arms": v["arms"], "legs": v["legs"]}


def load_scene(pmx_path, orig_path, fixed_path=None, margin=0.05, log=print, offset=(0.0, 0.0, 0.0)):
    """PMXと2つのVMDからシーンを作る (全フレーム計算はせず即時に返る)"""
    return Scene(pmx_path, orig_path, fixed_path, margin, log, offset=offset)


def circle_pts(center, axis, r, n=16):
    """軸に垂直な円の頂点列 [n,3]"""
    a = axis / max(np.linalg.norm(axis), 1e-9)
    h = np.array([0.0, 1.0, 0.0]) if abs(a[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(a, h)
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return center[None] + r * (np.cos(th)[:, None] * u[None] + np.sin(th)[:, None] * v[None])


class Viewer(tk.Toplevel):
    def __init__(self, master, scene, margin_var=None, deep_var=None, lead_var=None,
                 on_fix=None, extra_scenes=None, controls=None, use_cpu=False):
        super().__init__(master)
        self.title("MotionTuning — 3D プレビュー (灰=補正前 / 青=補正後 / 緑=シミュレーション / 赤=貫通中)")
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry("%dx%d" % (min(1220, max(820, sw - 60)), min(840, max(540, sh - 90))))
        self.minsize(780, 500)
        self.scene = scene
        self.extra_scenes = list(extra_scenes or [])
        self.controls = controls or {}
        self.use_cpu = tk.BooleanVar(value=bool(use_cpu))
        self._gl_win = None
        self._gl_job = None
        self.yaw, self.pitch, self.zoom = 0.0, 0.15, 1.0
        self.playing = False
        self.extra_bones = set()
        self.margin_var = margin_var if margin_var is not None else tk.DoubleVar(value=0.05)
        self.deep_var = deep_var if deep_var is not None else tk.DoubleVar(value=core.DEEP_PEN_DEFAULT)
        self.lead_var = lead_var if lead_var is not None else tk.IntVar(value=8)
        self.on_fix = on_fix
        self._scan_job = None

        main = tk.Frame(self)
        main.pack(fill="both", expand=True)
        left = tk.Frame(main)
        left.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(left, width=760, height=620, bg="white")
        self.canvas.pack(fill="both", expand=True)

        bar = tk.Frame(left)
        bar.pack(fill="x")
        self.frame_var = tk.IntVar(value=0)
        self.fvar = self.frame_var
        max_f = max([scene.F] + [s.F for s in self.extra_scenes]) - 1
        tk.Button(bar, text="◀", width=2, command=lambda: self.step(-1)).pack(side="left", padx=1)
        tk.Button(bar, text="▶", width=2, command=lambda: self.step(1)).pack(side="left", padx=1)
        self.slider = ttk.Scale(bar, from_=0, to=max(max_f, 1), command=self.on_slide)
        self.slider.pack(side="left", fill="x", expand=True, padx=6)
        self.play_btn = tk.Button(bar, text="再生", command=self.toggle_play, width=6)
        self.play_btn.pack(side="left", padx=4)
        self.render_lbl = tk.Label(bar, text="[GPU描画]", fg="#2b9348", font=("TkDefaultFont", 9, "bold"))
        self.render_lbl.pack(side="left", padx=4)
        tk.Checkbutton(bar, text="CPU描画", variable=self.use_cpu, command=self._on_toggle_cpu).pack(side="left", padx=2)

        # 接触タイムライン (赤=補正前の接触 / 青=補正後の接触)
        self.tl = tk.Canvas(left, height=16, bg="#f4f4f4", highlightthickness=0)
        self.tl.pack(fill="x", padx=6)
        self.tl.bind("<Button-1>", self.on_timeline)

        jump = tk.Frame(left)
        jump.pack(fill="x", padx=6)
        tk.Button(jump, text="◀ 前の接触", command=lambda: self.jump_contact(-1)).pack(side="left", padx=2)
        tk.Button(jump, text="次の接触 ▶", command=lambda: self.jump_contact(1)).pack(side="left", padx=2)
        self.scan_label = tk.Label(jump, text="", fg="#666")
        self.scan_label.pack(side="left", padx=8)

        opts = tk.Frame(left)
        opts.pack(fill="x")
        self.show_orig = tk.BooleanVar(value=True)
        self.show_fixed = tk.BooleanVar(value="fixed" in scene.keys)
        self.show_skel = tk.BooleanVar(value=True)
        self.show_caps = tk.BooleanVar(value=True)
        self.show_axes = tk.BooleanVar(value=True)
        self.show_labels = tk.BooleanVar(value=True)
        self.show_legs = tk.BooleanVar(value=True)
        self.sim_on = tk.BooleanVar(value=False)
        self.follow = tk.BooleanVar(value=True)
        for text, var in (
            ("補正前", self.show_orig), ("補正後", self.show_fixed), ("脚", self.show_legs),
            ("全身骨格", self.show_skel), ("衝突形状", self.show_caps),
            ("向き・ねじれ軸", self.show_axes), ("ボーン名", self.show_labels),
            ("体に追従", self.follow), ("シミュレーション", self.sim_on),
        ):
            tk.Checkbutton(opts, text=text, variable=var, command=self.redraw).pack(side="left", padx=3)

        mbar = tk.Frame(left)
        mbar.pack(fill="x", padx=6, pady=2)
        tk.Label(mbar, text="マージン:").pack(side="left")
        tk.Scale(mbar, variable=self.margin_var, from_=0.0, to=0.35, resolution=0.01,
                 orient="horizontal", length=140, showvalue=True,
                 command=lambda _v: self.redraw()).pack(side="left", padx=2)
        tk.Label(mbar, text="予見(f):").pack(side="left", padx=(8, 0))
        tk.Scale(mbar, variable=self.lead_var, from_=0, to=20, resolution=1,
                 orient="horizontal", length=120, showvalue=True).pack(side="left", padx=2)
        if self.on_fix is not None:
            self.fix_btn = tk.Button(mbar, text="この設定で今すぐ補正して反映", command=self.run_fix_now,
                                     bg="#1f6feb", fg="white")
            self.fix_btn.pack(side="left", padx=8)
        else:
            self.fix_btn = None

        self.info = tk.Label(left, anchor="w", justify="left")
        self.info.pack(fill="x", padx=6, pady=4)

        # ---- 右パネル: スライダー・オプション調整 + 複数ボーン選択
        rcol = tk.Frame(main)
        rcol.pack(side="right", fill="y", padx=6, pady=6)

        if self.controls:
            tune_p = tk.LabelFrame(rcol, text="プレビュー内 調整・オプション (メイン画面と連動)")
            tune_p.pack(fill="x", pady=(0, 6))
            sl_specs = [
                ("平滑化", "smooth", 0.0, 5.0, 0.1),
                ("最大補正角(°)", "max_angle", 15.0, 90.0, 5.0),
                ("動き縮小率", "motion_scale", 0.65, 1.00, 0.01),
                ("深貫通閾値", "deep", 0.1, 2.0, 0.05),
                ("最大速度(°/f)", "max_step", 1.0, 8.0, 0.5),
                ("腕の開き(°)", "arm_stance_deg", -30.0, 30.0, 1.0),
            ]
            for lbl, key, lo, hi, res in sl_specs:
                var = self.controls.get(key)
                if var is None:
                    continue
                rw = tk.Frame(tune_p)
                rw.pack(fill="x", padx=4, pady=1)
                tk.Label(rw, text=lbl, width=12, anchor="w").pack(side="left")
                tk.Scale(rw, variable=var, from_=lo, to=hi, resolution=res,
                         orient="horizontal", length=140, showvalue=True).pack(side="left")
            cb_wrap = tk.Frame(tune_p)
            cb_wrap.pack(fill="x", padx=4, pady=3)
            cb_specs = [
                ("頭を避ける", "fix_head"), ("腕クロス回避", "fix_cross"),
                ("手・指回避", "fix_hand"), ("足IK補正", "fix_feet"),
                ("実メッシュSDF", "use_sdf"), ("捩り分散", "twist_distribute"),
                ("表情自動補正", "fix_morph"),
            ]
            for ci, (lbl, key) in enumerate(cb_specs):
                var = self.controls.get(key)
                if var is not None:
                    tk.Checkbutton(cb_wrap, text=lbl, variable=var).grid(row=ci // 2, column=ci % 2, sticky="w", padx=2)

        side = tk.LabelFrame(rcol, text="ボーン強調表示 (クリックで複数選択)")
        side.pack(fill="both", expand=True)
        qframe = tk.Frame(side)
        qframe.pack(fill="x", padx=4, pady=2)
        for i, gname in enumerate(BONE_GROUPS):
            tk.Button(qframe, text=gname, width=8,
                      command=lambda g=gname: self.toggle_group(g)).grid(row=i // 2, column=i % 2, padx=2, pady=2)
        tk.Button(qframe, text="全解除", width=8, command=self.clear_bones).grid(row=len(BONE_GROUPS) // 2, column=1, padx=2, pady=2)

        self.search_var = tk.StringVar()
        self.search_var.trace_add("write", lambda *_: self.filter_bones())
        tk.Entry(side, textvariable=self.search_var, width=22).pack(padx=4, pady=4)
        self.lb = tk.Listbox(side, selectmode="multiple", width=24, height=16, exportselection=False)
        self.lb.pack(fill="both", expand=True, padx=4, pady=4)
        self.lb.bind("<<ListboxSelect>>", lambda e: self.on_select_bones())
        self.all_names = list(scene.bone_names)
        self.filter_bones()

        self._dragging = False
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        self.canvas.bind("<Button-4>", lambda e: self.zoom_by(1.1))
        self.canvas.bind("<Button-5>", lambda e: self.zoom_by(1 / 1.1))
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.tl.bind("<Configure>", lambda e: self.draw_timeline())
        self.center = np.zeros(3)
        self._gl_img = None
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.start_scan()
        if not self.use_cpu.get():
            self.open_gl(silent=True)
        else:
            self.render_lbl.configure(text="[CPU描画]", fg="#666")
        self.redraw()

    def _on_canvas_configure(self, e):
        if self._gl_win is not None and not self._gl_win.closed:
            self._gl_win.resize(e.width, e.height)
        self.redraw()

    def _on_close(self):
        self._close_gl()
        if hasattr(self, "_scan_stop"):
            self._scan_stop.set()
        self.destroy()

    def _close_gl(self):
        if self._gl_win is not None:
            self._gl_win.close()
            self._gl_win = None
        self._gl_img = None
        if self.winfo_exists():
            self.render_lbl.configure(text="[CPU描画]", fg="#666")

    def _on_toggle_cpu(self):
        if self.use_cpu.get():
            self._close_gl()
            self.redraw()
        else:
            self.open_gl(silent=False)

    def open_gl(self, silent=False):
        """1ウィンドウ統合のオフスクリーン OpenGL GPU レンダラーを初期化する (別ウィンドウは出ない)"""
        if self._gl_win is not None and not self._gl_win.closed:
            return
        try:
            import MotionTuning_gl_Beta_V1_1 as glv
            if not glv.is_available():
                self.use_cpu.set(True)
                self.render_lbl.configure(text="[CPU描画]", fg="#666")
                if not silent:
                    messagebox.showinfo("GPU 描画",
                                        "pyglet が未導入のため CPU 描画で表示しています。\n"
                                        "build_exe_v6.bat で再ビルドすると GPU 描画が有効になります。")
                return
            w = max(self.canvas.winfo_width(), 760)
            h = max(self.canvas.winfo_height(), 600)
            self._gl_win = glv.create_gl_renderer(width=w, height=h)
            self.use_cpu.set(False)
            self.render_lbl.configure(text="[GPU描画]", fg="#2b9348")
            self.redraw()
        except Exception as e:  # noqa: BLE001
            self._close_gl()
            self.use_cpu.set(True)
            if not silent:
                messagebox.showwarning("GPU 描画", "GPU 描画の初期化に失敗したため CPU 描画へ切り替えます:\n%s" % e)
            self.redraw()

    # ---- バックグラウンド接触スキャン (UIをブロックせず再生中は一時停止)
    def start_scan(self):
        if hasattr(self, "_scan_stop"):
            self._scan_stop.set()
        if self._scan_job is not None:
            try:
                self.after_cancel(self._scan_job)
            except Exception:
                pass
        sc = self.scene
        self._scan_stop = threading.Event()
        stop_ev = self._scan_stop

        def worker():
            while not stop_ev.is_set():
                if self.playing or self._dragging:
                    time.sleep(0.05)
                    continue
                if not sc.scan_step():
                    break
                time.sleep(0.02)

        threading.Thread(target=worker, daemon=True).start()
        self._scan_job = self.after(100, self.scan_tick)

    def scan_tick(self):
        self._scan_job = None
        if not self.winfo_exists():
            if hasattr(self, "_scan_stop"):
                self._scan_stop.set()
            return
        sc = self.scene
        done = sc.scan_next >= sc.scan_total
        self.scan_label.configure(
            text="接触スキャン完了" if done else "接触スキャン %d%%" % (100 * sc.scan_next // max(sc.scan_total, 1))
        )
        self.draw_timeline()
        if not done:
            self._scan_job = self.after(120, self.scan_tick)

    def draw_timeline(self):
        tl = self.tl
        tl.delete("all")
        w = max(tl.winfo_width(), 50)
        F = self.scene.F
        margin = float(self.margin_var.get())
        for key, col, y0 in (("orig", "#e03131", 0), ("fixed", "#1f6feb", 8)):
            if key not in self.scene.keys:
                continue
            m = self.scene.contact_frames(key, margin)
            px = np.zeros(w, dtype=bool)
            px[np.minimum((np.where(m)[0] * w // F), w - 1)] = True
            for x in np.where(px)[0]:
                tl.create_line(x, y0, x, y0 + 7, fill=col)
        x = int(self.frame_var.get() * w / max(F, 1))
        tl.create_line(x, 0, x, 16, fill="#222", width=2)

    def on_timeline(self, e):
        w = max(self.tl.winfo_width(), 50)
        self.set_frame(int(e.x * self.scene.F / w))

    def jump_contact(self, d):
        key = "fixed" if ("fixed" in self.scene.keys and self.show_fixed.get() and not self.show_orig.get()) else "orig"
        m = self.scene.contact_frames(key, float(self.margin_var.get()))
        f = self.frame_var.get()
        rng = range(f + 1, self.scene.F) if d > 0 else range(f - 1, -1, -1)
        for k in rng:
            if m[k]:
                self.set_frame(k)
                return
        self.scan_label.configure(text="これ以上接触フレームはありません(スキャン未完了の可能性あり)")

    def set_frame(self, f):
        f = int(np.clip(f, 0, self.scene.F - 1))
        self.slider.set(f)
        self.frame_var.set(f)
        self.redraw()

    def step(self, d):
        self.set_frame(self.frame_var.get() + d)

    def filter_bones(self):
        q = self.search_var.get().strip().lower()
        self.lb.delete(0, "end")
        self.shown_names = [n for n in self.all_names if q in n.lower()]
        for i, n in enumerate(self.shown_names):
            self.lb.insert("end", n)
            if n in self.extra_bones:
                self.lb.selection_set(i)

    def on_select_bones(self):
        sel = {self.shown_names[i] for i in self.lb.curselection()}
        for n in self.shown_names:
            if n in sel:
                self.extra_bones.add(n)
            else:
                self.extra_bones.discard(n)
        self.redraw()

    def toggle_group(self, gname):
        kws = BONE_GROUPS[gname]
        matched = {n for n in self.all_names if any(k in n for k in kws)}
        if matched and matched.issubset(self.extra_bones):
            self.extra_bones -= matched
        else:
            self.extra_bones |= matched
        self.filter_bones()
        self.redraw()

    def clear_bones(self):
        self.extra_bones.clear()
        self.lb.selection_clear(0, "end")
        self.redraw()

    # ---- 操作
    def on_press(self, e):
        self._last = (e.x, e.y)
        self._dragging = True

    def on_release(self, _e):
        self._dragging = False
        self.redraw()

    def on_drag(self, e):
        dx, dy = e.x - self._last[0], e.y - self._last[1]
        self._last = (e.x, e.y)
        self.yaw += dx * 0.01
        self.pitch = float(np.clip(self.pitch + dy * 0.01, -1.5, 1.5))
        self.redraw()

    def on_wheel(self, e):
        self.zoom_by(1.1 if e.delta > 0 else 1 / 1.1)

    def zoom_by(self, k):
        self.zoom = float(np.clip(self.zoom * k, 0.2, 8.0))
        self.redraw()

    def on_slide(self, v):
        self.frame_var.set(int(float(v)))
        self.redraw()

    def toggle_play(self):
        self.playing = not self.playing
        self.play_btn.configure(text="停止" if self.playing else "再生")
        if self.playing:
            self.tick()
        else:
            self.redraw()

    def tick(self):
        if not self.playing:
            return
        f = (self.frame_var.get() + 1) % self.scene.F
        self.slider.set(f)
        self.after(33, self.tick)

    # ---- 描画 (カメラ行列をフレーム単位でキャッシュし一括投影で高速化)
    def _begin_cam(self):
        cy, sy = np.cos(self.yaw), np.sin(self.yaw)
        cp, sp = np.cos(self.pitch), np.sin(self.pitch)
        w = max(self.canvas.winfo_width(), 100)
        h = max(self.canvas.winfo_height(), 100)
        sc = min(w, h) / 22.0 * self.zoom
        self._cam = (cy, sy, cp, sp, w * 0.5, h * 0.5, sc)

    def project(self, P):
        """ワールド座標 [...,3] -> 画面座標 [...,2]"""
        cy, sy, cp, sp, hw, hh, sc = self._cam
        Q = np.asarray(P) - self.center
        x = Q[..., 0] * cy + Q[..., 2] * sy
        z = -Q[..., 0] * sy + Q[..., 2] * cy
        y2 = Q[..., 1] * cp - z * sp
        return np.stack([hw + x * sc, hh - y2 * sc], axis=-1)

    def line(self, pts3, color, width=2):
        p = self.project(pts3)
        self.canvas.create_line(*p.reshape(-1).tolist(), fill=color, width=width)

    def dot(self, P, color, r=3):
        q = self.project(P)
        self.canvas.create_oval(q[0] - r, q[1] - r, q[0] + r, q[1] + r, fill=color, outline=color)

    def draw_triad(self, origin, R, scale=0.8):
        """ローカル回転行列 R[3,3] の3軸(赤=X, 緑=Y, 青=Z)を描画してねじれ・向きを可視化"""
        for col, vec in (("#e03131", R[:, 0]), ("#2b8a3e", R[:, 1]), ("#1971c2", R[:, 2])):
            self.line(np.stack([origin, origin + vec * scale]), col, 2)

    def draw_hand_plate(self, T, tipv, Rw, color):
        """手のひらプレート(手の幅と向き)を描画"""
        width_dir = Rw[:, 2] * 0.35
        p0, p1 = T - width_dir, T + width_dir
        p2 = T + tipv + width_dir * 0.7
        p3 = T + tipv - width_dir * 0.7
        self.line(np.stack([p0, p1, p2, p3, p0]), color, 2)
        palm_c = T + tipv * 0.5
        self.line(np.stack([palm_c, palm_c + Rw[:, 1] * 0.6]), "#2b8a3e", 2)

    def draw_arm(self, a, col, width, axes):
        pts = a["pts"]
        p2 = self.project(pts)
        self.canvas.create_line(*p2.reshape(-1).tolist(), fill=col, width=width)
        for q in p2:
            self.canvas.create_oval(q[0] - 3, q[1] - 3, q[0] + 3, q[1] + 3, fill=col, outline=col)
        if axes and "Ra" in a:
            self.draw_triad((pts[0] + pts[1]) * 0.5, a["Ra"], 0.75)
            self.draw_triad((pts[1] + pts[2]) * 0.5, a["Rf"], 0.65)
        self.draw_hand_plate(pts[2], a["tipv"], a["Rw"], col)

    def draw_leg(self, L, col, width, axes):
        pts = L["pts"]
        p2 = self.project(pts)
        self.canvas.create_line(*p2.reshape(-1).tolist(), fill=col, width=width)
        for q in p2:
            self.canvas.create_oval(q[0] - 3, q[1] - 3, q[0] + 3, q[1] + 3, fill=col, outline=col)
        if axes:
            self.draw_triad(pts[2], L["R"], 0.6)

    def redraw(self):
        c = self.canvas
        c.delete("all")
        sc = self.scene
        f = min(self.frame_var.get(), sc.F - 1)
        margin = float(self.margin_var.get())
        deep = float(self.deep_var.get())
        fd = sc.frame(f)
        pos_key = "fixed" if ("fixed" in fd["pos"] and self.show_fixed.get()) else "orig"
        pos = fd["pos"][pos_key]
        if self.follow.get() and sc.center_bone is not None:
            self.center = pos[sc.center_bone].copy()
        elif not self.follow.get() and not np.any(self.center):
            self.center = pos[sc.center_bone].copy() if sc.center_bone is not None else np.zeros(3)

        # ---- 1ウィンドウ統合 GPU (OpenGL オフスクリーン) 描画パス
        if self._gl_win is not None and not self._gl_win.closed and not self.use_cpu.get():
            try:
                w = max(c.winfo_width(), 320)
                h = max(c.winfo_height(), 240)
                self._gl_win.resize(w, h)
                ppm = self._gl_win.render_ppm(self, f, fd, margin)
                if ppm:
                    self._gl_img = tk.PhotoImage(data=ppm)
                    c.create_image(0, 0, anchor="nw", image=self._gl_img)
                    msgs = []
                    for key, show in (("orig", self.show_orig.get()), ("fixed", self.show_fixed.get())):
                        v = fd["variants"].get(key)
                        if not v or not show:
                            continue
                        lbl = "補正前" if key == "orig" else "補正後"
                        for side, a in v["arms"].items():
                            pen = a["pen"] + margin
                            tag = " ← 深い貫通(必ず補正)" if pen >= deep else (" ← めり込み" if pen > PEN_TOL else "")
                            msgs.append("%s %s腕: 貫通 %.3f%s" % (lbl, side, max(pen, 0.0), tag))
                    self.info.configure(text="フレーム %d / %d [GPU描画]\n" % (f, sc.F - 1) + "\n".join(msgs))
                    self.draw_timeline_cursor(f)
                    return
            except Exception:  # noqa: BLE001
                self._close_gl()
                self.use_cpu.set(True)

        self._begin_cam()
        fast = self.playing or self._dragging
        pos2 = self.project(pos)   # 全ボーンを1回のnumpy演算で一括投影

        # 1) 全身スケルトン(薄いグレー) + 体幹(濃いグレー)
        if self.show_skel.get():
            if not fast and len(sc.edge_p):
                p0 = pos2[sc.edge_p]
                p1 = pos2[sc.edge_c]
                for (x0, y0), (x1, y1) in zip(p0.tolist(), p1.tolist()):
                    c.create_line(x0, y0, x1, y1, fill="#d8d8d8", width=1)
            for _, chain in BODY_CHAINS:
                idxs = [sc.pmx.idx(n) for n in chain if sc.pmx.idx(n) is not None]
                if len(idxs) >= 2:
                    c.create_line(*pos2[idxs].reshape(-1).tolist(), fill="#555555", width=2)

        # 2) 衝突形状 (再生・ドラッグ中は円分割数を下げて軽量化)
        if self.show_caps.get():
            nseg = 10 if fast else 16
            step_k = 5 if fast else 4
            for name, a, b, r in fd["caps"]:
                ax = b - a if np.linalg.norm(b - a) > 1e-6 else np.array([0.0, 1.0, 0.0])
                ca = self.project(circle_pts(a, ax, r + margin, nseg))
                cb = self.project(circle_pts(b, ax, r + margin, nseg))
                col = "#e6a23c" if name == "head" else "#9ccc9c"
                c.create_line(*np.vstack([ca, ca[:1]]).reshape(-1).tolist(), fill=col, width=1)
                c.create_line(*np.vstack([cb, cb[:1]]).reshape(-1).tolist(), fill=col, width=1)
                for k in range(0, nseg, step_k):
                    c.create_line(ca[k, 0], ca[k, 1], cb[k, 0], cb[k, 1], fill=col, width=1)

        # 3) ユーザーが選択した複数ボーンの強調表示
        for nm in sorted(self.extra_bones):
            i = sc.name_to_i.get(nm)
            if i is None:
                continue
            p = sc.pmx.bones[i]["parent"]
            if p >= 0:
                c.create_line(pos2[p, 0], pos2[p, 1], pos2[i, 0], pos2[i, 1], fill="#8e44ad", width=2)
            pt = pos2[i]
            c.create_oval(pt[0] - 3, pt[1] - 3, pt[0] + 3, pt[1] + 3, fill="#8e44ad", outline="#8e44ad")
            if self.show_labels.get() and len(self.extra_bones) <= 30:
                c.create_text(pt[0] + 6, pt[1] - 6, text=nm, anchor="w", fill="#5b2c6f", font=("TkDefaultFont", 8))

        # 4) 補正前・補正後の両腕・両脚
        msgs = []
        only_one = not (self.show_orig.get() and self.show_fixed.get())
        for key, show, base in (("orig", self.show_orig.get(), "#888888"), ("fixed", self.show_fixed.get(), "#1f6feb")):
            v = fd["variants"].get(key)
            if not v or not show:
                continue
            label = "補正前" if key == "orig" else "補正後"
            for side, a in v["arms"].items():
                pen = a["pen"] + margin
                col = "#e03131" if pen > PEN_TOL else base
                self.draw_arm(a, col, 4 if key == "fixed" else 3, self.show_axes.get() and (key == "fixed" or not self.show_fixed.get()))
                tag = " ← 深い貫通(必ず補正)" if pen >= deep else (" ← めり込み" if pen > PEN_TOL else "")
                msgs.append("%s %s腕: 貫通 %.3f%s" % (label, side, max(pen, 0.0), tag))
            if self.show_legs.get():
                fc_pen = sc.foot_contact(v["legs"])
                lcol = "#e03131" if fc_pen > 0 else base
                for side, L in v["legs"].items():
                    self.draw_leg(L, lcol, 4 if key == "fixed" else 3, self.show_axes.get() and (key == "fixed" or not self.show_fixed.get()))
                if v["legs"]:
                    msgs.append("%s 脚: %s" % (label, "足同士が接触 %.2f" % fc_pen if fc_pen > 0 else "接触なし"))

        # 5) シミュレーション (現在マージンでその場で接触回避した腕=緑)
        if self.sim_on.get():
            orig_arms = fd["variants"]["orig"]["arms"]
            for side, sign in sc.sides:
                if side not in orig_arms:
                    continue
                other = None
                os_ = "右" if side == "左" else "左"
                if os_ in orig_arms and os_ in sc.arm_K:
                    Ko, op = sc.arm_K[os_], orig_arms[os_]["pts"]
                    other = [(op[0], op[1], Ko["r_up"]), (op[1], op[2], Ko["r_fore"]), (op[2], op[3], Ko["r_hand"])]
                r = sc.simulate(f, side, sign, margin, other)
                if r is None:
                    continue
                a = dict(r)
                a["Rw"] = r["Rw"]
                self.draw_arm(a, "#2b9348", 5, False)
                msgs.append("シミュレーション %s腕: 貫通 %.3f / 元からの変位 %.1f°" % (side, max(r["pen"], 0.0), r["dev"]))

        # 6) 複数モデル対応: 2体目以降のモデルを同じ3D空間へ同時描画
        palette = ("#d6336c", "#2b8a3e", "#e67700", "#6741d9")
        for ei, esc in enumerate(self.extra_scenes):
            ff = min(f, esc.F - 1)
            off = np.asarray(getattr(esc, "offset", (0.0, 0.0, 0.0)), dtype=float)
            vkey = "fixed" if (self.show_fixed.get() and "fixed" in esc.keys) else "orig"
            efr = esc.variant_frame(vkey, ff)
            ewp = efr["WP"] + off[None]
            epos2 = self.project(ewp)
            col = palette[ei % len(palette)]
            if self.show_skel.get() and len(esc.edge_p):
                for p, ch in zip(esc.edge_p, esc.edge_c):
                    c.create_line(epos2[p, 0], epos2[p, 1], epos2[ch, 0], epos2[ch, 1], fill="#ccc", width=1)
            for side, a in efr["arms"].items():
                pts2 = self.project(np.array([p + off for p in a["pts"]]))
                for k in range(len(pts2) - 1):
                    c.create_line(pts2[k, 0], pts2[k, 1], pts2[k + 1, 0], pts2[k + 1, 1], fill=col, width=3)
            msgs.append("モデル%d (%s): 表示中" % (ei + 2, "補正後" if vkey == "fixed" else "補正前"))

        self.info.configure(text="フレーム %d / %d\n" % (f, sc.F - 1) + "\n".join(msgs))
        self.draw_timeline_cursor(f)

    def draw_timeline_cursor(self, f):
        w = max(self.tl.winfo_width(), 50)
        self.tl.delete("cursor")
        x = int(f * w / max(self.scene.F, 1))
        self.tl.create_line(x, 0, x, 16, fill="#222", width=2, tags="cursor")

    def run_fix_now(self):
        if self.on_fix is None:
            return
        if self.fix_btn:
            self.fix_btn.configure(state="disabled", text="補正中...")
        self.on_fix(self)

    def reload_scene(self, new_scene, extra_scenes=None):
        self.scene = new_scene
        if extra_scenes is not None:
            self.extra_scenes = list(extra_scenes)
        self.show_fixed.set("fixed" in new_scene.keys)
        self.center = np.zeros(3)
        if self._gl_win is not None:
            self._gl_win.invalidate()
        if self.fix_btn:
            self.fix_btn.configure(state="normal", text="この設定で今すぐ補正して反映")
        self.start_scan()
        self.redraw()


def open_viewer(master, pmx_path, orig_path, fixed_path=None, margin=0.05,
                margin_var=None, deep_var=None, lead_var=None, on_fix=None,
                extra_models=None, controls=None, offset=(0.0, 0.0, 0.0), use_cpu=False):
    scene = load_scene(pmx_path, orig_path, fixed_path, margin, offset=offset)
    escenes = []
    for em in (extra_models or []):
        escenes.append(load_scene(
            em["pmx"], em["vmd"], em.get("fixed"), margin,
            offset=em.get("offset", (0.0, 0.0, 0.0)),
        ))
    return Viewer(master, scene, margin_var=margin_var, deep_var=deep_var,
                  lead_var=lead_var, on_fix=on_fix, extra_scenes=escenes, controls=controls,
                  use_cpu=use_cpu)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    root = tk.Tk()
    root.withdraw()
    v = open_viewer(root, sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    v.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()
