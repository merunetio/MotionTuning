# -*- coding: utf-8 -*-
"""MotionTuning コア補正エンジン (v6.0)

PMX(適用先モデル)とVMDのみを入力とし、作成元モデルは一切使わずに
実メッシュ3D SDF・時空間軌道最適化(CHOMP型)・迂回ルート自動選択・肩協調回避により
腕・ひじ・手首・足のめり込みを自然かつ高精度に補正して新しいVMDを書き出す。
"""
import argparse
import bisect
import math
import hashlib
import json
import os
import re
import struct
import sys

import numpy as np
from scipy.linalg import solve_banded
from scipy.ndimage import (
    binary_dilation,
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter1d,
)
from scipy.spatial.transform import Rotation

EPS = 1e-9
DEEP_PEN_DEFAULT = 0.6        # これ以上の貫通は必ず weight=1.0 (MMD単位)
SHALLOW_MAX_WEIGHT = 0.4      # 浅い貫通で跳ねが大きい区間の上限
BOUNCE_LIMIT_DEG = 15.0       # 「跳ねが大きい」とみなすフレーム間変化
CORR_LIMIT_DEG = 40.0         # 「跳ねが大きい」とみなす最大補正角
LOCK_RELEASE_DEG = 6.0        # 手首のみ回転区間のロック解除角
LINEAR_INTERP = bytes([20, 20, 107, 107] * 4) * 4
SMOOTH_INTERP = bytes([38, 0, 89, 127] * 4) * 4


# ---------------------------------------------------------------- クォータニオン
def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def qconj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def qnorm(q):
    n = np.linalg.norm(q)
    return q / n if n > EPS else np.array([0.0, 0.0, 0.0, 1.0])


def qangle(a, b):
    """2つのクォータニオン間の角度[rad]"""
    d = abs(float(np.dot(a, b)))
    return 2.0 * np.arccos(min(1.0, d))


def q2m_batch(q):
    """[N,4](x,y,z,w) -> [N,3,3]"""
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), EPS)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    m = np.empty((len(q), 3, 3))
    m[:, 0, 0] = 1 - 2 * (y * y + z * z)
    m[:, 0, 1] = 2 * (x * y - z * w)
    m[:, 0, 2] = 2 * (x * z + y * w)
    m[:, 1, 0] = 2 * (x * y + z * w)
    m[:, 1, 1] = 1 - 2 * (x * x + z * z)
    m[:, 1, 2] = 2 * (y * z - x * w)
    m[:, 2, 0] = 2 * (x * z - y * w)
    m[:, 2, 1] = 2 * (y * z + x * w)
    m[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def q2m(q):
    return q2m_batch(np.asarray(q, dtype=float)[None])[0]


def m2q(m):
    return Rotation.from_matrix(m).as_quat()


def q_to_rotvec(q):
    q = np.asarray(q, dtype=float)
    if q[3] < 0:
        q = -q
    v = q[:3]
    s = np.linalg.norm(v)
    if s < EPS:
        return np.zeros(3)
    return v / s * 2.0 * np.arctan2(s, q[3])


def rotvec_to_q(r):
    a = np.linalg.norm(r)
    if a < EPS:
        return np.array([0.0, 0.0, 0.0, 1.0])
    ax = r / a
    return np.concatenate([ax * np.sin(a / 2), [np.cos(a / 2)]])


def rot_between(a, b):
    """単位ベクトル a を b へ回す最小回転行列"""
    a = a / max(np.linalg.norm(a), EPS)
    b = b / max(np.linalg.norm(b), EPS)
    c = float(np.dot(a, b))
    if c > 1 - 1e-12:
        return np.eye(3)
    if c < -1 + 1e-9:
        ax = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(ax) < 1e-3:
            ax = np.cross(a, [0.0, 1.0, 0.0])
        ax /= np.linalg.norm(ax)
        return q2m(np.concatenate([ax, [0.0]]))
    ax = np.cross(a, b)
    s = np.linalg.norm(ax)
    return Rotation.from_rotvec(ax / s * np.arctan2(s, c)).as_matrix()


def swing_twist_decompose(q, axis):
    """q = swing * twist (twist は axis まわり)。(swing, twist) を返す"""
    q = np.asarray(q, dtype=float)
    p = axis * float(np.dot(q[:3], axis))
    tw = np.array([p[0], p[1], p[2], q[3]])
    if np.linalg.norm(tw) < 1e-6:
        tw = np.array([0.0, 0.0, 0.0, 1.0])
    tw = qnorm(tw)
    return qnorm(qmul(q, qconj(tw))), tw


def qslerp_batch(a, b, t):
    """[N,4] 同士の球面線形補間 (t: [N])"""
    d = np.sum(a * b, axis=1)
    b = np.where((d < 0)[:, None], -b, b)
    d = np.abs(d)
    t = t[:, None]
    th = np.arccos(np.clip(d, -1, 1))[:, None]
    s = np.sin(th)
    use_lin = s < 1e-5
    w0 = np.where(use_lin, 1 - t, np.sin((1 - t) * th) / np.where(use_lin, 1, s))
    w1 = np.where(use_lin, t, np.sin(t * th) / np.where(use_lin, 1, s))
    r = a * w0 + b * w1
    return r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), EPS)


def bezier_batch(x1, y1, x2, y2, x):
    """MMD補間カーブ(0..127)。x:[N] -> y:[N]"""
    if x1 == y1 and x2 == y2:
        return x
    p1x, p1y, p2x, p2y = x1 / 127.0, y1 / 127.0, x2 / 127.0, y2 / 127.0
    lo = np.zeros_like(x)
    hi = np.ones_like(x)
    t = x.copy()
    for _ in range(16):
        t = (lo + hi) / 2
        bx = 3 * (1 - t) ** 2 * t * p1x + 3 * (1 - t) * t * t * p2x + t ** 3
        big = bx > x
        hi = np.where(big, t, hi)
        lo = np.where(big, lo, t)
    return 3 * (1 - t) ** 2 * t * p1y + 3 * (1 - t) * t * t * p2y + t ** 3


# ---------------------------------------------------------------- 動きの滑らかさ制御 (v5.1)
def _slew_oneway(arr, max_step_rad, reverse=False):
    """一方向パスで |diff| <= max_step_rad に抑えた列を返す (入力は変更しない)

    高速化: フレームごとの np.linalg.norm (3要素) は呼び出しオーバーヘッドが大きく
    プロファイルで最大のボトルネックだったため、純Python float 演算で処理する。
    """
    a = np.asarray(arr, dtype=float)
    if len(a) < 2:
        return a.copy()
    lst = a.tolist()
    lim = float(max_step_rad)
    lim2 = lim * lim
    sqrt = math.sqrt
    rng = range(len(lst) - 2, -1, -1) if reverse else range(1, len(lst))
    for f in rng:
        g = f + 1 if reverse else f - 1   # 既に確定した隣接フレーム
        rx, ry, rz = lst[g]
        x, y, z = lst[f]
        dx, dy, dz = x - rx, y - ry, z - rz
        n2 = dx * dx + dy * dy + dz * dz
        if n2 > lim2:
            s = lim / sqrt(n2)
            lst[f] = [rx + dx * s, ry + dy * s, rz + dz * s]
    return np.array(lst, dtype=float)


def slew_limit_symmetric(arr, max_step_rad):
    """速度(1フレーム変化量)制限を前後対称に適用する。

    旧実装は前方パス→後方パスを直列に掛けていたため、前方パスで既に制限を満たして
    しまい後方パスが無力化し、補正が接触開始後にだけ遅れて立ち上がる
    『片側ランプ』になっていた。これが反射・反発のように見える急な動きの主因。
    前方向制限と後方向制限をそれぞれ元列へ独立に適用し平均すると、制限値は保った
    まま (Lipschitz列同士の平均は同じ制限値を満たす) 立ち上がり/立ち下がりが
    接触の前後へ対称に広がる。
    """
    if max_step_rad is None or max_step_rad <= 0 or len(arr) < 2:
        return np.array(arr, dtype=float, copy=True)
    fwd = _slew_oneway(arr, max_step_rad, reverse=False)
    bwd = _slew_oneway(arr, max_step_rad, reverse=True)
    return (fwd + bwd) * 0.5


def limit_acceleration(arr, max_accel_rad, iters=120):
    """加速度(2階差分=ジャークの元)を max_accel_rad 以下へ反復投影で抑える。

    中心点の移動でその点の加速度は -2*移動量 だけ変化する性質を使い、
    超過分を中心点へ少しずつ戻す (Jacobi型)。境界は対象外。
    """
    out = np.array(arr, dtype=float, copy=True)
    if max_accel_rad is None or max_accel_rad <= 0 or len(out) < 3:
        return out
    for _ in range(iters):
        acc = out[2:] - 2.0 * out[1:-1] + out[:-2]
        n = np.linalg.norm(acc, axis=1)
        over = n > max_accel_rad
        if not over.any():
            break
        scale = np.where(over, (1.0 - max_accel_rad / np.maximum(n, 1e-12)) * 0.35, 0.0)
        out[1:-1] += acc * scale[:, None]
    return out


def _dyn_within(arr, max_step_rad, max_accel_rad):
    """速度・加速度が既に上限内かをベクトル演算で判定する (早期終了用)"""
    if len(arr) >= 2 and max_step_rad:
        d1 = np.diff(arr, axis=0)
        if float(np.sqrt(np.einsum("ij,ij->i", d1, d1)).max()) > max_step_rad * 1.000001:
            return False
    if len(arr) >= 3 and max_accel_rad:
        d2 = arr[2:] - 2.0 * arr[1:-1] + arr[:-2]
        if float(np.sqrt(np.einsum("ij,ij->i", d2, d2)).max()) > max_accel_rad * 1.000001:
            return False
    return True


def limit_dynamics(arr, max_step_rad, max_accel_rad):
    """速度制限(対称) + 加速度制限を交互に適用し、急な反射的動きを防ぐ"""
    out = np.array(arr, dtype=float, copy=True)
    if len(out) < 2:
        return out
    # 既に上限内なら高コストな反復パスを丸ごと省略する (呼び出しの大半が該当)
    if _dyn_within(out, max_step_rad, max_accel_rad):
        return out
    for _ in range(3):
        out = slew_limit_symmetric(out, max_step_rad)
        out = limit_acceleration(out, max_accel_rad, iters=60)
        if _dyn_within(out, max_step_rad, max_accel_rad):
            return out
    return slew_limit_symmetric(out, max_step_rad)


def blend_smooth(arr, s0, s1, sigma):
    """区間 [s0,s1) だけを全列ガウス平滑へ滑らかにブレンドする。

    旧実装の『区間を切り取って平滑化し貼り戻す』方法は、区間境界で平滑前後の
    不一致が段差になり急な動きを生んでいた。重み窓自体を平滑化して境界を
    連続にすることで段差をなくす。
    """
    out = np.array(arr, dtype=float, copy=True)
    F = len(out)
    if F == 0 or sigma <= 0 or s1 <= s0:
        return out
    s0, s1 = max(0, s0), min(F, s1)
    sm = gaussian_filter1d(out, sigma, axis=0, mode="nearest")
    w = np.zeros(F)
    w[s0:s1] = 1.0
    w = np.clip(gaussian_filter1d(w, sigma, axis=0, mode="constant"), 0.0, 1.0)
    return out * (1.0 - w[:, None]) + sm * w[:, None]


def smooth_quat_series(q, sigma):
    """クォータニオン列の符号を揃えてガウス平滑化する (モーションキャプチャーのノイズ除去用)"""
    out = np.array(q, dtype=float, copy=True)
    if sigma <= 0 or len(out) < 3:
        return out
    for f in range(1, len(out)):
        if float(np.dot(out[f], out[f - 1])) < 0:
            out[f] *= -1
    sm = gaussian_filter1d(out, sigma, axis=0, mode="nearest")
    sm /= np.maximum(np.linalg.norm(sm, axis=1, keepdims=True), EPS)
    neg = np.sum(sm * q, axis=1) < 0
    sm[neg] *= -1
    return sm


# ---------------------------------------------------------------- VMD
VMD_HEADER = b"Vocaloid Motion Data 0002"


class Key:
    __slots__ = ("name_raw", "frame", "pos", "quat", "interp", "raw", "dirty")

    def __init__(self, raw):
        self.raw = raw
        self.name_raw = raw[:15]
        self.frame = struct.unpack_from("<I", raw, 15)[0]
        self.pos = np.array(struct.unpack_from("<3f", raw, 19), dtype=float)
        self.quat = np.array(struct.unpack_from("<4f", raw, 31), dtype=float)
        self.interp = raw[47:111]
        self.dirty = False

    def to_bytes(self):
        if not self.dirty:
            return self.raw
        return (self.name_raw + struct.pack("<I3f4f", self.frame, *self.pos, *self.quat)
                + self.interp)


class Track:
    def __init__(self, name):
        self.name = name
        self.keys = {}

    def frames(self):
        return sorted(self.keys)

    def sample(self, F):
        """全フレーム [0,F) の位置[F,3]・回転[F,4]をBezier補間で取得"""
        fr = self.frames()
        pos = np.zeros((F, 3))
        quat = np.tile([0.0, 0.0, 0.0, 1.0], (F, 1))
        if not fr:
            return pos, quat
        k0, kl = self.keys[fr[0]], self.keys[fr[-1]]
        pos[:fr[0]] = k0.pos
        quat[:fr[0]] = k0.quat
        pos[fr[-1]:] = kl.pos
        quat[fr[-1]:] = kl.quat
        for a, b in zip(fr[:-1], fr[1:]):
            ka, kb = self.keys[a], self.keys[b]
            x = (np.arange(a, b) - a) / float(b - a)
            ib = kb.interp
            tr = bezier_batch(ib[3], ib[7], ib[11], ib[15], x)
            tpx = bezier_batch(ib[0], ib[4], ib[8], ib[12], x)
            tpy = bezier_batch(ib[1], ib[5], ib[9], ib[13], x)
            tpz = bezier_batch(ib[2], ib[6], ib[10], ib[14], x)
            qa = np.tile(ka.quat, (len(x), 1))
            qb = np.tile(kb.quat, (len(x), 1))
            quat[a:b] = qslerp_batch(qa, qb, tr)
            dp = kb.pos - ka.pos
            pos[a:b, 0] = ka.pos[0] + dp[0] * tpx
            pos[a:b, 1] = ka.pos[1] + dp[1] * tpy
            pos[a:b, 2] = ka.pos[2] + dp[2] * tpz
        n = min(F, fr[-1] + 1)
        quat[n - 1] = self.keys[fr[-1]].quat if fr[-1] < F else quat[n - 1]
        return pos, quat

    def sample_range(self, a, b):
        """フレーム [a,b) だけを補間して返す (長尺VMDでも該当区間のキーしか見ないので高速)"""
        n = b - a
        pos = np.zeros((n, 3))
        quat = np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))
        fr = getattr(self, "_fr_np", None)
        if fr is None or len(fr) != len(self.keys):
            fr = np.array(sorted(self.keys), dtype=np.int64)
            self._fr_np = fr
        if len(fr) == 0:
            return pos, quat
        x_all = np.arange(a, b)
        # 各フレームが属するキー区間 [fr[j], fr[j+1])
        j = np.searchsorted(fr, x_all, side="right") - 1
        before = j < 0
        if before.any():
            k0 = self.keys[int(fr[0])]
            pos[before], quat[before] = k0.pos, k0.quat
        last = j >= len(fr) - 1
        if last.any():
            kl = self.keys[int(fr[-1])]
            pos[last], quat[last] = kl.pos, kl.quat
        mid = ~before & ~last
        if mid.any():
            for jj in np.unique(j[mid]):
                sel = np.where(mid & (j == jj))[0]
                fa, fb = int(fr[jj]), int(fr[jj + 1])
                ka, kb = self.keys[fa], self.keys[fb]
                x = (x_all[sel] - fa) / float(fb - fa)
                ib = kb.interp
                tr = bezier_batch(ib[3], ib[7], ib[11], ib[15], x)
                tpx = bezier_batch(ib[0], ib[4], ib[8], ib[12], x)
                tpy = bezier_batch(ib[1], ib[5], ib[9], ib[13], x)
                tpz = bezier_batch(ib[2], ib[6], ib[10], ib[14], x)
                qa = np.tile(ka.quat, (len(x), 1))
                qb = np.tile(kb.quat, (len(x), 1))
                quat[sel] = qslerp_batch(qa, qb, tr)
                dp = kb.pos - ka.pos
                pos[sel, 0] = ka.pos[0] + dp[0] * tpx
                pos[sel, 1] = ka.pos[1] + dp[1] * tpy
                pos[sel, 2] = ka.pos[2] + dp[2] * tpz
        return pos, quat


def encode_vmd_name(name):
    """VMD のボーン名/モーフ名(CP932・15バイト固定)へ安全にエンコードする"""
    buf = b""
    for ch in str(name):
        c = ch.encode("cp932", "replace")
        if len(buf) + len(c) > 15:
            break
        buf += c
    return buf.ljust(15, b"\x00")


def parse_morph_tail(tail):
    """VMD 末尾バイト列から先頭の表情(モーフ)トラックと後続生バイト列を分離する"""
    if len(tail) < 4:
        return [], tail
    n = struct.unpack_from("<I", tail, 0)[0]
    end = 4 + n * 23
    if end > len(tail):
        raise ValueError("VMD表情トラックのサイズが不正です (count=%d, tail=%d)" % (n, len(tail)))
    recs = []
    off = 4
    for _ in range(n):
        raw_name = tail[off:off + 15]
        name = raw_name.split(b"\x00")[0].decode("cp932", "replace")
        frame, weight = struct.unpack_from("<If", tail, off + 15)
        recs.append((raw_name, name, frame, weight))
        off += 23
    return recs, tail[end:]


def load_morph_map(path):
    """モーフ置換・倍率調整用 JSON ファイルを読み込む"""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("モーフ置換JSONはオブジェクト({\"元モーフ\": {\"to\": ..., \"scale\": ...}})である必要があります")
    return data


def apply_morph_map_to_tail(tail, morph_map):
    """表情トラックへ置換・倍率を適用して再構築する。表情より後ろの末尾バイトは一切変更しない"""
    if not morph_map:
        return tail, {"total": 0, "changed": 0}
    recs, rest = parse_morph_tail(tail)
    out = []
    changed = 0
    for raw_name, name, frame, weight in recs:
        rule = morph_map.get(name)
        if rule is None:
            out.append(raw_name + struct.pack("<If", frame, weight))
            continue
        if isinstance(rule, dict):
            new_name = str(rule.get("to", name))
            scale = float(rule.get("scale", 1.0))
        elif isinstance(rule, str):
            new_name = rule
            scale = 1.0
        elif isinstance(rule, (int, float)):
            new_name = name
            scale = float(rule)
        else:
            out.append(raw_name + struct.pack("<If", frame, weight))
            continue
        out.append(encode_vmd_name(new_name) + struct.pack("<If", frame, float(weight) * scale))
        changed += 1
    new_tail = struct.pack("<I", len(recs)) + b"".join(out) + rest
    return new_tail, {"total": len(recs), "changed": changed}


def _eye_side(name):
    """目モーフを左右片目系('L'/'R')と両目系('B')に分類する"""
    s = name.lower()
    has_r = ("右" in name) or ("_r" in s) or ("right" in s)
    has_l = ("左" in name) or ("_l" in s) or ("left" in s)
    is_wink = ("ウィンク" in name) or ("ウインク" in name) or ("ｳｨﾝｸ" in name) or ("wink" in s)
    if has_r and not has_l:
        return "R"
    if (has_l or is_wink) and not has_r:
        return "L"
    return "B"


def _reduce_morph_keys(arr, orig_frames, tol=0.005):
    """展開済みモーフ列 arr[F] を誤差 tol 以内でキー間引きして [(frame, weight), ...] を返す"""
    F = len(arr)
    if F == 0:
        return []
    keep = sorted(set(int(f) for f in orig_frames if 0 <= int(f) < F))
    if not keep:
        keep = [0, F - 1] if F > 1 else [0]
    x_all = np.arange(F, dtype=float)
    # 誤差が tol を超える区間へ最大誤差フレームを順次追加
    for _ in range(256):
        kf = np.array(keep, dtype=float)
        kv = arr[keep]
        interp = np.interp(x_all, kf, kv)
        err = np.abs(arr - interp)
        worst = int(np.argmax(err))
        if err[worst] <= tol:
            break
        keep.append(worst)
        keep.sort()
    return [(f, float(arr[f])) for f in keep]


def parse_morph_note_rule(note, vmd_morphs=(), pmx_morphs=()):
    """日本語の簡単なメモ書きからモーフ置換・倍率・上限および部位上限を解釈する内蔵パーサー"""
    if not note or not note.strip():
        return {}, {}
    morph_map = {}
    group_caps = {}
    known = sorted(set(list(vmd_morphs) + list(pmx_morphs)), key=len, reverse=True)

    def _sense_val(seg):
        m_pct = re.search(r"(\d+(?:\.\d+)?)\s*[%％]", seg)
        if m_pct:
            return float(np.clip(float(m_pct.group(1)) / 100.0, 0.0, 2.0))
        m_mul = re.search(r"(\d+(?:\.\d+)?)\s*倍", seg)
        if m_mul:
            return float(np.clip(float(m_mul.group(1)), 0.0, 2.0))
        m_max = re.search(r"(?:最大|上限|まで)\s*(\d+(?:\.\d+)?)", seg)
        if m_max:
            return float(np.clip(float(m_max.group(1)), 0.0, 2.0))
        m_num = re.search(r"(\d+(?:\.\d+)?)\s*(?:まで|以下|に抑|に制限)", seg)
        if m_num:
            return float(np.clip(float(m_num.group(1)), 0.0, 2.0))
        for kw, val in (
            ("かなり控えめ", 0.65), ("強く抑え", 0.65), ("強めに抑え", 0.65), ("大きく抑え", 0.65),
            ("少し控えめ", 0.85), ("少し弱め", 0.85), ("ちょっと控えめ", 0.85), ("ちょっと弱め", 0.85), ("少し抑え", 0.85),
            ("控えめ", 0.75), ("弱め", 0.75), ("抑えめ", 0.75), ("大きすぎ", 0.75), ("開きすぎ", 0.75),
            ("閉じすぎ", 0.75), ("つぶれ", 0.75), ("潰れ", 0.75),
            ("少し強め", 1.15), ("ちょっと強め", 1.15), ("強め", 1.25),
        ):
            if kw in seg:
                return val
        return None

    for raw_seg in re.split(r"[。\n;；]+", note.strip()):
        seg = raw_seg.strip()
        if not seg:
            continue
        val = _sense_val(seg)
        is_cap = any(k in seg for k in ("最大", "上限", "まで", "以下", "合計", "つぶれ", "潰れ"))

        # 置換パターン: 「AをBに」「A -> B」「A→B」「AはBに変え/置換」
        src_name, dst_name = None, None
        m_rep = re.search(r"[「『]?([^「」『』\s→\->をは]+)[」』]?\s*(?:->|→|を|は)\s*[「『]?([^「」『』\s→\->にへ]+)[」』]?\s*(?:に(?:変|置換|変更|する|して)|へ(?:変|置換|変更))", seg)
        if m_rep:
            src_name, dst_name = m_rep.group(1).strip(), m_rep.group(2).strip()
        else:
            m_arr = re.search(r"[「『]?([^「」『』\s→\->]+)[」』]?\s*(?:->|→)\s*[「『]?([^「」『』\s0-9０-９]+)[」』]?", seg)
            if m_arr:
                src_name, dst_name = m_arr.group(1).strip(), m_arr.group(2).strip()

        if src_name:
            rule = morph_map.setdefault(src_name, {})
            if dst_name:
                rule["to"] = dst_name
            if val is not None:
                rule["max" if is_cap else "scale"] = val
            continue

        # 部位全体指定 (目 / 口)
        if ("目" in seg and not any(k in seg for k in known if k != "目" and k in seg)):
            if val is not None:
                if "合計" in seg or "重なり" in seg or "つぶれ" in seg or "潰れ" in seg:
                    group_caps["eye_sum_max"] = val
                else:
                    group_caps["eye_max"] = val
            continue
        if ("口" in seg and not any(k in seg for k in known if k != "口" and k in seg)):
            if val is not None:
                if "合計" in seg or "重なり" in seg or "閉じすぎ" in seg:
                    group_caps["mouth_sum_max"] = val
                else:
                    group_caps["mouth_max"] = val
            continue

        # 既知モーフ名を含む文
        matched = [k for k in known if k and k in seg]
        if matched and val is not None:
            m0 = matched[0]
            rule = morph_map.setdefault(m0, {})
            rule["max" if is_cap else "scale"] = val
            continue
        # 未知モーフ名でも「Xを/は〜」形式なら抽出
        m_any = re.match(r"[「『]?([^「」『』\sをはが]+)[」』]?\s*[をはが]", seg)
        if m_any and val is not None:
            m0 = m_any.group(1).strip()
            if m0 not in ("目", "口", "全体", "表情"):
                rule = morph_map.setdefault(m0, {})
                rule["max" if is_cap else "scale"] = val
    return morph_map, group_caps


def process_morph_tail(tail, pmx_morph_panels, F, morph_map=None, fix_morph=False,
                       eye_sum_max=1.0, mouth_sum_max=1.0, eye_max=1.0, mouth_max=1.0, tol=0.005):
    """VMD表情トラックへ置換・倍率・上限・目/口グループ合計クランプを適用する。
    補正が無効、または変更が0件のときは元の tail バイト列を1バイトも変更せず保持する。"""
    eye_sum_max = float(np.clip(eye_sum_max, 0.1, 1.0))
    mouth_sum_max = float(np.clip(mouth_sum_max, 0.1, 1.0))
    eye_max = float(np.clip(min(eye_max, eye_sum_max), 0.1, 1.0))
    mouth_max = float(np.clip(min(mouth_max, mouth_sum_max), 0.1, 1.0))
    has_map = bool(morph_map)
    if not has_map and not fix_morph:
        return tail, None
    recs, rest = parse_morph_tail(tail)
    if not recs:
        return tail, {"total": 0, "changed": False, "eye_frames": 0, "mouth_frames": 0,
                      "eye_examples": [], "mouth_examples": [], "mapped": 0}

    # 1. モーフ名ごとにキー整理 + --morph-map の置換/倍率/個別max を抽出
    tracks = {}       # new_name -> {frame: weight}
    orig_raw = {}     # orig_name -> [23B raw, ...]
    orig_frames = {}  # new_name -> set(frames)
    per_max = {}      # new_name -> float
    renamed_set = set()
    mapped_cnt = 0
    max_mf = 0
    for raw_name, name, frame, weight in recs:
        max_mf = max(max_mf, frame)
        orig_raw.setdefault(name, []).append(raw_name + struct.pack("<If", frame, weight))
        rule = morph_map.get(name) if morph_map else None
        new_name, scale, rmax = name, 1.0, None
        if isinstance(rule, dict):
            new_name = str(rule.get("to", name))
            scale = float(rule.get("scale", 1.0))
            if "max" in rule and rule["max"] is not None:
                rmax = float(rule["max"])
        elif isinstance(rule, str):
            new_name = rule
        elif isinstance(rule, (int, float)):
            scale = float(rule)
        if rule is not None and (new_name != name or abs(scale - 1.0) > 1e-6 or rmax is not None):
            mapped_cnt += 1
        if new_name != name:
            renamed_set.add(new_name)
        if rmax is not None:
            per_max[new_name] = min(per_max.get(new_name, 1e9), rmax)
        w2 = float(weight) * scale
        td = tracks.setdefault(new_name, {})
        td[frame] = max(td[frame], w2) if frame in td else w2
        orig_frames.setdefault(new_name, set()).add(frame)

    Fm = max(int(F), max_mf + 1)
    x_all = np.arange(Fm, dtype=float)
    arrays = {}
    orig_arrays = {}
    for nm, td in tracks.items():
        fr = sorted(td)
        ws = [td[f] for f in fr]
        arr = np.interp(x_all, np.array(fr, dtype=float), np.array(ws, dtype=float))
        arrays[nm] = arr.copy()
        orig_arrays[nm] = arr

    # 2. 部位別・個別の上限キャップ
    panels = pmx_morph_panels or {}
    for nm, arr in arrays.items():
        p = panels.get(nm, 0)
        cap = per_max.get(nm, None)
        if fix_morph:
            if p == 2:
                cap = eye_max if cap is None else min(cap, eye_max)
            elif p == 3:
                cap = mouth_max if cap is None else min(cap, mouth_max)
        if cap is not None:
            arrays[nm] = np.minimum(arr, float(cap))

    # 3. 同時発動オーバーフロー防止 (目: パネル2 / 口: パネル3)
    eye_frames, mouth_frames = 0, 0
    eye_combos, mouth_combos = {}, {}
    if fix_morph and panels:
        eye_B, eye_L, eye_R, mouth_M = [], [], [], []
        for nm in arrays:
            p = panels.get(nm, 0)
            if p == 2:
                sd = _eye_side(nm)
                (eye_B if sd == "B" else (eye_L if sd == "L" else eye_R)).append(nm)
            elif p == 3:
                mouth_M.append(nm)

        if eye_B or eye_L or eye_R:
            sum_B = np.sum([arrays[m] for m in eye_B], axis=0) if eye_B else np.zeros(Fm)
            sum_Lo = np.sum([arrays[m] for m in eye_L], axis=0) if eye_L else np.zeros(Fm)
            sum_Ro = np.sum([arrays[m] for m in eye_R], axis=0) if eye_R else np.zeros(Fm)
            sum_L = sum_B + sum_Lo
            sum_R = sum_B + sum_Ro
            over_L = sum_L > eye_sum_max + 1e-6
            over_R = sum_R > eye_sum_max + 1e-6
            over = over_L | over_R
            eye_frames = int(over.sum())
            if eye_frames > 0:
                eye_all = eye_B + eye_L + eye_R
                for f in np.where(over)[0][::max(1, eye_frames // 200)]:
                    act = sorted(m for m in eye_all if arrays[m][f] > 0.05)
                    if len(act) >= 2:
                        key = "+".join(act[:3])
                        eye_combos[key] = eye_combos.get(key, 0) + 1
                sL = np.where(over_L, eye_sum_max / np.maximum(sum_L, 1e-9), 1.0)
                sR = np.where(over_R, eye_sum_max / np.maximum(sum_R, 1e-9), 1.0)
                sB = np.minimum(sL, sR)
                for m in eye_B:
                    arrays[m] = arrays[m] * sB
                for m in eye_L:
                    arrays[m] = arrays[m] * sL
                for m in eye_R:
                    arrays[m] = arrays[m] * sR

        if mouth_M:
            sum_M = np.sum([arrays[m] for m in mouth_M], axis=0)
            over_M = sum_M > mouth_sum_max + 1e-6
            mouth_frames = int(over_M.sum())
            if mouth_frames > 0:
                for f in np.where(over_M)[0][::max(1, mouth_frames // 200)]:
                    act = sorted(m for m in mouth_M if arrays[m][f] > 0.05)
                    if len(act) >= 2:
                        key = "+".join(act[:3])
                        mouth_combos[key] = mouth_combos.get(key, 0) + 1
                sM = np.where(over_M, mouth_sum_max / np.maximum(sum_M, 1e-9), 1.0)
                for m in mouth_M:
                    arrays[m] = arrays[m] * sM

    # 4. 変更有無を判定し、変更なしなら元バイト列を1バイトも変えず保持
    changed_morphs = set()
    for nm, arr in arrays.items():
        if nm in renamed_set or (morph_map and nm in morph_map):
            changed_morphs.add(nm)
        elif np.max(np.abs(arr - orig_arrays[nm])) > 1e-5:
            changed_morphs.add(nm)
    if not changed_morphs and mapped_cnt == 0:
        return tail, {"total": len(recs), "changed": False, "eye_frames": 0, "mouth_frames": 0,
                      "eye_examples": [], "mouth_examples": [], "mapped": 0}

    out = []
    for nm, arr in arrays.items():
        if nm not in changed_morphs and nm in orig_raw:
            out.extend(orig_raw[nm])
        else:
            enc = encode_vmd_name(nm)
            for f, w in _reduce_morph_keys(arr, orig_frames[nm], tol=tol):
                out.append(enc + struct.pack("<If", f, w))
    new_tail = struct.pack("<I", len(out)) + b"".join(out) + rest
    eye_ex = [k for k, _ in sorted(eye_combos.items(), key=lambda kv: -kv[1])[:3]]
    mouth_ex = [k for k, _ in sorted(mouth_combos.items(), key=lambda kv: -kv[1])[:3]]
    return new_tail, {
        "total": len(out),
        "changed": True,
        "eye_frames": eye_frames,
        "mouth_frames": mouth_frames,
        "eye_examples": eye_ex,
        "mouth_examples": mouth_ex,
        "mapped": mapped_cnt,
    }


def transform_camera_vmd(in_path, out_path, eye_dy, eye_scale):
    """カメラVMDのカメラトラック(1キー61バイト)のY座標と距離を補正して別VMDへ書き出す。
    カメラ以外のボーン・表情・照明・セルフシャドウ等は1バイトも変更せず保持する。"""
    with open(in_path, "rb") as f:
        data = f.read()
    if data[:len(VMD_HEADER)] != VMD_HEADER:
        raise ValueError("カメラVMDがVMD(Version 0002)ではありません: " + in_path)
    off = 50
    n_bone = struct.unpack_from("<I", data, off)[0]
    off += 4 + n_bone * 111
    n_morph = struct.unpack_from("<I", data, off)[0]
    off += 4 + n_morph * 23
    if off + 4 > len(data):
        raise ValueError("カメラVMDにカメラセクションが見つかりません: " + in_path)
    prefix = data[:off]
    n_cam = struct.unpack_from("<I", data, off)[0]
    off += 4
    end_cam = off + n_cam * 61
    if end_cam > len(data):
        raise ValueError("カメラトラックのサイズが不正です (count=%d)" % n_cam)
    cam_out = []
    for _ in range(n_cam):
        frame, dist, px, py, pz, rx, ry, rz, interp, fov, persp = struct.unpack_from("<If3f3f24sIB", data, off)
        off += 61
        new_py = float(py) + float(eye_dy)
        new_dist = float(dist) * float(eye_scale)
        cam_out.append(struct.pack("<If3f3f24sIB", frame, new_dist, px, new_py, pz, rx, ry, rz, interp, fov, persp))
    rest = data[end_cam:]
    with open(out_path, "wb") as f:
        f.write(prefix + struct.pack("<I", n_cam) + b"".join(cam_out) + rest)
    return {"keys": n_cam, "eye_dy": round(float(eye_dy), 3), "eye_scale": round(float(eye_scale), 3), "out": out_path}


class VMD:
    def __init__(self, data):
        if data[:len(VMD_HEADER)] != VMD_HEADER:
            raise ValueError("VMD(Version 0002)ではありません")
        self.header = data[:30]
        self.model = data[30:50]
        n = struct.unpack_from("<I", data, 50)[0]
        self.recs = []
        off = 54
        for _ in range(n):
            self.recs.append(data[off:off + 111])
            off += 111
        self.tail = data[off:]   # 表情・カメラ・IKオン/オフ等 (--morph-map 未指定時は一切触らない)
        self.max_frame = 0
        self.names = []
        for r in self.recs:
            self.names.append(r[:15].split(b"\x00")[0].decode("cp932", "replace"))
            self.max_frame = max(self.max_frame, struct.unpack_from("<I", r, 15)[0])

    def build_tracks(self, targets_and_ancestors):
        tracks = {}
        for r, nm in zip(self.recs, self.names):
            if nm in targets_and_ancestors:
                k = Key(r)
                tracks.setdefault(nm, Track(nm)).keys[k.frame] = k
        return tracks

    def serialize(self, tracks, edit_names, tail_override=None):
        """edit_names 以外のレコードは元バイト列のまま出力し、編集対象のみ再構築"""
        keep = [r for r, nm in zip(self.recs, self.names) if nm not in edit_names]
        edited = []
        for nm in sorted(edit_names):
            if nm in tracks:
                for f in tracks[nm].frames():
                    edited.append(tracks[nm].keys[f].to_bytes())
        allrec = keep + edited
        tail = self.tail if tail_override is None else tail_override
        return (self.header + self.model + struct.pack("<I", len(allrec))
                + b"".join(allrec) + tail)


# ---------------------------------------------------------------- WAV同期 (開始位置オフセット)
def detect_wav_onset_sec(path, drop_db=40.0, win_ms=10.0, sustain=3):
    """WAVファイルの最初の音の立ち上がり位置(秒)を検出する。

    10ms窓のRMSが「ピークから -40dB」を超えた状態が3窓続いた最初の窓の開始時刻を返す。
    無音の場合は None。対応形式は PCM WAV (8/16/24/32bit, モノラル/ステレオ)。
    """
    import wave
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        ch = max(1, w.getnchannels())
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sw == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= (1 << 23), v - (1 << 24), v)
        x = v.astype(np.float64) / float(1 << 23)
    elif sw == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError("未対応のWAVサンプル幅です (%d bytes)" % sw)
    if ch > 1:
        x = x[:len(x) // ch * ch].reshape(-1, ch).mean(axis=1)
    if len(x) == 0:
        return None
    win = max(1, int(sr * win_ms / 1000.0))
    nw = len(x) // win
    if nw == 0:
        return None
    rms = np.sqrt(np.mean(x[:nw * win].reshape(nw, win) ** 2, axis=1))
    peak = float(rms.max())
    if peak <= 1e-6:
        return None
    thr = peak * (10.0 ** (-abs(float(drop_db)) / 20.0))
    run = 0
    for i, a in enumerate(rms > thr):
        run = run + 1 if a else 0
        if run >= sustain:
            return (i - sustain + 1) * win / float(sr)
    return None


def shift_vmd_frames(vmd, offset):
    """VMD の全ボーンキーと表情キーのフレーム番号を offset フレーム後ろへずらす。

    カメラ・照明・影・IKオン/オフ (tail の表情より後ろ) は別ファイルで管理するのが
    MMDの通例のため変更しない。
    """
    if offset <= 0:
        return 0
    new_recs = []
    for r in vmd.recs:
        f = struct.unpack_from("<I", r, 15)[0]
        new_recs.append(r[:15] + struct.pack("<I", f + int(offset)) + r[19:])
    vmd.recs = new_recs
    vmd.max_frame += int(offset)
    try:
        mrecs, rest = parse_morph_tail(vmd.tail)
        if mrecs:
            out = [raw + struct.pack("<If", fr + int(offset), w) for raw, _n, fr, w in mrecs]
            vmd.tail = struct.pack("<I", len(out)) + b"".join(out) + rest
    except Exception:  # noqa: BLE001
        pass
    return int(offset)


def shift_vmd_bytes(data, offset):
    """シリアライズ済みVMDバイト列の全キー(ボーン+表情)を offset フレーム遅らせる"""
    if offset <= 0:
        return data
    v = VMD(data)
    shift_vmd_frames(v, int(offset))
    return (v.header + v.model + struct.pack("<I", len(v.recs))
            + b"".join(v.recs) + v.tail)


# ---------------------------------------------------------------- PMX
class PMX:
    def __init__(self, data):
        self.d = data
        self.o = 0
        self._parse()

    def _u(self, fmt):
        v = struct.unpack_from("<" + fmt, self.d, self.o)
        self.o += struct.calcsize("<" + fmt)
        return v if len(v) > 1 else v[0]

    def _text(self):
        n = self._u("i")
        b = self.d[self.o:self.o + n]
        self.o += n
        return b.decode("utf-16-le" if self.enc == 0 else "utf-8", "replace")

    def _idx(self, size, signed=True):
        fmt = {1: "b", 2: "h", 4: "i"}[size] if signed else {1: "B", 2: "H", 4: "I"}[size]
        return self._u(fmt)

    def _parse(self):
        if self.d[:4] != b"PMX ":
            raise ValueError("PMXではありません")
        self.o = 4
        self.version = self._u("f")
        gc = self._u("B")
        g = list(self.d[self.o:self.o + gc])
        self.o += gc
        self.enc, self.add_uv, vs, ts, ms, bs = g[0], g[1], g[2], g[3], g[4], g[5]
        mps = g[6] if len(g) > 6 else 1
        rbs = g[7] if len(g) > 7 else 1
        for _ in range(4):
            self._text()
        nv = self._u("i")
        vp = np.zeros((nv, 3))
        vb = np.zeros((nv, 4), dtype=int)
        vw = np.zeros((nv, 4))
        for i in range(nv):
            vp[i] = struct.unpack_from("<3f", self.d, self.o)
            self.o += 12 + 12 + 8 + 16 * self.add_uv
            t = self._u("B")
            if t == 0:
                vb[i, 0] = self._idx(bs)
                vw[i, 0] = 1
            elif t == 1:
                a, b = self._idx(bs), self._idx(bs)
                w = self._u("f")
                vb[i, :2] = (a, b)
                vw[i, :2] = (w, 1 - w)
            elif t in (2, 4):
                ids = [self._idx(bs) for _ in range(4)]
                ws = struct.unpack_from("<4f", self.d, self.o)
                self.o += 16
                vb[i] = ids
                vw[i] = ws
            else:  # SDEF
                a, b = self._idx(bs), self._idx(bs)
                w = self._u("f")
                self.o += 36
                vb[i, :2] = (a, b)
                vw[i, :2] = (w, 1 - w)
            self.o += 4
        self.vpos = vp
        dom = vb[np.arange(nv), np.argmax(vw, axis=1)]
        self.vdom = dom
        nf = self._u("i")
        self.o += nf * vs
        for _ in range(self._u("i")):
            self._text()
        for _ in range(self._u("i")):
            self._text()
            self._text()
            self.o += 16 + 12 + 4 + 12 + 1 + 16 + 4
            self._idx(ts)
            self._idx(ts)
            self._u("B")
            flag = self._u("B")
            if flag == 0:
                self._idx(ts)
            else:
                self._u("B")
            self._text()
            self._u("i")
        nb = self._u("i")
        self.bones = []
        for _ in range(nb):
            name = self._text()
            self._text()
            pos = np.array(struct.unpack_from("<3f", self.d, self.o))
            self.o += 12
            parent = self._idx(bs)
            self._u("i")
            flags = self._u("H")
            if flags & 1:
                self._idx(bs)
            else:
                self.o += 12
            app_par, app_rate, app_rot, app_pos = -1, 0.0, False, False
            if flags & 0x300:
                app_par = self._idx(bs)
                app_rate = float(self._u("f"))
                app_rot = bool(flags & 0x100)
                app_pos = bool(flags & 0x200)
            if flags & 0x400:
                self.o += 12
            if flags & 0x800:
                self.o += 24
            if flags & 0x2000:
                self._u("i")
            if flags & 0x20:
                self._idx(bs)
                self._u("i")
                self._u("f")
                for _ in range(self._u("i")):
                    self._idx(bs)
                    if self._u("B"):
                        self.o += 24
            self.bones.append({
                "name": name, "pos": pos, "parent": parent,
                "app_par": app_par, "app_rate": app_rate,
                "app_rot": app_rot, "app_pos": app_pos,
            })
        self.name2idx = {}
        for i, b in enumerate(self.bones):
            self.name2idx.setdefault(b["name"], i)

        # ---- モーフセクション(名前・パネル区分: 1:眉, 2:目, 3:口, 4:その他)
        self.morph_panels = {}
        if self.o + 4 <= len(self.d):
            try:
                nm = self._u("i")
                strides = {
                    0: mps + 4,    # グループ
                    1: vs + 12,    # 頂点
                    2: bs + 28,    # ボーン
                    3: vs + 16,    # UV
                    4: vs + 16,    # 追加UV1
                    5: vs + 16,    # 追加UV2
                    6: vs + 16,    # 追加UV3
                    7: vs + 16,    # 追加UV4
                    8: ms + 113,   # 材質
                    9: mps + 4,    # フリップ (PMX2.1)
                    10: rbs + 25,  # インパルス (PMX2.1)
                }
                for _ in range(max(0, nm)):
                    if self.o + 4 > len(self.d):
                        break
                    mname = self._text()
                    self._text()
                    panel = self._u("B")
                    mtype = self._u("B")
                    cnt = self._u("i")
                    st = strides.get(mtype)
                    if st is None or cnt < 0 or self.o + cnt * st > len(self.d):
                        break
                    self.o += cnt * st
                    self.morph_panels.setdefault(mname, int(panel))
            except Exception:  # noqa: BLE001
                pass

    def idx(self, name):
        return self.name2idx.get(name)


def add_semi_standard_bones_pmx(pmx_path, out_path=None, log=print):
    """PMXに不足している代表的な準標準ボーンを正しい階層順・インデックス再マップ付きで追加し、
    別ファイル (<元名>_semi.pmx) へ書き出す。元PMXは一切上書きしない。

    追加対象: 全ての親, グルーブ, 左足IK親, 右足IK親, 左肩P, 右肩P, 左肩C, 右肩C,
              左腕捩, 右腕捩, 左手捩, 右手捩, 左ダミー, 右ダミー
    戻り値: (使用するPMXパス, 追加したボーン名リスト)
    """
    with open(pmx_path, "rb") as f:
        data = f.read()
    if data[:4] != b"PMX ":
        return pmx_path, []

    o = 4
    ver = struct.unpack_from("<f", data, o)[0]
    o += 4
    gc = data[o]
    o += 1
    g = list(data[o:o + gc])
    o += gc
    enc, add_uv, vs, ts, ms, bs = g[0], g[1], g[2], g[3], g[4], g[5]
    mps = g[6] if len(g) > 6 else 1
    rbs = g[7] if len(g) > 7 else 1

    def u(fmt):
        nonlocal o
        v = struct.unpack_from("<" + fmt, data, o)
        o += struct.calcsize("<" + fmt)
        return v if len(v) > 1 else v[0]

    def rtext():
        nonlocal o
        n = u("i")
        raw = data[o:o + n]
        o += n
        return raw.decode("utf-16-le" if enc == 0 else "utf-8", "replace")

    def wtext(s):
        b = s.encode("utf-16-le" if enc == 0 else "utf-8")
        return struct.pack("<i", len(b)) + b

    def ridx(sz, signed=True):
        fmt = {1: "b", 2: "h", 4: "i"}[sz] if signed else {1: "B", 2: "H", 4: "I"}[sz]
        return u(fmt)

    def widx(val, sz, signed=True):
        fmt = {1: "b", 2: "h", 4: "i"}[sz] if signed else {1: "B", 2: "H", 4: "I"}[sz]
        return struct.pack("<" + fmt, int(val))

    # モデル情報4テキスト
    info_start = o
    for _ in range(4):
        rtext()
    info_raw = data[info_start:o]

    # 頂点セクションをパース (ボーンインデックス再マップ用)
    nv = u("i")
    verts = []
    for _ in range(nv):
        head_len = 12 + 12 + 8 + 16 * add_uv
        vhead = data[o:o + head_len]
        o += head_len
        wt = u("B")
        if wt == 0:
            wdata = (ridx(bs),)
        elif wt == 1:
            wdata = (ridx(bs), ridx(bs), u("f"))
        elif wt in (2, 4):
            ids = [ridx(bs) for _ in range(4)]
            ws = data[o:o + 16]
            o += 16
            wdata = (ids, ws)
        else:  # 3: SDEF
            b0, b1, w0 = ridx(bs), ridx(bs), u("f")
            sdef_tail = data[o:o + 36]
            o += 36
            wdata = (b0, b1, w0, sdef_tail)
        edge = data[o:o + 4]
        o += 4
        verts.append((vhead, wt, wdata, edge))

    # 面・テクスチャ・材質はボーン参照を持たないため生バイト保持
    mid_start = o
    nf = u("i")
    o += nf * vs
    for _ in range(u("i")):
        rtext()
    for _ in range(u("i")):
        rtext()
        rtext()
        o += 16 + 12 + 4 + 12 + 1 + 16 + 4
        ridx(ts)
        ridx(ts)
        u("B")
        flag_t = u("B")
        if flag_t == 0:
            ridx(ts)
        else:
            u("B")
        rtext()
        u("i")
    mid_raw = data[mid_start:o]

    # ボーンセクションをフルパース
    nb = u("i")
    bones = []
    for _ in range(nb):
        name = rtext()
        name_e = rtext()
        pos = list(struct.unpack_from("<3f", data, o))
        o += 12
        parent = ridx(bs)
        layer = u("i")
        flags = u("H")
        tail_bone = ridx(bs) if (flags & 1) else -1
        tail_off = [0.0, 0.0, 0.0] if (flags & 1) else list(struct.unpack_from("<3f", data, o))
        if not (flags & 1):
            o += 12
        app_par, app_rate = -1, 0.0
        if flags & 0x300:
            app_par = ridx(bs)
            app_rate = u("f")
        fixed_axis = list(struct.unpack_from("<3f", data, o)) if (flags & 0x400) else None
        if flags & 0x400:
            o += 12
        local_axis = data[o:o + 24] if (flags & 0x800) else None
        if flags & 0x800:
            o += 24
        ext_par = u("i") if (flags & 0x2000) else None
        ik_info = None
        if flags & 0x20:
            ik_t = ridx(bs)
            ik_loop = u("i")
            ik_rad = u("f")
            links = []
            for _ in range(u("i")):
                lb = ridx(bs)
                lim = u("B")
                lim_raw = data[o:o + 24] if lim else b""
                if lim:
                    o += 24
                links.append([lb, lim, lim_raw])
            ik_info = [ik_t, ik_loop, ik_rad, links]
        bones.append({
            "name": name, "name_e": name_e, "pos": pos, "parent": parent, "layer": layer,
            "flags": flags, "tail_bone": tail_bone, "tail_off": tail_off,
            "app_par": app_par, "app_rate": app_rate, "fixed_axis": fixed_axis,
            "local_axis": local_axis, "ext_par": ext_par, "ik_info": ik_info,
        })

    # 追加すべき準標準ボーンを決定 (存在チェック)
    bnames = {b["name"] for b in bones}
    def bidx_of(nm):
        for ii, bb in enumerate(bones):
            if bb["name"] == nm:
                return ii
        return None

    # 新規ボーンの定義リスト (挿入位置と親付け替えを安全に実行)
    # インデックス再マップのため、既存ボーンは id として元インデックスを保持
    for ii, bb in enumerate(bones):
        bb["_orig_id"] = ii

    def make_bone(name, name_e, pos, parent_obj, flags, tail_off=(0.0, 0.0, 0.0),
                  app_par_obj=None, app_rate=0.0, fixed_axis=None, layer=0):
        return {
            "name": name, "name_e": name_e, "pos": [float(pos[0]), float(pos[1]), float(pos[2])],
            "parent": -1, "_parent_obj": parent_obj, "layer": int(layer), "flags": int(flags),
            "tail_bone": -1, "tail_off": [float(tail_off[0]), float(tail_off[1]), float(tail_off[2])],
            "app_par": -1, "_app_par_obj": app_par_obj, "app_rate": float(app_rate),
            "fixed_axis": [float(x) for x in fixed_axis] if fixed_axis is not None else None,
            "local_axis": None, "ext_par": None, "ik_info": None, "_orig_id": None,
        }

    # 既存ボーンの親参照をオブジェクト参照へ一時変換 (挿入によるインデックス移動に追従)
    for bb in bones:
        bb["_parent_obj"] = bones[bb["parent"]] if 0 <= bb["parent"] < len(bones) else None
        bb["_app_par_obj"] = bones[bb["app_par"]] if 0 <= bb["app_par"] < len(bones) else None

    added_names = []
    # フラグ定数: 0x0002=回転, 0x0004=移動, 0x0008=表示, 0x0010=操作
    F_ROTMOV = 0x0002 | 0x0004 | 0x0008 | 0x0010
    F_ROT = 0x0002 | 0x0008 | 0x0010

    def find_obj(nm):
        for bb in bones:
            if bb["name"] == nm:
                return bb
        return None

    # 1) 全ての親 (先頭へ挿入、既存ルートボーンの親に)
    if "全ての親" not in bnames and find_obj("センター") is not None:
        m_par = make_bone("全ての親", "mother", (0.0, 0.0, 0.0), None, F_ROTMOV, tail_off=(0.0, 1.0, 0.0))
        for bb in bones:
            if bb["_parent_obj"] is None:
                bb["_parent_obj"] = m_par
        bones.insert(0, m_par)
        added_names.append("全ての親")

    # 2) グルーブ (センター直後へ挿入、センター直下の体幹ボーンの親に)
    c_obj = find_obj("センター")
    if "グルーブ" not in bnames and c_obj is not None:
        gp = [c_obj["pos"][0], c_obj["pos"][1] + 0.2, c_obj["pos"][2]]
        g_obj = make_bone("グルーブ", "groove", gp, c_obj, F_ROTMOV, tail_off=(0.0, 0.5, 0.0), layer=c_obj["layer"])
        for bb in bones:
            if bb["_parent_obj"] is c_obj and bb["name"] in ("腰", "下半身", "上半身"):
                bb["_parent_obj"] = g_obj
        bones.insert(bones.index(c_obj) + 1, g_obj)
        added_names.append("グルーブ")

    # 3) 左足IK親 / 右足IK親
    root_obj = find_obj("全ての親")
    for side, en in (("左", "L"), ("右", "R")):
        ik_nm = side + "足ＩＫ"
        ikp_nm = side + "足IK親"
        ik_obj = find_obj(ik_nm)
        if ikp_nm not in bnames and ik_obj is not None:
            ikp = make_bone(ikp_nm, "leg IK parent " + en, ik_obj["pos"],
                            ik_obj["_parent_obj"] or root_obj, F_ROTMOV,
                            tail_off=(0.0, 0.5, 0.0), layer=ik_obj["layer"])
            ik_obj["_parent_obj"] = ikp
            bones.insert(bones.index(ik_obj), ikp)
            added_names.append(ikp_nm)

    # 4) 左肩P/C, 右肩P/C
    for side, en in (("左", "L"), ("右", "R")):
        sh_obj = find_obj(side + "肩")
        arm_obj = find_obj(side + "腕")
        sp_nm, sc_nm = side + "肩P", side + "肩C"
        sp_obj = find_obj(sp_nm)
        if sp_obj is None and sh_obj is not None:
            sp_obj = make_bone(sp_nm, "shoulderP_" + en, sh_obj["pos"], sh_obj["_parent_obj"],
                               F_ROT, tail_off=(0.0, 0.3, 0.0), layer=sh_obj["layer"])
            sh_obj["_parent_obj"] = sp_obj
            bones.insert(bones.index(sh_obj), sp_obj)
            added_names.append(sp_nm)
        if sc_nm not in bnames and sh_obj is not None and arm_obj is not None and sp_obj is not None:
            sc_obj = make_bone(sc_nm, "shoulderC_" + en, arm_obj["pos"], sh_obj,
                               F_ROT | 0x0100, tail_off=(0.0, 0.2, 0.0),
                               app_par_obj=sp_obj, app_rate=-1.0, layer=sh_obj["layer"])
            if arm_obj["_parent_obj"] is sh_obj:
                arm_obj["_parent_obj"] = sc_obj
            bones.insert(bones.index(sh_obj) + 1, sc_obj)
            added_names.append(sc_nm)

    # 5) 左腕捩/右腕捩, 左手捩/右手捩 (軸制限付き・捩り分散対応)
    for side, en in (("左", "L"), ("右", "R")):
        arm_obj = find_obj(side + "腕")
        elb_obj = find_obj(side + "ひじ")
        wr_obj = find_obj(side + "手首")
        at_nm, wt_nm = side + "腕捩", side + "手捩"
        if at_nm not in bnames and arm_obj is not None and elb_obj is not None:
            pa, pe = np.array(arm_obj["pos"]), np.array(elb_obj["pos"])
            ax = pe - pa
            an = float(np.linalg.norm(ax))
            ax_u = (ax / an).tolist() if an > 1e-5 else [1.0 if side == "左" else -1.0, 0.0, 0.0]
            mid = ((pa + pe) * 0.5).tolist()
            at_obj = make_bone(at_nm, "arm twist_" + en, mid, arm_obj,
                               F_ROT | 0x0400, tail_off=(0.0, 0.0, 0.0),
                               fixed_axis=ax_u, layer=arm_obj["layer"])
            if elb_obj["_parent_obj"] is arm_obj:
                elb_obj["_parent_obj"] = at_obj
            bones.insert(bones.index(arm_obj) + 1, at_obj)
            added_names.append(at_nm)
        if wt_nm not in bnames and elb_obj is not None and wr_obj is not None:
            pe, pw = np.array(elb_obj["pos"]), np.array(wr_obj["pos"])
            ax = pw - pe
            an = float(np.linalg.norm(ax))
            ax_u = (ax / an).tolist() if an > 1e-5 else [1.0 if side == "左" else -1.0, 0.0, 0.0]
            mid = ((pe + pw) * 0.5).tolist()
            wt_obj = make_bone(wt_nm, "wrist twist_" + en, mid, elb_obj,
                               F_ROT | 0x0400, tail_off=(0.0, 0.0, 0.0),
                               fixed_axis=ax_u, layer=elb_obj["layer"])
            if wr_obj["_parent_obj"] is elb_obj:
                wr_obj["_parent_obj"] = wt_obj
            bones.insert(bones.index(elb_obj) + 1, wt_obj)
            added_names.append(wt_nm)

    # 2b) 腰 (グルーブ/センターと下半身・上半身の間)
    g_or_c = find_obj("グルーブ") or find_obj("センター")
    if "腰" not in bnames and g_or_c is not None:
        lo_obj = find_obj("下半身")
        wp = list(lo_obj["pos"]) if lo_obj is not None else [g_or_c["pos"][0], g_or_c["pos"][1] + 0.5, g_or_c["pos"][2]]
        w_obj = make_bone("腰", "waist", wp, g_or_c, F_ROTMOV, tail_off=(0.0, 0.5, 0.0), layer=g_or_c["layer"])
        for bb in bones:
            if bb["_parent_obj"] is g_or_c and bb["name"] in ("下半身", "上半身"):
                bb["_parent_obj"] = w_obj
        bones.insert(bones.index(g_or_c) + 1, w_obj)
        added_names.append("腰")

    # 6) 左ダミー / 右ダミー および 左親指０ / 右親指０
    for side, en in (("左", "L"), ("右", "R")):
        dm_nm = side + "ダミー"
        wr_obj = find_obj(side + "手首")
        if dm_nm not in bnames and wr_obj is not None:
            f_obj = find_obj(side + "中指１") or find_obj(side + "人指１")
            if f_obj is not None:
                dp = ((np.array(wr_obj["pos"]) + np.array(f_obj["pos"])) * 0.5).tolist()
            else:
                dp = [wr_obj["pos"][0] + (0.3 if side == "左" else -0.3), wr_obj["pos"][1], wr_obj["pos"][2]]
            dm_obj = make_bone(dm_nm, "dummy_" + en, dp, wr_obj, F_ROTMOV,
                               tail_off=(0.0, 0.0, -0.3), layer=wr_obj["layer"])
            bones.insert(bones.index(wr_obj) + 1, dm_obj)
            added_names.append(dm_nm)
        th0_nm, th1_obj = side + "親指０", find_obj(side + "親指１")
        if th0_nm not in bnames and wr_obj is not None and th1_obj is not None:
            tp = ((np.array(wr_obj["pos"]) * 0.4 + np.array(th1_obj["pos"]) * 0.6)).tolist()
            th0_obj = make_bone(th0_nm, "thumb0_" + en, tp, wr_obj, F_ROT,
                                tail_off=(0.0, 0.0, -0.15), layer=th1_obj["layer"])
            if th1_obj["_parent_obj"] is wr_obj:
                th1_obj["_parent_obj"] = th0_obj
            bones.insert(bones.index(th1_obj), th0_obj)
            added_names.append(th0_nm)

    if not added_names:
        log("[準標準ボーン追加] 主要な準標準ボーンはすべて搭載済みのためスキップしました")
        return pmx_path, []

    # 新インデックス確定 & 旧→新マップ作成
    obj2new = {id(bb): ii for ii, bb in enumerate(bones)}
    old2new = {bb["_orig_id"]: ii for ii, bb in enumerate(bones) if bb["_orig_id"] is not None}

    def remap(idx_old):
        if idx_old < 0:
            return -1
        return old2new.get(idx_old, -1)

    new_nb = len(bones)
    new_bs = bs
    if new_bs == 1 and new_nb > 127:
        new_bs = 2
    if new_bs == 2 and new_nb > 32767:
        new_bs = 4

    # ボーン参照の解決
    for bb in bones:
        bb["parent"] = obj2new[id(bb["_parent_obj"])] if bb["_parent_obj"] is not None else -1
        bb["app_par"] = obj2new[id(bb["_app_par_obj"])] if bb["_app_par_obj"] is not None else -1
        if bb["_orig_id"] is not None:
            if bb["flags"] & 1:
                bb["tail_bone"] = remap(bb["tail_bone"])
            if bb["ik_info"] is not None:
                bb["ik_info"][0] = remap(bb["ik_info"][0])
                for lk in bb["ik_info"][3]:
                    lk[0] = remap(lk[0])

    # モーフ以降のセクションをパースしてボーン参照を再マップ
    # モーフ
    morph_chunks = []
    if o + 4 <= len(data):
        nm = u("i")
        morph_chunks.append(struct.pack("<i", nm))
        for _ in range(nm):
            m_n1, m_n2 = rtext(), rtext()
            panel, mtype, cnt = u("B"), u("B"), u("i")
            morph_chunks.append(wtext(m_n1) + wtext(m_n2) + struct.pack("<BBi", panel, mtype, cnt))
            if mtype == 2:  # ボーンモーフ
                for _ in range(cnt):
                    bi_m = remap(ridx(bs))
                    rest = data[o:o + 28]
                    o += 28
                    morph_chunks.append(widx(bi_m, new_bs) + rest)
            else:
                st = {0: mps + 4, 1: vs + 12, 3: vs + 16, 4: vs + 16, 5: vs + 16,
                      6: vs + 16, 7: vs + 16, 8: ms + 113, 9: mps + 4, 10: rbs + 25}[mtype]
                morph_chunks.append(data[o:o + cnt * st])
                o += cnt * st

    # 表示枠
    disp_chunks = []
    if o + 4 <= len(data):
        nd = u("i")
        # 追加ボーン用の「準標準」枠を1つ足す
        disp_chunks.append(struct.pack("<i", nd + 1))
        for _ in range(nd):
            dn1, dn2 = rtext(), rtext()
            sp, ecnt = u("B"), u("i")
            disp_chunks.append(wtext(dn1) + wtext(dn2) + struct.pack("<Bi", sp, ecnt))
            for _ in range(ecnt):
                et = u("B")
                if et == 0:
                    disp_chunks.append(struct.pack("<B", 0) + widx(remap(ridx(bs)), new_bs))
                else:
                    disp_chunks.append(struct.pack("<B", et) + data[o:o + mps])
                    o += mps
        # 追加した準標準ボーンの表示枠
        disp_chunks.append(wtext("準標準") + wtext("SemiStandard") + struct.pack("<Bi", 0, len(added_names)))
        for anm in added_names:
            ai_idx = obj2new[id(find_obj(anm))]
            disp_chunks.append(struct.pack("<B", 0) + widx(ai_idx, new_bs))

    # 剛体 (関連ボーン index のみ再マップ / 残りは61バイト: 1+2+1+12+12+12+4*5+1)
    rb_chunks = []
    if o + 4 <= len(data):
        nrb = u("i")
        rb_chunks.append(struct.pack("<i", nrb))
        for _ in range(nrb):
            rn1, rn2 = rtext(), rtext()
            rbi = remap(ridx(bs))
            rest = data[o:o + 61]
            o += 61
            rb_chunks.append(wtext(rn1) + wtext(rn2) + widx(rbi, new_bs) + rest)

    # 残り (ジョイント・ソフトボディ等) はボーン参照無しのためそのまま保持
    tail_raw = data[o:]

    # ヘッダ再構築
    g_out = list(g)
    g_out[5] = new_bs
    out = bytearray()
    out += b"PMX " + struct.pack("<fB", ver, len(g_out)) + bytes(g_out)
    out += info_raw

    # 頂点再構築
    out += struct.pack("<i", nv)
    for vhead, wt, wdata, edge in verts:
        out += vhead + struct.pack("<B", wt)
        if wt == 0:
            out += widx(remap(wdata[0]), new_bs)
        elif wt == 1:
            out += widx(remap(wdata[0]), new_bs) + widx(remap(wdata[1]), new_bs) + struct.pack("<f", wdata[2])
        elif wt in (2, 4):
            for bi_v in wdata[0]:
                out += widx(remap(bi_v), new_bs)
            out += wdata[1]
        else:  # SDEF
            out += widx(remap(wdata[0]), new_bs) + widx(remap(wdata[1]), new_bs) + struct.pack("<f", wdata[2]) + wdata[3]
        out += edge

    out += mid_raw

    # ボーン再構築
    out += struct.pack("<i", new_nb)
    for bb in bones:
        out += wtext(bb["name"]) + wtext(bb["name_e"])
        out += struct.pack("<3f", *bb["pos"])
        out += widx(bb["parent"], new_bs)
        out += struct.pack("<iH", bb["layer"], bb["flags"])
        if bb["flags"] & 1:
            out += widx(bb["tail_bone"], new_bs)
        else:
            out += struct.pack("<3f", *bb["tail_off"])
        if bb["flags"] & 0x300:
            out += widx(bb["app_par"], new_bs) + struct.pack("<f", bb["app_rate"])
        if bb["flags"] & 0x400:
            out += struct.pack("<3f", *bb["fixed_axis"])
        if bb["flags"] & 0x800:
            out += bb["local_axis"]
        if bb["flags"] & 0x2000:
            out += struct.pack("<i", bb["ext_par"])
        if bb["flags"] & 0x20:
            ik_t, ik_loop, ik_rad, links = bb["ik_info"]
            out += widx(ik_t, new_bs) + struct.pack("<ifi", ik_loop, ik_rad, len(links))
            for lb, lim, lim_raw in links:
                out += widx(lb, new_bs) + struct.pack("<B", lim) + lim_raw

    for ch in morph_chunks:
        out += ch
    for ch in disp_chunks:
        out += ch
    for ch in rb_chunks:
        out += ch
    out += tail_raw

    if out_path is None:
        base, ext = os.path.splitext(pmx_path)
        out_path = base + "_semi" + (ext or ".pmx")
    with open(out_path, "wb") as f:
        f.write(out)
    log("[準標準ボーン追加] %d本を追加して出力しました: %s (%s)" % (
        len(added_names), out_path, ", ".join(added_names)))
    return out_path, added_names


# ---------------------------------------------------------------- カプセル
class Cap:
    def __init__(self, name, bone, a_l, b_l, r, k):
        self.name, self.bone, self.a_l, self.b_l, self.r, self.k = name, bone, a_l, b_l, r, k


def _mk_cap(name, pmx, bone, A, B, V, tlo, thi, min_verts=15):
    axis = B - A
    L2 = float(np.dot(axis, axis))
    if L2 < 1e-8:
        return None
    t = ((V - A) @ axis) / L2
    sel = (t >= tlo) & (t < thi)
    if sel.sum() < min_verts:
        return None
    Vs, ts = V[sel], t[sel]
    rel = Vs - (A[None] + ts[:, None] * axis[None])
    # 前後(±Z)・左右(±X)の非対称性(胸の張り出し等)を実頂点の中心オフセットとして反映し、
    # 「胸でめり込むのに背中で離れすぎる」誤差を抑える
    x_lo, x_hi = float(np.percentile(rel[:, 0], 8)), float(np.percentile(rel[:, 0], 92))
    z_lo, z_hi = float(np.percentile(rel[:, 2], 8)), float(np.percentile(rel[:, 2], 92))
    cx = 0.5 * (x_lo + x_hi)
    cz = 0.5 * (z_lo + z_hi)
    rx = max(0.5 * (x_hi - x_lo), 0.05)
    rz = max(0.5 * (z_hi - z_lo), 0.05)
    r = (rx + rz) / 2 * 0.94
    k = np.array([r / rx, 1.0, r / rz])
    bp = pmx.bones[bone]["pos"]
    off = np.array([cx, 0.0, cz])
    return Cap(name, bone, A + axis * tlo + off - bp, A + axis * thi + off - bp, r, k)


def build_capsules(pmx):
    """適用先PMXの頂点ウェイトのみから胴体・胸部・スカート・頭の衝突形状を生成"""
    caps = []
    P = lambda n: (pmx.idx(n) if pmx.idx(n) is not None else None)
    pos = lambda i: pmx.bones[i]["pos"]
    dom_names = np.array([pmx.bones[d]["name"] if 0 <= d < len(pmx.bones) else "" for d in pmx.vdom])
    V = pmx.vpos
    ub, ub2, neck, lb, head = P("上半身"), P("上半身2"), P("首"), P("下半身"), P("頭")

    def verts_of(names=(), contains=()):
        m = np.isin(dom_names, list(names))
        for c in contains:
            m |= np.array([c in n for n in dom_names])
        return V[m]

    if ub is not None and neck is not None:
        # 独立した胸部・装飾ボーン(左胸/右胸/胸/chest/リボン等)にウェイトが振られた頂点も胴体形状に含める
        Vt = verts_of(["上半身", "上半身2"], contains=["胸", "chest", "Chest", "リボン", "ribbon"])
        chain = [ub, ub2, neck] if ub2 is not None else [ub, neck]
        for i in range(len(chain) - 1):
            segs = [(0.0, 0.5), (0.5, 1.0)] if (ub2 is None or i == len(chain) - 2) else [(0.0, 1.0)]
            for j, (lo, hi) in enumerate(segs):
                c = _mk_cap("torso%d_%d" % (i, j), pmx, chain[i], pos(chain[i]), pos(chain[i + 1]), Vt, lo, hi)
                if c:
                    caps.append(c)
    if lb is not None:
        knees = [P("左ひじ".replace("ひじ", "ひざ")), P("右ひざ")]
        knees = [k for k in knees if k is not None]
        if knees:
            B = np.mean([pos(k) for k in knees], axis=0)
            Vs = verts_of(["下半身"], contains=["スカート", "skirt", "Skirt", "ドレス", "dress", "Dress"])
            for j, (lo, hi) in enumerate([(0.0, 0.35), (0.35, 0.7), (0.7, 1.0)]):
                c = _mk_cap("skirt%d" % j, pmx, lb, pos(lb), B, Vs, lo, hi)
                if c:
                    caps.append(c)
    if head is not None:
        Vh = verts_of(["頭"])
        if len(Vh) >= 15:
            c0 = np.median(Vh, axis=0)
            r = float(np.percentile(np.linalg.norm(Vh - c0, axis=1), 80)) * 0.95
            caps.append(Cap("head", head, c0 - pos(head), c0 - pos(head), r, np.ones(3)))
    return caps


# ---------------------------------------------------------------- 動く衝突形状(反対側の腕など)
class DynCap:
    """フレームごとに動くカプセル(線分 A-B と半径 r)。owner の腕自身は無視される"""

    def __init__(self, owner, A, B, r, is_hand=False):
        self.owner, self.A, self.B, self.r, self.is_hand = owner, A, B, r, bool(is_hand)


def seg_query(P, A, B, R, sign):
    """点群 P[n,3] と線分 A-B[n,3] (半径 R) の貫通量と押し出しベクトル"""
    ab = B - A
    t = np.clip(np.sum((P - A) * ab, axis=1) / np.maximum(np.sum(ab * ab, axis=1), 1e-9), 0.0, 1.0)
    v = P - (A + t[:, None] * ab)
    dist = np.sqrt(np.einsum("ij,ij->i", v, v))
    pen = R - dist
    dirn = v / np.maximum(dist, 1e-6)[:, None]
    deg = dist < 1e-6
    if deg.any():
        dirn[deg] = np.array([sign, 0.0, 0.0])
    return pen, dirn * pen[:, None]


def arm_consts(pmx, side):
    """腕ボーン長・太さ・手オフセットなどの定数をPMXから計測する (PMX単位でキャッシュ)"""
    cache = getattr(pmx, "_arm_consts_cache", None)
    if cache is None:
        cache = pmx._arm_consts_cache = {}
    if side in cache:
        return cache[side]
    res = _arm_consts_impl(pmx, side)
    cache[side] = res
    return res


def _arm_consts_impl(pmx, side):
    ia, ie, iw = pmx.idx(side + "腕"), pmx.idx(side + "ひじ"), pmx.idx(side + "手首")
    P = lambda i: pmx.bones[i]["pos"]
    V, dom = pmx.vpos, pmx.vdom

    def radius(bone, a, b, dflt):
        m = dom == bone
        if m.sum() < 10:
            return dflt
        Vs = V[m]
        ab = b - a
        t = np.clip(((Vs - a) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
        d = np.linalg.norm(Vs - (a + t[:, None] * ab[None]), axis=1)
        return max(float(np.percentile(d, 85)) * 0.9, 0.05)

    r_up = radius(ia, P(ia), P(ie), 0.25)
    r_fore = radius(ie, P(ie), P(iw), 0.2)
    par = [b["parent"] for b in pmx.bones]
    desc = []
    for i in range(len(par)):
        j, k = i, 0
        while j >= 0 and k < len(par):
            if j == iw:
                desc.append(i)
                break
            j, k = par[j], k + 1
    Vh = V[np.isin(dom, desc)]
    W0 = P(iw)
    fdir = W0 - P(ie)
    fdir = fdir / max(float(np.linalg.norm(fdir)), 1e-9)
    if len(Vh) >= 10:
        rel = Vh - W0
        d = np.linalg.norm(rel, axis=1)
        tip = Vh[d >= np.percentile(d, 90)].mean(axis=0) - W0
        cen = rel.mean(axis=0)
        ax = tip / max(float(np.linalg.norm(tip)), 1e-9)
        perp = np.linalg.norm(rel - ((rel @ ax)[:, None] * ax[None]), axis=1)
        r_hand = max(float(np.percentile(perp, 75)) * 0.9, 0.06)
    else:
        tip, cen, r_hand = fdir * 0.9, fdir * 0.45, 0.12
    return {"r_up": r_up, "r_fore": r_fore, "r_hand": r_hand, "cen": cen, "tip": tip}


def qmul_batch(a, b):
    """[N,4] 同士のクォータニオン積"""
    ax, ay, az, aw = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx, by, bz, bw = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], axis=1)


def qscale_batch(q, rate):
    """クォータニオン列 [N,4] の回転角を rate 倍にする (PMX 付与親用)"""
    if abs(rate) < 1e-7:
        return np.tile([0.0, 0.0, 0.0, 1.0], (len(q), 1))
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), EPS)
    q = np.where((q[:, 3:4] < 0), -q, q)
    if rate < 0:
        q = np.concatenate([-q[:, :3], q[:, 3:4]], axis=1)
        rate = -rate
    v = q[:, :3]
    vn = np.linalg.norm(v, axis=1)
    ang = np.arctan2(vn, np.clip(q[:, 3], -1.0, 1.0)) * rate
    ax = v / np.maximum(vn, EPS)[:, None]
    out = np.concatenate([ax * np.sin(ang)[:, None], np.cos(ang)[:, None]], axis=1)
    ident = np.tile([0.0, 0.0, 0.0, 1.0], (len(q), 1))
    return np.where((vn < 1e-7)[:, None], ident, out)


def mid_chain_rot(pmx, top_idx, child_idx, ctx):
    """top_idx と child_idx の間にある中間ボーン(腕捩・手捩など)の合成ローカル回転 [F,3,3] を返す"""
    chain = []
    cur = pmx.bones[child_idx]["parent"]
    steps = 0
    while cur >= 0 and cur != top_idx and steps < len(pmx.bones):
        chain.append(cur)
        cur = pmx.bones[cur]["parent"]
        steps += 1
    F = ctx.F
    R = np.broadcast_to(np.eye(3), (F, 3, 3)).copy()
    if cur != top_idx or not chain:
        return R
    for i in reversed(chain):
        if i in ctx.LR:
            R = np.einsum("fij,fjk->fik", R, ctx.LR[i])
    return R


def arm_geometry(pmx, side, tracks, ctx, F, qa=None, qe=None, qw=None):
    """腕の肩・ひじ・手首・指先の全フレームのワールド位置と回転行列を返す (腕捩・手捩も反映)"""
    n_arm, n_elb, n_wr = side + "腕", side + "ひじ", side + "手首"
    ia, ie, iw = pmx.idx(n_arm), pmx.idx(n_elb), pmx.idx(n_wr)
    if None in (ia, ie, iw):
        return None
    ident = np.tile([0.0, 0.0, 0.0, 1.0], (F, 1))
    qa = (tracks[n_arm].sample(F)[1] if n_arm in tracks else ident) if qa is None else qa
    qe = (tracks[n_elb].sample(F)[1] if n_elb in tracks else ident) if qe is None else qe
    qw = (tracks[n_wr].sample(F)[1] if n_wr in tracks else ident) if qw is None else qw
    S0, E0, W0 = pmx.bones[ia]["pos"], pmx.bones[ie]["pos"], pmx.bones[iw]["pos"]
    par = pmx.bones[ia]["parent"]
    if par < 0 or par not in ctx.WR:
        return None
    Rp = ctx.WR[par]
    R_mid1 = mid_chain_rot(pmx, ia, ie, ctx)   # 腕捩など
    R_mid2 = mid_chain_rot(pmx, ie, iw, ctx)   # 手捩など
    S = ctx.WP[par] + np.einsum("fij,j->fi", Rp, S0 - pmx.bones[par]["pos"])
    Ra = np.einsum("fij,fjk->fik", Rp, q2m_batch(qa))
    Ra_eff = np.einsum("fij,fjk->fik", Ra, R_mid1)
    Rf = np.einsum("fij,fjk->fik", Ra_eff, q2m_batch(qe))
    Rf_eff = np.einsum("fij,fjk->fik", Rf, R_mid2)
    E = S + np.einsum("fij,j->fi", Ra, E0 - S0)
    T = E + np.einsum("fij,j->fi", Rf, W0 - E0)
    Rw = np.einsum("fij,fjk->fik", Rf_eff, q2m_batch(qw))
    K = arm_consts(pmx, side)
    tipv = np.einsum("fij,j->fi", Rw, K["tip"])
    cenv = np.einsum("fij,j->fi", Rw, K["cen"])
    return {"S": S, "E": E, "T": T, "tipv": tipv, "cenv": cenv, "K": K, "Ra": Ra, "Rf": Rf, "Rw": Rw}


# ---------------------------------------------------------------- 実メッシュ 3D SDF (符号付き距離場)
class BoneSDF:
    """ボーンローカル空間の実メッシュ 3D 符号付き距離場 (距離 + 外向き法線勾配の三線形補間)"""

    def __init__(self, bone, name, bmin, bmax, sdf, grad, center):
        self.bone = int(bone)
        self.name = str(name)
        self.bmin = np.asarray(bmin, dtype=np.float64)
        self.bmax = np.asarray(bmax, dtype=np.float64)
        self.sdf = np.asarray(sdf, dtype=np.float32)          # [rx, ry, rz] (内側<0, 外側>0)
        self.grad = np.asarray(grad, dtype=np.float32)        # [rx, ry, rz, 3] 正規化外向き法線
        self.center = np.asarray(center, dtype=np.float64)
        self.shape = np.array(self.sdf.shape, dtype=np.float64)
        self.span = np.maximum(self.bmax - self.bmin, 1e-6)
        self.inv_step = (self.shape - 1.0) / self.span

    def query(self, loc, side_sign=1.0, grad_dist=None):
        """ボーンローカル点群 loc[n,3] の (距離[n], 外向き法線[n,3], 有効マスク[n]) を返す

        grad_dist を指定すると、距離がそれ未満の点だけ勾配(三線形補間)を計算し、
        遠い点は中心方向フォールバックにする (押し出しに使われない点の高速化)。
        """
        n = len(loc)
        dist = np.full(n, 1e6, dtype=np.float64)
        nrm = np.zeros((n, 3), dtype=np.float64)
        inside_box = np.all((loc >= self.bmin[None]) & (loc <= self.bmax[None]), axis=1)
        if not inside_box.any():
            return dist, nrm, inside_box
        pts = loc[inside_box]
        u = (pts - self.bmin[None]) * self.inv_step[None]
        u = np.clip(u, 0.0, self.shape[None] - 1.0001)
        i0 = u.astype(np.int32)
        f = u - i0
        i1 = i0 + 1
        x0, y0, z0 = i0[:, 0], i0[:, 1], i0[:, 2]
        x1, y1, z1 = i1[:, 0], i1[:, 1], i1[:, 2]
        fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
        wx0, wx1 = 1.0 - fx, fx
        wy0, wy1 = 1.0 - fy, fy
        wz0, wz1 = 1.0 - fz, fz

        s = self.sdf
        d = (
            s[x0, y0, z0] * (wx0 * wy0 * wz0) + s[x1, y0, z0] * (wx1 * wy0 * wz0)
            + s[x0, y1, z0] * (wx0 * wy1 * wz0) + s[x1, y1, z0] * (wx1 * wy1 * wz0)
            + s[x0, y0, z1] * (wx0 * wy0 * wz1) + s[x1, y0, z1] * (wx1 * wy0 * wz1)
            + s[x0, y1, z1] * (wx0 * wy1 * wz1) + s[x1, y1, z1] * (wx1 * wy1 * wz1)
        )
        near = np.ones(len(pts), dtype=bool) if grad_dist is None else (d < float(grad_dist))
        gv = np.zeros((len(pts), 3), dtype=np.float64)
        if near.any():
            ni = np.where(near)[0]
            g = self.grad
            gv[ni] = (
                g[x0[ni], y0[ni], z0[ni]] * (wx0[ni] * wy0[ni] * wz0[ni])[:, None]
                + g[x1[ni], y0[ni], z0[ni]] * (wx1[ni] * wy0[ni] * wz0[ni])[:, None]
                + g[x0[ni], y1[ni], z0[ni]] * (wx0[ni] * wy1[ni] * wz0[ni])[:, None]
                + g[x1[ni], y1[ni], z0[ni]] * (wx1[ni] * wy1[ni] * wz0[ni])[:, None]
                + g[x0[ni], y0[ni], z1[ni]] * (wx0[ni] * wy0[ni] * wz1[ni])[:, None]
                + g[x1[ni], y0[ni], z1[ni]] * (wx1[ni] * wy0[ni] * wz1[ni])[:, None]
                + g[x0[ni], y1[ni], z1[ni]] * (wx0[ni] * wy1[ni] * wz1[ni])[:, None]
                + g[x1[ni], y1[ni], z1[ni]] * (wx1[ni] * wy1[ni] * wz1[ni])[:, None]
            )
        gn = np.sqrt(np.einsum("ij,ij->i", gv, gv))
        bad = gn < 1e-4
        if bad.any():
            rad = pts[bad] - self.center[None]
            rn = np.linalg.norm(rad, axis=1)
            fb = np.where((rn > 1e-6)[:, None], rad / np.maximum(rn, 1e-9)[:, None],
                          np.array([side_sign, 0.0, 0.0])[None])
            gv[bad] = fb
            gn[bad] = 1.0
        gv = gv / np.maximum(gn, 1e-9)[:, None]
        dist[inside_box] = d
        nrm[inside_box] = gv
        return dist, nrm, inside_box


def build_bone_sdfs(pmx, caps, res=26):
    """PMX の実頂点群から、各衝突ボーンのローカル 3D 符号付き距離場(SDF)を自動構築する。

    円柱カプセル近似と異なり、胸・リボン・フリル・スカート・髪の実際の凹凸に沿った
    正確な距離と連続的な押し出し法線を提供する。
    """
    if len(pmx.vpos) < 40 or not caps:
        return []
    # 衝突対象ボーンごとに、自身＋胸/ドレス/スカート/頭装飾などの子孫ボーン頂点をまとめる
    cap_bones = {}
    for c in caps:
        cap_bones.setdefault(c.bone, c.name)

    # 子孫ボーンを最も近い衝突親ボーンへ紐付け (腕・脚・手・指は除外)
    skip_kw = ("腕", "ひじ", "手", "指", "足", "ひざ", "つま先", "肩", "目", "IK", "ＩＫ")
    nb = len(pmx.bones)
    owner_map = {}
    for bi in range(nb):
        if bi in cap_bones:
            owner_map[bi] = bi
            continue
        nm = pmx.bones[bi]["name"]
        if any(k in nm for k in skip_kw):
            continue
        cur = pmx.bones[bi]["parent"]
        depth = 0
        while cur >= 0 and depth < 8:
            if cur in cap_bones:
                owner_map[bi] = cur
                break
            if any(k in pmx.bones[cur]["name"] for k in skip_kw):
                break
            cur = pmx.bones[cur]["parent"]
            depth += 1

    V, dom = pmx.vpos, pmx.vdom
    sdfs = []
    for bi, cname in cap_bones.items():
        bset = [k for k, v in owner_map.items() if v == bi]
        mask = np.isin(dom, bset)
        if int(mask.sum()) < 40:
            continue
        origin = pmx.bones[bi]["pos"]
        loc = V[mask] - origin[None]
        # 外れ値頂点(極端に飛んだ装飾など)を 1%〜99% でクリップした安全範囲
        lo = np.percentile(loc, 1.0, axis=0)
        hi = np.percentile(loc, 99.0, axis=0)
        span = hi - lo
        if float(span.max()) < 0.25:
            continue
        pad = max(0.55, float(span.max()) * 0.22)
        bmin = lo - pad
        bmax = hi + pad
        ext = np.maximum(bmax - bmin, 1e-4)
        # 最長辺を res に合わせた等方ボクセル (最低 12 セル)
        step = float(ext.max()) / float(max(res - 1, 8))
        dims = np.clip(np.ceil(ext / step).astype(int) + 1, 10, res + 4)
        bmax = bmin + (dims - 1) * step

        occ = np.zeros(tuple(dims), dtype=bool)
        idx = np.clip(np.round((loc - bmin[None]) / step).astype(int), 0, dims[None] - 1)
        occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        # 薄い殻メッシュでも穴が開かないよう 1ボクセル膨張＋軸別スライス＆3Dの穴埋め
        solid = binary_dilation(occ, iterations=1)
        for y in range(dims[1]):
            if solid[:, y, :].any():
                solid[:, y, :] = binary_fill_holes(solid[:, y, :])
        # 注意: Z方向スライスの穴埋めは腰のくびれ(胸/リボンとスカートの間)を埋めて
        # 手が前へ押し出される原因になるため行わない。3D穴埋めは閉じた内部のみ埋める。
        solid = binary_fill_holes(solid)
        if not solid.any():
            continue

        d_out = distance_transform_edt(~solid) * step
        d_in = distance_transform_edt(solid) * step
        # 1ボクセル膨張分を差し引き実メッシュ表面(=0)へ合わせる
        surf_off = 1.0 * step if cname.startswith("skirt") else 0.85 * step
        sdf = (d_out - d_in + surf_off).astype(np.float32)
        # スカートはプリーツの凹凸に指が引っかからないよう、法線だけガウス平滑化したグレーズドSDFを使う
        sdf_for_grad = sdf
        if cname.startswith("skirt"):
            sdf_for_grad = gaussian_filter1d(
                gaussian_filter1d(gaussian_filter1d(sdf, 1.0, axis=0), 1.0, axis=1), 1.0, axis=2
            ).astype(np.float32)
        gx, gy, gz = np.gradient(sdf_for_grad, step, step, step)
        grad = np.stack([gx, gy, gz], axis=-1).astype(np.float32)
        gn = np.linalg.norm(grad, axis=-1, keepdims=True)
        grad = np.where(gn > 1e-5, grad / np.maximum(gn, 1e-5), 0.0)
        sdfs.append(BoneSDF(bi, cname, bmin, bmax, sdf, grad, loc.mean(axis=0)))
    return sdfs


# ---------------------------------------------------------------- FK(全フレーム一括)
class Context:
    """全フレームの祖先FK(付与親含む)とカプセル・実メッシュSDFのワールド変換を事前計算"""

    def __init__(self, pmx, tracks, F, caps, arm_ancestor_bones, use_sdf=True,
                 sdfs=None, sdf_res=26):
        self.pmx, self.F, self.caps = pmx, F, caps
        if not use_sdf:
            self.sdfs = []
        elif sdfs is not None:
            self.sdfs = sdfs          # ビューア等で構築済みSDFを再利用 (ブロックごとの再構築を回避)
        else:
            self.sdfs = build_bone_sdfs(pmx, caps, res=sdf_res)
        self.sdf_bones = {s.bone for s in self.sdfs}
        need = set()
        nb = len(pmx.bones)

        def add_chain(i):
            stack = [i]
            while stack:
                cur = stack.pop()
                if cur is None or cur < 0 or cur >= nb or cur in need:
                    continue
                need.add(cur)
                b = pmx.bones[cur]
                if b["parent"] >= 0:
                    stack.append(b["parent"])
                ap = b.get("app_par", -1)
                if ap >= 0 and (b.get("app_rot") or b.get("app_pos")):
                    stack.append(ap)

        for c in caps:
            add_chain(c.bone)
        for i in arm_ancestor_bones:
            add_chain(i)
        head = pmx.idx("頭")
        if head is not None:
            add_chain(head)

        # 親および付与親が先に計算されるトポロジカル順を作る (循環参照ガード付き)
        order, state = [], {}

        def visit(i):
            st = state.get(i, 0)
            if st != 0:
                return
            state[i] = 1
            b = pmx.bones[i]
            p = b["parent"]
            if p >= 0 and p in need:
                visit(p)
            ap = b.get("app_par", -1)
            if ap >= 0 and ap in need and (b.get("app_rot") or b.get("app_pos")):
                visit(ap)
            state[i] = 2
            order.append(i)

        for i in sorted(need):
            visit(i)

        self.WR, self.WP, self.LR, self.LQ, self.LP = {}, {}, {}, {}, {}
        ident_q = np.tile([0.0, 0.0, 0.0, 1.0], (F, 1))
        for i in order:
            b = pmx.bones[i]
            nm = b["name"]
            if nm in tracks:
                tp, tq = tracks[nm].sample(F)
            else:
                tp, tq = np.zeros((F, 3)), ident_q.copy()
            ap = b.get("app_par", -1)
            rate = b.get("app_rate", 0.0)
            if ap >= 0 and abs(rate) > 1e-7:
                if b.get("app_rot") and ap in self.LQ:
                    tq = qmul_batch(tq, qscale_batch(self.LQ[ap], rate))
                if b.get("app_pos") and ap in self.LP:
                    tp = tp + self.LP[ap] * rate
            self.LQ[i], self.LP[i] = tq, tp
            Rl = q2m_batch(tq)
            self.LR[i] = Rl
            p = b["parent"]
            rest = b["pos"]
            if p >= 0 and p in self.WR:
                off = rest - pmx.bones[p]["pos"]
                self.WR[i] = np.einsum("fij,fjk->fik", self.WR[p], Rl)
                self.WP[i] = self.WP[p] + np.einsum("fij,fj->fi", self.WR[p], off[None] + tp)
            else:
                self.WR[i] = Rl
                self.WP[i] = rest[None] + tp
        self.head_y = self.WP[head][:, 1] if head is not None else np.full(F, 1e9)
        self.margin = 0.05
        self.dyn = []
        self.ext_dyn = []
        self.hand_pair_mask = None

    def set_arm_dyn(self, side, g):
        """腕 g (arm_geometry の結果) を side の動く障害物として登録(同じ腕自身は無視)"""
        self.dyn = [d for d in self.dyn if d.owner != side]
        if not hasattr(self, "orig_arm_mid"):
            self.orig_arm_mid = {}
        if not hasattr(self, "orig_arm_seg"):
            self.orig_arm_seg = {}
        if not hasattr(self, "cur_arm_seg"):
            self.cur_arm_seg = {}
        # 初回登録時(未補正の元姿勢)の前腕線分を記憶し、トポロジー(四面体符号付き体積)保存に使う
        if side not in self.orig_arm_mid:
            self.orig_arm_mid[side] = 0.5 * (g["E"] + g["T"])
        if side not in self.orig_arm_seg:
            self.orig_arm_seg[side] = (g["E"].copy(), g["T"].copy())
        self.cur_arm_seg[side] = (g["E"].copy(), g["T"].copy())
        K = g["K"]
        self.dyn.append(DynCap(side, g["S"], g["E"], K["r_up"], is_hand=False))
        self.dyn.append(DynCap(side, g["E"], g["T"], K["r_fore"], is_hand=False))
        self.dyn.append(DynCap(side, g["T"], g["T"] + g["tipv"], K["r_hand"], is_hand=True))

    def enforce_arm_topology(self, side, Ew, Tw, fidx):
        """3Dトポロジー制約: 左右前腕の四面体符号付き体積 V = det(T1-E1, E2-E1, T2-E1) の符号を
        元VMDと一致させ、体(SDF)や相手腕から押されても上下・表裏が入れ替わらないよう射影する。
        両手合わせ保護区間(hand_pair_mask)は手を上下にズラさないため除外する。"""
        other = "右" if side == "左" else "左"
        orig_seg = getattr(self, "orig_arm_seg", {})
        cur_seg = getattr(self, "cur_arm_seg", {})
        if side not in orig_seg or other not in orig_seg or other not in cur_seg:
            return Ew, Tw
        E1_0, T1_0 = orig_seg[side][0][fidx], orig_seg[side][1][fidx]
        E2_0, T2_0 = orig_seg[other][0][fidx], orig_seg[other][1][fidx]
        # 元姿勢で両前腕が近接・交差しているフレームのみトポロジー制約を適用 (両手合わせ区間は除外)
        mid_d0 = np.linalg.norm(0.5 * (E1_0 + T1_0) - 0.5 * (E2_0 + T2_0), axis=1)
        v0 = np.einsum("ij,ij->i", T1_0 - E1_0, np.cross(E2_0 - E1_0, T2_0 - E1_0))
        active = (mid_d0 < 2.6) & (np.abs(v0) > 0.08)
        if getattr(self, "hand_pair_mask", None) is not None:
            active = active & (~self.hand_pair_mask[fidx])
        if not active.any():
            return Ew, Tw
        E2, T2 = cur_seg[other][0][fidx], cur_seg[other][1][fidx]
        E1, T1 = Ew.copy(), Tw.copy()
        s0 = np.sign(v0)
        # 符号反転(入れ替わり)だけを防ぎ、上下が大きく離れないよう最小マージンを控えめにする
        v_min = np.minimum(np.abs(v0) * 0.12, 0.08)
        for _ in range(3):
            gT = np.cross(E2 - E1, T2 - E1)             # dV / dT1
            gE = np.cross(T2 - T1, E2 - T1)             # dV / dE1
            vc = np.einsum("ij,ij->i", T1 - E1, gT)
            viol = active & ((s0 * vc) < v_min)
            if not viol.any():
                break
            dv = (v_min - s0 * vc)
            denom = np.sum(gE * gE + gT * gT, axis=1) + 1e-6
            lam = np.where(viol, (s0 * dv) / denom, 0.0)
            dE = gE * lam[:, None]
            dT = gT * lam[:, None]
            # 1回の射影で極端に飛ばないよう安全クリップ
            nE = np.linalg.norm(dE, axis=1)
            nT = np.linalg.norm(dT, axis=1)
            dE = np.where((nE > 0.18)[:, None], dE * (0.18 / np.maximum(nE, 1e-9))[:, None], dE)
            dT = np.where((nT > 0.18)[:, None], dT * (0.18 / np.maximum(nT, 1e-9))[:, None], dT)
            E1 = E1 + dE
            T1 = T1 + dT
        return E1, T1

    def cap_query(self, P, fidx, side_sign, extra=0.0, exclude=None, is_hand_pt=False):
        """点群 P[n,3] (フレーム fidx[n]) の最大貫通量と押し出しベクトルを返す (実メッシュSDF・バッチ対応)"""
        n = len(fidx)
        best = np.full(n, -1e9)
        push = np.zeros((n, 3))
        extra_v = np.asarray(extra, dtype=np.float64)
        # 1) 実メッシュ 3D SDF による高精度判定 (胸・フリル・衣装・頭の真の形状に沿う)
        for s in self.sdfs:
            R = self.WR[s.bone][fidx]
            O = self.WP[s.bone][fidx]
            loc = np.einsum("nji,nj->ni", R, P - O)
            grad_thr = self.margin + float(np.max(extra_v)) + (0.05 if s.name.startswith("skirt") else 0.0) + 0.02
            dist, nrm_l, valid = s.query(loc, side_sign, grad_dist=grad_thr)
            if not valid.any():
                continue
            is_skirt = s.name.startswith("skirt")
            is_head = (s.name == "head")
            # スカートは物理剛体のめくれを防ぐため腕半径100%+外側オフセット0.05を適用。
            # 頭(髪・帽子・耳当て込みで大きい)は腕半径の上乗せを15%に抑え、頭上拍手がY字に開くのを防ぐ。
            ex_scale = 1.0 if is_skirt else (0.15 if is_head else 0.40)
            skirt_pad = 0.05 if is_skirt else 0.0
            pen = self.margin + extra_v * ex_scale + skirt_pad - dist
            upd = valid & (pen > best)
            if upd.any():
                best = np.where(upd, pen, best)
                n_u = nrm_l[upd]
                if is_skirt:
                    # 前方(-Z)への押し出し過多を抑え、外側(±X)への接線すべり成分を混ぜる
                    slide = np.array([side_sign * 0.35, 0.0, 0.0], dtype=np.float64)
                    tan = slide[None] - np.sum(slide[None] * n_u, axis=1, keepdims=True) * n_u
                    n_u = n_u + tan * 0.65
                    n_u = n_u / np.maximum(np.linalg.norm(n_u, axis=1, keepdims=True), 1e-6)
                pl = n_u * pen[upd, None]
                push[upd] = np.einsum("nij,nj->ni", R[upd], pl)
        # 2) SDF 未対応ボーン (頂点数不足または --no-sdf 時) はカプセルで評価
        for c in self.caps:
            if c.bone in self.sdf_bones:
                continue
            R = self.WR[c.bone][fidx]
            O = self.WP[c.bone][fidx]
            loc = np.einsum("nji,nj->ni", R, P - O) - c.a_l[None]
            ls = loc * c.k[None]
            bs = (c.b_l - c.a_l) * c.k
            bb = float(np.dot(bs, bs))
            t = np.clip(ls @ bs / bb, 0, 1) if bb > 1e-9 else np.zeros(n)
            d = ls - t[:, None] * bs[None]
            dist = np.sqrt(np.einsum("ij,ij->i", d, d))
            pen = c.r + self.margin + extra_v - dist
            dirn = d / np.maximum(dist, 1e-6)[:, None]
            deg = dist < 1e-6
            if deg.any():
                dirn[deg] = np.array([side_sign, 0.0, 0.0])
            pl = dirn * pen[:, None] / c.k[None]
            pw = np.einsum("nij,nj->ni", R, pl)
            upd = pen > best
            best = np.where(upd, pen, best)
            push[upd] = pw[upd]
        keep_hp = self.hand_pair_mask[fidx] if self.hand_pair_mask is not None else None
        hand_mask = np.asarray(is_hand_pt, dtype=bool)
        orig_mids = getattr(self, "orig_arm_mid", {})
        for d in self.dyn:
            if exclude is not None and d.owner == exclude:
                continue
            # 反対側の腕との交差時は、腕組み等の密着ポーズを無理に引き剥がさないよう
            # 腕判定点のパッドを d.r*0.35 までに抑える(手・指は extra_v をそのまま使用)
            if hand_mask.ndim == 0:
                eff_ex = extra_v if bool(hand_mask) else np.minimum(extra_v, d.r * 0.35)
            else:
                eff_ex = np.where(hand_mask, extra_v, np.minimum(extra_v, d.r * 0.35))
            pd, ph = seg_query(P, d.A[fidx], d.B[fidx], d.r + eff_ex + self.margin, side_sign)
            # 腕組み等で上下・前後が入れ替わるのを防ぐため、元VMDの相対順序(Y/Z)と逆向きの押し出しを反転補正
            if exclude in orig_mids and d.owner in orig_mids:
                rel0 = orig_mids[exclude][fidx] - orig_mids[d.owner][fidx]
                ph = ph.copy()
                hi_y = rel0[:, 1] > 0.06
                lo_y = rel0[:, 1] < -0.06
                ph[hi_y, 1] = np.abs(ph[hi_y, 1])
                ph[lo_y, 1] = -np.abs(ph[lo_y, 1])
                fr_z = rel0[:, 2] < -0.06
                bk_z = rel0[:, 2] > 0.06
                ph[fr_z, 2] = -np.abs(ph[fr_z, 2])
                ph[bk_z, 2] = np.abs(ph[bk_z, 2])
            # 両手合わせ保護は「手・指どうし」だけに限定し、前腕・上腕どうしの交差貫通は確実に回避する
            if keep_hp is not None and d.is_hand:
                if hand_mask.ndim == 0:
                    if bool(hand_mask):
                        pd = np.where(keep_hp, -1e9, pd)
                else:
                    pd = np.where(keep_hp & hand_mask, -1e9, pd)
            upd = pd > best
            best = np.where(upd, pd, best)
            push[upd] = ph[upd]
        # 複数モデル対応: 他モデルの体・頭・スカート・腕カプセルとの相互干渉回避
        for d in self.ext_dyn:
            fi = np.minimum(fidx, len(d.A) - 1)
            pd, ph = seg_query(P, d.A[fi], d.B[fi], d.r + self.margin + extra_v, side_sign)
            upd = pd > best
            best = np.where(upd, pd, best)
            push[upd] = ph[upd]
        return best, push


def detect_sustained_mask(cond, min_frames=4, pad=2):
    """連続して min_frames 以上 True が続く区間だけを抽出し、前後 pad フレームを余白展開した bool マスクを返す"""
    c = np.asarray(cond, dtype=bool)
    F = len(c)
    out = np.zeros(F, dtype=bool)
    if F == 0 or not c.any():
        return out
    i = 0
    while i < F:
        if not c[i]:
            i += 1
            continue
        j = i
        while j < F and c[j]:
            j += 1
        if (j - i) >= min_frames:
            out[max(0, i - pad):min(F, j + pad)] = True
        i = j
    return out


# ---------------------------------------------------------------- 手首のみ回転区間
def detect_wrist_only_spin_masks(qa, qe, qw, wrist_y, head_y, win=4,
                                 still_deg=3.0, spin_deg=15.0):
    """元VMDで腕・ひじがほぼ静止し、手首だけ回っている頭上区間の bool マスク"""
    F = len(qa)
    base = np.arange(F)

    def dev(q):
        m = np.zeros(F)
        for k in range(-win, win + 1):
            j = np.clip(base + k, 0, F - 1)
            d = np.abs(np.sum(q * q[j], axis=1))
            m = np.maximum(m, 2 * np.arccos(np.clip(d, 0, 1)))
        return np.degrees(m)

    return (dev(qa) < still_deg) & (dev(qe) < still_deg) & (dev(qw) > spin_deg) & (wrist_y > head_y)


# ---------------------------------------------------------------- AI判断
def find_model(explicit=None):
    cands = []
    if explicit:
        cands.append(explicit)
    if os.environ.get("MMD_FIX_MODEL"):
        cands.append(os.environ["MMD_FIX_MODEL"])
    dirs = []
    if getattr(sys, "_MEIPASS", None):
        dirs.append(os.path.join(sys._MEIPASS, "models"))
    dirs.append(os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "models"))
    dirs.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
    for d in dirs:
        if os.path.isdir(d):
            cands += [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".gguf")]
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


# ダウンロード可能なGGUFモデル候補 (古めのPCでも動きやすい軽量モデルを上位に配置)
MODEL_CHOICES = [
    ("SmolLM2-135M (超軽量・約0.1GB・古めのPC向け)", "SmolLM2-135M-Instruct-Q4_K_M.gguf",
     "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf"),
    ("Qwen2.5-0.5B (軽量・約0.4GB・推奨)", "qwen2.5-0.5b-instruct-q4_k_m.gguf",
     "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"),
    ("Qwen2.5-1.5B (標準・約1.0GB)", "qwen2.5-1.5b-instruct-q4_k_m.gguf",
     "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"),
    ("Qwen2.5-3B (高精度・約2.0GB)", "qwen2.5-3b-instruct-q4_k_m.gguf",
     "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf"),
    ("Qwen2.5-7B (会話向け・約4.7GB・GPU推奨)", "qwen2.5-7b-instruct-q4_k_m.gguf",
     "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q4_k_m.gguf"),
    ("Qwen2.5-14B (高性能・約9.0GB・メモリ16GB以上+GPU推奨)", "qwen2.5-14b-instruct-q4_k_m.gguf",
     "https://huggingface.co/Qwen/Qwen2.5-14B-Instruct-GGUF/resolve/main/qwen2.5-14b-instruct-q4_k_m.gguf"),
    ("Gemma 3 4B (Google製・約2.5GB)", "google_gemma-3-4b-it-Q4_K_M.gguf",
     "https://huggingface.co/bartowski/google_gemma-3-4b-it-GGUF/resolve/main/google_gemma-3-4b-it-Q4_K_M.gguf"),
    ("Gemma 3 12B (Google製・会話向け・約7.3GB・GPU推奨)", "google_gemma-3-12b-it-Q4_K_M.gguf",
     "https://huggingface.co/bartowski/google_gemma-3-12b-it-GGUF/resolve/main/google_gemma-3-12b-it-Q4_K_M.gguf"),
]


def models_dir():
    """モデルの保存先 (exe化時は exe の隣の models フォルダ)"""
    base = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
    d = os.path.join(base, "models")
    os.makedirs(d, exist_ok=True)
    return d


def list_models():
    """見つかった .gguf のフルパス一覧"""
    dirs = [models_dir()]
    if getattr(sys, "_MEIPASS", None):
        dirs.append(os.path.join(sys._MEIPASS, "models"))
    out = []
    for d in dirs:
        if os.path.isdir(d):
            out += [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".gguf")]
    return out


def download_model(url, filename, log, progress=None):
    """GGUFモデルを models フォルダへダウンロード (途中経過は log/progress へ)"""
    import urllib.request
    dest = os.path.join(models_dir(), filename)
    tmp = dest + ".part"
    log("[モデル] ダウンロード開始: " + url)
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        got, last = 0, -1
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if total:
                pct = int(got * 100 / total)
                if pct != last and pct % 5 == 0:
                    last = pct
                    log("[モデル] %d%% (%d / %d MB)" % (pct, got >> 20, total >> 20))
                if progress:
                    progress(got, total)
    os.replace(tmp, dest)
    log("[モデル] 保存しました: " + dest)
    return dest


import threading as _threading
import time as _time

_LLM_CACHE = {}
_LLM_LOCK = _threading.Lock()
_LLM_BROKEN = False
LAST_RUN_META = {}


class _Timer:
    """フェーズごとの所要秒数を [TIME] ログへ出力しつつ辞書へ記録する軽量タイマー"""

    def __init__(self, log):
        self.log = log
        self.t0 = _time.perf_counter()
        self.t_start = self.t0
        self.laps = {}
        self.total_sec = 0.0

    def lap(self, name):
        now = _time.perf_counter()
        dt = round(now - self.t0, 3)
        self.laps[name] = dt
        self.log("[TIME] %-24s: %.2fs" % (name, dt))
        self.t0 = now

    def total(self):
        self.total_sec = round(_time.perf_counter() - self.t_start, 3)
        self.log("[TIME] %-24s: %.2fs" % ("合計処理時間", self.total_sec))


def cpu_has_avx2():
    """内蔵AI(llama.cpp 既定ビルド)に必要な AVX2 の有無。判定不能なら True (読み込みを試す)"""
    try:
        if sys.platform == "win32":
            import ctypes
            return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))   # PF_AVX2_INSTRUCTIONS_AVAILABLE
        if os.path.isfile("/proc/cpuinfo"):
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
                return "avx2" in f.read()
    except Exception:  # noqa: BLE001
        pass
    return True


def detect_pc_env():
    """PCのCPUコア数・メモリ容量(GB)・AVX2対応を調べ、推奨モデルのインデックスを返す"""
    cores = os.cpu_count() or 4
    ram_gb = 8.0
    try:
        if sys.platform == "win32":
            import ctypes

            class MEMSTAT(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            st = MEMSTAT()
            st.dwLength = ctypes.sizeof(MEMSTAT)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                ram_gb = st.ullTotalPhys / (1024 ** 3)
        elif os.path.isfile("/proc/meminfo"):
            with open("/proc/meminfo", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        ram_gb = int(line.split()[1]) / (1024 ** 2)
                        break
    except Exception:  # noqa: BLE001
        pass
    avx2 = cpu_has_avx2()
    if ram_gb < 8.0 or cores <= 4:
        rec = 0   # SmolLM2-135M (超軽量)
    elif ram_gb < 16.0:
        rec = 1   # Qwen2.5-0.5B (軽量)
    elif ram_gb < 32.0:
        rec = 2   # Qwen2.5-1.5B (標準)
    else:
        rec = 3   # Qwen2.5-3B (高精度)
    return {"cores": cores, "ram_gb": round(ram_gb, 1), "avx2": avx2, "recommended_idx": rec}


_SPECS_CACHE = None


def app_root_dir():
    """アプリ本体(exe またはスクリプト)が置かれているルートフォルダを返す"""
    return os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))


def collect_pc_specs():
    """Betaテスト用: OS・CPU・メモリ・GPU・実行環境などのPCスペック表を軽量取得する(キャッシュあり)"""
    global _SPECS_CACHE
    if _SPECS_CACHE is not None:
        return dict(_SPECS_CACHE)
    import platform
    import subprocess
    env = detect_pc_env()
    cpu_name = platform.processor() or platform.machine() or "Unknown"
    gpus = []
    try:
        if sys.platform == "win32":
            # レジストリからCPU名を高速取得
            try:
                import winreg
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                    val, _ = winreg.QueryValueEx(k, "ProcessorNameString")
                    if val:
                        cpu_name = str(val).strip()
            except Exception:  # noqa: BLE001
                pass
            # GPU名をタイムアウト付きで取得 (画面を出さず実行)
            try:
                kw = {"stdout": subprocess.PIPE, "stderr": subprocess.DEVNULL, "timeout": 2.5, "text": True}
                kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                r = subprocess.run(
                    ["powershell", "-NoProfile", "-Command",
                     "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join ' | '"],
                    **kw,
                )
                if r.returncode == 0 and r.stdout.strip():
                    gpus = [g.strip() for g in r.stdout.strip().split("|") if g.strip()]
            except Exception:  # noqa: BLE001
                pass
        elif os.path.isfile("/proc/cpuinfo"):
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        cpu_name = line.split(":", 1)[1].strip()
                        break
    except Exception:  # noqa: BLE001
        pass
    specs = {
        "app_version": "MotionTuning Beta V.1.1",
        "os": "%s %s (%s)" % (platform.system(), platform.release(), platform.machine()),
        "cpu": cpu_name,
        "cores": env["cores"],
        "avx2": env["avx2"],
        "ram_gb": env["ram_gb"],
        "gpu": ", ".join(gpus) if gpus else "未検出/オンボード",
        "runtime": "PyInstaller EXE" if getattr(sys, "frozen", False) else ("Python " + platform.python_version()),
        "llama_server": os.path.basename(find_llama_server() or "") or "未導入",
    }
    _SPECS_CACHE = dict(specs)
    return specs


def format_pc_specs(specs):
    """PCスペック辞書をログ先頭用の見やすいスペック表テキストへ整形する"""
    lines = [
        "================ PCスペック表 (Betaテスト記録) ================",
        "アプリ   : %s (%s)" % (specs.get("app_version", ""), specs.get("runtime", "")),
        "OS       : %s" % specs.get("os", ""),
        "CPU      : %s (%dスレッド / AVX2: %s)" % (
            specs.get("cpu", ""), specs.get("cores", 0), "対応" if specs.get("avx2") else "非対応"),
        "メモリ   : %.1f GB" % float(specs.get("ram_gb", 0.0)),
        "GPU      : %s" % specs.get("gpu", ""),
        "AIエンジン: %s" % specs.get("llama_server", ""),
        "=============================================================",
    ]
    return "\n".join(lines)


def save_beta_record(log_dir, ts, specs, run_meta, error=None):
    """Betaテストの1実行分(スペック・入力体型・設定・動作内訳・処理時間・結果)を学習用JSONへ保存する"""
    os.makedirs(log_dir, exist_ok=True)
    rec = {
        "schema": "motiontuning_beta_v1",
        "timestamp": ts,
        "specs": specs,
        "status": "error" if error else "ok",
        "error": str(error) if error else None,
        "run": run_meta or {},
    }
    path = os.path.join(log_dir, "MotionTuning_%s.beta.json" % ts)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
    return path


def summarize_beta_learning(log_dir, diag=None, max_files=60):
    """Logフォルダ内の過去Beta記録(*.beta.json)を読み込み、体型が近い成功設定・注意傾向を学習サマリとして返す"""
    if not log_dir or not os.path.isdir(log_dir):
        return None
    files = sorted(
        (os.path.join(log_dir, fn) for fn in os.listdir(log_dir) if fn.endswith(".beta.json")),
        reverse=True,
    )[:max_files]
    if not files:
        return None
    sk_t = float(diag.get("skirt_ratio", 0.35)) if diag else 0.35
    arm_t = float(diag.get("arm_to_torso", 1.0)) if diag else 1.0
    scored = []
    for p in files:
        try:
            with open(p, encoding="utf-8") as f:
                obj = json.load(f)
            if obj.get("status") != "ok":
                continue
            run = obj.get("run") or {}
            prof = run.get("pmx_profile") or {}
            st = run.get("settings") or {}
            arms = run.get("arms") or {}
            if not arms or not st:
                continue
            # 貫通削減率と滑らかさ(最大変化速度)から品質スコアを算出
            pen_bef = sum(int(a.get("pen_frames_before", 0)) for a in arms.values())
            pen_aft = sum(int(a.get("pen_frames_after", 0)) for a in arms.values())
            max_rem = max((float(a.get("pen_after", 0.0)) for a in arms.values()), default=0.0)
            max_spd = max((float(a.get("max_step_deg", 0.0)) for a in arms.values()), default=0.0)
            red_ratio = (pen_bef - pen_aft) / float(max(1, pen_bef))
            # 体型類似度 (近いほど高スコア)
            d_sk = abs(float(prof.get("skirt_ratio", sk_t)) - sk_t)
            d_arm = abs(float(prof.get("arm_to_torso", arm_t)) - arm_t)
            sim = 1.0 / (1.0 + 3.0 * d_sk + 1.5 * d_arm)
            # 滑らかさペナルティ (15°/f超の急跳ねは減点)
            spd_pen = max(0.0, (max_spd - 10.0) * 0.03)
            score = sim * (red_ratio - 0.35 * max_rem - spd_pen)
            scored.append({
                "score": round(score, 3),
                "sim": round(sim, 2),
                "pmx": run.get("pmx_name", ""),
                "vmd": run.get("vmd_name", ""),
                "settings": st,
                "pen_before": pen_bef,
                "pen_after": pen_aft,
                "max_rem": round(max_rem, 3),
                "max_step_deg": round(max_spd, 1),
                "total_sec": run.get("total_sec", 0.0),
            })
        except Exception:  # noqa: BLE001
            continue
    if not scored:
        return None
    scored.sort(key=lambda x: x["score"], reverse=True)
    best = scored[0]
    lines = [
        "過去のBeta実行ログ %d 件を学習参照しました。" % len(scored),
        "最も好結果だった近縁事例 (%s + %s): 貫通 %d→%df / 最大速度 %.1f°/f / 所要 %.1f秒" % (
            best["pmx"], best["vmd"], best["pen_before"], best["pen_after"],
            best["max_step_deg"], float(best["total_sec"])),
        "その時の設定: margin=%.2f, deep=%.2f, smooth=%.1f, lead=%df, max_angle=%.0f°, motion_scale=%.2f, arm_stance=%.1f°" % (
            float(best["settings"].get("margin", 0.05)),
            float(best["settings"].get("deep", 0.60)),
            float(best["settings"].get("smooth", 2.0)),
            int(best["settings"].get("lead", 8)),
            float(best["settings"].get("max_angle", 45.0)),
            float(best["settings"].get("motion_scale", 1.0)),
            float(best["settings"].get("arm_stance_deg", 0.0)),
        ),
    ]
    return {
        "count": len(scored),
        "best": best,
        "top3": scored[:3],
        "summary_text": "\n".join(lines),
    }


def user_prefs_path(log_dir):
    return os.path.join(log_dir, "user_prefs.json")


def load_user_memory(log_dir):
    """ユーザーの普段の好みメモとフレーム修正学習履歴(Log/user_prefs.json)を読み込む"""
    empty = {"schema": "motiontuning_prefs_v1", "preferences": [], "frame_feedbacks": []}
    if not log_dir:
        return empty
    p = user_prefs_path(log_dir)
    if not os.path.isfile(p):
        return empty
    try:
        with open(p, encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict):
            obj.setdefault("schema", "motiontuning_prefs_v1")
            obj.setdefault("preferences", [])
            obj.setdefault("frame_feedbacks", [])
            return obj
    except Exception:  # noqa: BLE001
        pass
    return empty


def save_user_memory(log_dir, mem):
    if not log_dir:
        return None
    os.makedirs(log_dir, exist_ok=True)
    p = user_prefs_path(log_dir)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(mem, f, ensure_ascii=False, indent=2)
    return p


def clear_user_memory(log_dir):
    p = user_prefs_path(log_dir)
    if os.path.isfile(p):
        try:
            os.remove(p)
        except OSError:
            pass


def record_user_preference(log_dir, text, sliders=None):
    """ユーザーが伝えた普段の好みを Log/user_prefs.json へ永続保存する"""
    t = str(text or "").strip()
    if not t or not log_dir:
        return False
    mem = load_user_memory(log_dir)
    prefs = [p for p in mem.get("preferences", []) if p.get("note") != t]
    entry = {"note": t}
    if isinstance(sliders, dict):
        entry["sliders"] = {k: sliders[k] for k in (
            "smooth", "lead", "margin", "max_angle", "motion_scale",
            "deep", "max_step", "max_accel", "arm_stance_deg", "mocap") if k in sliders}
    prefs.append(entry)
    mem["preferences"] = prefs[-20:]
    save_user_memory(log_dir, mem)
    return True


def parse_frame_range(text):
    """日本語の要望から対象フレーム番号(単体または範囲)を抽出する。見つからなければ None"""
    if not text:
        return None
    m = re.search(r"(\d+)\s*(?:[-〜~～]\s*(\d+))?\s*(?:f|F|フレーム|フレ)", text)
    if not m:
        return None
    a = int(m.group(1))
    b = int(m.group(2)) if m.group(2) else a
    if a > b:
        a, b = b, a
    return (a, b)


def apply_frame_feedback(dec_path, user_msg, log_dir=None):
    """処理完了後の『○○フレームがおかしい』フィードバックを解析し、
    該当区間の .decisions.json の採用率をピンポイント修正＋学習履歴へ保存する。"""
    fr = parse_frame_range(user_msg)
    if fr is None:
        return None
    fa, fb = fr
    t = user_msg
    # 症状の分類
    if any(k in t for k in ("めり込", "貫通", "突き抜", "当た", "めくれ", "捲れ", "ぶつか")):
        kind = "more_avoid"
        kind_jp = "回避を強化(めり込み・当たり対策)"
    elif any(k in t for k in ("カク", "ガタ", "跳ね", "急", "震え")):
        kind = "smoother"
        kind_jp = "動きを滑らかに緩和(カクつき・跳ね対策)"
    else:
        kind = "less_avoid"
        kind_jp = "過度な回避を抑えて元ポーズ寄りへ修正"

    updated_keys = []
    matched_motions = []
    has_dec = bool(dec_path and os.path.isfile(dec_path))
    if has_dec:
        try:
            with open(dec_path, encoding="utf-8") as f:
                dec = json.load(f)
            segs = dec.get("segments", [])
            for seg in segs:
                ft = seg.get("features") or {}
                sa = int(ft.get("start", -9999))
                sb = int(ft.get("end", -9999))
                # 指定フレームと重なる区間(前後15f余裕)を対象とする
                if sb < fa - 15 or sa > fb + 15:
                    continue
                old_w = float(seg.get("ai_weight", seg.get("weight", 0.7)))
                if kind == "more_avoid":
                    new_w = 1.0
                elif kind == "smoother":
                    new_w = round(min(old_w, 0.65), 2)
                else:
                    new_w = round(max(0.20, old_w - 0.35), 2)
                seg["ai_weight"] = new_w
                seg["weight"] = new_w
                seg["source"] = "user_fix"
                updated_keys.append("%s (%.2f→%.2f)" % (seg.get("key", "%d-%d" % (sa, sb)), old_w, new_w))
                if seg.get("motion"):
                    matched_motions.append(seg["motion"])
            if updated_keys:
                with open(dec_path, "w", encoding="utf-8") as f:
                    json.dump(dec, f, ensure_ascii=False, indent=1)
        except Exception:  # noqa: BLE001
            updated_keys = []

    if log_dir:
        mem = load_user_memory(log_dir)
        fbs = mem.get("frame_feedbacks", [])
        fbs.append({
            "frames": [fa, fb],
            "note": user_msg.strip(),
            "kind": kind,
            "motions": sorted(set(matched_motions)),
            "updated_segments": len(updated_keys),
        })
        mem["frame_feedbacks"] = fbs[-30:]
        save_user_memory(log_dir, mem)

    return {
        "frames": (fa, fb),
        "kind": kind,
        "kind_jp": kind_jp,
        "updated_keys": updated_keys,
        "has_dec": has_dec,
    }


def summarize_user_memory(log_dir):
    """記憶しているユーザーの好みメモとフレーム修正学習のサマリを返す"""
    mem = load_user_memory(log_dir)
    prefs = mem.get("preferences", [])
    fbs = mem.get("frame_feedbacks", [])
    if not prefs and not fbs:
        return None
    lines = []
    if prefs:
        lines.append("【記憶している普段の好み】")
        for p in prefs[-6:]:
            lines.append("・" + str(p.get("note", "")))
    if fbs:
        lines.append("【過去のフレーム修正フィードバック学習 (%d件)】" % len(fbs))
        for fb in fbs[-4:]:
            fr = fb.get("frames", [0, 0])
            fr_s = ("%df" % fr[0]) if fr[0] == fr[1] else ("%d-%df" % (fr[0], fr[1]))
            lines.append("・%s: %s" % (fr_s, str(fb.get("note", ""))))
    return {
        "pref_count": len(prefs),
        "fb_count": len(fbs),
        "preferences": prefs,
        "frame_feedbacks": fbs,
        "summary_text": "\n".join(lines),
    }


def runtime_dir():
    """llama-server.exe の保存先 (exe の隣の bin フォルダ)"""
    base = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
    d = os.path.join(base, "bin")
    os.makedirs(d, exist_ok=True)
    return d


def find_llama_server():
    """同梱または bin / models フォルダ内の llama-server.exe (Linux は llama-server) を探す"""
    exe = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    dirs = [runtime_dir(), models_dir()]
    if getattr(sys, "_MEIPASS", None):
        dirs.append(os.path.join(sys._MEIPASS, "bin"))
    for d in dirs:
        p = os.path.join(d, exe)
        if os.path.isfile(p):
            return p
    return None


def download_llama_runtime(kind, log, progress=None):
    """公式 ggml-org/llama.cpp Releases (直近8件) から Windows用バイナリ(vulkan または cpu)を取得して bin/ へ展開"""
    import urllib.request
    import zipfile
    api = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=8"
    log("[AIエンジン] 公式 llama.cpp のリリース一覧を確認中...")
    req = urllib.request.Request(api, headers={"User-Agent": "MMD-Collision-Fixer-v5"})
    with urllib.request.urlopen(req, timeout=30) as r:
        rels = json.loads(r.read().decode("utf-8"))
    keys = ("win-vulkan-x64.zip",) if kind == "vulkan" else (
        "win-cpu-x64.zip", "win-avx2-x64.zip", "win-noavx-x64.zip",
    )
    asset = None
    for rel in rels:
        for k in keys:
            asset = next((a for a in rel.get("assets", []) if k in a["name"].lower()), None)
            if asset is not None:
                break
        if asset is not None:
            break
    if asset is None:
        raise RuntimeError("公式リリースに Windows用(%s)バイナリが見つかりませんでした" % kind)
    url = asset["browser_download_url"]
    dest_dir = runtime_dir()
    zpath = os.path.join(dest_dir, asset["name"] + ".part")
    log("[AIエンジン] ダウンロード開始: " + asset["name"])
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "MMD-Collision-Fixer-v5"}), timeout=120) as r, open(zpath, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        got, last = 0, -1
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if total:
                pct = int(got * 100 / total)
                if pct != last and pct % 10 == 0:
                    last = pct
                    log("[AIエンジン] %d%% (%d / %d MB)" % (pct, got >> 20, total >> 20))
                if progress:
                    progress(got, total)
    log("[AIエンジン] 展開中...")
    with zipfile.ZipFile(zpath, "r") as zf:
        for m in zf.infolist():
            bn = os.path.basename(m.filename)
            if not bn or m.is_dir():
                continue
            if bn.lower().endswith((".exe", ".dll")):
                with zf.open(m) as src, open(os.path.join(dest_dir, bn), "wb") as dst:
                    dst.write(src.read())
    try:
        os.remove(zpath)
    except OSError:
        pass
    srv = find_llama_server()
    if not srv:
        raise RuntimeError("展開後に llama-server.exe が見つかりませんでした")
    log("[AIエンジン] 導入完了: " + srv)
    return srv


class _LocalServerLLM:
    """公式 llama-server.exe をローカル(127.0.0.1)で起動し Llama互換の create_chat_completion を提供"""

    def __init__(self, server_exe, model_path, use_gpu=True):
        import atexit
        import socket
        import subprocess
        import threading
        import time
        import urllib.request

        self.proc = None
        self._err_tail = []

        def _drain_stderr(pipe, tail):
            try:
                for line in iter(pipe.readline, b""):
                    tail.append(line.decode("utf-8", "replace"))
                    if len(tail) > 20:
                        del tail[:-20]
            except Exception:  # noqa: BLE001
                pass
            finally:
                try:
                    pipe.close()
                except Exception:  # noqa: BLE001
                    pass

        n_thr = str(max(2, (os.cpu_count() or 4) // 2))
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = "http://127.0.0.1:%d/v1/chat/completions" % port
        health = "http://127.0.0.1:%d/health" % port
        cmd = [server_exe, "-m", model_path, "--host", "127.0.0.1", "--port", str(port),
               "-c", "8192", "-t", n_thr, "-ngl", "99" if use_gpu else "0"]
        kw = {"stdout": subprocess.DEVNULL, "stderr": subprocess.PIPE}
        if sys.platform == "win32":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        self._err_tail = []
        self.proc = subprocess.Popen(cmd, **kw)
        # stderr をバックグラウンドで常時ドレインし、Windowsパイプバッファ満杯によるデッドロックを防止
        t_drain = threading.Thread(target=_drain_stderr, args=(self.proc.stderr, self._err_tail), daemon=True)
        t_drain.start()
        atexit.register(self.close)
        t0 = time.time()
        while time.time() - t0 < 30.0:
            if self.proc.poll() is not None:
                t_drain.join(timeout=0.5)
                err = "".join(self._err_tail)[-300:].strip()
                raise RuntimeError("llama-server起動失敗(code=%s): %s" % (self.proc.returncode, err))
            try:
                with urllib.request.urlopen(health, timeout=1.0) as r:
                    if r.status == 200:
                        return
            except Exception:  # noqa: BLE001
                time.sleep(0.25)
        self.close()
        raise RuntimeError("llama-serverの起動がタイムアウトしました")

    def create_chat_completion(self, messages, max_tokens=60, temperature=0.0, response_format=None, timeout=60):
        import urllib.request
        payload = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "repeat_penalty": 1.15,
            "cache_prompt": True,
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def close(self):
        if getattr(self, "proc", None) and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except Exception:  # noqa: BLE001
                pass


class AIJudge:
    """内蔵ローカルAI(公式 llama-server.exe または llama-cpp-python + GGUF)。使えなければ自動で内蔵診断へ"""

    def __init__(self, enabled, model_path, log):
        global _LLM_BROKEN
        self.log, self.llm, self.ok = log, None, False
        self.partner = None   # 合議用セカンドモデル (attach_partner で接続)
        if not enabled:
            log("[AI] 無効(--no-ai): 内蔵診断で判断します")
            return
        if _LLM_BROKEN:
            log("[AI] 前回の読み込み失敗のため内蔵診断で続行します")
            return
        path = find_model(model_path)
        if not path:
            log("[AI] GGUFモデルが見つかりません: 内蔵診断へフォールバック")
            return
        with _LLM_LOCK:
            if path in _LLM_CACHE:
                self.llm = _LLM_CACHE[path]
                self.ok = True
                self.gpu = bool(getattr(self.llm, "use_gpu", False))
                self.model_name = os.path.basename(path)
                log("[AI] 内蔵モデルを再利用: %s (%s)" % (self.model_name, "GPU/Vulkan" if self.gpu else "CPU"))
                return
            # GGUFファイル破損・未完了チェック
            try:
                sz = os.path.getsize(path)
                with open(path, "rb") as f:
                    magic = f.read(4)
                if magic != b"GGUF" or sz < 1_000_000:
                    log("[AI] GGUFファイルが破損または未完了です(%s, %d bytes)。削除して再ダウンロードしてください。" % (
                        os.path.basename(path), sz))
                    return
            except OSError as e:
                log("[AI] モデルファイルを開けません(%s): 内蔵診断で続行します" % e)
                return

            # 1) 公式 llama-server.exe があれば最優先で使用 (CPU自動判別・Vulkan GPU対応・0xc000001d回避)
            srv = find_llama_server()
            if srv:
                for use_gpu in ((True, False) if os.environ.get("MMD_CPU_ONLY") != "1" else (False,)):
                    try:
                        self.llm = _LocalServerLLM(srv, path, use_gpu=use_gpu)
                        self.llm.use_gpu = use_gpu
                        self.gpu = use_gpu
                        self.model_name = os.path.basename(path)
                        _LLM_CACHE[path] = self.llm
                        self.ok = True
                        log("[AI] 公式llama-serverで読み込みました: %s (%s)" % (
                            self.model_name, "GPU/Vulkan" if use_gpu else "CPU"))
                        return
                    except Exception as e:  # noqa: BLE001
                        log("[AI] llama-server(%s)試行失敗: %s" % ("GPU" if use_gpu else "CPU", e))

        # 2) llama-cpp-python へフォールバック
        if not cpu_has_avx2():
            _LLM_BROKEN = True
            log("[AI] このCPUはAVX2非対応のため既定のllama-cpp-pythonを動かせません。"
                "GUIの『環境別セットアップ』から公式AIエンジン(CPU版)を導入するか、内蔵診断で続行してください。")
            return

        # Windowsで日本語パスが原因の 0xe06d7363 を防ぐため 8.3 短パスへ変換
        load_path = path
        if sys.platform == "win32" and not path.isascii():
            try:
                import ctypes
                buf = ctypes.create_unicode_buffer(1024)
                if ctypes.windll.kernel32.GetShortPathNameW(path, buf, 1024) > 0:
                    load_path = buf.value
            except Exception:  # noqa: BLE001
                pass

        if sys.platform == "win32":
            cand_dirs = []
            if getattr(sys, "_MEIPASS", None):
                cand_dirs.append(os.path.join(sys._MEIPASS, "llama_cpp", "lib"))
            try:
                import importlib.util
                sp = importlib.util.find_spec("llama_cpp")
                if sp and sp.origin:
                    cand_dirs.append(os.path.join(os.path.dirname(sp.origin), "lib"))
            except Exception:  # noqa: BLE001
                pass
            for d in cand_dirs:
                if os.path.isdir(d):
                    try:
                        os.add_dll_directory(d)
                    except Exception:  # noqa: BLE001
                        pass
                    if d not in os.environ.get("PATH", ""):
                        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")

        cpp_logs = []
        try:
            import ctypes
            import llama_cpp
            from llama_cpp import Llama
            log_cb_ref = None
            if hasattr(llama_cpp, "llama_log_set") and hasattr(llama_cpp, "llama_log_callback"):
                def _cb(level, text, _ud):
                    if level >= 3 and text:
                        cpp_logs.append(text.decode("utf-8", "replace").strip())
                log_cb_ref = llama_cpp.llama_log_callback(_cb)
                llama_cpp.llama_log_set(log_cb_ref, ctypes.c_void_p())

            can_gpu = False
            if os.environ.get("MMD_CPU_ONLY") != "1":
                fn_gpu = getattr(llama_cpp, "llama_supports_gpu_offload", None)
                if callable(fn_gpu):
                    try:
                        can_gpu = bool(fn_gpu())
                    except Exception:  # noqa: BLE001
                        can_gpu = False
            attempts = []
            if can_gpu:
                attempts.append((True, -1, True))
            attempts += [(False, 0, True), (False, 0, False)]
            last_err = None
            for use_gpu, ngl, mmap in attempts:
                try:
                    self.llm = Llama(model_path=load_path, n_ctx=4096, n_threads=os.cpu_count() or 4,
                                     n_gpu_layers=ngl, use_mmap=mmap, verbose=False)
                    self.gpu = use_gpu
                    last_err = None
                    break
                except BaseException as ex:  # noqa: BLE001
                    if isinstance(ex, KeyboardInterrupt):
                        raise
                    last_err = ex
                    if "0xc000001d" in str(ex) or "-1073741795" in str(ex):
                        break
            if last_err is not None:
                raise last_err
            _LLM_CACHE[path] = self.llm
            self.ok = True
            log("[AI] 内蔵モデルを読み込みました: %s (%s)" % (
                os.path.basename(path), "GPU併用" if self.gpu else "CPU"))
        except BaseException as e:  # noqa: BLE001
            if isinstance(e, KeyboardInterrupt):
                raise
            _LLM_BROKEN = True
            self.llm, self.ok = None, False
            es = str(e)
            detail = " / ".join(x for x in cpp_logs[-3:] if x)
            if "0xc000001d" in es or "-1073741795" in es:
                log("[AI] 既定llama-cpp-pythonがCPU非対応(0xc000001d)です。"
                    "GUIの『環境別セットアップ』から公式AIエンジン(Vulkan/CPU版)を導入すると解決します。今回は内蔵診断で続行します。")
            elif "0xe06d7363" in es or "-529697949" in es:
                log("[AI] llama.cpp内部エラー(0xe06d7363): パス=%s%s。今回は内蔵診断で続行します。" % (
                    load_path, (" / 詳細: " + detail) if detail else ""))
            elif isinstance(e, ModuleNotFoundError) and "llama_cpp" in es:
                log("[AI] 公式AIエンジンが未導入です。GUIの『環境別セットアップ』から Vulkan GPU版 または CPU版 を導入してください。今回は内蔵診断で続行します。")
            else:
                log("[AI] 読み込めないため内蔵診断で続行します(%s: %s%s)" % (
                    type(e).__name__, e, (" / 詳細: " + detail) if detail else ""))

    def predict_motion(self, pmx_prof, seg_feat):
        """PMXの体型比率と区間モーション特徴から動作種別と推奨縮小率・上限角を予測する"""
        presets = {
            "arm_cross":   (0.80, 28.0),   # 腕組み・胸前交差: 動きを縮小して元ポーズ優先
            "overhead":    (0.92, 42.0),   # 頭上動作
            "skirt_brush": (0.88, 38.0),   # スカート付近
            "fast_swing":  (0.88, 40.0),   # 素早い振り
            "normal":      (1.00, 45.0),   # 通常
        }
        if self.ok:
            msg = [
                {"role": "system", "content":
                    "あなたはMMDモーション解析AIです。PMXの体型比率と区間特徴から動作種別を "
                    "arm_cross(腕組み・両手が胸前で近い), overhead(頭上), skirt_brush(スカート付近), "
                    "fast_swing(素早い振り), normal(通常) の1つ選びJSONのみで返します。"
                    "例: {\"motion\":\"arm_cross\",\"scale\":0.82}"},
                {"role": "user", "content": json.dumps({"pmx": pmx_prof, "seg": seg_feat}, ensure_ascii=False)},
            ]
            try:
                out = self.llm.create_chat_completion(messages=msg, max_tokens=50, temperature=0.0)
                txt = out["choices"][0]["message"]["content"].lower()
                for k, (sc, ma) in presets.items():
                    if k in txt:
                        m = re.search(r"scale\"?\s*[:=]\s*([0-9]*\.?[0-9]+)", txt)
                        sc2 = float(np.clip(float(m.group(1)), 0.65, 1.0)) if m else sc
                        return k, sc2, ma, "ai"
            except Exception:  # noqa: BLE001
                pass
        # 内蔵診断ルール (PMX体型比率も加味)
        short_arm = pmx_prof.get("arm_to_torso", 1.0) < 0.78
        if seg_feat["wrist_dist"] < max(0.9, pmx_prof.get("shoulder_w", 2.0) * 0.65) and seg_feat["in_front"] > 0.4:
            return "arm_cross", (0.76 if short_arm else 0.82), 28.0, "rule"
        if seg_feat["above_head"] > 0.4:
            return "overhead", 0.92, 42.0, "rule"
        if seg_feat["near_skirt"] > 0.4:
            return "skirt_brush", (0.84 if pmx_prof.get("skirt_ratio", 0.0) > 0.45 else 0.90), 38.0, "rule"
        if seg_feat["speed"] > 0.55:
            return "fast_swing", 0.88, 40.0, "rule"
        return "normal", (0.94 if short_arm else 1.00), 45.0, "rule"

    def choose_arm_scale_mode(self, info):
        """方法Aの結果を見て、接触が多数残っていれば方法Bへ切り替えるかを判断する"""
        if self.ok:
            msg = [
                {"role": "system", "content":
                    "あなたはMMDモーション縮尺調整AIです。方法A(Y軸とひじ曲げのみ縮小)と"
                    "方法B(平均姿勢基準で全体を縮小)の貫通フレーム数を比べ、Aで接触が多数残るならB、"
                    "十分減っていればAを選びJSONのみで返します。例: {\"mode\":\"B\"}"},
                {"role": "user", "content": json.dumps(info, ensure_ascii=False)},
            ]
            try:
                out = self.llm.create_chat_completion(messages=msg, max_tokens=30, temperature=0.0)
                txt = out["choices"][0]["message"]["content"].upper()
                if "B" in txt and "A" not in txt:
                    return "B", "ai"
                if "A" in txt:
                    return "A", "ai"
            except Exception:  # noqa: BLE001
                pass
        # 内蔵診断: 方法Aでも元貫通の60%以上(かつ20f以上)残っていて、方法Bの方が明確に減るならB
        orig_n = max(info["pen_orig"], 1)
        if info["pen_A"] >= 20 and info["pen_A"] > orig_n * 0.60 and info["pen_B"] < info["pen_A"] * 0.85:
            return "B", "rule"
        return "A", "rule"

    def decide(self, feat):
        if not self.ok:
            return None
        msg = [
            {"role": "system", "content":
                "あなたはMMDモーション干渉補正の判断AIです。補正の採用率weight(0.0〜1.0)を"
                "JSONのみで返します。例: {\"weight\": 0.8}。貫通が深ければ1.0に近く、"
                "浅いのに補正の跳ねが大きければ小さくしてください。"},
            {"role": "user", "content": json.dumps(feat, ensure_ascii=False)},
        ]
        try:
            out = self.llm.create_chat_completion(messages=msg, max_tokens=40, temperature=0.0)
            txt = out["choices"][0]["message"]["content"]
            m = re.search(r"weight\"?\s*[:=]\s*([0-9]*\.?[0-9]+)", txt) or re.search(r"([0-9]*\.?[0-9]+)", txt)
            return float(np.clip(float(m.group(1)), 0.0, 1.0))
        except Exception as e:  # noqa: BLE001
            self.log("[AI] 推論できないためルールベースで続行します(%s)" % e)
            self.ok = False   # 以降の区間でも失敗を繰り返さない
            return None

    def attach_partner(self, model_path):
        """合議用の2つ目のAIモデルを接続する。

        decide (採用率) は両AIの平均、review (検品) は厳しい方、
        suggest_sliders (提案・会話) は数値の平均で合議する。
        """
        if not model_path:
            return
        p = AIJudge(True, model_path, self.log)
        if p.ok:
            self.partner = p
            self.log("[AI合議] セカンドモデルを接続しました: %s" % model_path)
        else:
            self.log("[AI合議] セカンドモデルを読み込めなかったため単独判断で続行します")

    def _chat(self, messages, max_tokens=200, temperature=0.0, json_mode=False):
        if isinstance(self.llm, _LocalServerLLM):
            # CPU推論では長文生成に数分かかることがあるため、会話系は長めに待つ
            return self.llm.create_chat_completion(messages=messages, max_tokens=max_tokens,
                                                   temperature=temperature, timeout=300)
        return self.llm.create_chat_completion(messages=messages, max_tokens=max_tokens, temperature=temperature)

    def predict_motion_batch(self, pmx_prof, sfeat_list, batch_size=12):
        """複数区間の動作種別・縮小率・上限角を幾何特徴量から高速に判定する"""
        n = len(sfeat_list)
        results = [None] * n
        short_arm = pmx_prof.get("arm_to_torso", 1.0) < 0.78
        for j in range(n):
            sf = sfeat_list[j]
            if sf["wrist_dist"] < max(0.9, pmx_prof.get("shoulder_w", 2.0) * 0.65) and sf["in_front"] > 0.4:
                results[j] = ("arm_cross", (0.88 if short_arm else 0.94), 45.0, "rule")
            elif sf["above_head"] > 0.4:
                results[j] = ("overhead", 0.95, 45.0, "rule")
            elif sf["near_skirt"] > 0.4:
                results[j] = ("skirt_brush", (0.90 if pmx_prof.get("skirt_ratio", 0.0) > 0.45 else 0.94), 42.0, "rule")
            elif sf["speed"] > 0.55:
                results[j] = ("fast_swing", 0.92, 45.0, "rule")
            else:
                results[j] = ("normal", (0.96 if short_arm else 1.00), 45.0, "rule")
        return results

    def decide_batch(self, feat_list, batch_size=12, deep_thr=DEEP_PEN_DEFAULT, max_ai_items=24):
        """採用率の合議ラッパー: セカンドモデル接続時は両AIの平均を採用する"""
        res = self._decide_batch_impl(feat_list, batch_size, deep_thr, max_ai_items)
        pt = getattr(self, "partner", None)
        if pt is None:
            return res
        res2 = pt.decide_batch(feat_list, batch_size, deep_thr, max_ai_items)
        merged = list(res)
        n_both = n_diff = 0
        for i in range(len(merged)):
            a = res[i]
            b = res2[i] if i < len(res2) else None
            if a is not None and b is not None:
                n_both += 1
                if abs(a - b) >= 0.4:
                    n_diff += 1
                merged[i] = (a + b) * 0.5
            elif a is None:
                merged[i] = b
        if n_both:
            self.log("[AI合議] decide: 両AIが判断 %d件 / 大きな不一致 %d件 (平均化して採用)" % (n_both, n_diff))
        return merged

    def _decide_batch_impl(self, feat_list, batch_size=12, deep_thr=DEEP_PEN_DEFAULT, max_ai_items=24):
        """複数区間の採用率 weight(0.0〜1.0) を推論する。
        明確な深貫通(>=deep_thr)・極浅貫通(<0.08)はスキップし、判断が微妙なグレー区間のみ最大 max_ai_items 件をAIバッチ推論する。"""
        n = len(feat_list)
        results = [None] * n
        if not self.ok or n == 0:
            return results
        # 判断が難しい中間帯(0.08 <= max_pen < deep_thr)だけを優先抽出
        gray_idx = [j for j, ft in enumerate(feat_list)
                    if 0.08 <= float(ft.get("max_pen", 0.0)) < float(deep_thr)]
        if len(gray_idx) > max_ai_items:
            # 跳ねや補正角が大きい難区間を優先して最大 max_ai_items 件に絞る
            gray_idx.sort(key=lambda j: (float(feat_list[j].get("bounce_deg", 0.0))
                                         + 0.3 * float(feat_list[j].get("max_corr_deg", 0.0))), reverse=True)
            gray_idx = sorted(gray_idx[:max_ai_items])
        if not gray_idx:
            return results
        sys_prompt = (
            "あなたはMMDモーション干渉補正の判断AIです。各区間の補正採用率weight(0.0〜1.0)を"
            "JSONオブジェクトのみで返します。貫通が深ければ1.0に近く、浅いのに跳ねが大きければ小さくしてください。"
            "形式: {\"items\":[{\"i\":0,\"weight\":0.8}]}"
        )
        for b0 in range(0, len(gray_idx), batch_size):
            if not self.ok:
                break
            sub = gray_idx[b0:b0 + batch_size]
            sub_set = set(sub)
            chunk = [{"i": j, **feat_list[j]} for j in sub]
            msg = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": json.dumps({"segs": chunk}, ensure_ascii=False)},
            ]
            try:
                out = self._chat(msg, max_tokens=min(600, 32 * len(chunk) + 64), temperature=0.0, json_mode=True)
                txt = out["choices"][0]["message"]["content"]
            except Exception as e:  # noqa: BLE001
                self.log("[AI] 推論できないためルールベースで続行します(%s)" % e)
                self.ok = False
                break
            items = None
            try:
                m = re.search(r"\{.*\}", txt, re.S)
                obj = json.loads(m.group(0) if m else txt)
                items = obj.get("items", obj) if isinstance(obj, dict) else obj
            except Exception:  # noqa: BLE001
                items = []
                for mm in re.finditer(r"\"i\"\s*:\s*(\d+)[^\{\}]*?\"weight\"\s*:\s*([0-9]*\.?[0-9]+)", txt, re.I):
                    items.append({"i": int(mm.group(1)), "weight": float(mm.group(2))})
            if isinstance(items, list):
                for it in items:
                    if not isinstance(it, dict) or "i" not in it or "weight" not in it:
                        continue
                    idx_i = int(it["i"])
                    if idx_i in sub_set:
                        results[idx_i] = float(np.clip(float(it["weight"]), 0.0, 1.0))
        return results

    def review(self, report):
        """補正後の検品レポートを見て修正方針(repush / smooth / ok)を返す"""
        if self.ok:
            msg = [
                {"role": "system", "content":
                    "あなたはMMDモーション補正の検品AIです。補正後の区間データを見て、"
                    "action を repush(貫通が残る), smooth(急な跳ね・不自然), ok(問題なし) の"
                    "いずれか1つ選びJSONのみで返します。例: {\"action\":\"repush\"}"},
                {"role": "user", "content": json.dumps(report, ensure_ascii=False)},
            ]
            try:
                out = self.llm.create_chat_completion(messages=msg, max_tokens=40, temperature=0.0)
                txt = out["choices"][0]["message"]["content"].lower()
                for act in ("repush", "smooth", "ok"):
                    if act in txt:
                        return act, "ai"
            except Exception as e:  # noqa: BLE001
                self.log("[AI] 検品推論に失敗したためルール診断へ切替(%s)" % e)
                self.ok = False
        # ルール診断フォールバック
        if report["rem_pen"] > 0.03:
            return "repush", "rule"
        if report["max_jump_deg"] > 22.0 or report["max_jerk_deg"] > 14.0:
            return "smooth", "rule"
        return "ok", "rule"

    def review_batch(self, reports, batch_size=12):
        """検品の合議ラッパー: セカンドモデル接続時は厳しい方の action を採用する"""
        res, calls = self._review_batch_impl(reports, batch_size)
        pt = getattr(self, "partner", None)
        if pt is None:
            return res, calls
        res2, calls2 = pt.review_batch(reports, batch_size)
        calls += calls2
        sev = {"ok": 0, "smooth": 1, "repush": 2}
        merged = []
        n_diff = 0
        for i in range(len(res)):
            a = res[i]
            b = res2[i] if i < len(res2) else None
            if a is not None and b is not None:
                if sev.get(a[0], 0) >= sev.get(b[0], 0):
                    merged.append(a)
                    if a[0] != b[0]:
                        n_diff += 1
                else:
                    merged.append((b[0], "ai" if "ai" in (a[1], b[1]) else "rule"))
                    n_diff += 1
            else:
                merged.append(a if a is not None else b)
        if n_diff:
            self.log("[AI合議] review: 判定が割れた %d件 (厳しい方を採用)" % n_diff)
        return merged, calls

    def _review_batch_impl(self, reports, batch_size=12):
        """複数区間の補正後検品を最大 batch_size 件ずつ一括推論する (明確区間はルールで即時スキップ)"""
        n = len(reports)
        results = [None] * n
        need_idx = []
        # 明確な区間(深い残留貫通 or 極端な跳ね)はLLM呼び出しを省略して即時確定
        for j, rep in enumerate(reports):
            if rep["rem_pen"] > 0.04:
                results[j] = ("repush", "rule")
            elif rep["max_jump_deg"] > 26.0 or rep["max_jerk_deg"] > 18.0:
                results[j] = ("smooth", "rule")
            else:
                need_idx.append(j)
        llm_calls = 0
        if self.ok and need_idx:
            sys_prompt = (
                "あなたはMMDモーション補正の検品AIです。各区間の補正後データを見て、"
                "action を repush, smooth, ok の1つ選びJSONオブジェクトのみで返します。"
                "形式: {\"items\":[{\"i\":0,\"action\":\"ok\"}]}"
            )
            for b0 in range(0, len(need_idx), batch_size):
                if not self.ok:
                    break
                sub = need_idx[b0:b0 + batch_size]
                chunk = [{"i": j, **reports[j]} for j in sub]
                msg = [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": json.dumps({"segs": chunk}, ensure_ascii=False)},
                ]
                llm_calls += 1
                try:
                    out = self._chat(msg, max_tokens=min(600, 28 * len(chunk) + 64), temperature=0.0)
                    txt = out["choices"][0]["message"]["content"]
                except Exception as e:  # noqa: BLE001
                    self.log("[AI] 検品バッチ推論に失敗したためルール診断へ切替(%s)" % e)
                    self.ok = False
                    break
                items = None
                try:
                    m = re.search(r"\{.*\}", txt, re.S)
                    obj = json.loads(m.group(0) if m else txt)
                    items = obj.get("items", obj) if isinstance(obj, dict) else obj
                except Exception:  # noqa: BLE001
                    items = []
                    for mm in re.finditer(r"\"i\"\s*:\s*(\d+)[^\{\}]*?\"action\"\s*:\s*\"(repush|smooth|ok)\"", txt, re.I):
                        items.append({"i": int(mm.group(1)), "action": mm.group(2).lower()})
                sub_set = set(sub)
                if isinstance(items, list):
                    for it in items:
                        if not isinstance(it, dict) or "i" not in it:
                            continue
                        idx_i = int(it["i"])
                        act = str(it.get("action", "")).lower().strip()
                        if idx_i in sub_set and act in ("repush", "smooth", "ok"):
                            results[idx_i] = (act, "ai")
        for j in range(n):
            if results[j] is not None:
                continue
            rep = reports[j]
            if rep["rem_pen"] > 0.03:
                results[j] = ("repush", "rule")
            elif rep["max_jump_deg"] > 22.0 or rep["max_jerk_deg"] > 14.0:
                results[j] = ("smooth", "rule")
            else:
                results[j] = ("ok", "rule")
        return results, llm_calls

    def parse_morph_note(self, note, vmd_morphs, pmx_morphs):
        """日本語メモ書きからモーフ置換・倍率・上限ルールと部位上限を抽出する(AI優先・失敗時は内蔵パーサー)"""
        if not note or not note.strip():
            return {}, {}, "none"
        if self.ok:
            msg = [
                {"role": "system", "content":
                    "あなたはMMDのモーフ調整メモをJSONへ変換するアシスタントです。"
                    "出力は必ず1つのJSONオブジェクトのみとし、説明文は書かないでください。"
                    "形式: {\"morph_map\": {\"元モーフ名\": {\"to\": \"置換先(任意)\", \"scale\": 倍率0.0-2.0(任意), \"max\": 上限0.0-2.0(任意)}}, "
                    "\"group_caps\": {\"eye_sum_max\": 数値(任意), \"eye_max\": 数値(任意), \"mouth_sum_max\": 数値(任意), \"mouth_max\": 数値(任意)}}。"
                    "感覚語は 少し控えめ=0.85, 控えめ/大きすぎ/つぶれ=0.75, かなり控えめ=0.65, 少し強め=1.15 を目安にしてください。"},
                {"role": "user", "content": json.dumps({
                    "note": note,
                    "vmd_morphs": sorted(set(vmd_morphs))[:60],
                    "pmx_morphs": sorted(set(pmx_morphs))[:80],
                }, ensure_ascii=False)},
            ]
            try:
                out = self.llm.create_chat_completion(messages=msg, max_tokens=220, temperature=0.0)
                txt = out["choices"][0]["message"]["content"].strip()
                m = re.search(r"\{.*\}", txt, re.S)
                if m:
                    obj = json.loads(m.group(0))
                    mm_raw = obj.get("morph_map", {}) if isinstance(obj, dict) else {}
                    gc_raw = obj.get("group_caps", {}) if isinstance(obj, dict) else {}
                    mm, gc = {}, {}
                    if isinstance(mm_raw, dict):
                        for k, v in mm_raw.items():
                            if not isinstance(k, str) or not isinstance(v, dict):
                                continue
                            r = {}
                            if isinstance(v.get("to"), str) and v["to"].strip():
                                r["to"] = v["to"].strip()
                            for fld in ("scale", "max"):
                                if isinstance(v.get(fld), (int, float)):
                                    r[fld] = round(float(np.clip(v[fld], 0.0, 2.0)), 3)
                            if r:
                                mm[k] = r
                    if isinstance(gc_raw, dict):
                        for fld in ("eye_sum_max", "eye_max", "mouth_sum_max", "mouth_max"):
                            if isinstance(gc_raw.get(fld), (int, float)):
                                gc[fld] = round(float(np.clip(gc_raw[fld], 0.1, 2.0)), 3)
                    if mm or gc:
                        return mm, gc, "ai"
            except Exception as e:  # noqa: BLE001
                self.log("[AI] モーフメモ解釈に失敗したため内蔵パーサーへ切替(%s)" % e)
        mm, gc = parse_morph_note_rule(note, vmd_morphs, pmx_morphs)
        return mm, gc, "rule"

    def summarize(self, stats):
        """最終AIレポートの所見文を生成する"""
        if self.ok:
            msg = [
                {"role": "system", "content":
                    "あなたはMMDモーション干渉補正の検品AIです。結果JSONを読み、"
                    "良かった点・残った注意点・次に調整すべきパラメータを日本語で3行以内に簡潔にまとめてください。"},
                {"role": "user", "content": json.dumps(stats, ensure_ascii=False)},
            ]
            try:
                out = self.llm.create_chat_completion(messages=msg, max_tokens=160, temperature=0.2)
                txt = out["choices"][0]["message"]["content"].strip()
                # 日本語のひらがなが含まれ、かつ同一トークン反復ループでない正常文のみ採用
                has_jp = bool(re.search(r"[\u3040-\u309f]", txt))
                has_loop = bool(re.search(r"(.{2,12})\1{3,}", txt))
                if txt and has_jp and not has_loop:
                    return txt, "ai"
            except Exception:  # noqa: BLE001
                pass
        notes = []
        max_rem = max((s["pen_after"] for s in stats["arms"].values()), default=0.0)
        clamped = sum(len(s["clamped_segs"]) for s in stats["arms"].values())
        if max_rem <= 0.03:
            notes.append("腕の貫通は許容範囲内(%.3f)まで解消されました。" % max_rem)
        else:
            notes.append("一部に貫通(最大 %.3f)が残っています。腕組み等で元ポーズ保護の上限(%.0f°)に当たった区間があります。" % (
                max_rem, stats["max_angle"]))
        if clamped:
            notes.append("元モーションから大きく崩れそうだった %d 区間を最大 %.0f° 以内に抑えました。" % (clamped, stats["max_angle"]))
        notes.append("急な動きが気になる場合は『なめらかさ』や『予見(f)』を上げ、腕組みを優先したい場合は『動き縮小率』や『最大補正角』を下げてください。")
        return "\n".join(notes), "rule"

    def suggest_sliders(self, diag, current, user_msg=None, history=None, learned_hint=None, user_memory=None):
        """提案・会話の合議ラッパー: 両AIとも有効なら数値提案を平均化する"""
        sl, rep, src = self._suggest_sliders_impl(diag, current, user_msg, history, learned_hint, user_memory)
        pt = getattr(self, "partner", None)
        if pt is None:
            return sl, rep, src
        sl2, rep2, src2 = pt.suggest_sliders(diag, current, user_msg, history, learned_hint, user_memory)
        if src2 != "ai":
            return sl, rep, src
        if src != "ai":
            return sl2, rep2, src2
        merged = dict(sl)
        for k, v2 in sl2.items():
            v1 = merged.get(k)
            if isinstance(v2, bool) or isinstance(v1, bool):
                merged[k] = bool(v1) or bool(v2)
            elif isinstance(v2, (int, float)) and isinstance(v1, (int, float)):
                merged[k] = (float(v1) + float(v2)) * 0.5
            elif v1 is None:
                merged[k] = v2
        self.log("[AI合議] suggest: 両AIのスライダー提案を平均化しました")
        return merged, rep, src

    def _suggest_sliders_impl(self, diag, current, user_msg=None, history=None, learned_hint=None, user_memory=None):
        """PMX/VMD診断・ユーザー要望・過去Beta学習データ・ユーザー好み記憶から推奨スライダー値と日本語説明を返す"""
        bounds = {
            "smooth": (0.0, 5.0),
            "lead": (0, 20),
            "margin": (0.0, 0.35),
            "max_angle": (15.0, 90.0),
            "motion_scale": (0.65, 1.00),
            "deep": (0.10, 2.00),
            "max_step": (1.0, 8.0),
            "max_accel": (0.3, 5.0),
            "arm_stance_deg": (-20.0, 20.0),
        }

        alias = {
            "max_step_deg": "max_step", "max_accel_deg": "max_accel",
            "arm_stance": "arm_stance_deg", "stance": "arm_stance_deg",
            "平滑化": "smooth", "予見": "lead", "マージン": "margin",
            "最大補正角": "max_angle", "深貫通": "deep",
        }

        ai_safe_bounds = {
            "smooth": (1.0, 4.5),
            "lead": (4, 16),
            "margin": (0.01, 0.20),
            "max_angle": (30.0, 75.0),
            "motion_scale": (0.80, 1.00),
            "deep": (0.30, 1.00),
            "max_step": (2.0, 7.0),
            "max_accel": (0.8, 3.5),
            "arm_stance_deg": (-12.0, 12.0),
        }

        def _clamp(d, from_ai=False):
            out = dict(current)
            norm = {}
            for k, v in d.items():
                norm[alias.get(k, k)] = v
            use_b = ai_safe_bounds if from_ai else bounds
            for k, (lo, hi) in use_b.items():
                if k in norm:
                    try:
                        v = float(norm[k])
                        # AIが誤って差分(負数)を出した場合は現在値への加減算として救済
                        if from_ai and k != "arm_stance_deg" and v < 0:
                            v = float(current.get(k, lo)) + v
                        v = max(float(lo), min(float(hi), v))
                        out[k] = int(round(v)) if k == "lead" else round(v, 2)
                    except Exception:  # noqa: BLE001
                        pass
            if "mocap" in norm:
                out["mocap"] = bool(norm["mocap"])
            return out

        jp_names = {
            "smooth": ("平滑化", "f", "動きのブレやガタつきを抑えます"),
            "lead": ("予見フレーム", "f", "接触前から早めにゆったり避け始めます"),
            "margin": ("マージン", "", "体・服・スカートとの隙間を保ちます"),
            "max_angle": ("最大補正角", "°", "元ポーズから動かせる角度の上限です"),
            "motion_scale": ("動き縮小率", "", "全体の動きの大きさを調整します"),
            "deep": ("深貫通閾値", "", "この深さ以上のめり込みを確実に回避します"),
            "max_step": ("最大速度", "°/f", "1フレームあたりの急な跳ねを抑えます"),
            "max_accel": ("加速度上限", "°/f²", "動きの急発進・急停止を滑らかにします"),
            "arm_stance_deg": ("腕の開き調整", "°", "腕を外側(+)または内側(-)へ開きます"),
            "mocap": ("モキャプ設定", "", "細かいノイズ除去と滑らか化を有効にします"),
        }

        def _is_japanese_sentence(text):
            return bool(text and re.search(r"[\u3040-\u309f]", text) and len(text.strip()) >= 8)

        def _describe_diff(before, after):
            parts = []
            for k, (label, unit, desc) in jp_names.items():
                if after.get(k) != before.get(k):
                    b_v, a_v = before.get(k), after.get(k)
                    if k == "mocap":
                        parts.append("%sを %s → %s に変更しました（%s）。" % (
                            label, "ON" if b_v else "OFF", "ON" if a_v else "OFF", desc))
                    else:
                        parts.append("%sを %s%s → %s%s に調整しました（%s）。" % (
                            label, b_v, unit, a_v, unit, desc))
            return "\n".join(parts) if parts else "現在の設定のまま維持しています。"

        is_question = bool(user_msg and any(
            q in user_msg for q in ("なぜ", "どうして", "理由", "意味", "教えて", "とは", "？", "?", "説明", "どういう")))

        ai_reply = None
        if self.ok:
            sys_prompt = (
                "あなたはMMDモーション補正ツール『MotionTuning』の親しみやすい専属チューニングAIです。\n"
                "ユーザーと自然な日本語で会話しながら、必要に応じてスライダー値を調整します。\n"
                "必ずJSONのみで返答してください。reply には必ず丁寧な日本語の文章(2〜3文)を書き、キー名や数値の羅列だけにしないでください。\n"
                "sliders には差分(+や-)ではなく変更後の最終的な数値(絶対値)だけを書きます。質問への回答など変更不要なときは sliders を空 {} にしてください。\n"
                "【回答例1: 調整依頼】\n"
                "ユーザー: スカートに手が当たってめくれます\n"
                "出力: {\"sliders\": {\"margin\": 0.10, \"arm_stance_deg\": 4.0, \"deep\": 0.40}, "
                "\"reply\": \"スカートとの接触を防ぐため、マージンを 0.10 に広げて腕の開きを +4° 外側へ調整しました。深貫通閾値も 0.40 に下げたので、スカートへめり込む前にしっかり避けるようになります。\"}\n"
                "【回答例2: 理由の質問】\n"
                "ユーザー: なぜこの数値を変更したのですか？\n"
                "出力: {\"sliders\": {}, "
                "\"reply\": \"マージンを上げることで手とスカートの間に余裕を作り、腕の開きを +4° 外側へ広げることで最初からスカートへ当たりにくくするためです。深貫通閾値を下げることで軽い接触でも確実に回避します。\"}\n"
                "調整の目安(最終的な絶対値): スカート当たり→margin:0.10, arm_stance_deg:4.0, deep:0.40, lead:10 / "
                "貫通→margin:0.09, deep:0.40 / 肩貫通→max_angle:60.0, arm_stance_deg:4.0 / "
                "浮き防止→margin:0.02 / 滑らかに→smooth:3.0, lead:12, max_step:3.5, max_accel:1.2 / "
                "腕組み保護→max_angle:35.0, motion_scale:0.90"
            )
            msgs = [{"role": "system", "content": sys_prompt}]
            ctx_txt = ("診断情報: " + json.dumps(diag, ensure_ascii=False)
                       + "\n現在スライダー: " + json.dumps(current, ensure_ascii=False))
            if learned_hint and isinstance(learned_hint, dict) and learned_hint.get("summary_text"):
                ctx_txt += "\n過去Betaログ学習データ:\n" + learned_hint["summary_text"]
            if user_memory and isinstance(user_memory, dict) and user_memory.get("summary_text"):
                ctx_txt += "\nユーザーの普段の好み・学習記憶:\n" + user_memory["summary_text"]
            msgs.append({"role": "user", "content": ctx_txt})
            if history:
                for role, text in history[-12:]:
                    msgs.append({"role": role, "content": str(text)[:1000]})
            if user_msg:
                msgs.append({"role": "user", "content": "ユーザー: " + user_msg})
            else:
                msgs.append({"role": "user", "content": "このモデルとモーションに最適な初期スライダー案と理由を日本語で提案してください。"})
            try:
                out = self._chat(msgs, max_tokens=900, temperature=0.25)
                txt = out["choices"][0]["message"]["content"]
                obj = None
                try:
                    m = re.search(r"\{.*\}", txt, re.S)
                    obj = json.loads(m.group(0) if m else txt)
                except Exception:  # noqa: BLE001
                    # JSON途中で切れた場合でも、スライダー数値と reply を正規表現でレスキュー
                    sl_r = {}
                    for k_r in list(bounds.keys()) + list(alias.keys()):
                        mm = re.search(r'"%s"\s*:\s*(-?\d+(?:\.\d+)?)' % re.escape(k_r), txt)
                        if mm:
                            sl_r[k_r] = float(mm.group(1))
                    mm_mc = re.search(r'"mocap"\s*:\s*(true|false)', txt, re.I)
                    if mm_mc:
                        sl_r["mocap"] = (mm_mc.group(1).lower() == "true")
                    mm_rep = re.search(r'"reply"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)', txt)
                    rep_r = mm_rep.group(1).replace("\\n", "\n") if mm_rep else ""
                    if sl_r or rep_r:
                        obj = {"sliders": sl_r, "reply": rep_r}
                if isinstance(obj, dict):
                    sl = obj.get("sliders", {})
                    if not isinstance(sl, dict):
                        sl = {}
                    rep = str(obj.get("reply", "")).strip()
                    clamped = _clamp(sl, from_ai=True) if sl else dict(current)
                    changed = any(clamped.get(k) != current.get(k) for k in clamped)
                    if not _is_japanese_sentence(rep):
                        rep = _describe_diff(current, clamped) if changed else ""
                    # 質問の場合はスライダー変更なしでもAIの日本語説明をそのまま返す
                    if is_question and _is_japanese_sentence(rep):
                        return clamped, rep, "ai"
                    if changed or not user_msg:
                        return clamped, (rep or _describe_diff(current, clamped)), "ai"
                    if _is_japanese_sentence(rep):
                        ai_reply = rep
                elif is_question and _is_japanese_sentence(txt):
                    # JSONでなく直接日本語で答えてくれた場合も質問ならそのまま返す
                    return dict(current), txt.strip(), "ai"
            except Exception as e:  # noqa: BLE001
                self.log("[AI] スライダー提案に失敗したため内蔵診断で応答します(%s)" % e)

        # 内蔵診断 & 日本語要望パーサー フォールバック
        s = dict(current)
        reasons = []
        if not user_msg:
            sk = float(diag.get("skirt_ratio", 0.0))
            avg_gap = float(diag.get("avg_key_gap", 5.0))
            arm_r = float(diag.get("arm_to_torso", 1.0))
            if avg_gap <= 1.6 and int(diag.get("frames", 0)) >= 60:
                s["mocap"] = True
                s["smooth"] = 3.0
                s["lead"] = 12
                s["max_step"] = 3.0
                s["max_accel"] = 1.0
                reasons.append("元モーションのキー密度が高い(モキャプ系)ため、ノイズ除去となめらか設定を推奨します。")
            if sk >= 0.40:
                s["margin"] = 0.04
                reasons.append("スカート比(%.2f)が大きめのため、腰前で手が浮きすぎないようマージンを 0.04 に抑えました。" % sk)
            elif sk < 0.25:
                s["margin"] = 0.06
            if arm_r >= 1.25:
                s["deep"] = 0.50
                reasons.append("胴体に対して腕が長め(腕胴比 %.2f)のため、深貫通閾値を 0.50 にして確実に回避します。" % arm_r)
            if user_memory and isinstance(user_memory, dict) and user_memory.get("preferences"):
                pref_txt = " ".join(str(p.get("note", "")) for p in user_memory["preferences"][-5:])
                applied_pref = False
                if any(k in pref_txt for k in ("なめらか", "滑らか", "ゆっくり")):
                    s["smooth"] = min(4.5, float(s.get("smooth", 2.0)) + 0.6)
                    s["lead"] = min(16, int(s.get("lead", 8)) + 2)
                    applied_pref = True
                if any(k in pref_txt for k in ("腕を開", "開き気味", "広げ")):
                    s["arm_stance_deg"] = min(12.0, float(s.get("arm_stance_deg", 0.0)) + 3.0)
                    applied_pref = True
                if any(k in pref_txt for k in ("閉じ", "内側")):
                    s["arm_stance_deg"] = max(-12.0, float(s.get("arm_stance_deg", 0.0)) - 3.0)
                    applied_pref = True
                if any(k in pref_txt for k in ("控えめ", "元ポーズ", "崩れ")):
                    s["max_angle"] = max(30.0, float(s.get("max_angle", 45.0)) - 5.0)
                    applied_pref = True
                if any(k in pref_txt for k in ("浮", "隙間")):
                    s["margin"] = max(0.02, float(s.get("margin", 0.05)) - 0.02)
                    applied_pref = True
                if any(k in pref_txt for k in ("しっかり避", "めり込", "スカート")):
                    s["margin"] = min(0.15, float(s.get("margin", 0.05)) + 0.03)
                    applied_pref = True
                if applied_pref:
                    reasons.append("記憶している『普段の好み』を初期設定に自動反映しました。")
            if not reasons:
                reasons.append("標準的な体型・モーションのため、バランスの良い標準設定をおすすめします。")
            return _clamp(s), "\n".join(reasons), "rule"

        t = user_msg
        if any(k in t for k in ("スカート", "めくれ", "捲れ", "裾")):
            s["margin"] = min(0.25, max(0.08, float(s.get("margin", 0.05)) + 0.05))
            s["deep"] = max(0.30, float(s.get("deep", 0.60)) - 0.15)
            s["arm_stance_deg"] = min(15.0, float(s.get("arm_stance_deg", 0.0)) + 4.0)
            s["lead"] = min(20, int(s.get("lead", 8)) + 2)
            msg_sk = "スカートとの接触・めくれを防ぐため、マージンを上げ、腕の開きを +4° 外へ広げ、予見フレームを増やして早めに避けるようにしました。"
            if "足" in t or "脚" in t:
                msg_sk += "\n※ 足とスカート物理によるめくれは、動き縮小率を少し下げるか、MMD側でスカートの物理設定を調整するとさらに効果的です。"
                s["motion_scale"] = max(0.85, float(s.get("motion_scale", 1.0)) - 0.06)
            reasons.append(msg_sk)
        if any(k in t for k in ("なめらか", "滑らか", "カク", "ガタ", "跳ね", "急", "ゆっくり", "不自然", "硬い")):
            s["smooth"] = min(5.0, float(s.get("smooth", 2.0)) + 0.8)
            s["lead"] = min(20, int(s.get("lead", 8)) + 3)
            s["max_step"] = max(1.5, float(s.get("max_step", 5.0)) - 1.0)
            s["max_accel"] = max(0.5, float(s.get("max_accel", 2.0)) - 0.5)
            reasons.append("平滑化・予見フレームを上げ、速度/加速度上限を抑えて滑らかにしました。")
        if any(k in t for k in ("浮", "離れ", "前に出", "隙間")):
            s["margin"] = max(0.0, float(s.get("margin", 0.05)) - 0.03)
            reasons.append("マージンを下げて体や腰の前で手が浮きにくくしました。")
        if (not any(k in t for k in ("スカート", "めくれ", "捲れ", "裾"))
                and any(k in t for k in ("めり込", "貫通", "突き抜", "当た", "ぶつか", "接触", "干渉", "引っかか", "服が厚", "フリル", "リボン", "袖", "髪", "しっかり避"))):
            s["margin"] = min(0.25, float(s.get("margin", 0.05)) + 0.04)
            s["deep"] = max(0.25, float(s.get("deep", 0.60)) - 0.15)
            reasons.append("マージンを上げ、深貫通閾値を下げて接触・めり込みを強く防ぐようにしました。")
        if any(k in t for k in ("肩", "腕上", "バンザイ", "頭上")):
            s["max_angle"] = min(70.0, max(55.0, float(s.get("max_angle", 45.0)) + 10.0))
            s["arm_stance_deg"] = min(15.0, float(s.get("arm_stance_deg", 0.0)) + 3.0)
            s["deep"] = max(0.30, float(s.get("deep", 0.60)) - 0.10)
            reasons.append("腕上げ時の肩貫通を防ぐため、最大補正角を広げ、腕の開きと回避強度を上げました。")
        if any(k in t for k in ("腕組", "崩れ", "元ポーズ", "入れ替", "控えめ")):
            s["max_angle"] = max(25.0, float(s.get("max_angle", 45.0)) - 10.0)
            reasons.append("最大補正角を下げて元ポーズ（腕組み等）の崩れを抑えました。")
        if any(k in t for k in ("腕を開", "肩幅", "衣装が厚", "幅が広", "広げ")):
            s["arm_stance_deg"] = min(15.0, float(s.get("arm_stance_deg", 0.0)) + 4.0)
            reasons.append("腕の開き調整を +4° 広げて体との余裕を増やしました。")
        if any(k in t for k in ("閉じ", "内側", "狭め")):
            s["arm_stance_deg"] = max(-15.0, float(s.get("arm_stance_deg", 0.0)) - 3.0)
            reasons.append("腕の開き調整を -3° 内側へ戻しました。")
        if any(k in t for k in ("小さく", "コンパクト", "抑えめ", "大きすぎ")):
            s["motion_scale"] = max(0.75, float(s.get("motion_scale", 1.0)) - 0.08)
            reasons.append("動き縮小率を下げて動きをコンパクトに抑えました。")
        if any(k in t for k in ("モキャプ", "キャプチャ", "震え", "ノイズ")):
            s["mocap"] = True
            s["smooth"] = max(3.0, float(s.get("smooth", 2.0)))
            reasons.append("モーションキャプチャー用設定を有効にしました。")
        if any(k in t for k in ("標準", "戻し", "リセット")):
            s.update({"smooth": 2.0, "lead": 8, "margin": 0.05, "max_angle": 45.0,
                      "motion_scale": 1.0, "deep": 0.60, "max_step": 5.0, "max_accel": 2.0,
                      "arm_stance_deg": 0.0, "mocap": False})
            reasons.append("すべてのスライダーを標準値へ戻しました。")
        if not reasons:
            if ai_reply:
                reasons.append(ai_reply)
            elif is_question:
                defaults = {"smooth": 2.0, "lead": 8, "margin": 0.05, "max_angle": 45.0,
                            "motion_scale": 1.0, "deep": 0.60, "max_step": 5.0, "max_accel": 2.0,
                            "arm_stance_deg": 0.0, "mocap": False}
                exps = []
                for k, (label, unit, desc) in jp_names.items():
                    if current.get(k) != defaults.get(k):
                        exps.append("・%s (%s%s): %s" % (label, current.get(k), unit, desc))
                if exps:
                    reasons.append("現在の主な調整理由は以下の通りです。\n" + "\n".join(exps))
                else:
                    reasons.append("現在はすべての項目が標準設定です。気になる症状（例: スカートに当たる、肩が貫通する、動きが急など）を教えていただければ調整します。")
            else:
                reasons.append("ご要望を受け止めました。『スカートに手が当たる』『肩が貫通する』『もっと滑らかに』『手が浮かないように』『腕組みを崩さないで』のように伝えると自動調整できます。")
        return _clamp(s), "\n".join(reasons), "rule"


def diagnose_scene_for_ai(pmx_path, vmd_path):
    """AIチューニング提案用に PMX 体型と VMD のキー密度・総フレーム数を軽量診断する"""
    with open(pmx_path, "rb") as f:
        pmx = PMX(f.read())
    with open(vmd_path, "rb") as f:
        vmd = VMD(f.read())
    caps = build_capsules(pmx)
    prof = inspect_pmx_proportions(pmx, caps)
    dm = measure_pmx_metrics(pmx)
    F = max(1, vmd.max_frame + 1)
    arm_keys = [0]
    for nm in ("左腕", "右腕"):
        fr = sorted(set(struct.unpack_from("<I", r, 15)[0] for r, n in zip(vmd.recs, vmd.names) if n == nm))
        if len(fr) >= 2:
            arm_keys.append(float(np.mean(np.diff(fr))))
    avg_gap = float(np.mean(arm_keys[1:])) if len(arm_keys) > 1 else 10.0
    return {
        "pmx_name": os.path.basename(pmx_path),
        "vmd_name": os.path.basename(vmd_path),
        "frames": int(F),
        "avg_key_gap": round(avg_gap, 2),
        "height_cm": round(float(dm.get("height", 0.0)) * 8.0, 1),
        "arm_len": round(float(prof["arm_len"]), 2),
        "shoulder_w": round(float(prof["shoulder_w"]), 2),
        "arm_to_torso": round(float(prof["arm_to_torso"]), 2),
        "skirt_ratio": round(float(prof["skirt_ratio"]), 2),
    }


def rule_weight(f, deep):
    w = 0.5 + 0.5 * min(1.0, f["max_pen"] / deep)
    if f["wrist_only_ratio"] > 0.5:
        w = min(w, 0.7)
    return w


def safety_guard(w, f, deep):
    """深い貫通は必ず1.0、浅くて跳ねが大きい区間は最大0.4"""
    if f["max_pen"] >= deep:
        return 1.0
    if f["bounce_deg"] >= BOUNCE_LIMIT_DEG or f["max_corr_deg"] >= CORR_LIMIT_DEG:
        w = min(w, SHALLOW_MAX_WEIGHT)
    return float(np.clip(w, 0.0, 1.0))


def inspect_pmx_proportions(pmx, caps):
    """適用先PMXの体型比率(腕長・肩幅・胴体高・スカート比)を観察する (元モデル不要)"""
    def pos(nm):
        i = pmx.idx(nm)
        return pmx.bones[i]["pos"] if i is not None else None

    la, le, lw = pos("左腕"), pos("左ひじ"), pos("左手首")
    ra = pos("右腕")
    lo, hd = pos("下半身"), pos("頭")
    arm_len = (float(np.linalg.norm(le - la) + np.linalg.norm(lw - le))
               if all(x is not None for x in (la, le, lw)) else 4.0)
    shoulder_w = float(np.linalg.norm(la - ra)) if (la is not None and ra is not None) else 2.2
    torso_h = float(abs(hd[1] - lo[1])) if (lo is not None and hd is not None) else 5.0
    skirt_r = max((c.r for c in caps if "skirt" in c.name), default=0.0)
    torso_r = max((c.r for c in caps if "torso" in c.name), default=0.8)
    head_r = max((c.r for c in caps if c.name == "head"), default=1.0)
    return {
        "arm_len": round(arm_len, 2),
        "shoulder_w": round(shoulder_w, 2),
        "torso_h": round(torso_h, 2),
        "torso_r": round(torso_r, 2),
        "skirt_r": round(skirt_r, 2),
        "head_r": round(head_r, 2),
        "arm_to_torso": round(arm_len / max(torso_h, 1e-3), 3),
        "skirt_ratio": round(skirt_r / max(arm_len, 1e-3), 3),
    }


def measure_pmx_metrics(pmx):
    """PMXの脚長・センター高さ・目/頭高さ・全高・腕長・肩幅を計測する"""
    P = lambda nm: pmx.bones[pmx.idx(nm)]["pos"] if pmx.idx(nm) is not None else None
    legs = []
    for s in ("左", "右"):
        p_hip, p_kn, p_an = P(s + "足"), P(s + "ひざ"), P(s + "足首")
        if p_hip is not None and p_kn is not None and p_an is not None:
            legs.append(float(np.linalg.norm(p_kn - p_hip) + np.linalg.norm(p_an - p_kn)))
    leg_len = float(np.mean(legs)) if legs else None

    c_pos = P("センター")
    center_y = float(c_pos[1]) if (c_pos is not None and c_pos[1] > 1e-3) else None
    if center_y is None:
        lh, rh = P("左足"), P("右足")
        ys = [float(p[1]) for p in (lh, rh, P("下半身")) if p is not None and p[1] > 1e-3]
        center_y = float(np.mean(ys)) if ys else None

    eye_ys = [float(P(nm)[1]) for nm in ("両目", "左目", "右目") if P(nm) is not None]
    if eye_ys:
        eye_y = float(np.mean(eye_ys))
    elif P("頭") is not None:
        eye_y = float(P("頭")[1]) + 0.8
    elif len(pmx.vpos):
        eye_y = float(pmx.vpos[:, 1].max()) * 0.92
    else:
        eye_y = 14.0

    if len(pmx.vpos):
        height = float(pmx.vpos[:, 1].max() - min(0.0, float(pmx.vpos[:, 1].min())))
    else:
        height = eye_y / 0.92

    arms = []
    for s in ("左", "右"):
        pa, pe, pw = P(s + "腕"), P(s + "ひじ"), P(s + "手首")
        if pa is not None and pe is not None and pw is not None:
            arms.append(float(np.linalg.norm(pe - pa) + np.linalg.norm(pw - pe)))
    arm_len = float(np.mean(arms)) if arms else None

    la, ra = P("左腕"), P("右腕")
    shoulder_w = float(abs(la[0] - ra[0])) if (la is not None and ra is not None) else None
    return {
        "leg_len": leg_len,
        "center_y": center_y,
        "eye_y": eye_y,
        "height": height,
        "arm_len": arm_len,
        "shoulder_w": shoulder_w,
    }


def compute_ref_scales(dst_pmx, src_pmx=None, src_height=0.0):
    """元PMXまたは基準身長から、適用先PMX向けの移動スケール・腕プロポーション比・カメラ補正量を算出する"""
    if src_pmx is None and (src_height is None or src_height <= 1e-6):
        return None
    dm = measure_pmx_metrics(dst_pmx)
    if src_pmx is not None:
        sm = measure_pmx_metrics(src_pmx)
        ratios = []
        if dm["leg_len"] and sm["leg_len"] and sm["leg_len"] > 1e-3:
            ratios.append(dm["leg_len"] / sm["leg_len"])
        if dm["center_y"] and sm["center_y"] and sm["center_y"] > 1e-3:
            ratios.append(dm["center_y"] / sm["center_y"])
        if not ratios and dm["height"] > 1e-3 and sm["height"] > 1e-3:
            ratios.append(dm["height"] / sm["height"])
        move_scale = float(np.clip(np.mean(ratios) if ratios else 1.0, 0.3, 3.0))
        # 元モデルと適用先モデルの腕/肩プロポーション差(サイジング用参照値)
        arm_ref_scale = 1.0
        if (dm["arm_len"] and sm["arm_len"] and dm["shoulder_w"] and sm["shoulder_w"]
                and sm["arm_len"] > 1e-3 and dm["shoulder_w"] > 1e-3):
            src_ratio = sm["arm_len"] / sm["shoulder_w"]
            dst_ratio = dm["arm_len"] / dm["shoulder_w"]
            if dst_ratio > 1e-3:
                arm_ref_scale = float(np.clip(src_ratio / dst_ratio, 0.70, 1.00))
        elif dm["arm_len"] and sm["arm_len"] and sm["arm_len"] > 1e-3:
            arm_rel = (dm["arm_len"] / sm["arm_len"]) / max(move_scale, 1e-3)
            if arm_rel > 1.02:
                arm_ref_scale = float(np.clip(1.0 / arm_rel, 0.70, 1.00))
        eye_dy = dm["eye_y"] - sm["eye_y"]
        eye_scale = float(np.clip(dm["eye_y"] / max(sm["eye_y"], 1e-3), 0.3, 3.0))
        reason = "元PMX比=%.3f (脚/センター比, 目高さ %.2f→%.2f)" % (move_scale, sm["eye_y"], dm["eye_y"])
        return {
            "source": "src_pmx",
            "move_scale": round(move_scale, 3),
            "arm_ref_scale": round(arm_ref_scale, 3),
            "eye_dy": float(eye_dy),
            "eye_scale": float(eye_scale),
            "dst_metrics": dm,
            "src_metrics": sm,
            "reason": reason,
        }
    # --src-height 指定時 (50以上はcmとみなして1MMD単位=8cm換算)
    src_h_mmd = float(src_height) / 8.0 if float(src_height) >= 50.0 else float(src_height)
    move_scale = float(np.clip(dm["height"] / max(src_h_mmd, 1e-3), 0.3, 3.0))
    src_eye_est = dm["eye_y"] / max(move_scale, 1e-3)
    eye_dy = dm["eye_y"] - src_eye_est
    reason = "基準身長比=%.3f (元%.2f / 先%.2f MMD単位)" % (move_scale, src_h_mmd, dm["height"])
    return {
        "source": "src_height",
        "move_scale": round(move_scale, 3),
        "arm_ref_scale": 1.0,
        "eye_dy": float(eye_dy),
        "eye_scale": float(move_scale),
        "dst_metrics": dm,
        "src_metrics": {"height": src_h_mmd, "eye_y": src_eye_est},
        "reason": reason,
    }


def estimate_vmd_scale(pmx, tracks, F):
    """元モデルを使わず、適用先PMXの脚長・身長(標準158cm=19.7MMD単位/脚長9.2基準)と
    入力VMDのセンター/足IKの伸びから推奨縮尺率を推定する"""
    il, ik, ia = pmx.idx("左足"), pmx.idx("左ひざ"), pmx.idx("左足首")
    if None in (il, ik, ia):
        return 1.0, "足ボーン不足のため1.00"
    P = lambda i: pmx.bones[i]["pos"]
    leg_len = float(np.linalg.norm(P(ik) - P(il)) + np.linalg.norm(P(ia) - P(ik)))
    hip_y = float(P(il)[1])
    ratios = []
    cp = tracks["センター"].sample(F)[0] if "センター" in tracks else np.zeros((F, 3))
    gp = tracks["グルーブ"].sample(F)[0] if "グルーブ" in tracks else np.zeros((F, 3))
    body_p = cp + gp
    has_move = float(np.linalg.norm(body_p, axis=1).max()) > 1e-3
    for side in ("左", "右"):
        n_ik = side + "足ＩＫ"
        i_hip = pmx.idx(side + "足")
        i_ik = pmx.idx(n_ik)
        if n_ik not in tracks or None in (i_hip, i_ik):
            continue
        fp = tracks[n_ik].sample(F)[0]
        if float(np.linalg.norm(fp, axis=1).max()) > 1e-3:
            has_move = True
        hip_w = P(i_hip)[None] + body_p
        ik_w = P(i_ik)[None] + fp
        dist = np.linalg.norm(ik_w - hip_w, axis=1)
        p95 = float(np.percentile(dist, 95))
        if p95 > 1e-3 and p95 > leg_len * 1.01:
            ratios.append(leg_len / p95)
    # センターのY下降が股関節高さを超えて床に沈む場合も縮尺ヒントにする
    min_y = float(body_p[:, 1].min())
    if min_y < -0.5 * hip_y:
        ratios.append(0.75 * hip_y / abs(min_y))
    if not has_move:
        return 1.0, "足IK/センター移動なしのため1.00"
    # 単体モデル時は MMD標準体型(脚長9.2 / 身長19.7MMD単位≈158cm)との比率を基準にする
    # (脚伸び上限比 ratios がさらに小さい場合はそちらを優先して破綻を防ぐ)
    dm = measure_pmx_metrics(pmx)
    std_ratios = [leg_len / 9.2]
    h_use = dm.get("height", 0.0)
    ih = pmx.idx("頭")
    if ih is not None:
        # 帽子・髪飾り・耳で頂点最大Yが膨らむため、頭ボーン高さ+標準の頭頂まで(≈2.3)で推定し小さい方を採用
        h_head = float(pmx.bones[ih]["pos"][1]) + 2.3
        if h_head > 5.0:
            h_use = min(h_use, h_head) if h_use > 5.0 else h_head
    if h_use > 5.0:
        std_ratios.append(h_use / 19.75)
    dm["height"] = h_use
    std_s = float(np.mean(std_ratios))
    s_raw = min([std_s] + ratios) if ratios else std_s
    s = float(np.clip(s_raw, 0.65, 1.15))
    if abs(s - 1.0) < 0.01:
        s = 1.0
    return round(s, 3), "体型(脚長%.2f/身長%.1fcm)基準の自動推定=%.3f" % (leg_len, dm.get("height", 0.0) * 8.0, s)


def apply_vmd_scale(tracks, scale):
    """センター・グルーブ・左右足IKの位置キーを scale 倍する (回転・補間曲線はそのまま)"""
    scaled = []
    if abs(scale - 1.0) < 1e-4:
        return scaled
    for nm in ("センター", "グルーブ", "左足ＩＫ", "右足ＩＫ"):
        if nm not in tracks:
            continue
        cnt = 0
        for k in tracks[nm].keys.values():
            if np.linalg.norm(k.pos) > 1e-6:
                k.pos = k.pos * scale
                k.dirty = True
                cnt += 1
        if cnt:
            tracks[nm]._fr_np = None
            scaled.append(nm)
    return scaled


def apply_arm_scale_A(qa, qe, scale):
    """方法A: 腕下げ角(Z)とねじれを保ち、胸前への振り込み(Y)とひじ曲げ角だけを scale 倍する"""
    if scale >= 0.999:
        return qa.copy(), qe.copy()
    eul = Rotation.from_quat(qa).as_euler("ZXY")
    eul[:, 1] *= scale
    qa_s = Rotation.from_euler("ZXY", eul).as_quat()
    neg = np.sum(qa_s * qa, axis=1) < 0
    qa_s[neg] *= -1
    rv_e = Rotation.from_quat(qe).as_rotvec() * scale
    qe_s = Rotation.from_rotvec(rv_e).as_quat()
    neg_e = np.sum(qe_s * qe, axis=1) < 0
    qe_s[neg_e] *= -1
    return qa_s, qe_s


def apply_arm_scale_B(qa, qe, scale, ref_mask=None):
    """方法B: VMD内の平均姿勢(非貫通フレーム優先)を基準に、腕・ひじ全体の振れ幅を scale 倍する"""
    if scale >= 0.999:
        return qa.copy(), qe.copy()

    def mean_q(q, mask):
        sub = q[mask] if (mask is not None and mask.sum() >= 5) else q
        ref = sub[0]
        aligned = np.where((np.sum(sub * ref, axis=1) < 0)[:, None], -sub, sub)
        return qnorm(aligned.mean(axis=0))

    def shrink_to(q, qref):
        F = len(q)
        qr_c = np.tile(qconj(qref), (F, 1))
        rel = qmul_batch(qr_c, q)
        rv = Rotation.from_quat(rel).as_rotvec() * scale
        out = qmul_batch(np.tile(qref, (F, 1)), Rotation.from_rotvec(rv).as_quat())
        neg = np.sum(out * q, axis=1) < 0
        out[neg] *= -1
        return out

    return shrink_to(qa, mean_q(qa, ref_mask)), shrink_to(qe, mean_q(qe, ref_mask))


def scale_motion_excursion(q_orig, a, b, scale, lead):
    """区間 [a-lead, b+lead] の動きの振幅だけを境界姿勢基準で scale 倍へ滑らかに縮小する(回転ベクトル差分を返す)"""
    F = len(q_orig)
    d = np.zeros((F, 3))
    if scale >= 0.995:
        return d
    s0, s1 = max(0, a - lead), min(F - 1, b + lead)
    if s1 <= s0:
        return d
    qa0, qb0 = q_orig[s0], q_orig[s1]
    t = (np.arange(s0, s1 + 1) - s0) / float(s1 - s0)
    q_ref = qslerp_batch(np.tile(qa0, (len(t), 1)), np.tile(qb0, (len(t), 1)), t)
    # 境界で0、区間で1になる滑らかな窓
    win = np.ones(len(t))
    if lead > 0:
        for k in range(min(lead, len(t))):
            w = 0.5 * (1.0 - np.cos(np.pi * k / float(lead)))
            win[k] = min(win[k], w)
            win[-(k + 1)] = min(win[-(k + 1)], w)
    shrink = (1.0 - scale) * win
    for j, f in enumerate(range(s0, s1 + 1)):
        if shrink[j] < 1e-4:
            continue
        # q_target = q_ref * (q_ref^-1 * q_orig)^(1 - shrink) -> q_orig^-1 * q_target = exp(-shrink * log(q_ref^-1 * q_orig))
        rv_ex = q_to_rotvec(qmul(qconj(q_ref[j]), q_orig[f]))
        d[f] = -rv_ex * shrink[j]
    return d


# ---------------------------------------------------------------- 腕補正
SIDES = (("左", 1.0), ("右", -1.0))


def _reproject(S, E, T, l1, l2, pole_ref):
    """2ボーン長を保って E,T を再投影 (ポールは元姿勢基準で反転・特異点を防止)"""
    v = T - S
    dist = np.linalg.norm(v, axis=1)
    dc = np.clip(dist, abs(l1 - l2) + 1e-3, l1 + l2 - 1e-4)
    u = v / np.maximum(dist, 1e-9)[:, None]
    T = S + u * dc[:, None]
    w = E - S
    pr = w - u * np.sum(w * u, axis=1)[:, None]
    ref_p = pole_ref - u * np.sum(pole_ref * u, axis=1)[:, None]
    pn = np.linalg.norm(pr, axis=1)
    rn = np.linalg.norm(ref_p, axis=1)
    # 腕が真上・伸びきり付近でひじ方向が元姿勢と逆向き(裏返り)になる特異点を防ぐ
    flipped = (rn > 1e-5) & (np.sum(pr * ref_p, axis=1) < 0.0)
    bad = (pn < 1e-4) | flipped
    pr = np.where(bad[:, None], ref_p, pr)
    pole = pr / np.maximum(np.linalg.norm(pr, axis=1), 1e-9)[:, None]
    a = (l1 * l1 - l2 * l2 + dc * dc) / (2 * dc)
    h = np.sqrt(np.maximum(l1 * l1 - a * a, 0))
    return S + u * a[:, None] + pole * h[:, None], T


def apply_arm_stance(qa, sign, deg):
    """左右の腕の開き(スタンス)を Z 軸回りに一律オフセットする (正値で外へ開く)"""
    if abs(deg) <= 1e-6:
        return qa
    q_off = rotvec_to_q(np.array([0.0, 0.0, sign * np.radians(deg)]))
    x1, y1, z1, w1 = q_off
    x2, y2, z2, w2 = qa[:, 0], qa[:, 1], qa[:, 2], qa[:, 3]
    out = np.stack([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], axis=1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), EPS)


def _is_twist_between(pmx, i_src, i_tw, i_child):
    """捩りボーン i_tw が階層上 i_src の配下(通常 i_src -> i_tw -> i_child)にあるか確認"""
    if pmx.bones[i_tw]["parent"] == i_src:
        return True
    cur = pmx.bones[i_child]["parent"]
    seen = set()
    found_tw = False
    while cur >= 0 and cur not in seen:
        seen.add(cur)
        if cur == i_tw:
            found_tw = True
        if cur == i_src:
            return found_tw
        cur = pmx.bones[cur]["parent"]
    return False


def distribute_arm_twist(pmx, tracks, F, ratio, edit, log, skip_bones=None, min_deg=45.0):
    """腕・ひじのツイスト成分のうち min_deg(既定45°)を超えた超過分だけを指定割合で腕捩・手捩ボーンへ分散する。
    通常の小さな捩りまで引き剥がすと肩メッシュのバランス崩れや大量キー増大を招くため、超過分のみ対象とする。
    捩りボーンが存在しないモデル、またはウェイト無しで新規追加した捩りボーンでは安全にスキップする。"""
    ratio = float(np.clip(ratio, 0.0, 1.0))
    if ratio <= 1e-6:
        return {}
    min_deg = max(0.0, float(min_deg))
    skip_set = set(skip_bones) if skip_bones else set()
    summary = {}
    for side, _ in SIDES:
        pairs = (
            (side + "腕", side + "腕捩", side + "ひじ"),
            (side + "ひじ", side + "手捩", side + "手首"),
        )
        for n_src, n_tw, n_child in pairs:
            if n_tw in skip_set:
                continue
            i_src, i_tw, i_child = pmx.idx(n_src), pmx.idx(n_tw), pmx.idx(n_child)
            if None in (i_src, i_tw, i_child):
                continue
            if not _is_twist_between(pmx, i_src, i_tw, i_child):
                continue
            if n_src not in tracks or not tracks[n_src].keys:
                continue
            v = pmx.bones[i_child]["pos"] - pmx.bones[i_src]["pos"]
            nv = float(np.linalg.norm(v))
            if nv < 1e-6:
                continue
            axis = v / nv
            src_tr = tracks[n_src]
            tw_tr = tracks.get(n_tw)
            src_frames = src_tr.frames()
            if tw_tr and tw_tr.keys:
                all_frames = sorted(set(src_frames) | set(tw_tr.frames()))
            else:
                all_frames = src_frames
            p_src, q_src = src_tr.sample(F)
            if tw_tr and tw_tr.keys:
                p_tw, q_tw0 = tw_tr.sample(F)
            else:
                p_tw = np.zeros((F, 3))
                q_tw0 = np.tile([0.0, 0.0, 0.0, 1.0], (F, 1))
            valid_frames = [f for f in all_frames if 0 <= f < F]
            moved_idx = set()
            cand_src, cand_tw = {}, {}
            max_deg = 0.0
            for idx_f, f in enumerate(valid_frames):
                sw, tw = swing_twist_decompose(q_src[f], axis)
                rv = q_to_rotvec(tw)
                rv_n = float(np.linalg.norm(rv))
                abs_deg = float(np.degrees(rv_n))
                if abs_deg <= min_deg or rv_n < 1e-9:
                    continue
                excess_deg = (abs_deg - min_deg) * ratio
                if excess_deg < 0.1:
                    continue
                if excess_deg > max_deg:
                    max_deg = excess_deg
                move_rv = rv * (np.radians(excess_deg) / rv_n)
                tw_keep = rotvec_to_q(rv - move_rv)
                tw_move = rotvec_to_q(move_rv)
                qs = qnorm(qmul(sw, tw_keep))
                qt = qnorm(qmul(tw_move, q_tw0[f]))
                if np.dot(qs, q_src[f]) < 0:
                    qs = -qs
                if np.dot(qt, q_tw0[f]) < 0:
                    qt = -qt
                cand_src[f] = qs
                cand_tw[f] = qt
                moved_idx.add(idx_f)
            if max_deg < 0.1 or not moved_idx:
                continue
            # 超過フレームと、補間にじみ防止のための直前・直後アンカーフレームのみ書き込む
            write_idx = set(moved_idx)
            for idx_f in moved_idx:
                if idx_f > 0:
                    write_idx.add(idx_f - 1)
                if idx_f + 1 < len(valid_frames):
                    write_idx.add(idx_f + 1)
            new_src, new_tw = {}, {}
            for idx_f in sorted(write_idx):
                f = valid_frames[idx_f]
                if f in cand_src:
                    new_src[f] = cand_src[f]
                    new_tw[f] = cand_tw[f]
                else:
                    new_tw[f] = q_tw0[f]
            if tw_tr is None:
                tw_tr = Track(n_tw)
                tracks[n_tw] = tw_tr
            src_name_raw = encode_vmd_name(n_src)
            tw_name_raw = encode_vmd_name(n_tw)
            for f, qs in new_src.items():
                if f in src_tr.keys:
                    k = src_tr.keys[f]
                    k.quat = qs
                    k.dirty = True
                else:
                    raw = src_name_raw + struct.pack("<I3f4f", f, *p_src[f], *qs) + LINEAR_INTERP
                    k = Key(raw)
                    k.dirty = True
                    src_tr.keys[f] = k
            for f, qt in new_tw.items():
                if f in tw_tr.keys:
                    k = tw_tr.keys[f]
                    k.quat = qt
                    k.dirty = True
                else:
                    interp = src_tr.keys[f].interp if f in src_tr.keys else LINEAR_INTERP
                    raw = tw_name_raw + struct.pack("<I3f4f", f, *p_tw[f], *qt) + interp
                    k = Key(raw)
                    k.dirty = True
                    tw_tr.keys[f] = k
            edit.add(n_src)
            edit.add(n_tw)
            summary[n_tw] = {"keys": len(new_tw), "max_deg": round(max_deg, 1)}
            log("[捩り分散] %s -> %s (%.0f°超過分×%.2f / %dキー / 最大移動角 %.1f°)" % (
                n_src, n_tw, min_deg, ratio, len(new_tw), max_deg))
    return summary


def _build_chomp_band(T, lam_orig=0.35, lam_acc=4.0, pin_ends=True):
    """長さ T の軌道変位に対する対称正定値 5重対角帯行列 A = lam_orig*I + lam_acc*D2^T*D2 を
    scipy.linalg.solve_banded((2, 2), ab, rhs) 用の帯形式 ab[5, T] で構築する。
    """
    ab = np.zeros((5, T), dtype=np.float64)
    # 主対角 (row 2)
    ab[2, :] = lam_orig
    if T >= 3:
        # 2階差分 D2 (行 i: [1, -2, 1] at cols i, i+1, i+2) による D2^T * D2
        # 各列 j への寄与を直接加算 (O(T))
        w = float(lam_acc)
        # 対角
        ab[2, 0] += w * 1.0
        ab[2, -1] += w * 1.0
        if T == 3:
            ab[2, 1] += w * 4.0
        else:
            ab[2, 1] += w * 5.0
            ab[2, -2] += w * 5.0
            if T > 4:
                ab[2, 2:-2] += w * 6.0
        # 1つ上/下 (row 1, row 3): 係数 -2 (端), -4 (内部)
        ab[1, 1] += -2.0 * w
        ab[3, 0] += -2.0 * w
        if T > 3:
            ab[1, -1] += -2.0 * w
            ab[3, -2] += -2.0 * w
            if T > 3:
                ab[1, 2:-1] += -4.0 * w
                ab[3, 1:-2] += -4.0 * w
        # 2つ上/下 (row 0, row 4): 係数 +1
        ab[0, 2:] += 1.0 * w
        ab[4, :-2] += 1.0 * w
    if pin_ends and T >= 2:
        # ウィンドウ両端を元軌道へ滑らかに固定
        ab[2, 0] += 1e4
        ab[2, -1] += 1e4
    return ab


def fix_arm(side, sign, pmx, tracks, ctx, ai, args, log, decisions_old, timer=None):
    F = ctx.F
    n_arm, n_elb, n_wr = side + "腕", side + "ひじ", side + "手首"
    if n_arm not in tracks or n_elb not in tracks:
        log("[%s] 腕/ひじのキーがないためスキップ" % side)
        return {}, []
    ia, ie, iw = pmx.idx(n_arm), pmx.idx(n_elb), pmx.idx(n_wr)
    if None in (ia, ie, iw):
        log("[%s] PMXに腕ボーンが見つかりません" % side)
        return {}, []
    S0, E0, W0 = pmx.bones[ia]["pos"], pmx.bones[ie]["pos"], pmx.bones[iw]["pos"]
    d1v, d2v = E0 - S0, W0 - E0
    l1, l2 = np.linalg.norm(d1v), np.linalg.norm(d2v)
    d1, d2 = d1v / l1, d2v / l2
    par = pmx.bones[ia]["parent"]
    Rp = ctx.WR[par]
    R_mid1 = mid_chain_rot(pmx, ia, ie, ctx)   # 腕捩など
    R_mid2 = mid_chain_rot(pmx, ie, iw, ctx)   # 手捩など
    S = ctx.WP[par] + np.einsum("fij,j->fi", Rp, S0 - pmx.bones[par]["pos"])
    qa_o = tracks[n_arm].sample(F)[1]
    qe_o = tracks[n_elb].sample(F)[1]
    qw_o = tracks[n_wr].sample(F)[1] if n_wr in tracks else np.tile([0.0, 0.0, 0.0, 1.0], (F, 1))
    if getattr(args, "mocap", False):
        # モーションキャプチャー特有の高周波ノイズ(手ブレ・ジッター)を補正前に除去する。
        # 除去後の姿勢を基準にするため、貫通が無い腕でも結果は bake される (呼び出し側の早期return参照)。
        msig = float(getattr(args, "mocap_smooth", 1.2))
        if msig > 0:
            qa_o = smooth_quat_series(qa_o, msig)
            qe_o = smooth_quat_series(qe_o, msig)
            qw_o = smooth_quat_series(qw_o, msig)
            log("[%s] モーションキャプチャー用ノイズ除去 (sigma=%.2f)" % (side, msig))

    stance_deg = float(getattr(args, "arm_stance_deg", 0.0))
    stance_timing = getattr(args, "arm_stance_timing", "before")
    if abs(stance_deg) > 1e-6 and stance_timing == "before":
        qa_o = apply_arm_stance(qa_o, sign, stance_deg)
        log("[%s] 腕スタンス調整(補正前): %+.1f°" % (side, stance_deg))

    def world(qa, qe, qw=None):
        Ra = np.einsum("fij,fjk->fik", Rp, q2m_batch(qa))
        Ra_eff = np.einsum("fij,fjk->fik", Ra, R_mid1)
        Rf = np.einsum("fij,fjk->fik", Ra_eff, q2m_batch(qe))
        return Ra, Rf

    Ra_o, Rf_o = world(qa_o, qe_o)
    E_o = S + np.einsum("fij,j->fi", Ra_o, d1v)
    T_o = E_o + np.einsum("fij,j->fi", Rf_o, d2v)
    Rw_o = np.einsum("fij,fjk->fik", np.einsum("fij,fjk->fik", Rf_o, R_mid2), q2m_batch(qw_o))
    u_o = (T_o - S) / np.maximum(np.linalg.norm(T_o - S, axis=1), 1e-9)[:, None]
    pole_o = (E_o - S) - u_o * np.sum((E_o - S) * u_o, axis=1)[:, None]

    K = arm_consts(pmx, side)
    r_up, r_fore, r_hand = K["r_up"], K["r_fore"], K["r_hand"]
    # 手の世界姿勢は元VMDのまま維持されるので、手の代表点は手首位置+固定オフセットで表せる
    hand_off = [np.einsum("fij,j->fi", Rw_o, o) for o in (K["cen"], K["tip"])]
    use_hand = not args.no_hand
    # index 0 (u=0.25) は腕上げ区間(T.y > S.y + 0.1)のみ有効にして肩付け根〜上腕上部の貫通を検知する
    # 精度向上: 判定点を 9点→12点へ増やし、サンプル間隔 (上腕0.20→0.15 / 前腕0.25→約0.17) を
    # 細かくして、スカートのプリーツ等の細い障害物を点の間で見落とさないようにする
    _U_UP = (0.25, 0.45, 0.65, 0.85)
    _U_FO = (0.25, 0.5, 0.75)
    ge8 = np.array([min(1.0 / u, 3.0) for u in _U_UP] + [1.0]
                   + [min(1.0 / (1.0 - u), 3.0) for u in _U_FO] + [0.0])
    gt8 = np.array([0.0] * len(_U_UP) + [0.0] + list(_U_FO) + [1.0])

    def points(E, T, S=S):
        pts = []
        for u in _U_UP:
            pts.append(S + (E - S) * u)
        pts.append(E)
        for u in _U_FO:
            pts.append(E + (T - E) * u)
        pts.append(T)
        return pts

    def rows(E, T, Sv, fidx):
        """全判定点の (貫通量, 押し出しベクトル, ひじへの配分, 手首への配分) を返す (一括バッチクエリ)"""
        n = len(fidx)
        pts8 = points(E, T, Sv)
        batch_p = list(pts8)
        batch_ge = list(ge8)
        batch_gt = list(gt8)
        # 手のひら全体の幅(r_hand)ではなく手の実厚み相当を使うことで、腰・お腹前で手が浮きすぎるのを防ぐ
        r_hand_thick = min(r_hand * 0.45, 0.16)
        # 上腕4点(u=0.25,0.45,0.65,0.85)とひじ〜前腕4点に腕の太さ(半径×0.65)を加算し、
        # ボーン中心線だけでなく腕表面・物理剛体がスカート等へめり込む手前で回避させる
        batch_ex = [r_up * 0.65] * 4 + [r_fore * 0.65] * 4 + [r_hand_thick]
        batch_hp = [False] * (len(pts8) - 1) + [True]
        hp = None
        if use_hand:
            hp = [T + h[fidx] for h in hand_off]
            for p in hp:                                   # 手・指と体/頭/スカート/反対側の腕
                batch_p.append(p)
                batch_ge.append(0.0)
                batch_gt.append(1.0)
                batch_ex.append(r_hand_thick)
                batch_hp.append(True)
        K_b = len(batch_p)
        P_all = np.concatenate(batch_p, axis=0)
        f_all = np.tile(fidx, K_b)
        ex_all = np.repeat(np.array(batch_ex, dtype=np.float64), n)
        hp_all = np.repeat(np.array(batch_hp, dtype=bool), n)
        pen_all, push_all = ctx.cap_query(P_all, f_all, sign, ex_all, exclude=side, is_hand_pt=hp_all)
        # 頭上エリアは押し出し方向を真上(+Y)中心にし、Y字に大きく開くのを防ぐ
        over = P_all[:, 1] > ctx.head_y[f_all]
        if over.any():
            is_hp_over = (ctx.hand_pair_mask[f_all] if ctx.hand_pair_mask is not None
                          else np.zeros(len(f_all), dtype=bool))
            px_norm = sign * np.maximum(np.abs(push_all[:, 0]), np.maximum(pen_all, 0) * 0.15)
            py_norm = np.maximum(push_all[:, 1], np.maximum(pen_all, 0) * 0.25)
            pz_norm = np.minimum(push_all[:, 2], 0.0) * 0.5
            # 頭上拍手(両手合わせ)中は外側(±X=Y字)へ開かず、真上(+Y)と少し前方(-Z)へ逃がす
            px = np.where(is_hp_over, push_all[:, 0] * 0.15, px_norm)
            py = np.where(is_hp_over, np.maximum(push_all[:, 1], np.maximum(pen_all, 0) * 0.75), py_norm)
            pz = np.where(is_hp_over, np.minimum(push_all[:, 2], -np.maximum(pen_all, 0) * 0.25), pz_norm)
            res = np.stack([px, py, pz], axis=1)
            rn = np.linalg.norm(res, axis=1)
            fallback = np.where(is_hp_over[:, None], np.array([0.0, 1.0, 0.0])[None], np.array([sign * 0.5, 0.86, 0.0])[None])
            res = np.where((rn < 1e-6)[:, None], fallback, res / np.maximum(rn, 1e-9)[:, None])
            push_all = np.where(over[:, None], res * np.maximum(pen_all, 0)[:, None], push_all)
        raised = T[:, 1] > (Sv[:, 1] + 0.1)
        out = []
        for k in range(K_b):
            s_k = slice(k * n, (k + 1) * n)
            pk, vk = pen_all[s_k], push_all[s_k]
            if k == 0:
                # 上腕上部(u=0.25)は腕を下げた通常姿勢での胴体誤検知を防ぐため、腕上げフレームのみ有効化
                pk = np.where(raised, pk, -1e9)
                vk = np.where(raised[:, None], vk, 0.0)
            out.append((pk, vk, batch_ge[k], batch_gt[k]))
        if use_hand and hp is not None:
            for p in hp:                                   # 手・指と自分の上腕(ひじを伸ばして回避)
                pen, push = seg_query(p, Sv, E, r_up + ctx.margin + r_hand * 0.5, sign)
                out.append((pen, push, 0.0, 1.0))
        return out

    def depth_of(E, T, fidx):
        return np.max(np.stack([r[0] for r in rows(E, T, S[fidx], fidx)]), axis=0)

    allf = np.arange(F)
    tol = 0.02
    pair_synced = False
    other_side = "右" if side == "左" else "左"
    sh_other = getattr(ctx, "pair_shift", {}).get(other_side)
    if sh_other is not None and np.linalg.norm(sh_other, axis=1).max() > 0.02:
        sh_s = gaussian_filter1d(sh_other, 1.5, axis=0, mode="nearest") if F >= 3 else sh_other
        idx_p = np.where(np.linalg.norm(sh_s, axis=1) > 0.015)[0]
        if len(idx_p):
            Eg, Tg = _reproject(S[idx_p], E_o[idx_p], T_o[idx_p] + sh_s[idx_p], l1, l2, pole_o[idx_p])
            dg = depth_of(Eg, Tg, idx_p)
            ok_p = dg <= tol
            if ok_p.any():
                qa_n, qe_n = qa_o.copy(), qe_o.copy()
                for k_i in np.where(ok_p)[0]:
                    f_i = int(idx_p[k_i])
                    v1 = (Eg[k_i] - S[f_i]) / l1
                    Ra_t = rot_between(Ra_o[f_i] @ d1, v1) @ Ra_o[f_i]
                    qa_t = m2q(Rp[f_i].T @ Ra_t)
                    qa_t = qa_t if np.dot(qa_t, qa_o[f_i]) >= 0 else -qa_t
                    sw_a, _ = swing_twist_decompose(qmul(qconj(qa_o[f_i]), qa_t), d1)
                    qa_n[f_i] = qnorm(qmul(qa_o[f_i], sw_a))
                    Ra_eff_t = Rp[f_i] @ q2m(qa_n[f_i]) @ R_mid1[f_i]
                    v2 = (Tg[k_i] - Eg[k_i]) / l2
                    Rf_t = rot_between(Ra_eff_t @ d2, v2) @ Ra_eff_t
                    qe_t = m2q(Ra_eff_t.T @ Rf_t)
                    qe_t = qe_t if np.dot(qe_t, qe_o[f_i]) >= 0 else -qe_t
                    sw_e, _ = swing_twist_decompose(qmul(qconj(qe_o[f_i]), qe_t), d2)
                    qe_n[f_i] = qnorm(qmul(qe_o[f_i], sw_e))
                qa_o, qe_o = qa_n, qe_n
                Ra_o, Rf_o = world(qa_o, qe_o)
                E_o = S + np.einsum("fij,j->fi", Ra_o, d1v)
                T_o = E_o + np.einsum("fij,j->fi", Rf_o, d2v)
                Rw_o = np.einsum("fij,fjk->fik", np.einsum("fij,fjk->fik", Rf_o, R_mid2), q2m_batch(qw_o))
                u_o = (T_o - S) / np.maximum(np.linalg.norm(T_o - S, axis=1), 1e-9)[:, None]
                pole_o = (E_o - S) - u_o * np.sum((E_o - S) * u_o, axis=1)[:, None]
                hand_off = [np.einsum("fij,j->fi", Rw_o, o) for o in (K["cen"], K["tip"])]
                pair_synced = True
                log("[%s] 両手合わせ区間の相対位置を%s腕へ同期 (%dフレーム)" % (side, other_side, int(ok_p.sum())))
    depth_o = depth_of(E_o, T_o, allf)
    pen_mask = depth_o > tol

    # ---- 腕の角度縮尺自動逆算 (--scale-only または --src-pmx で腕プロポーション差がある時のみ)
    # 通常の補正実行で腕角度全体を一律縮小すると左右バラバラの倍率になりポーズのズレが目立つため、
    # 移動量スケーリング(fit_scale)とは分離する。
    arm_scale_info = {"mode": "none", "scale": 1.0}
    orig_pen_before_scale = int(pen_mask.sum())
    orig_max_pen = float(depth_o.max())
    ref_sc = getattr(ctx, "ref_scales", None)
    has_arm_ref = bool(ref_sc and ref_sc.get("arm_ref_scale", 1.0) < 0.98)
    if (getattr(args, "scale_only", False) or has_arm_ref) and pen_mask.any():
        orig_pen_n = orig_pen_before_scale
        cands = [1.00, 0.94, 0.88, 0.82, 0.76, 0.70]
        if has_arm_ref:
            ars = round(float(ref_sc["arm_ref_scale"]), 2)
            if ars not in cands:
                cands = sorted(set(cands + [ars]), reverse=True)
                log("[%s] 元PMXの腕プロポーション比(%.2f)を腕角度縮尺候補へ追加" % (side, ars))

        pen_eval_idx = np.where(depth_o > tol * 0.5)[0]

        def eval_pair(qa_t, qe_t):
            Ra_t, Rf_t = world(qa_t, qe_t)
            Et = S[pen_eval_idx] + np.einsum("fij,j->fi", Ra_t[pen_eval_idx], d1v)
            Tt = Et + np.einsum("fij,j->fi", Rf_t[pen_eval_idx], d2v)
            dt = depth_of(Et, Tt, pen_eval_idx)
            return int((dt > tol).sum()), float(dt.max()) if len(dt) else 0.0

        best_A = (orig_pen_n, 1.00, None)
        for sc in cands[1:]:
            qa_t, qe_t = apply_arm_scale_A(qa_o, qe_o, sc)
            pn, mp, *_ = eval_pair(qa_t, qe_t)
            if pn < best_A[0] * 0.95:
                best_A = (pn, sc, (qa_t, qe_t))
        best_B = (orig_pen_n, 1.00, None)
        non_pen = ~pen_mask
        for sc in cands[1:]:
            qa_t, qe_t = apply_arm_scale_B(qa_o, qe_o, sc, non_pen)
            pn, mp, *_ = eval_pair(qa_t, qe_t)
            if pn < best_B[0] * 0.95:
                best_B = (pn, sc, (qa_t, qe_t))

        mode, msrc = ai.choose_arm_scale_mode({
            "side": side, "pen_orig": orig_pen_n,
            "pen_A": best_A[0], "scale_A": best_A[1],
            "pen_B": best_B[0], "scale_B": best_B[1],
        })
        chosen = best_B if (mode == "B" and best_B[2] is not None) else best_A
        if chosen[2] is not None and chosen[0] < orig_pen_n:
            qa_o, qe_o = chosen[2]
            Ra_o, Rf_o = world(qa_o, qe_o)
            E_o = S + np.einsum("fij,j->fi", Ra_o, d1v)
            T_o = E_o + np.einsum("fij,j->fi", Rf_o, d2v)
            Rw_o = np.einsum("fij,fjk->fik", np.einsum("fij,fjk->fik", Rf_o, R_mid2), q2m_batch(qw_o))
            u_o = (T_o - S) / np.maximum(np.linalg.norm(T_o - S, axis=1), 1e-9)[:, None]
            pole_o = (E_o - S) - u_o * np.sum((E_o - S) * u_o, axis=1)[:, None]
            hand_off = [np.einsum("fij,j->fi", Rw_o, o) for o in (K["cen"], K["tip"])]
            depth_o = depth_of(E_o, T_o, allf)
            pen_mask = depth_o > tol
            arm_scale_info = {"mode": "方法" + mode, "scale": chosen[1], "source": msrc}
            log("[%s] 腕角度縮尺(%s / %s): scale=%.2f (貫通フレーム %d → %d)" % (
                side, arm_scale_info["mode"], msrc, chosen[1], orig_pen_n, int(pen_mask.sum())))

    if getattr(args, "scale_only", False):
        if not hasattr(ctx, "report"):
            ctx.report = {}
        ctx.report[side] = {
            "pen_frames_before": orig_pen_before_scale,
            "pen_frames_after": int(pen_mask.sum()),
            "pen_before": round(orig_max_pen, 3),
            "pen_after": round(float(depth_o.max()), 3),
            "max_dev_deg": 0.0,
            "max_step_deg": 0.0,
            "arm_scale": arm_scale_info,
            "motions": {},
            "clamped_segs": [],
            "reviews": [],
        }
        if arm_scale_info["mode"] != "none" or abs(stance_deg) > 1e-6:
            if abs(stance_deg) > 1e-6 and stance_timing == "after":
                qa_o = apply_arm_stance(qa_o, sign, stance_deg)
                log("[%s] 腕スタンス調整(補正後): %+.1f°" % (side, stance_deg))
            return {n_arm: qa_o, n_elb: qe_o}, []
        return {}, []

    # ---- 肩の協調回避 (オプション --coop-shoulder 指定時のみ、肩ボーンを小さく滑らかに逃がす)
    shoulder_out = None
    if pen_mask.any() and getattr(args, "coop_shoulder", False):
        n_sh = side + "肩"
        ish = pmx.idx(n_sh)
        if ish is not None and (ish == par or (par >= 0 and pmx.bones[par]["parent"] == ish)):
            sh_par = pmx.bones[ish]["parent"]
            if sh_par >= 0 and sh_par in ctx.WR and ish in ctx.WR:
                ident_q = np.tile([0.0, 0.0, 0.0, 1.0], (F, 1))
                qs_o = tracks[n_sh].sample(F)[1] if n_sh in tracks else ident_q.copy()
                R_sh_o = ctx.WR[ish]
                R_sh_to_par = (np.einsum("fji,fjk->fik", R_sh_o, Rp) if par != ish else None)
                R_sh_p = ctx.WR[sh_par]
                P_sh_p = ctx.WP[sh_par]
                sh_off = pmx.bones[ish]["pos"] - pmx.bones[sh_par]["pos"]
                sh_pos = P_sh_p + np.einsum("fij,j->fi", R_sh_p, sh_off)
                sh_arm_v = S0 - pmx.bones[ish]["pos"]
                l_sh = float(np.linalg.norm(sh_arm_v))
                if l_sh > 1e-4:
                    # 貫通フレームの押し出し方向平均から、手先が大きくズレない範囲(最大4.5°既定)で肩を控えめに協調逃がし
                    max_sh_rad = np.radians(float(getattr(args, "shoulder_max_deg", 4.5)))
                    pidx = np.where(pen_mask)[0]
                    rws0 = rows(E_o[pidx], T_o[pidx], S[pidx], pidx)
                    pens0 = np.stack([r[0] for r in rws0])
                    push0 = np.stack([r[1] for r in rws0])
                    wp0 = np.maximum(pens0 - tol * 0.5, 0.0)
                    ws0 = np.maximum(wp0.sum(axis=0), 1e-12)
                    avg_push = (push0 * wp0[:, :, None]).sum(axis=0) / ws0[:, None]
                    rv_sh = np.zeros((F, 3), dtype=np.float64)
                    sh_dir0 = sh_arm_v / l_sh
                    for j_p, f_p in enumerate(pidx):
                        # 腕が肩より上がっているフレームは鎖骨の自然な挙上に合わせて可動域を拡大(最大12°)し、肩貫通を防止
                        is_up = bool(T_o[f_p, 1] > S[f_p, 1] + 0.1)
                        k_sh = 0.35 if is_up else 0.16
                        lim_sh = max(max_sh_rad, np.radians(12.0)) if is_up else max_sh_rad
                        cur_v = R_sh_o[f_p] @ sh_dir0
                        tgt_v = cur_v * l_sh + avg_push[j_p] * k_sh
                        tn = float(np.linalg.norm(tgt_v))
                        if tn > 1e-6:
                            R_rot = rot_between(cur_v, tgt_v / tn)
                            qs_t = m2q(R_sh_p[f_p].T @ R_rot @ R_sh_o[f_p])
                            if np.dot(qs_t, qs_o[f_p]) < 0:
                                qs_t = -qs_t
                            rv = q_to_rotvec(qnorm(qmul(qconj(qs_o[f_p]), qs_t)))
                            rn = float(np.linalg.norm(rv))
                            if rn > lim_sh:
                                rv = rv * (lim_sh / rn)
                            rv_sh[f_p] = rv
                    if np.linalg.norm(rv_sh, axis=1).max() > 1e-4:
                        rv_sh = gaussian_filter1d(rv_sh, max(2.0, args.smooth), axis=0, mode="nearest")
                        rv_sh = limit_dynamics(rv_sh, np.radians(1.5), np.radians(0.6))
                        qs_f = qs_o.copy()
                        for f_s in np.where(np.linalg.norm(rv_sh, axis=1) > 1e-6)[0]:
                            q_new = qnorm(qmul(qs_o[f_s], rotvec_to_q(rv_sh[f_s])))
                            qs_f[f_s] = q_new if np.dot(q_new, qs_o[f_s]) >= 0 else -q_new
                        R_sh_new = np.einsum("fij,fjk->fik", R_sh_p, q2m_batch(qs_f))
                        Rp = (np.einsum("fij,fjk->fik", R_sh_new, R_sh_to_par)
                              if R_sh_to_par is not None else R_sh_new)
                        S = sh_pos + np.einsum("fij,j->fi", R_sh_new, sh_arm_v)
                        Ra_o, Rf_o = world(qa_o, qe_o)
                        E_o = S + np.einsum("fij,j->fi", Ra_o, d1v)
                        T_o = E_o + np.einsum("fij,j->fi", Rf_o, d2v)
                        Rw_o = np.einsum("fij,fjk->fik", np.einsum("fij,fjk->fik", Rf_o, R_mid2), q2m_batch(qw_o))
                        u_o = (T_o - S) / np.maximum(np.linalg.norm(T_o - S, axis=1), 1e-9)[:, None]
                        pole_o = (E_o - S) - u_o * np.sum((E_o - S) * u_o, axis=1)[:, None]
                        hand_off = [np.einsum("fij,j->fi", Rw_o, o) for o in (K["cen"], K["tip"])]
                        depth_o = depth_of(E_o, T_o, allf)
                        pen_mask = depth_o > tol
                        shoulder_out = (n_sh, qs_f)
                        max_sd = float(np.degrees(np.linalg.norm(rv_sh, axis=1).max()))
                        log("[%s] 肩の協調回避を適用 (%s: 最大 %.1f° / 残貫通 %dフレーム)" % (
                            side, n_sh, max_sd, int(pen_mask.sum())))

    wrist_only = detect_wrist_only_spin_masks(qa_o, qe_o, qw_o, T_o[:, 1], ctx.head_y)
    log("[%s] 貫通フレーム: %d / %d (手首のみ回転・頭上: %d)" % (side, pen_mask.sum(), F, wrist_only.sum()))
    if not pen_mask.any():
        if (arm_scale_info["mode"] != "none" or getattr(args, "mocap", False)
                or abs(stance_deg) > 1e-6 or pair_synced or shoulder_out is not None):
            if abs(stance_deg) > 1e-6 and stance_timing == "after":
                qa_o = apply_arm_stance(qa_o, sign, stance_deg)
                log("[%s] 腕スタンス調整(補正後): %+.1f°" % (side, stance_deg))
            out_map = {n_arm: qa_o, n_elb: qe_o, n_wr: qw_o}
            if shoulder_out is not None:
                out_map[shoulder_out[0]] = shoulder_out[1]
            return out_map, []
        return {}, []

    # ---- 押し出しIK(貫通フレームのみ・加重平均 + 反復強化でめり込みを確実に抜く)
    idx = np.where(pen_mask)[0]
    n = len(idx)

    def push_ik(Sx, Ex, Tx, pr, fidx, iters=24, rigid=False):
        for _ in range(iters):
            rws = rows(Ex, Tx, Sx, fidx)
            pens = np.stack([r[0] for r in rws])
            pushes = np.stack([r[1] for r in rws])
            ge = np.array([r[2] for r in rws])
            gt = np.array([r[3] for r in rws])
            if rigid:   # 手首も一緒に動かして腕全体を押し出す(最終手段)
                gt = np.maximum(gt, ge)
            w_pt = np.maximum(pens - tol * 0.5, 0.0) ** 2
            w_sum = np.maximum(w_pt.sum(axis=0), 1e-12)
            if (w_pt.sum(axis=0) <= 1e-12).all():
                break
            dE = (pushes * (w_pt * ge[:, None])[:, :, None]).sum(axis=0) / w_sum[:, None]
            dT = (pushes * (w_pt * gt[:, None])[:, :, None]).sum(axis=0) / w_sum[:, None]
            Ex = Ex + dE * 0.85
            Tx = Tx + dT * 0.85
            if not args.no_cross:
                Ex, Tx = ctx.enforce_arm_topology(side, Ex, Tx, fidx)
            Ex, Tx = _reproject(Sx, Ex, Tx, l1, l2, pr)
        return Ex, Tx

    # ---- 次世代エンジン: 時空間軌道最適化(CHOMP型) + 迂回ルート自動選択
    opt_E = E_o.copy()
    opt_T = T_o.copy()
    opt_mask = pen_mask.copy()
    if getattr(args, "traj_opt", True):
        # 衝突区間ごとに前後 lead フレームを含めたウィンドウ全体を同時最適化
        raw_segs, st_s, pv_s = [], int(idx[0]), int(idx[0])
        for ff in list(idx[1:]) + [None]:
            if ff is None or int(ff) - pv_s > max(6, args.lead):
                raw_segs.append((st_s, pv_s))
                if ff is not None:
                    st_s = int(ff)
            if ff is not None:
                pv_s = int(ff)

        def chomp_optimize(s0, s1, bias_vec=None, iters=16):
            fidx = np.arange(s0, s1)
            T_len = len(fidx)
            Sw = S[fidx]
            E0w, T0w, prw = E_o[fidx].copy(), T_o[fidx].copy(), pole_o[fidx]
            Ew, Tw = E0w.copy(), T0w.copy()
            if bias_vec is not None:
                # 深い貫通フレーム中心に控えめな迂回初期バイアスを与え、裏側ワープを回避
                pen_w = np.clip(depth_o[fidx] / max(float(depth_o[fidx].max()), 1e-4), 0.0, 1.0)
                if T_len >= 3:
                    pen_w = gaussian_filter1d(pen_w, 1.2, mode="nearest")
                Ew = Ew + pen_w[:, None] * bias_vec[None] * 0.55
                Tw = Tw + pen_w[:, None] * bias_vec[None] * 0.85
                if not args.no_cross:
                    Ew, Tw = ctx.enforce_arm_topology(side, Ew, Tw, fidx)
                Ew, Tw = _reproject(Sw, Ew, Tw, l1, l2, prw)
            # lam_orig=1.0 で過大増幅を防ぎ、接触がギリギリ抜ける最小変位へ収束させる
            lam_acc = max(1.0, float(args.smooth) * 1.2)
            ab = _build_chomp_band(T_len, lam_orig=1.0, lam_acc=lam_acc, pin_ends=(T_len >= 5))
            for it_c in range(iters):
                rws = rows(Ew, Tw, Sw, fidx)
                pens = np.stack([r[0] for r in rws])
                pushes = np.stack([r[1] for r in rws])
                ge = np.array([r[2] for r in rws])
                gt = np.array([r[3] for r in rws])
                if it_c >= iters - 4:
                    gt = np.maximum(gt, ge)
                w_pt = np.maximum(pens - tol * 0.5, 0.0) ** 2
                w_sum = np.maximum(w_pt.sum(axis=0), 1e-12)
                has_p = (w_pt.sum(axis=0) > 1e-12)
                if not has_p.any() and it_c >= 1:
                    break
                gE = np.where(has_p[:, None],
                              (pushes * (w_pt * ge[:, None])[:, :, None]).sum(axis=0) / w_sum[:, None], 0.0)
                gT = np.where(has_p[:, None],
                              (pushes * (w_pt * gt[:, None])[:, :, None]).sum(axis=0) / w_sum[:, None], 0.0)
                # 衝突勾配 + 強めの元軌道復元力を帯行列 A^-1 で時間全体へ滑らかに伝播
                rhs_E = gE - 0.25 * (Ew - E0w)
                rhs_T = gT - 0.28 * (Tw - T0w)
                step_E = solve_banded((2, 2), ab, rhs_E)
                step_T = solve_banded((2, 2), ab, rhs_T)
                Ew = Ew + step_E * 0.75
                Tw = Tw + step_T * 0.75
                if not args.no_cross:
                    Ew, Tw = ctx.enforce_arm_topology(side, Ew, Tw, fidx)
                Ew, Tw = _reproject(Sw, Ew, Tw, l1, l2, prw)
            # 総合エネルギー評価 (残留貫通 + 元軌道からの変位重視 + 加速度エネルギー)
            rem_d = depth_of(Ew, Tw, fidx)
            rem_pen = float(np.maximum(rem_d - tol, 0.0).sum())
            dev_e = float(np.mean(np.sum((Ew - E0w) ** 2 + (Tw - T0w) ** 2, axis=1)))
            acc_e = (float(np.mean(np.sum(np.diff(Ew, 2, axis=0) ** 2 + np.diff(Tw, 2, axis=0) ** 2, axis=1)))
                     if T_len >= 3 else 0.0)
            cost = rem_pen * 60.0 + dev_e * 3.5 + acc_e * 4.0
            return Ew, Tw, cost

        route_counts = {}
        pad_w = max(4, int(args.lead))
        for (sa, sb) in raw_segs:
            s0 = max(0, sa - pad_w)
            s1 = min(F, sb + pad_w + 1)
            T_len = s1 - s0
            if T_len < 4:
                fidx_s = np.arange(s0, s1)
                Ew, Tw = push_ik(S[fidx_s], E_o[fidx_s].copy(), T_o[fidx_s].copy(), pole_o[fidx_s], fidx_s)
                opt_E[s0:s1], opt_T[s0:s1] = Ew, Tw
                opt_mask[s0:s1] = True
                route_counts["direct"] = route_counts.get("direct", 0) + 1
                continue
            seg_max_pen = float(depth_o[sa:sb + 1].max())
            # 両腕が近接する区間(腕組み等)では迂回バイアスで相手腕を飛び越えて上下入れ替わるのを防ぐ
            other_side_c = "右" if side == "左" else "左"
            other_T_c = getattr(ctx, "wrists", {}).get(other_side_c)
            is_arm_near = (other_T_c is not None and
                           float(np.linalg.norm(T_o[sa:sb + 1] - other_T_c[sa:sb + 1], axis=1).min()) < 2.2)
            # 中〜深い貫通区間(>=0.30)で複数迂回ルート(最短・前・外・頭上時は上)を並列評価して最良ルートを採用
            cands = [("direct", None)]
            if seg_max_pen >= 0.30 and (sb - sa) >= 2 and not is_arm_near:
                cands.append(("front", np.array([0.0, 0.0, -0.22])))
                cands.append(("side", np.array([sign * 0.22, 0.0, 0.0])))
                if float(T_o[sa:sb + 1, 1].max()) > float(ctx.head_y[sa:sb + 1].min()) - 1.5:
                    cands.append(("up", np.array([0.0, 0.22, 0.0])))
            best_route, best_cost, best_Ew, best_Tw = "direct", 1e18, None, None
            for rname, bvec in cands:
                it_try = 10 if len(cands) > 1 else 16
                Ew_c, Tw_c, cost_c = chomp_optimize(s0, s1, bias_vec=bvec, iters=it_try)
                if cost_c < best_cost:
                    best_route, best_cost, best_Ew, best_Tw = rname, cost_c, Ew_c, Tw_c
            if len(cands) > 1:
                # 選ばれた最良ルートをさらに仕上げ最適化
                bmap = dict(cands)
                best_Ew, best_Tw, _ = chomp_optimize(s0, s1, bias_vec=bmap[best_route], iters=16)
            # CHOMP 後も微小な残留貫通があるフレームだけ局所押し出しで完全解消
            fidx_s = np.arange(s0, s1)
            rem_s = depth_of(best_Ew, best_Tw, fidx_s)
            if (rem_s > tol).any():
                b_loc = np.where(rem_s > tol)[0]
                b_f = fidx_s[b_loc]
                Ee_f, Te_f = push_ik(S[b_f], best_Ew[b_loc].copy(), best_Tw[b_loc].copy(), pole_o[b_f], b_f, iters=14)
                best_Ew[b_loc], best_Tw[b_loc] = Ee_f, Te_f
            opt_E[s0:s1], opt_T[s0:s1] = best_Ew, best_Tw
            opt_mask[s0:s1] = True
            route_counts[best_route] = route_counts.get(best_route, 0) + 1
        rc_str = ", ".join("%s=%d" % (k, v) for k, v in sorted(route_counts.items()))
        log("[%s] 時空間軌道最適化(CHOMP): %d区間 (%s)" % (side, len(raw_segs), rc_str))
    else:
        Sx, Ex0, Tx0, pr = S[idx], E_o[idx].copy(), T_o[idx].copy(), pole_o[idx]
        Ex0, Tx0 = push_ik(Sx, Ex0, Tx0, pr, idx)
        opt_E[idx], opt_T[idx] = Ex0, Tx0
    if timer:
        timer.lap("[%s] CHOMP最適化" % side)

    opt_idx = np.where(opt_mask)[0]

    # ---- 回転へ変換 (元姿勢からの相対増分のツイストのみ0にして余計なひねりを完全防止)
    qa_c, qe_c = qa_o.copy(), qe_o.copy()
    # 頭上・手首回転区間の端数フレームを広げて境界のがたつきを防ぐ
    w_spin = wrist_only.copy()
    for k in range(1, 5):
        w_spin[:-k] |= wrist_only[k:] & (T_o[:-k, 1] > ctx.head_y[:-k])
        w_spin[k:] |= wrist_only[:-k] & (T_o[k:, 1] > ctx.head_y[k:])

    for f in opt_idx:
        Rpf = Rp[f]
        dir1 = (opt_E[f] - S[f]) / l1
        Rs = rot_between(Ra_o[f] @ d1, dir1)
        qa = m2q(Rpf.T @ Rs @ Ra_o[f])
        dq_a = qmul(qconj(qa_o[f]), qa)
        sw_a, _ = swing_twist_decompose(dq_a, d1)
        qa = qnorm(qmul(qa_o[f], sw_a))

        Ra_w = Rpf @ q2m(qa)
        Ra_eff = Ra_w @ R_mid1[f]
        Rf0 = Ra_eff @ q2m(qe_o[f])
        dir2 = (opt_T[f] - opt_E[f]) / max(np.linalg.norm(opt_T[f] - opt_E[f]), 1e-9)
        Rf = rot_between(Rf0 @ d2, dir2) @ Rf0
        qe = m2q(Ra_eff.T @ Rf)
        dq_e = qmul(qconj(qe_o[f]), qe)
        sw_e, _ = swing_twist_decompose(dq_e, d2)
        qe = qnorm(qmul(qe_o[f], sw_e))

        for q, qo in ((qa, qa_o[f]), (qe, qe_o[f])):
            if np.dot(q, qo) < 0:
                q *= -1
        qa_c[f], qe_c[f] = qa, qe
        # 手首のみ回転区間: 元姿勢から6度未満の変化ならロック
        if args.wrist_lock and w_spin[f] and np.degrees(max(qangle(qa, qa_o[f]), qangle(qe, qe_o[f]))) < LOCK_RELEASE_DEG:
            qa_c[f], qe_c[f] = qa_o[f], qe_o[f]

    # ---- 右デルタ(回転ベクトル) d = conj(qo)*qc
    def delta(qc, qo):
        d = np.zeros((F, 3))
        for f in opt_idx:
            d[f] = q_to_rotvec(qmul(qconj(qo[f]), qc[f]))
        return d

    dA, dE = delta(qa_c, qa_o), delta(qe_c, qe_o)
    corr_deg = np.degrees(np.maximum(np.linalg.norm(dA, axis=1), np.linalg.norm(dE, axis=1)))

    # ---- 区間化 + 特徴量 + 採用率
    segs, start, prev = [], idx[0], idx[0]
    for f in list(idx[1:]) + [None]:
        if f is None or f - prev > 6:
            segs.append((int(start), int(prev)))
            if f is not None:
                start = f
        if f is not None:
            prev = f
    pmx_prof = getattr(ctx, "pmx_prof", {})
    other_side = "右" if side == "左" else "左"
    other_T = getattr(ctx, "wrists", {}).get(other_side)
    torso_i = pmx.idx("上半身")
    torso_pos = ctx.WP[torso_i] if torso_i is not None and torso_i in ctx.WP else np.zeros((F, 3))
    skirt_y = float(pmx.bones[pmx.idx("下半身")]["pos"][1]) if pmx.idx("下半身") is not None else 8.0
    global_scale = float(getattr(args, "motion_scale", 1.0))
    base_max_deg = float(getattr(args, "max_angle", 45.0))
    seg_max_rad = np.full(F, np.radians(base_max_deg))
    scale_dA, scale_dE = np.zeros((F, 3)), np.zeros((F, 3))
    motion_counts = {}

    judged = []
    wvec = np.zeros(F)
    # 1) 全区間の動作特徴量を先に集めて AI へ一括バッチ送信 (リクエスト数 1/24)
    sfeats = []
    for (a, b) in segs:
        sl = slice(a, b + 1)
        w_dist = (float(np.linalg.norm(T_o[sl] - other_T[sl], axis=1).min())
                  if other_T is not None else 9.9)
        in_front = float(((T_o[sl, 2] < torso_pos[sl, 2] - 0.1) & (T_o[sl, 1] > skirt_y - 0.5)).mean())
        above_head = float((T_o[sl, 1] > ctx.head_y[sl] - 0.2).mean())
        near_skirt = float((T_o[sl, 1] < skirt_y + 0.5).mean())
        spd = float(np.linalg.norm(np.diff(T_o[sl], axis=0), axis=1).mean()) if (b - a) >= 1 else 0.0
        sfeats.append({
            "wrist_dist": round(w_dist, 3), "in_front": round(in_front, 2),
            "above_head": round(above_head, 2), "near_skirt": round(near_skirt, 2),
            "speed": round(spd, 3),
        })
    motion_preds = ai.predict_motion_batch(pmx_prof, sfeats)
    if timer:
        timer.lap("[%s] predict_motion_batch" % side)

    # 2) 全区間の補正特徴量を先に集め、未決定区間だけ AI へ一括バッチ送信
    seg_meta = []
    to_decide_idx = []
    to_decide_feats = []
    for i_seg, (a, b) in enumerate(segs):
        sl = slice(a, b + 1)
        cd = corr_deg[sl]
        mtype, mscale, mmax_deg, msrc = motion_preds[i_seg]
        motion_counts[mtype] = motion_counts.get(mtype, 0) + 1
        # ユーザーが動き縮小率(--motion-scale < 1.0)を明示指定した場合のみ区間角度縮小を適用する。
        # 標準(1.0)時に腕組み(0.82)や頭上(0.92)を勝手に縮めると、トポロジー入れ替わりや腕上げ不足の原因になる。
        eff_scale = float(np.clip(mscale * global_scale, 0.55, 1.0)) if global_scale < 0.995 else 1.0
        eff_max = min(base_max_deg, mmax_deg)
        s0_m, s1_m = max(0, a - args.lead), min(F, b + args.lead + 1)
        seg_max_rad[s0_m:s1_m] = np.minimum(seg_max_rad[s0_m:s1_m], np.radians(eff_max))
        if eff_scale < 0.995:
            sdA = scale_motion_excursion(qa_o, a, b, eff_scale, args.lead)
            sdE = scale_motion_excursion(qe_o, a, b, eff_scale, args.lead)
            mA = np.linalg.norm(sdA, axis=1) > np.linalg.norm(scale_dA, axis=1)
            mE = np.linalg.norm(sdE, axis=1) > np.linalg.norm(scale_dE, axis=1)
            scale_dA[mA] = sdA[mA]
            scale_dE[mE] = sdE[mE]
        feat = {
            "side": side, "start": a, "end": b, "frames": b - a + 1, "motion": mtype,
            "max_pen": round(float(depth_o[sl].max()), 4),
            "mean_pen": round(float(depth_o[sl][pen_mask[sl]].mean()), 4),
            "max_corr_deg": round(float(cd.max()), 2),
            "bounce_deg": round(float(np.abs(np.diff(cd)).max()) if len(cd) > 1 else 0.0, 2),
            "wrist_only_ratio": round(float(wrist_only[sl].mean()), 3),
        }
        key = "%s:%d:%d" % (side, a, b)
        seg_meta.append((a, b, sl, mtype, eff_scale, feat, key))
        if key not in decisions_old:
            to_decide_idx.append(i_seg)
            to_decide_feats.append(feat)
    decided_ai = ai.decide_batch(to_decide_feats, deep_thr=args.deep)
    if timer:
        timer.lap("[%s] decide_batch (%d件)" % (side, len(to_decide_feats)))
    ai_w_map = {to_decide_idx[k]: decided_ai[k] for k in range(len(to_decide_idx))}

    for i_seg, (a, b, sl, mtype, eff_scale, feat, key) in enumerate(seg_meta):
        if key in decisions_old:
            w, src = decisions_old[key]["ai_weight"], decisions_old[key].get("source", "reuse")
        else:
            w = ai_w_map.get(i_seg)
            src = "ai"
            if w is None:
                w, src = rule_weight(feat, args.deep), "rule"
        wf = safety_guard(w, feat, args.deep)
        wvec[sl] = wf
        if getattr(args, "traj_opt", True):
            # CHOMP が生成した前後 lead フレームの滑らかなアプローチ軌道を切らずに活かす
            pad_w2 = max(4, int(args.lead))
            for k in range(1, pad_w2 + 1):
                wc = wf * 0.5 * (1.0 + np.cos(np.pi * k / float(pad_w2 + 1)))
                if a - k >= 0 and wc > wvec[a - k]:
                    wvec[a - k] = wc
                if b + k < F and wc > wvec[b + k]:
                    wvec[b + k] = wc
        judged.append({"key": key, "motion": mtype, "scale": round(eff_scale, 2),
                       "features": feat, "ai_weight": float(w), "weight": wf, "source": src})
        log("[%s] 区間 %d-%d [%s 縮小%.2f] 貫通%.3f 補正%.1f° → weight %.2f (%s)" % (
            side, a, b, mtype, eff_scale, feat["max_pen"], feat["max_corr_deg"], wf, src))

    # ---- 腕・ひじの予見ランプ(脊髄反射のような急回避を防止) + 平滑化
    def finalize(dd, wv, sigma, lead):
        base = dd * wv[:, None]
        if lead > 0:
            out = base.copy()
            for (a, b) in segs:
                # 開始直前(leadフレーム前)からS字コサインカーブでゆったり避け始める
                va = base[a:min(b + 1, a + 3)].mean(axis=0)
                vb = base[max(a, b - 2):b + 1].mean(axis=0)
                for k in range(1, lead + 1):
                    w_cos = 0.5 * (1.0 + np.cos(np.pi * k / float(lead + 1)))
                    if a - k >= 0:
                        cand = va * w_cos
                        if np.linalg.norm(cand) > np.linalg.norm(out[a - k]):
                            out[a - k] = cand
                    if b + k < F:
                        cand = vb * w_cos
                        if np.linalg.norm(cand) > np.linalg.norm(out[b + k]):
                            out[b + k] = cand
            base = out
        return gaussian_filter1d(base, sigma, axis=0, mode="nearest") if sigma > 0 else base

    def compose(qo, ds):
        out = qo.copy()
        for f in np.where(np.linalg.norm(ds, axis=1) > 1e-7)[0]:
            q = qmul(qo[f], rotvec_to_q(ds[f]))
            out[f] = q if np.dot(q, qo[f]) >= 0 else -q
        return out

    def clamp_rv(arr, max_rad):
        """回転ベクトル列 [F,3] の大きさを max_rad (スカラーまたは[F]) 以下に抑える"""
        nrm = np.linalg.norm(arr, axis=1)
        over = nrm > max_rad
        if over.any():
            arr = arr.copy()
            lim = max_rad[over] if np.ndim(max_rad) > 0 else max_rad
            arr[over] *= (lim / nrm[over])[:, None]
        return arr

    def rate_limit(arr, max_step_rad):
        """速度(対称スルーレート制限)+加速度制限で、反射のような急な跳ねを防止する。

        旧実装の直列前後パスは片側ランプ化して補正が遅れて立ち上がり、
        終端では一気に抜ける『反射』挙動を生んでいた。対称制限+加速度制限に置換。
        """
        return limit_dynamics(arr, max_step_rad,
                              np.radians(float(getattr(args, "max_accel_deg", 2.0))))

    max_ang_deg = base_max_deg
    max_ang_rad = seg_max_rad
    max_step_rad = np.radians(float(getattr(args, "max_step_deg", 5.0)))
    clamped_segs = []
    for (a, b) in segs:
        if float(corr_deg[a:b + 1].max()) > max_ang_deg:
            clamped_segs.append((a, b, round(float(corr_deg[a:b + 1].max()), 1)))

    dA_c = clamp_rv(dA, max_ang_rad)
    dE_c = clamp_rv(dE, max_ang_rad)
    # CHOMP 有効時は既に前後アプローチ最適化済みのため、finalize での二重引き伸ばしを避ける
    fin_smooth = args.smooth * 0.5 if getattr(args, "traj_opt", True) else args.smooth
    fin_lead = 0 if getattr(args, "traj_opt", True) else args.lead
    dsA = rate_limit(clamp_rv(finalize(dA_c, wvec, fin_smooth, fin_lead) + scale_dA, max_ang_rad), max_step_rad)
    dsE = rate_limit(clamp_rv(finalize(dE_c, wvec, fin_smooth, fin_lead) + scale_dE, max_ang_rad), max_step_rad)
    qa_f, qe_f = compose(qa_o, dsA), compose(qe_o, dsE)
    Ra_f, Rf_f = world(qa_f, qe_f)
    E_f = S + np.einsum("fij,j->fi", Ra_f, d1v)
    T_f = E_f + np.einsum("fij,j->fi", Rf_f, d2v)
    dep_f = depth_of(E_f, T_f, allf)
    log("[%s] 補正後の最大貫通: %.3f (補正前 %.3f / 最大補正角上限 %.0f°)" % (side, dep_f.max(), depth_o.max(), max_ang_deg))

    # ---- 残留接触の除去: 増分を必ず平滑化・上限クリップ・速度制限してから反映し、急な動きを防ぐ
    if getattr(args, "clear_contact", True):
        for it in range(4):
            bad = np.where(dep_f > tol)[0]
            if len(bad) == 0:
                break
            sel = np.unique(np.clip(np.concatenate([bad + k for k in range(-2, 3)]), 0, F - 1))
            Sr = S[sel]
            Er, Tr = E_f[sel].copy(), T_f[sel].copy()
            uu = (Tr - Sr) / np.maximum(np.linalg.norm(Tr - Sr, axis=1), 1e-9)[:, None]
            prr = (Er - Sr) - uu * np.sum((Er - Sr) * uu, axis=1)[:, None]
            Er, Tr = push_ik(Sr, Er, Tr, prr, sel, 24, rigid=(it >= 2))
            resA, resE = np.zeros((F, 3)), np.zeros((F, 3))
            for j, f in enumerate(sel):
                if dep_f[f] <= tol and np.linalg.norm(Er[j] - E_f[f]) < 1e-9 and np.linalg.norm(Tr[j] - T_f[f]) < 1e-9:
                    continue
                Rpf = Rp[f]
                dir1 = (Er[j] - Sr[j]) / l1
                Ra_c = Ra_f[f]
                Rs = rot_between(Ra_c @ d1, dir1)
                qa = m2q(Rpf.T @ Rs @ Ra_c)
                sw_a, _ = swing_twist_decompose(qmul(qconj(qa_f[f]), qa), d1)
                qa = qnorm(qmul(qa_f[f], sw_a))
                Ra_eff = Rpf @ q2m(qa) @ R_mid1[f]
                Rf0 = Ra_eff @ q2m(qe_f[f])
                dir2 = (Tr[j] - Er[j]) / max(np.linalg.norm(Tr[j] - Er[j]), 1e-9)
                qe = m2q(Ra_eff.T @ rot_between(Rf0 @ d2, dir2) @ Rf0)
                sw_e, _ = swing_twist_decompose(qmul(qconj(qe_f[f]), qe), d2)
                qe = qnorm(qmul(qe_f[f], sw_e))
                resA[f] = q_to_rotvec(qmul(qconj(qa_f[f]), qa))
                resE[f] = q_to_rotvec(qmul(qconj(qe_f[f]), qe))
            sm_sig = max(1.2, args.smooth * 0.6)
            dsA = rate_limit(clamp_rv(dsA + gaussian_filter1d(resA, sm_sig, axis=0, mode="nearest"), max_ang_rad), max_step_rad)
            dsE = rate_limit(clamp_rv(dsE + gaussian_filter1d(resE, sm_sig, axis=0, mode="nearest"), max_ang_rad), max_step_rad)
            qa_f, qe_f = compose(qa_o, dsA), compose(qe_o, dsE)
            Ra_f, Rf_f = world(qa_f, qe_f)
            E_f = S + np.einsum("fij,j->fi", Ra_f, d1v)
            T_f = E_f + np.einsum("fij,j->fi", Rf_f, d2v)
            dep_f = depth_of(E_f, T_f, allf)
        log("[%s] 残留接触除去後の最大貫通: %.3f" % (side, dep_f.max()))
    if timer:
        timer.lap("[%s] 残留接触除去" % side)

    # ---- AI検品＆自動再修正: 異常区間をまとめてバッチ検品(明確区間はルール即決・グレー区間のみ12件単位LLM)
    fixed_cnt = 0
    review_logs = []
    rev_items = []
    for (a, b) in segs:
        sl = slice(max(0, a - 1), min(F, b + 2))
        rem = float(dep_f[a:b + 1].max())
        ra_s, re_s = dsA[sl], dsE[sl]
        jump = float(np.degrees(max(
            np.linalg.norm(np.diff(ra_s, axis=0), axis=1).max() if len(ra_s) > 1 else 0.0,
            np.linalg.norm(np.diff(re_s, axis=0), axis=1).max() if len(re_s) > 1 else 0.0,
        )))
        jerk = float(np.degrees(max(
            np.linalg.norm(np.diff(ra_s, 2, axis=0), axis=1).max() if len(ra_s) > 2 else 0.0,
            np.linalg.norm(np.diff(re_s, 2, axis=0), axis=1).max() if len(re_s) > 2 else 0.0,
        )))
        if rem <= tol and jump <= 15.0 and jerk <= 10.0:
            continue
        rep = {
            "side": side, "start": a, "end": b,
            "rem_pen": round(rem, 4), "max_jump_deg": round(jump, 1), "max_jerk_deg": round(jerk, 1),
        }
        rev_items.append((a, b, rem, jump, rep))
    rev_res, rev_llm_calls = ai.review_batch([it[4] for it in rev_items]) if rev_items else ([], 0)
    for (a, b, rem, jump, _rep), (act, rsrc) in zip(rev_items, rev_res):
        # 優先順位を固定 (repush > smooth > ok): 貫通が残る区間へ smooth を当てて振動・再貫通するのを防止
        if rem > tol * 1.5:
            act = "repush"
        if act == "smooth" and (b - a) >= 2:
            s0, s1 = max(0, a - 4), min(F, b + 5)
            # 区間だけ切り取って貼り戻すと境界に段差ができるため、全列平滑へ滑らかにブレンドする
            dsA = blend_smooth(dsA, s0, s1, max(2.0, args.smooth))
            dsE = blend_smooth(dsE, s0, s1, max(2.0, args.smooth))
            fixed_cnt += 1
            review_logs.append({"seg": [a, b], "action": "smooth", "source": rsrc, "jump": round(jump, 1)})
        elif act == "repush" and rem > tol:
            review_logs.append({"seg": [a, b], "action": "keep_cap", "source": rsrc, "rem_pen": round(rem, 3)})
    if fixed_cnt:
        dsA = rate_limit(clamp_rv(dsA, max_ang_rad), max_step_rad)
        dsE = rate_limit(clamp_rv(dsE, max_ang_rad), max_step_rad)
        qa_f, qe_f = compose(qa_o, dsA), compose(qe_o, dsE)
        Ra_f, Rf_f = world(qa_f, qe_f)
        E_f = S + np.einsum("fij,j->fi", Ra_f, d1v)
        T_f = E_f + np.einsum("fij,j->fi", Rf_f, d2v)
        dep_f = depth_of(E_f, T_f, allf)
        log("[%s] AI検品・平滑再調整 (%d区間) 後の最大貫通: %.3f" % (side, fixed_cnt, dep_f.max()))
    if timer:
        timer.lap("[%s] ai.review (%d件/AI %d回)" % (side, len(rev_items), rev_llm_calls))

    # ---- 最終トポロジー検証: 後処理(weight/平滑/速度制限)で両腕の上下関係が反転したフレームを滑らかに戻す
    if not args.no_cross:
        E_t, T_t = ctx.enforce_arm_topology(side, E_f.copy(), T_f.copy(), allf)
        topo_f = np.where(
            (np.linalg.norm(E_t - E_f, axis=1) > 1e-4) | (np.linalg.norm(T_t - T_f, axis=1) > 1e-4)
        )[0]
        if len(topo_f):
            E_t[topo_f], T_t[topo_f] = _reproject(S[topo_f], E_t[topo_f], T_t[topo_f], l1, l2, pole_o[topo_f])
            topoA, topoE = np.zeros((F, 3)), np.zeros((F, 3))
            for f in topo_f:
                Rpf = Rp[f]
                dir1 = (E_t[f] - S[f]) / l1
                qa = m2q(Rpf.T @ rot_between(Ra_f[f] @ d1, dir1) @ Ra_f[f])
                sw_a, _ = swing_twist_decompose(qmul(qconj(qa_f[f]), qa), d1)
                qa = qnorm(qmul(qa_f[f], sw_a))
                Ra_eff = Rpf @ q2m(qa) @ R_mid1[f]
                Rf0 = Ra_eff @ q2m(qe_f[f])
                dir2 = (T_t[f] - E_t[f]) / max(np.linalg.norm(T_t[f] - E_t[f]), 1e-9)
                qe = m2q(Ra_eff.T @ rot_between(Rf0 @ d2, dir2) @ Rf0)
                sw_e, _ = swing_twist_decompose(qmul(qconj(qe_f[f]), qe), d2)
                qe = qnorm(qmul(qe_f[f], sw_e))
                topoA[f] = q_to_rotvec(qmul(qconj(qa_f[f]), qa))
                topoE[f] = q_to_rotvec(qmul(qconj(qe_f[f]), qe))
            sm_t = max(1.2, args.smooth * 0.6)
            dsA = rate_limit(clamp_rv(dsA + gaussian_filter1d(topoA, sm_t, axis=0, mode="nearest"), max_ang_rad), max_step_rad)
            dsE = rate_limit(clamp_rv(dsE + gaussian_filter1d(topoE, sm_t, axis=0, mode="nearest"), max_ang_rad), max_step_rad)
            qa_f, qe_f = compose(qa_o, dsA), compose(qe_o, dsE)
            Ra_f, Rf_f = world(qa_f, qe_f)
            E_f = S + np.einsum("fij,j->fi", Ra_f, d1v)
            T_f = E_f + np.einsum("fij,j->fi", Rf_f, d2v)
            dep_f = depth_of(E_f, T_f, allf)
            log("[%s] 最終トポロジー検証: %dフレームの上下入れ替わりを滑らかに防止" % (side, len(topo_f)))

    if abs(stance_deg) > 1e-6 and stance_timing == "after":
        qa_f = apply_arm_stance(qa_f, sign, stance_deg)
        Ra_f, Rf_f = world(qa_f, qe_f)
        E_f = S + np.einsum("fij,j->fi", Ra_f, d1v)
        T_f = E_f + np.einsum("fij,j->fi", Rf_f, d2v)
        dep_f = depth_of(E_f, T_f, allf)
        log("[%s] 腕スタンス調整(補正後): %+.1f°" % (side, stance_deg))

    if not hasattr(ctx, "report"):
        ctx.report = {}
    max_dev_deg = float(np.degrees(max(np.linalg.norm(dsA, axis=1).max(), np.linalg.norm(dsE, axis=1).max())))
    max_step_deg = float(np.degrees(max(
        np.linalg.norm(np.diff(dsA, axis=0), axis=1).max() if F > 1 else 0.0,
        np.linalg.norm(np.diff(dsE, axis=0), axis=1).max() if F > 1 else 0.0,
    )))
    ctx.report[side] = {
        "pen_frames_before": int(pen_mask.sum()),
        "pen_frames_after": int((dep_f > tol).sum()),
        "pen_before": round(float(depth_o.max()), 3),
        "pen_after": round(float(dep_f.max()), 3),
        "max_dev_deg": round(max_dev_deg, 1),
        "max_step_deg": round(max_step_deg, 1),
        "arm_scale": arm_scale_info,
        "motions": motion_counts,
        "clamped_segs": clamped_segs[:10],
        "reviews": review_logs[:10],
    }

    def verify(qa, qe, fidx=None):
        """書き込み後のキー列から再サンプルした姿勢の貫通量を返す (fidx指定時は局所フレームのみ高速評価)"""
        if fidx is None:
            Ra_, Rf_ = world(qa, qe)
            E_ = S + np.einsum("fij,j->fi", Ra_, d1v)
            T_ = E_ + np.einsum("fij,j->fi", Rf_, d2v)
            return depth_of(E_, T_, allf)
        fi = np.asarray(fidx, dtype=np.int64)
        Ra_ = np.einsum("fij,fjk->fik", Rp[fi], q2m_batch(qa))
        Rf_ = np.einsum("fij,fjk->fik", np.einsum("fij,fjk->fik", Ra_, R_mid1[fi]), q2m_batch(qe))
        E_ = S[fi] + np.einsum("fij,j->fi", Ra_, d1v)
        T_ = E_ + np.einsum("fij,j->fi", Rf_, d2v)
        return depth_of(E_, T_, fi)
    if not hasattr(ctx, "verify"):
        ctx.verify = {}
    ctx.verify[side] = (verify, tol, dep_f)
    if not args.no_cross:
        ctx.set_arm_dyn(side, {"S": S, "E": E_f, "T": T_f, "K": K,
                               "tipv": np.einsum("fij,j->fi", Rw_o, K["tip"])})
    if ctx.hand_pair_mask is not None and ctx.hand_pair_mask.any():
        if not hasattr(ctx, "pair_shift"):
            ctx.pair_shift = {}
        ctx.pair_shift[side] = np.where(ctx.hand_pair_mask[:, None], T_f - T_o, 0.0)

    # ---- 手首の回転は腕・ひじの最終姿勢確定後に計算する
    # 腕を上げながら大きく回転する動作で手首を元のワールド向き(Rw_o)へ引き戻すと
    # 手首が取り残されたように折れ曲がるため、挙上区間・高速回転区間は前腕ローカル(qw_o)へ自然追従させる。
    qw_f = qw_o.copy()
    ae_changed = (np.linalg.norm(dsA, axis=1) > 1e-4) | (np.linalg.norm(dsE, axis=1) > 1e-4)
    # 腕の角速度(フレーム間変化)が高い区間や、手首が肩より高く上がっている区間を検出
    arm_spd = np.zeros(F)
    if F > 1:
        da_step = 2.0 * np.arccos(np.clip(np.abs(np.sum(qa_o[1:] * qa_o[:-1], axis=1)), 0.0, 1.0))
        arm_spd[1:] = np.degrees(da_step)
    arm_raised = T_o[:, 1] > (S[:, 1] + 0.15)
    max_wr_sw = np.radians(8.0)
    max_wr_tw = np.radians(10.0)
    max_wr_rad = np.radians(10.0)
    rv_w = np.zeros((F, 3))
    for f in np.where(ae_changed)[0]:
        if arm_raised[f] or arm_spd[f] > 4.0:
            continue   # 腕上げ・回転中は前腕にそのまま追従させ、手首の取り残しを防止
        qw_t = m2q((Rf_f[f] @ R_mid2[f]).T @ Rw_o[f])
        q_del = qnorm(qmul(qconj(qw_o[f]), qw_t))
        q_sw, q_tw = swing_twist_decompose(q_del, d2)
        rv_s = q_to_rotvec(q_sw) * 0.35
        rv_t = q_to_rotvec(q_tw) * 0.45
        ns = np.linalg.norm(rv_s)
        if ns > max_wr_sw:
            rv_s = rv_s * (max_wr_sw / ns)
        nt = np.linalg.norm(rv_t)
        if nt > max_wr_tw:
            rv_t = rv_t * (max_wr_tw / nt)
        rv_w[f] = q_to_rotvec(qnorm(qmul(rotvec_to_q(rv_s), rotvec_to_q(rv_t))))
    if np.linalg.norm(rv_w, axis=1).max() > 1e-7:
        if args.smooth > 0:
            rv_w = gaussian_filter1d(rv_w, max(1.2, args.smooth * 0.7), axis=0, mode="nearest")
        rv_w = rate_limit(clamp_rv(rv_w, max_wr_rad), max_step_rad)
        for f in np.where(np.linalg.norm(rv_w, axis=1) > 1e-7)[0]:
            qw = qmul(qw_o[f], rotvec_to_q(rv_w[f]))
            qw_f[f] = qw if np.dot(qw, qw_o[f]) >= 0 else -qw
    out_map = {n_arm: qa_f, n_elb: qe_f, n_wr: qw_f}
    if shoulder_out is not None:
        out_map[shoulder_out[0]] = shoulder_out[1]
    return out_map, judged


def _rdp_keys(qfinal, a, b, must, tol_rad):
    """区間 [a, b] を球面線形補間の誤差 tol_rad 以内で間引く (RDP)"""
    keep = sorted(f for f in must if a <= f <= b)
    if not keep or keep[0] != a:
        keep.insert(0, a)
    if keep[-1] != b:
        keep.append(b)
    added = True
    while added:
        added = False
        new_keep = list(keep)
        for p, q in zip(keep[:-1], keep[1:]):
            if q - p <= 1:
                continue
            t = (np.arange(p + 1, q) - p) / float(q - p)
            interp = qslerp_batch(np.tile(qfinal[p], (len(t), 1)), np.tile(qfinal[q], (len(t), 1)), t)
            dots = np.abs(np.sum(interp * qfinal[p + 1:q], axis=1))
            errs = 2.0 * np.arccos(np.clip(dots, 0.0, 1.0))
            worst = int(np.argmax(errs))
            if errs[worst] > tol_rad:
                new_keep.append(p + 1 + worst)
                added = True
        keep = sorted(set(new_keep))
    return keep


def bake(track, qfinal, F, key_tol_deg=2.0):
    """元々打ち込まれているキーフレームだけを補正後の姿勢へ更新する (新規キーは追加しない)"""
    orig_p, orig_q = track.sample(F)
    tol = np.radians(0.15)
    cnt = 0
    for f in track.frames():
        if f < F and qangle(orig_q[f], qfinal[f]) > tol:
            k = track.keys[f]
            k.quat, k.dirty = qfinal[f].copy(), True
            cnt += 1
    track._fr_np = None
    return cnt


def insert_key(track, qfinal, f, orig_p, base_raw):
    """指定フレーム f にだけ補正後姿勢のキーを追加する (2点間補間で接触した箇所用 / O(1))"""
    f = int(f)
    if f in track.keys:
        k = track.keys[f]
        if qangle(k.quat, qfinal[f]) <= np.radians(0.15):
            return False
        k.quat, k.dirty = qfinal[f].copy(), True
    else:
        k = Key(base_raw)
        # 追加キーは線形補間に統一する。SMOOTH(イーズ)補間はキー前後で速度が
        # 0近くまで落ちて再加速するため、補正の脈動(反射感)の原因になっていた。
        k.frame, k.pos, k.quat, k.interp, k.dirty = f, orig_p[f].copy(), qfinal[f].copy(), LINEAR_INTERP, True
        track.keys[f] = k
    track._fr_np = None
    return True


def fix_foot_ground(tracks, F, log):
    """足IKの床沈み(Y<0)クランプと、縮尺差による一定の浮きズレを床(Y=0)へ接地補正する"""
    fixed_bones = []
    for nm in ("左足ＩＫ", "右足ＩＫ"):
        if nm not in tracks or not tracks[nm].keys:
            continue
        tr = tracks[nm]
        ys = tr.sample(F)[0][:, 1]
        p05 = float(np.percentile(ys, 5))
        p15 = float(np.percentile(ys, 15))
        # 下位5%〜15%が狭い帯域で一定量だけ浮いている場合は接地オフセットとして差し引く
        y_off = p05 if (0.03 <= p05 <= 0.80 and abs(p15 - p05) < 0.08) else 0.0
        cnt_sink, cnt_lift = 0, 0
        for k in tr.keys.values():
            y = float(k.pos[1])
            ny = y - y_off if y_off > 0.0 else y
            if ny < -0.02:
                ny = 0.0
                cnt_sink += 1
            elif y_off > 0.0:
                ny = max(0.0, ny)
                cnt_lift += 1
            if abs(ny - y) > 1e-4:
                k.pos[1] = ny
                k.dirty = True
        if cnt_sink or cnt_lift:
            tr._fr_np = None
            fixed_bones.append(nm)
            log("[接地補正] %s: 床沈み補正 %dキー / 浮き補正 %.3f (%dキー)" % (nm, cnt_sink, y_off, cnt_lift))
    return fixed_bones


def fix_feet(pmx, tracks, F, log, keep_pairs=True):
    nl, nr = "左足ＩＫ", "右足ＩＫ"
    if nl not in tracks or nr not in tracks:
        return
    il, ir = pmx.idx("左足"), pmx.idx("右足")
    if il is None or ir is None:
        return
    xl0, xr0 = float(pmx.bones[il]["pos"][0]), float(pmx.bones[ir]["pos"][0])
    sel = np.isin(pmx.vdom, [il, pmx.idx("左ひざ") if pmx.idx("左ひざ") is not None else -9])
    if sel.sum() < 20:
        return
    r = float(np.percentile(np.abs(np.abs(pmx.vpos[sel][:, 0]) - abs(xl0)), 90)) + 0.1
    dmin = 2 * r * 0.9

    pl_o, ql = tracks[nl].sample(F)
    pr_o, qr = tracks[nr].sample(F)
    foot_pair_mask = np.zeros(F, dtype=bool)
    if keep_pairs:
        dx_o = (pl_o[:, 0] + xl0) - (pr_o[:, 0] + xr0)
        dy_o = np.abs(pl_o[:, 1] - pr_o[:, 1])
        dz_o = np.abs(pl_o[:, 2] - pr_o[:, 2])
        # 左右が交差せず連続4f以上隣り合って揃っている区間(足を揃えてジャンプ・直立など)を保護
        aligned = (dx_o >= 0.0) & (dx_o < dmin * 1.15) & (dz_o < dmin) & (dy_o < dmin * 0.8)
        foot_pair_mask = detect_sustained_mask(aligned, min_frames=4, pad=2)
        if foot_pair_mask.any():
            log("[ペア保護] 連続した両足そろえ区間を検出: %dフレーム (無理な引き離しを抑制)" % int(foot_pair_mask.sum()))
    dmin_arr = np.where(foot_pair_mask, dmin * 0.45, dmin)

    def foot_push(pl, pr):
        """全フレームのワールドX差から、左・右それぞれの必要なX押し出し量(符号付き)を返す"""
        wl = pl[:, 0] + xl0
        wr = pr[:, 0] + xr0
        dx = wl - wr
        near = (np.abs(dx) < dmin_arr) & (np.abs(pl[:, 2] - pr[:, 2]) < dmin) & (np.abs(pl[:, 1] - pr[:, 1]) < dmin)
        # 交差が浅ければ元の左右へ戻し、完全に反対側へ抜けている場合は近い外側へ逃がす
        sgn = np.where(dx >= -0.3 * dmin_arr, 1.0, -1.0)
        need = np.where(near, np.maximum(dmin_arr - sgn * dx, 0.0), 0.0)
        return need * sgn, -need * sgn

    def smooth_push(p):
        # 足IKの押し出し量もフレーム間で滑らかにする (生の押し出しはキーごとに跳ねる)
        return gaussian_filter1d(np.asarray(p, dtype=float), 1.5, axis=0, mode="nearest") if len(p) >= 3 else p

    # 1) 元から打ち込まれているキーフレームだけを修正
    pl, pr = pl_o, pr_o
    base_raw = {nl: tracks[nl].keys[tracks[nl].frames()[0]].raw,
                nr: tracks[nr].keys[tracks[nr].frames()[0]].raw}
    _push_l, _push_r = foot_push(pl, pr)
    push_l, push_r = smooth_push(_push_l), smooth_push(_push_r)
    cnt = 0
    for name, push, other in ((nl, push_l, nr), (nr, push_r, nl)):
        for f in tracks[name].frames():
            if f < F and abs(push[f]) > 1e-4:
                share = 0.5 if f in tracks[other].keys else 1.0
                k = tracks[name].keys[f]
                k.pos[0] += push[f] * share
                k.dirty = True
                cnt += 1
        tracks[name]._fr_np = None

    # 2) 2点間の補間中で接触している箇所にだけ、ピークフレームへキーを追加
    added = 0
    tried = set()
    for _ in range(15):
        pl = tracks[nl].sample(F)[0]
        pr = tracks[nr].sample(F)[0]
        push_l, push_r = foot_push(pl, pr)
        push_l, push_r = smooth_push(push_l), smooth_push(push_r)
        pen = np.abs(push_l)
        bad = np.where(pen > 0.02)[0]
        if len(bad) == 0:
            break
        # 連続する接触区間ごとにピーク1フレームへ一括追加
        segs_b, sb, pb = [], int(bad[0]), int(bad[0])
        for bf in list(bad[1:]) + [None]:
            if bf is None or int(bf) - pb > 3:
                segs_b.append((sb, pb))
                if bf is not None:
                    sb = int(bf)
            if bf is not None:
                pb = int(bf)
        progressed = False
        for sa, sb2 in segs_b:
            f = sa + int(np.argmax(pen[sa:sb2 + 1]))
            if f in tried:
                continue
            tried.add(f)
            for name, pos_arr, q_arr, push in ((nl, pl, ql, push_l), (nr, pr, qr, push_r)):
                tr = tracks[name]
                if f in tr.keys:
                    tr.keys[f].pos[0] += push[f] * 0.5
                    tr.keys[f].dirty = True
                else:
                    k = Key(base_raw[name])
                    k.frame = f
                    k.pos = pos_arr[f].copy()
                    k.pos[0] += push[f] * 0.5
                    k.quat = q_arr[f].copy()
                    k.interp, k.dirty = LINEAR_INTERP, True
                    tr.keys[f] = k
                tr._fr_np = None
            added += 1
            progressed = True
        if not progressed:
            break
    if cnt or added:
        log("[足IK] 足同士の貫通を修正 (既存 %d キー / 補間追加 %d フレーム)" % (cnt, added))


# ---------------------------------------------------------------- main
def sha1_of(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None, log=None, ext_dyn=None):
    log = log or (lambda s: print(s, flush=True))
    ap = argparse.ArgumentParser(description="MMDモーション自動干渉補正")
    ap.add_argument("pmx")
    ap.add_argument("vmd")
    ap.add_argument("-o", "--output")
    ap.add_argument("--no-ai", action="store_true", help="AIを使わずルールベースで判断")
    ap.add_argument("--model", help="GGUFモデルのパス(省略時は同梱modelsを探索)")
    ap.add_argument("--model2", default=None,
                    help="合議用セカンドGGUFモデルのパス (decide=平均 / review=厳しい方 / 提案=平均で2つのAIが総合判断する)")
    ap.add_argument("--reuse-decisions", action="store_true", help=".decisions.json を再利用")
    ap.add_argument("--deep", type=float, default=DEEP_PEN_DEFAULT)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--smooth", type=float, default=2.0, help="補正量の時間平滑化sigma(フレーム)")
    ap.add_argument("--lead", type=int, default=8, help="接触前後でゆったり避け始める予見フレーム数")
    ap.add_argument("--max-angle", type=float, default=45.0, help="元姿勢からの最大補正角上限(度・腕組み等の崩れ防止)")
    ap.add_argument("--motion-scale", type=float, default=1.0, help="全体の動き縮小率(0.6〜1.0・小さいほど動きをコンパクト化)")
    ap.add_argument("--fit-scale", dest="fit_scale", action="store_true", help="センター・グルーブ・足IKの移動量をPMX縮尺へ自動合わせ(標準:有効)")
    ap.add_argument("--no-fit-scale", dest="fit_scale", action="store_false", help="移動量の自動縮尺合わせを無効化")
    ap.add_argument("--scale-only", action="store_true", help="縮尺合わせ(移動量+腕角度縮尺)のみ行いIK押し出しを行わない")
    ap.add_argument("--vmd-scale", type=float, default=0.0, help="移動量の手動縮尺倍率(0で自動/--fit-scale併用)")
    ap.add_argument("--key-tol", type=float, default=2.0, help="キー間引きの許容誤差(度)")
    ap.add_argument("--no-arms", action="store_true", help="腕・ひじ・手首の補正を行わない")
    ap.add_argument("--no-feet", action="store_true", help="足IKの補正を行わない")
    ap.add_argument("--no-wrist-lock", dest="wrist_lock", action="store_false", help="頭上・手首のみ回転区間のロックを無効化")
    ap.add_argument("--no-head", action="store_true", help="頭の回避を行わない")
    ap.add_argument("--no-cross", action="store_true", help="腕どうしのクロス(交差)回避を行わない")
    ap.add_argument("--no-hand", action="store_true", help="手・指のめり込み回避を行わない")
    ap.add_argument("--no-clear-contact", dest="clear_contact", action="store_false", help="補正後の残留接触除去を行わない")
    ap.add_argument("--max-step-deg", type=float, default=5.0,
                    help="補正量の1フレーム最大変化速度(度/f・小さいほど反射的な急変を抑える)")
    ap.add_argument("--max-accel-deg", type=float, default=2.0,
                    help="補正量の加速度上限(度/f^2・ジャーク抑制。小さいほど滑らか)")
    ap.add_argument("--mocap", action="store_true",
                    help="モーションキャプチャー用設定を有効化 (入力ノイズ除去+強めの平滑化/予見+厳しい速度・加速度制限+細かいキー許容誤差)")
    ap.add_argument("--mocap-smooth", type=float, default=1.2,
                    help="モーションキャプチャー入力のノイズ除去sigma(フレーム)")
    ap.add_argument("--twist-distribute", dest="twist_distribute", action="store_true",
                    help="腕・ひじのツイスト成分を腕捩・手捩ボーンへ分散する(既定: 有効)")
    ap.add_argument("--no-twist-distribute", dest="twist_distribute", action="store_false",
                    help="腕捩・手捩ボーンへの捩り分散を無効化")
    ap.add_argument("--twist-ratio", type=float, default=0.5,
                    help="腕捩・手捩ボーンへ分散するツイスト割合(0.0〜1.0・既定0.5)")
    ap.add_argument("--arm-stance-deg", type=float, default=0.0,
                    help="左右の腕の開き(スタンス)を一律オフセット調整する角度(度・正値で外へ開く)")
    ap.add_argument("--arm-stance-timing", choices=("before", "after"), default="before",
                    help="腕スタンス調整の適用タイミング(before: 補正前 / after: 補正後)")
    ap.add_argument("--morph-map", default=None,
                    help="モーフ置換・倍率・上限調整用JSONファイルのパス(未指定時は表情トラックを1バイトも変更せず保持)")
    ap.add_argument("--morph-note", default=None,
                    help="日本語の簡単なメモからモーフ置換・控えめ調整を解釈する(例: あを「あ2」にして少し弱める。口を控えめに)")
    ap.add_argument("--fix-morph", dest="fix_morph", action="store_true",
                    help="表情モーフの破綻(目のつぶれ・口の閉じすぎ)を自動補正する(標準:有効)")
    ap.add_argument("--no-fix-morph", dest="fix_morph", action="store_false",
                    help="表情モーフの破綻自動補正を無効化")
    ap.add_argument("--morph-vmd", default=None,
                    help="独立した表情VMDファイルのパス(任意・指定時はその表情VMDへ破綻補正/調整を適用して別出力)")
    ap.add_argument("--morph-out", default=None,
                    help="独立表情VMDの出力パス(省略時は <morph-vmd>_<PMX名>_fixed.vmd)")
    ap.add_argument("--auto-tune", action="store_true",
                    help="AI(または内蔵診断)にPMX/VMDを診断させてスライダー値を自動決定してから補正を実行する")
    ap.add_argument("--add-semi-bones", dest="add_semi_bones", action="store_true",
                    help="PMXに不足している準標準ボーンを自動追加して別名(_semi.pmx)へ出力する(標準:有効)")
    ap.add_argument("--no-add-semi-bones", dest="add_semi_bones", action="store_false",
                    help="準標準ボーンの自動追加を無効化")
    ap.add_argument("--eye-sum-max", type=float, default=1.0,
                    help="目モーフの同時発動合計上限(既定1.0・左右ウィンク同時発動は許容)")
    ap.add_argument("--mouth-sum-max", type=float, default=1.0,
                    help="口モーフの同時発動合計上限(既定1.0)")
    ap.add_argument("--eye-max", type=float, default=1.0,
                    help="目モーフ単体の上限値(既定1.0)")
    ap.add_argument("--mouth-max", type=float, default=1.0,
                    help="口モーフ単体の上限値(既定1.0)")
    ap.add_argument("--morph-tol", type=float, default=0.005,
                    help="表情補正後のキー間引き許容誤差(既定0.005)")
    ap.add_argument("--src-pmx", default=None,
                    help="作成元モデルのPMXファイルパス(任意・指定時は脚長/センター高さ比・腕比・目高さ差を参照)")
    ap.add_argument("--src-height", type=float, default=0.0,
                    help="作成元モデルの基準身長(任意・50以上はcmとして1MMD単位=8cm換算、50未満はMMD単位)")
    ap.add_argument("--wav", default=None,
                    help="BGMのWAVファイル (指定時は最初の音の立ち上がりを自動検出し、モーションの開始をその位置まで遅らせる)")
    ap.add_argument("--delay-sec", type=float, default=0.0,
                    help="モーション開始を遅らせる秒数 (WAV検出位置へ加算される。WAVなしの単独指定も可)")
    ap.add_argument("--delay-frames", type=int, default=-1,
                    help="モーション開始を遅らせるフレーム数 (0以上を指定すると最優先)")
    ap.add_argument("--camera-vmd", default=None,
                    help="補正対象のカメラVMDファイルパス(任意・--src-pmxまたは--src-heightと併用)")
    ap.add_argument("--camera-out", default=None,
                    help="補正後カメラVMDの出力パス(省略時は <camera-vmd>_fixed.vmd)")
    ap.add_argument("--no-keep-pairs", dest="keep_pairs", action="store_false",
                    help="連続した両手合わせ・両足そろえ区間の自動保護を無効化")
    ap.add_argument("--use-sdf", dest="use_sdf", action="store_true",
                    help="PMX実メッシュから3D符号付き距離場(SDF)を自動構築して高精度判定を行う(既定:有効)")
    ap.add_argument("--sdf-res", type=int, default=26,
                    help="実メッシュSDFのグリッド解像度 (大きいほどスカート等の凹凸を正確に捉えるが構築が遅くなる・既定26)")
    ap.add_argument("--no-sdf", dest="use_sdf", action="store_false",
                    help="実メッシュ3D SDFを無効化し従来の円柱カプセル判定のみを使用")
    ap.add_argument("--traj-opt", dest="traj_opt", action="store_true",
                    help="時空間軌道最適化(CHOMP型)+迂回ルート自動選択を有効化(既定:有効)")
    ap.add_argument("--no-traj-opt", dest="traj_opt", action="store_false",
                    help="時空間軌道最適化を無効化し従来のフレーム単位押し出しを使用")
    ap.add_argument("--coop-shoulder", dest="coop_shoulder", action="store_true",
                    help="肩ボーン(左肩/右肩)も小さく協調させて自然な回避を行う(標準:有効)")
    ap.add_argument("--no-coop-shoulder", dest="coop_shoulder", action="store_false",
                    help="肩ボーンの協調回避を無効化")
    ap.add_argument("--shoulder-max-deg", type=float, default=4.5,
                    help="肩協調回避の最大回転角(度・既定4.5)")
    ap.set_defaults(wrist_lock=True, clear_contact=True, twist_distribute=True,
                    keep_pairs=True, use_sdf=True, traj_opt=True,
                    coop_shoulder=True, fit_scale=True, fix_morph=True,
                    add_semi_bones=True)
    args = ap.parse_args(argv)
    if args.mocap:
        # モキャプ向けプリセット: 個別指定が既定値のままの項目だけを引き締める
        args.smooth = max(args.smooth, 3.0)
        args.lead = max(args.lead, 12)
        args.key_tol = min(args.key_tol, 1.0)
        if abs(args.max_step_deg - 5.0) < 1e-9:
            args.max_step_deg = 2.5
        if abs(args.max_accel_deg - 2.0) < 1e-9:
            args.max_accel_deg = 0.9
    if args.scale_only:
        args.fit_scale = True
    suffix = "_scaled.vmd" if args.scale_only else "_fixed.vmd"
    pmx_stem = os.path.splitext(os.path.basename(args.pmx))[0]
    out = args.output or (os.path.splitext(args.vmd)[0] + "_" + pmx_stem + suffix)

    tm = _Timer(log)
    pmx_use = args.pmx
    semi_added = []
    if getattr(args, "add_semi_bones", True):
        log("[準備] 準標準ボーン確認中: " + os.path.basename(args.pmx))
        try:
            pmx_use, semi_added = add_semi_standard_bones_pmx(args.pmx, log=log)
        except Exception as e:  # noqa: BLE001
            log("[準標準ボーン追加] スキップしました(%s)" % e)
            pmx_use = args.pmx
            semi_added = []
    log("PMX読み込み: " + pmx_use)
    with open(pmx_use, "rb") as f:
        pmx = PMX(f.read())
    src_pmx = None
    if args.src_pmx:
        log("元PMX読み込み(任意参照): " + args.src_pmx)
        with open(args.src_pmx, "rb") as f:
            src_pmx = PMX(f.read())
    ref_scales = compute_ref_scales(pmx, src_pmx, args.src_height)
    if ref_scales:
        log("[基準参照] %s (腕プロポーション比=%.3f)" % (ref_scales["reason"], ref_scales["arm_ref_scale"]))
    log("VMD読み込み: " + args.vmd)
    with open(args.vmd, "rb") as f:
        vmd = VMD(f.read())
    # ---- WAV同期: モーションの開始位置を遅らせる (MMDは30fps固定)
    delay_frames = 0
    onset_sec = None
    if getattr(args, "delay_frames", -1) is not None and args.delay_frames >= 0:
        delay_frames = int(args.delay_frames)
    else:
        total_sec = max(0.0, float(getattr(args, "delay_sec", 0.0) or 0.0))
        if getattr(args, "wav", None):
            try:
                onset_sec = detect_wav_onset_sec(args.wav)
            except Exception as e:  # noqa: BLE001
                log("[WAV同期] WAVの解析に失敗しました: %s" % e)
                onset_sec = None
            if onset_sec is not None:
                total_sec += onset_sec
        delay_frames = int(round(total_sec * 30.0))
    if delay_frames > 0:
        # 補正処理は元のタイムラインで行い、シフトは出力時に一括適用する
        # (先にずらすと「開始前」の保持ポーズへ補正キーが書かれてしまうため)
        log("[WAV同期] モーション開始を %d フレーム (%.2f秒) 遅らせます%s" % (
            delay_frames, delay_frames / 30.0,
            (" (WAVの音の立ち上がり: %.2f秒)" % onset_sec) if onset_sec is not None else ""))
    F = vmd.max_frame + 1

    caps = build_capsules(pmx)
    if args.no_head:
        caps = [c for c in caps if c.name != "head"]
    log("衝突形状: " + ", ".join("%s(r=%.2f)" % (c.name, c.r) for c in caps))
    pmx_prof = inspect_pmx_proportions(pmx, caps)
    log("[PMX観察] 腕長=%.2f 肩幅=%.2f 胴体高=%.2f 腕/胴比=%.2f スカート比=%.2f" % (
        pmx_prof["arm_len"], pmx_prof["shoulder_w"], pmx_prof["torso_h"],
        pmx_prof["arm_to_torso"], pmx_prof["skirt_ratio"]))
    arm_names = [s + b for s, _ in SIDES for b in ("腕", "ひじ", "手首")]
    twist_names = [s + b for s, _ in SIDES for b in ("腕捩", "手捩")]
    foot_names = ["左足ＩＫ", "右足ＩＫ"]
    anc = set(arm_names + twist_names + foot_names + ["センター", "グルーブ"])
    seen_anc = set()

    def add_anc(i):
        stack = [i]
        while stack:
            cur = stack.pop()
            if cur is None or cur < 0 or cur >= len(pmx.bones) or cur in seen_anc:
                continue
            seen_anc.add(cur)
            b = pmx.bones[cur]
            anc.add(b["name"])
            if b["parent"] >= 0:
                stack.append(b["parent"])
            ap_i = b.get("app_par", -1)
            if ap_i >= 0 and (b.get("app_rot") or b.get("app_pos")):
                stack.append(ap_i)

    for c in caps:
        add_anc(c.bone)
    arm_idx = []
    for s, _ in SIDES:
        for bname in ("手首", "ひじ", "腕"):
            bi = pmx.idx(s + bname)
            if bi is not None:
                add_anc(bi)
                arm_idx.append(bi)
    tracks = vmd.build_tracks(anc)

    scaled_bones = []
    vmd_scale_used = 1.0
    if args.fit_scale or args.vmd_scale > 0 or ref_scales is not None:
        if args.vmd_scale > 0:
            vmd_scale_used, reason = float(args.vmd_scale), "手動指定=%.3f" % args.vmd_scale
        elif ref_scales is not None:
            vmd_scale_used, reason = ref_scales["move_scale"], ref_scales["reason"]
        else:
            vmd_scale_used, reason = estimate_vmd_scale(pmx, tracks, F)
        scaled_bones = apply_vmd_scale(tracks, vmd_scale_used)
        log("[縮尺合わせ] %s → 対象ボーン: %s" % (reason, ", ".join(scaled_bones) if scaled_bones else "変更なし"))
        # 元PMX/基準身長の明示参照時または縮尺のみ出力時だけ、腕の動き縮小率を緩やかに連動
        if ref_scales is not None or args.scale_only:
            arm_hint = min(vmd_scale_used, ref_scales["arm_ref_scale"] if ref_scales else 1.0)
            if arm_hint < 0.98 and abs(args.motion_scale - 1.0) < 1e-4:
                args.motion_scale = round(float(np.clip(0.5 + 0.5 * arm_hint, 0.75, 1.0)), 2)
                log("[縮尺合わせ] 腕の動き縮小率を %.2f へ自動連動" % args.motion_scale)

    ctx = Context(pmx, tracks, F, caps, arm_idx, use_sdf=args.use_sdf,
                  sdf_res=int(getattr(args, "sdf_res", 26)))
    if ctx.sdfs:
        log("[実メッシュSDF] %d部位の高精度3D距離場を構築 (%s)" % (
            len(ctx.sdfs), ", ".join(s.name for s in ctx.sdfs)))
    if ext_dyn:
        ctx.ext_dyn = list(ext_dyn)
    ctx.margin = args.margin
    ctx.pmx_prof = pmx_prof
    ctx.ref_scales = ref_scales
    ctx.wrists = {}
    hand_radii = []
    arm_geoms = {}
    if not args.no_arms:
        for side_, _ in SIDES:
            g = arm_geometry(pmx, side_, tracks, ctx, F)
            if g:
                ctx.wrists[side_] = g["T"]
                arm_geoms[side_] = g
                hand_radii.append(g["K"]["r_hand"])
                if not args.no_cross:
                    ctx.set_arm_dyn(side_, g)
        if args.keep_pairs and "左" in arm_geoms and "右" in arm_geoms:
            gL, gR = arm_geoms["左"], arm_geoms["右"]
            dw = np.linalg.norm(gL["T"] - gR["T"], axis=1)
            thr = max(1.8, float(sum(hand_radii)) * 2.2) if len(hand_radii) == 2 else 1.8
            # 腕組み(左右の手が交差、または前腕中点が手首より近い状態)を両手合わせ保護へ誤認しないようにする
            mid_d = np.linalg.norm(0.5 * (gL["E"] + gL["T"]) - 0.5 * (gR["E"] + gR["T"]), axis=1)
            not_crossed = np.sum((gL["T"] - gR["T"]) * (gL["S"] - gR["S"]), axis=1) >= -0.1
            forearms_apart = mid_d > (dw * 0.95 + 0.25)
            hp_mask = detect_sustained_mask((dw < thr) & not_crossed & forearms_apart, min_frames=4, pad=2)
            if hp_mask.any():
                ctx.hand_pair_mask = hp_mask
                log("[ペア保護] 連続した両手合わせ区間を検出: %dフレーム (腕組み除外 / 手・指の押し離しを抑制)" % int(hp_mask.sum()))
    tm.lap("PMX/VMD読込+SDF構築")

    dec_path = out + ".decisions.json"
    sha = {"pmx_sha1": sha1_of(args.pmx), "vmd_sha1": sha1_of(args.vmd)}
    old = {}
    if args.reuse_decisions and os.path.isfile(dec_path):
        with open(dec_path, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("pmx_sha1") == sha["pmx_sha1"] and d.get("vmd_sha1") == sha["vmd_sha1"]:
            old = {s["key"]: s for s in d["segments"]}
            log("[判断] 保存済みdecisionsを再利用 (%d区間)" % len(old))
    ai = AIJudge(not args.no_ai and not old and not args.no_arms, args.model, log)
    if getattr(args, "model2", None) and not args.no_ai:
        ai.attach_partner(args.model2)
    if getattr(args, "auto_tune", False):
        arm_gaps = []
        for nm_g in ("左腕", "右腕"):
            if nm_g in tracks and len(tracks[nm_g].keys) >= 2:
                arm_gaps.append(float(np.mean(np.diff(tracks[nm_g].frames()))))
        diag_a = {
            "pmx_name": os.path.basename(args.pmx),
            "vmd_name": os.path.basename(args.vmd),
            "frames": int(F),
            "avg_key_gap": round(float(np.mean(arm_gaps)) if arm_gaps else 10.0, 2),
            "arm_len": round(float(pmx_prof["arm_len"]), 2),
            "shoulder_w": round(float(pmx_prof["shoulder_w"]), 2),
            "arm_to_torso": round(float(pmx_prof["arm_to_torso"]), 2),
            "skirt_ratio": round(float(pmx_prof["skirt_ratio"]), 2),
        }
        cur_sl = {
            "smooth": args.smooth, "lead": args.lead, "margin": args.margin,
            "max_angle": args.max_angle, "motion_scale": args.motion_scale,
            "deep": args.deep, "max_step": args.max_step_deg, "max_accel": args.max_accel_deg,
            "arm_stance_deg": args.arm_stance_deg, "mocap": bool(args.mocap),
        }
        # おまかせ実行では初期スライダー決定を軽量診断で即時確定し(待ち時間0秒)、
        # ローカルAI(GPU)は各区間の動作分類・採用率判断へ集中させる
        rule_tuner = AIJudge(False, None, lambda *_: None)
        new_sl, rep_sl, src_sl = rule_tuner.suggest_sliders(diag_a, cur_sl)
        args.smooth = float(new_sl["smooth"])
        args.lead = min(10, int(new_sl["lead"]))
        args.margin = float(new_sl["margin"])
        ctx.margin = args.margin
        args.max_angle = float(new_sl["max_angle"])
        args.motion_scale = float(new_sl["motion_scale"])
        args.deep = float(new_sl["deep"])
        args.max_step_deg = float(new_sl["max_step"])
        args.max_accel_deg = float(new_sl["max_accel"])
        args.arm_stance_deg = float(new_sl["arm_stance_deg"])
        # モキャプ設定は勝手にONにすると処理が重くなるため、ユーザー指定を尊重
        log("[AIおまかせ調整(即時診断)] 平滑=%.1f 予見=%df マージン=%.2f 最大角=%.0f° 深貫通=%.2f 速度=%.1f 加速度=%.1f 腕開き=%+.1f° モキャプ=%s" % (
            args.smooth, args.lead, args.margin, args.max_angle, args.deep,
            args.max_step_deg, args.max_accel_deg, args.arm_stance_deg, "ON" if args.mocap else "OFF"))
        log("  理由: " + rep_sl.replace("\n", " / "))
    tm.lap("AI初期化")

    all_dec, edit = [], set(scaled_bones)
    if not args.no_arms:
        for side, sign in SIDES:
            res, judged = fix_arm(side, sign, pmx, tracks, ctx, ai, args, log, old, timer=tm)
            all_dec += judged
            for nm, q in res.items():
                if args.coop_shoulder and nm.endswith("肩"):
                    if nm not in tracks:
                        tracks[nm] = Track(nm)
                    tr_sh = tracks[nm]
                    orig_p_sh = tr_sh.sample(F)[0] if tr_sh.keys else np.zeros((F, 3))
                    base_raw_sh = (tr_sh.keys[tr_sh.frames()[0]].raw if tr_sh.keys
                                   else encode_vmd_name(nm) + struct.pack("<I3f4f", 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0) + LINEAR_INTERP)
                    must_sh = tr_sh.frames() if tr_sh.keys else [0, F - 1]
                    must_sh_set = set(must_sh)
                    keep_sh = _rdp_keys(q, 0, F - 1, must_sh, np.radians(max(2.0, args.key_tol)))
                    # 元キー以外の新規肩キーは最小5フレーム間隔を保ち、毎フレーム連打を防ぐ
                    filtered_sh = []
                    last_new = -999
                    for f_k in keep_sh:
                        if f_k in must_sh_set or (f_k - last_new) >= 5:
                            filtered_sh.append(f_k)
                            if f_k not in must_sh_set:
                                last_new = f_k
                    cnt_sh = 0
                    for f_k in filtered_sh:
                        if insert_key(tr_sh, q, f_k, orig_p_sh, base_raw_sh):
                            cnt_sh += 1
                    if cnt_sh:
                        edit.add(nm)
                        log("  %s: %dキーを協調回避出力" % (nm, cnt_sh))
                    continue
                if nm not in tracks:
                    continue   # VMDに元キーが無いボーン(例: 手首キー無し)は書き込み対象外
                n = bake(tracks[nm], q, F, args.key_tol)
                if n:
                    edit.add(nm)
                    log("  %s: %dフレームを書き換え" % (nm, n))
            ver = getattr(ctx, "verify", {}).get(side)
            if ver and (side + "腕") in res:
                fn, tol_v, dep_ideal = ver
                na, ne, nw = side + "腕", side + "ひじ", side + "手首"
                orig_p_map, base_raw_map = {}, {}
                for nm in (na, ne, nw):
                    if nm in res and nm in tracks and tracks[nm].keys:
                        orig_p_map[nm] = tracks[nm].sample(F)[0]
                        base_raw_map[nm] = tracks[nm].keys[tracks[nm].frames()[0]].raw
                import bisect

                def _neighbor_window(fk_t, bnames=(na, ne, nw)):
                    """フレーム fk_t を挟む前後キーの範囲 [lo, hi) を bisect で O(log K) 取得"""
                    lo_t, hi_t = fk_t, fk_t
                    for nm_t in bnames:
                        if nm_t in tracks and tracks[nm_t].keys:
                            fr_np = getattr(tracks[nm_t], "_fr_np", None)
                            if fr_np is None or len(fr_np) != len(tracks[nm_t].keys):
                                fr_np = np.array(sorted(tracks[nm_t].keys), dtype=np.int64)
                                tracks[nm_t]._fr_np = fr_np
                            pos_l = bisect.bisect_left(fr_np, fk_t)
                            if pos_l > 0:
                                lo_t = min(lo_t, int(fr_np[pos_l - 1]))
                            pos_r = bisect.bisect_right(fr_np, fk_t)
                            if pos_r < len(fr_np):
                                hi_t = max(hi_t, int(fr_np[pos_r]))
                    return max(0, lo_t), min(F, hi_t + 1)

                orig_fr = {nm: set(tracks[nm].keys.keys()) for nm in (na, ne, nw) if nm in tracks}
                added_f = 0
                tried_fp = set()
                thr = np.maximum(tol_v, dep_ideal + 0.025)
                # 初回のみ全フレーム評価し、2回目以降はキーを追加した前後キー間だけ局所更新
                d = fn(tracks[na].sample(F)[1], tracks[ne].sample(F)[1])
                for _ in range(8):
                    bad = np.where(d > thr)[0]
                    if len(bad) == 0:
                        break
                    # 連続区間ごとに最も貫通が深いフレームへ1本だけキーを打つ (最小3f間隔)
                    segs_b, sb, pb = [], int(bad[0]), int(bad[0])
                    for bf in list(bad[1:]) + [None]:
                        if bf is None or int(bf) - pb > 4:
                            segs_b.append((sb, pb))
                            if bf is not None:
                                sb = int(bf)
                        if bf is not None:
                            pb = int(bf)
                    progressed = False
                    dirty_wins = []
                    for sa, sb2 in segs_b:
                        fp = sa + int(np.argmax(d[sa:sb2 + 1]))
                        if any(abs(fp - tf) < 3 for tf in tried_fp):
                            continue
                        tried_fp.add(fp)
                        hit = False
                        for nm in (na, ne, nw):
                            if nm in orig_p_map:
                                if insert_key(tracks[nm], res[nm], fp, orig_p_map[nm], base_raw_map[nm]):
                                    edit.add(nm)
                                    hit = True
                        if hit:
                            added_f += 1
                            progressed = True
                            dirty_wins.append(_neighbor_window(fp))
                    if not progressed:
                        break
                    dirty_wins.sort()
                    merged_w = []
                    for wl, wh in dirty_wins:
                        if merged_w and wl <= merged_w[-1][1]:
                            merged_w[-1] = (merged_w[-1][0], max(merged_w[-1][1], wh))
                        else:
                            merged_w.append((wl, wh))
                    for wl, wh in merged_w:
                        fi_w = np.arange(wl, wh)
                        qa_w = tracks[na].sample_range(wl, wh)[1]
                        qe_w = tracks[ne].sample_range(wl, wh)[1]
                        d[wl:wh] = fn(qa_w, qe_w, fi_w)

                # ---- 理想(毎フレーム)姿勢と、キー補間後の実姿勢の偏差が大きい箇所へもキーを追加する。
                # 中間フレームはアプリ側補間に任せるため、許容 2.0°・最小間隔 6f で必要最小限のみ追加する。
                dev_added = 0
                if na in res and ne in res:
                    tol_dev = np.radians(max(2.0, args.key_tol))
                    err = np.zeros(F)
                    for nm in (na, ne, nw):
                        if nm in res and nm in tracks:
                            qs_ = tracks[nm].sample(F)[1]
                            err = np.maximum(err, np.degrees(2.0 * np.arccos(np.clip(
                                np.abs(np.sum(qs_ * res[nm], axis=1)), 0.0, 1.0))))
                    for _ in range(3):
                        worst = np.argsort(err)[::-1]
                        picked = []
                        for wf in worst:
                            if err[wf] <= np.degrees(tol_dev):
                                break
                            if all(abs(int(wf) - p) >= 6 for p in picked) and all(abs(int(wf) - tf) >= 5 for tf in tried_fp):
                                picked.append(int(wf))
                            if len(picked) >= 4:
                                break
                        if not picked:
                            break
                        hit_wins = []
                        for fp in picked:
                            tried_fp.add(fp)
                            hit_fp = False
                            for nm in (na, ne, nw):
                                if nm in orig_p_map:
                                    if insert_key(tracks[nm], res[nm], fp, orig_p_map[nm], base_raw_map[nm]):
                                        edit.add(nm)
                                        hit_fp = True
                            if hit_fp:
                                dev_added += 1
                                hit_wins.append(_neighbor_window(fp))
                        if not hit_wins:
                            break
                        for wl, wh in hit_wins:
                            ew = np.zeros(wh - wl)
                            for nm in (na, ne, nw):
                                if nm in res and nm in tracks:
                                    qs_ = tracks[nm].sample_range(wl, wh)[1]
                                    ew = np.maximum(ew, np.degrees(2.0 * np.arccos(np.clip(
                                        np.abs(np.sum(qs_ * res[nm][wl:wh], axis=1)), 0.0, 1.0))))
                            err[wl:wh] = ew
                            fi_w = np.arange(wl, wh)
                            d[wl:wh] = fn(tracks[na].sample_range(wl, wh)[1],
                                          tracks[ne].sample_range(wl, wh)[1], fi_w)

                # ---- ボーン別独立間引き: 補正で書き換え/追加したキー(dirty)のみを対象とし、
                # 腕・ひじ・手首それぞれ独立に、削除しても姿勢差が tol_prune 以内かつ貫通が増えないキーを除去する。
                pruned = 0
                tol_prune = max(2.5 if getattr(args, "mocap", False) else 2.0, float(args.key_tol))
                d_cap = np.maximum(d, thr) + 0.02
                snap = {nm: tracks[nm].sample(F)[1].copy() for nm in (na, ne, nw) if nm in tracks}
                for nm in (na, ne, nw):
                    if nm not in tracks or not tracks[nm].keys:
                        continue
                    fr_all = sorted(tracks[nm].keys.keys())
                    tracks[nm]._fr_np = np.array(fr_all, dtype=np.int64)
                    cand_nm = [f_c for f_c in fr_all[1:-1]
                               if tracks[nm].keys[f_c].dirty or f_c not in orig_fr.get(nm, set())]
                    for fk in cand_nm:
                        if fk not in tracks[nm].keys:
                            continue
                        lo_w, hi_w = _neighbor_window(fk, (nm,))
                        kk_saved = tracks[nm].keys.pop(fk)
                        tracks[nm]._fr_np = None
                        qs_ = tracks[nm].sample_range(lo_w, hi_w)[1]
                        err_w = float(np.degrees(2.0 * np.arccos(np.clip(
                            np.abs(np.sum(qs_ * snap[nm][lo_w:hi_w], axis=1)), 0.0, 1.0))).max())
                        ok = (err_w <= tol_prune)
                        if ok and nm in (na, ne):
                            fi_w = np.arange(lo_w, hi_w)
                            qa_w = qs_ if nm == na else tracks[na].sample_range(lo_w, hi_w)[1]
                            qe_w = qs_ if nm == ne else tracks[ne].sample_range(lo_w, hi_w)[1]
                            dw = fn(qa_w, qe_w, fi_w)
                            if bool((dw > d_cap[lo_w:hi_w]).any()):
                                ok = False
                            else:
                                d[lo_w:hi_w] = dw
                        if ok:
                            pruned += 1
                        else:
                            tracks[nm].keys[fk] = kk_saved
                            tracks[nm]._fr_np = None
                log("[%s] 2点間補間チェック: 追加 %d フレーム / 最大貫通 %.3f / 補間偏差キー追加 %d フレーム / 間引き %d キー" % (
                    side, added_f, float(d.max()), dev_added, pruned))
                tm.lap("[%s] 補間チェック+間引き" % side)
    if not args.no_feet:
        g_bones = fix_foot_ground(tracks, F, log)
        edit.update(g_bones)
        if not args.scale_only:
            fix_feet(pmx, tracks, F, log, keep_pairs=args.keep_pairs)
            for nm in foot_names:
                if nm in tracks and any(k.dirty for k in tracks[nm].keys.values()):
                    edit.add(nm)
    twist_info = {}
    if not args.no_arms and not args.scale_only and args.twist_distribute:
        twist_info = distribute_arm_twist(pmx, tracks, F, args.twist_ratio, edit, log, skip_bones=semi_added)

    tail_override = None
    morph_info = None
    merged_mmap = {}
    eye_sum_max, mouth_sum_max = float(args.eye_sum_max), float(args.mouth_sum_max)
    eye_max, mouth_max = float(args.eye_max), float(args.mouth_max)
    use_fix_morph = bool(args.fix_morph)
    if args.morph_note and args.morph_note.strip():
        vmd_mrecs, _ = parse_morph_tail(vmd.tail)
        vmd_mnames = sorted(set(r[1] for r in vmd_mrecs))
        note_map, note_caps, nsrc = ai.parse_morph_note(args.morph_note, vmd_mnames, list(pmx.morph_panels.keys()))
        if note_map:
            merged_mmap.update(note_map)
        if note_caps:
            if "eye_sum_max" in note_caps:
                eye_sum_max = min(eye_sum_max, note_caps["eye_sum_max"])
            if "eye_max" in note_caps:
                eye_max = min(eye_max, note_caps["eye_max"])
            if "mouth_sum_max" in note_caps:
                mouth_sum_max = min(mouth_sum_max, note_caps["mouth_sum_max"])
            if "mouth_max" in note_caps:
                mouth_max = min(mouth_max, note_caps["mouth_max"])
            use_fix_morph = True
        log("[モーフメモ解釈(%s)] ルール=%s / 部位上限=%s" % (
            "ローカルAI" if nsrc == "ai" else "内蔵パーサー",
            json.dumps(note_map, ensure_ascii=False),
            json.dumps(note_caps, ensure_ascii=False)))
    if args.morph_map:
        merged_mmap.update(load_morph_map(args.morph_map))

    if merged_mmap or use_fix_morph:
        new_tail, morph_info = process_morph_tail(
            vmd.tail, pmx.morph_panels, F,
            morph_map=merged_mmap if merged_mmap else None,
            fix_morph=use_fix_morph,
            eye_sum_max=eye_sum_max, mouth_sum_max=mouth_sum_max,
            eye_max=eye_max, mouth_max=mouth_max, tol=float(args.morph_tol),
        )
        if morph_info and morph_info.get("changed"):
            tail_override = new_tail
            if morph_info.get("mapped"):
                log("[モーフ置換・調整] 対象 %d キー / 書き出し計 %d キー" % (
                    morph_info["mapped"], morph_info["total"]))
            if use_fix_morph:
                ex_e = (" (主な重複: %s)" % ", ".join(morph_info["eye_examples"])) if morph_info["eye_examples"] else ""
                ex_m = (" (主な重複: %s)" % ", ".join(morph_info["mouth_examples"])) if morph_info["mouth_examples"] else ""
                log("[表情破綻補正] 目グループ上限超え補正: %dフレーム%s / 口グループ上限超え補正: %dフレーム%s" % (
                    morph_info["eye_frames"], ex_e, morph_info["mouth_frames"], ex_m))
        elif use_fix_morph:
            log("[表情破綻補正] 上限超え・変更なしのため表情データを無傷保持しました")

    # 出力VMD内部のモデル名ヘッダ(20バイト固定長 Shift-JIS)にも読み込んだPMXファイル名を反映
    try:
        m_bytes = pmx_stem.encode("cp932", "ignore")[:19]
        if m_bytes:
            vmd.model = m_bytes.ljust(20, b"\x00")
    except Exception:  # noqa: BLE001
        pass
    out_bytes = vmd.serialize(tracks, edit if edit else set(), tail_override=tail_override)
    if delay_frames > 0:
        out_bytes = shift_vmd_bytes(out_bytes, delay_frames)
    with open(out, "wb") as f:
        f.write(out_bytes)

    if getattr(args, "morph_vmd", None) and os.path.isfile(args.morph_vmd):
        log("[独立表情VMD] 読み込み: " + args.morph_vmd)
        with open(args.morph_vmd, "rb") as f:
            mvmd = VMD(f.read())
        mv_recs, _ = parse_morph_tail(mvmd.tail)
        mF = max(F, (max((r[2] for r in mv_recs), default=0) + 1), mvmd.max_frame + 1)
        m_mmap = dict(merged_mmap)
        m_esum, m_msum, m_emax, m_mmax = eye_sum_max, mouth_sum_max, eye_max, mouth_max
        if args.morph_note and args.morph_note.strip() and mv_recs:
            mv_names = sorted(set(r[1] for r in mv_recs))
            n_map2, n_caps2, _ = ai.parse_morph_note(args.morph_note, mv_names, list(pmx.morph_panels.keys()))
            if n_map2:
                m_mmap.update(n_map2)
            if n_caps2:
                m_esum = min(m_esum, n_caps2.get("eye_sum_max", m_esum))
                m_emax = min(m_emax, n_caps2.get("eye_max", m_emax))
                m_msum = min(m_msum, n_caps2.get("mouth_sum_max", m_msum))
                m_mmax = min(m_mmax, n_caps2.get("mouth_max", m_mmax))
        new_mtail, minfo2 = process_morph_tail(
            mvmd.tail, pmx.morph_panels, mF,
            morph_map=m_mmap if m_mmap else None,
            fix_morph=True,
            eye_sum_max=m_esum, mouth_sum_max=m_msum,
            eye_max=m_emax, mouth_max=m_mmax, tol=float(args.morph_tol),
        )
        m_out = args.morph_out or (os.path.splitext(args.morph_vmd)[0] + "_" + pmx_stem + "_fixed.vmd")
        try:
            mb2 = pmx_stem.encode("cp932", "ignore")[:19]
            if mb2:
                mvmd.model = mb2.ljust(20, b"\x00")
        except Exception:  # noqa: BLE001
            pass
        m_bytes_out = mvmd.serialize({}, set(), tail_override=(new_mtail if (minfo2 and minfo2.get("changed")) else None))
        if delay_frames > 0:
            m_bytes_out = shift_vmd_bytes(m_bytes_out, delay_frames)
        with open(m_out, "wb") as f:
            f.write(m_bytes_out)
        if minfo2 and minfo2.get("changed"):
            log("[独立表情VMD] 目補正 %dフレーム / 口補正 %dフレーム → %s" % (
                minfo2["eye_frames"], minfo2["mouth_frames"], m_out))
        else:
            log("[独立表情VMD] 破綻なし(無傷コピー) → %s" % m_out)

    cam_info = None
    if args.camera_vmd:
        if ref_scales is None:
            log("[カメラ補正] --src-pmx または --src-height が未指定のためスキップします")
        else:
            cam_out = args.camera_out or (os.path.splitext(args.camera_vmd)[0] + "_fixed.vmd")
            cam_info = transform_camera_vmd(args.camera_vmd, cam_out, ref_scales["eye_dy"], ref_scales["eye_scale"])
            log("[カメラ補正] %s -> %s (%dキー / Y補正 %+.3f / 距離倍率 %.3f)" % (
                args.camera_vmd, cam_out, cam_info["keys"], cam_info["eye_dy"], cam_info["eye_scale"]))

    # ---- 最終AIレポートの生成・ログ出力・ファイル保存
    rep_arms = getattr(ctx, "report", {})
    stats = {
        "frames": F,
        "max_angle": args.max_angle,
        "margin": args.margin,
        "smooth": args.smooth,
        "lead": args.lead,
        "max_step_deg": args.max_step_deg,
        "max_accel_deg": args.max_accel_deg,
        "mocap": bool(args.mocap),
        "mocap_smooth": args.mocap_smooth if args.mocap else 0.0,
        "twist_distribute": bool(args.twist_distribute),
        "twist_ratio": args.twist_ratio,
        "twist_result": twist_info,
        "arm_stance_deg": args.arm_stance_deg,
        "arm_stance_timing": args.arm_stance_timing,
        "morph_result": morph_info,
        "vmd_scale": vmd_scale_used,
        "ref_source": ref_scales["source"] if ref_scales else None,
        "camera_result": cam_info,
        "edited_bones": sorted(edit),
        "arms": rep_arms,
    }
    summary_txt, sum_src = ai.summarize(stats)
    lines = [
        "================ AIレポート (%s) ================" % ("ローカルAI" if sum_src == "ai" else "内蔵診断"),
        "対象フレーム数: %d / 設定: 最大補正角 %.0f°, 動き縮小率 %.2f, マージン %.2f, 平滑 %.1f, 予見 %df, 速度上限 %.1f°/f, 加速度上限 %.2f°/f^2%s" % (
            F, args.max_angle, args.motion_scale, args.margin, args.smooth, args.lead,
            args.max_step_deg, args.max_accel_deg,
            (" / モーションキャプチャー用設定 ON (ノイズ除去 sigma=%.2f)" % args.mocap_smooth) if args.mocap else ""),
        "PMX観察: 腕長 %.2f / 肩幅 %.2f / 胴体高 %.2f / 腕胴比 %.2f / スカート比 %.2f" % (
            pmx_prof["arm_len"], pmx_prof["shoulder_w"], pmx_prof["torso_h"],
            pmx_prof["arm_to_torso"], pmx_prof["skirt_ratio"]),
    ]
    for s_name, st in rep_arms.items():
        lines.append("[%s腕] 貫通フレーム: %d → %d / 最大貫通: %.3f → %.3f / 最大変位: %.1f° / 最大変化速度: %.1f°/f" % (
            s_name, st["pen_frames_before"], st["pen_frames_after"],
            st["pen_before"], st["pen_after"], st["max_dev_deg"], st["max_step_deg"]))
        if st.get("arm_scale") and st["arm_scale"].get("mode") != "none":
            asc = st["arm_scale"]
            lines.append("  腕角度縮尺: %s (倍率 %.2f / %s)" % (asc["mode"], asc["scale"], asc.get("source", "")))
        if st.get("motions"):
            m_str = ", ".join("%s:%d区間" % (k, v) for k, v in st["motions"].items())
            lines.append("  予測された動作内訳: " + m_str)
        if st["clamped_segs"]:
            seg_str = ", ".join("%d-%df(元案%.0f°)" % (a, b, dg) for a, b, dg in st["clamped_segs"][:5])
            lines.append("  ※ 元ポーズ保護のため上限(%.0f°)で抑えた区間: %s" % (args.max_angle, seg_str))
    lines.append("【所見】")
    lines.append(summary_txt)
    lines.append("=================================================")
    rep_body = "\n".join(lines)
    for ln in lines:
        log(ln)
    rep_path = out + ".report.txt"
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write(rep_body + "\n")
    with open(dec_path, "w", encoding="utf-8") as f:
        json.dump({**sha, "segments": all_dec, "report": stats, "summary": summary_txt}, f, ensure_ascii=False, indent=1)
    tm.lap("捩り分散+書き出し")
    tm.total()
    LAST_RUN_META.clear()
    LAST_RUN_META.update({
        "pmx_name": os.path.basename(args.pmx),
        "vmd_name": os.path.basename(args.vmd),
        "frames": int(F),
        "pmx_profile": dict(pmx_prof),
        "sdf_parts": [s.name for s in ctx.sdfs] if ctx.sdfs else [],
        "ai": {
            "enabled": not args.no_ai,
            "used_llm": bool(getattr(ai, "ok", False)),
            "gpu": bool(getattr(ai, "gpu", False)),
            "model": getattr(ai, "model_name", None) or "rule",
        },
        "settings": {
            "smooth": float(args.smooth),
            "lead": int(args.lead),
            "margin": float(args.margin),
            "max_angle": float(args.max_angle),
            "motion_scale": float(args.motion_scale),
            "deep": float(args.deep),
            "max_step": float(args.max_step_deg),
            "max_accel": float(args.max_accel_deg),
            "arm_stance_deg": float(args.arm_stance_deg),
            "mocap": bool(args.mocap),
            "use_sdf": bool(args.use_sdf),
            "traj_opt": bool(args.traj_opt),
            "coop_shoulder": bool(args.coop_shoulder),
            "twist_distribute": bool(args.twist_distribute),
        },
        "vmd_scale": float(vmd_scale_used),
        "timings": dict(tm.laps),
        "total_sec": float(tm.total_sec),
        "arms": rep_arms,
        "twist_result": twist_info,
        "summary": summary_txt,
    })
    log("完了: " + out + " (レポート: " + rep_path + ")")
    return out


def build_model_world_caps(pmx_path, vmd_path, offset=(0.0, 0.0, 0.0), owner="ext"):
    """複数モデル相互干渉回避用: 1モデルの体・頭・スカート・両腕をワールド座標の DynCap 列へ変換する"""
    with open(pmx_path, "rb") as f:
        pmx = PMX(f.read())
    with open(vmd_path, "rb") as f:
        vmd = VMD(f.read())
    F = vmd.max_frame + 1
    caps = build_capsules(pmx)
    off_v = np.asarray(offset, dtype=float)
    anc = set()
    seen = set()

    def add_anc(i):
        stack = [i]
        while stack:
            cur = stack.pop()
            if cur is None or cur < 0 or cur >= len(pmx.bones) or cur in seen:
                continue
            seen.add(cur)
            b = pmx.bones[cur]
            anc.add(b["name"])
            if b["parent"] >= 0:
                stack.append(b["parent"])
            ap_i = b.get("app_par", -1)
            if ap_i >= 0 and (b.get("app_rot") or b.get("app_pos")):
                stack.append(ap_i)

    for c in caps:
        add_anc(c.bone)
    arm_idx = []
    for s, _ in SIDES:
        for bn in ("手首", "ひじ", "腕"):
            bi = pmx.idx(s + bn)
            if bi is not None:
                add_anc(bi)
                arm_idx.append(bi)
    tracks = vmd.build_tracks(anc)
    ctx = Context(pmx, tracks, F, caps, arm_idx)
    out = []
    for c in caps:
        R = ctx.WR[c.bone]
        O = ctx.WP[c.bone]
        A = O + np.einsum("fij,j->fi", R, c.a_l) + off_v[None]
        B = O + np.einsum("fij,j->fi", R, c.b_l) + off_v[None]
        out.append(DynCap(owner, A, B, c.r))
    for s, _ in SIDES:
        g = arm_geometry(pmx, s, tracks, ctx, F)
        if g:
            K = g["K"]
            out.append(DynCap(owner, g["S"] + off_v[None], g["E"] + off_v[None], K["r_up"]))
            out.append(DynCap(owner, g["E"] + off_v[None], g["T"] + off_v[None], K["r_fore"]))
            out.append(DynCap(owner, g["T"] + off_v[None], g["T"] + g["tipv"] + off_v[None], K["r_hand"]))
    return out, measure_pmx_metrics(pmx)


def run_multi(entries, common_argv=(), inter_collision=True, log=None):
    """複数モデルの一括バッチ補正・モデル同士の相互干渉回避・共通平均身長カメラ補正を実行する。
    entries: [{"pmx": path, "vmd": path, "offset": (ox, oy, oz), "output": optional}, ...]"""
    log = log or (lambda s: print(s, flush=True))
    if not entries:
        return [], None
    # common_argv から --camera-vmd / --camera-out / --src-pmx / --src-height を抽出
    cam_vmd, cam_out, src_pmx_p, src_h = None, None, None, 0.0
    filtered_argv = []
    i = 0
    ca = list(common_argv)
    while i < len(ca):
        tok = ca[i]
        if tok == "--camera-vmd" and i + 1 < len(ca):
            cam_vmd = ca[i + 1]
            i += 2
            continue
        if tok == "--camera-out" and i + 1 < len(ca):
            cam_out = ca[i + 1]
            i += 2
            continue
        if tok == "--morph-vmd" and i + 1 < len(ca):
            i += 2
            continue
        if tok == "--src-pmx" and i + 1 < len(ca):
            src_pmx_p = ca[i + 1]
        if tok == "--src-height" and i + 1 < len(ca):
            try:
                src_h = float(ca[i + 1])
            except ValueError:
                pass
        filtered_argv.append(tok)
        i += 1

    log("=== 複数モデル処理を開始 (%d体 / 相互干渉回避: %s) ===" % (
        len(entries), "ON" if inter_collision else "OFF"))
    world_caps = []
    metrics_list = []
    for idx, e in enumerate(entries):
        off = tuple(float(x) for x in e.get("offset", (0.0, 0.0, 0.0)))
        if inter_collision and len(entries) >= 2:
            wc, mt = build_model_world_caps(e["pmx"], e["vmd"], off, owner="m%d" % idx)
        else:
            with open(e["pmx"], "rb") as f:
                mt = measure_pmx_metrics(PMX(f.read()))
            wc = []
        world_caps.append(wc)
        metrics_list.append(mt)

    outs = []
    for idx, e in enumerate(entries):
        log("--- [モデル %d/%d] %s ---" % (idx + 1, len(entries), os.path.basename(e["pmx"])))
        off_i = np.asarray(e.get("offset", (0.0, 0.0, 0.0)), dtype=float)
        ext = []
        if inter_collision and len(entries) >= 2:
            for j, wcs in enumerate(world_caps):
                if j == idx:
                    continue
                for d in wcs:
                    ext.append(DynCap(d.owner, d.A - off_i[None], d.B - off_i[None], d.r))
        argv_i = [e["pmx"], e["vmd"]] + list(filtered_argv)
        if e.get("morph_vmd"):
            argv_i += ["--morph-vmd", e["morph_vmd"]]
        if e.get("output"):
            argv_i += ["-o", e["output"]]
        out_p = main(argv_i, log=log, ext_dyn=ext if ext else None)
        outs.append(out_p)
        if inter_collision and len(entries) >= 2 and out_p and os.path.isfile(out_p):
            world_caps[idx], _ = build_model_world_caps(e["pmx"], out_p, off_i, owner="m%d" % idx)

    # 共通カメラ補正 (全モデルの平均目高さ・平均身長から算出)
    cam_res = None
    if cam_vmd:
        avg_eye = float(np.mean([m["eye_y"] for m in metrics_list]))
        avg_h = float(np.mean([m["height"] for m in metrics_list]))
        src_eye, src_scale = None, None
        if src_pmx_p and os.path.isfile(src_pmx_p):
            with open(src_pmx_p, "rb") as f:
                sm = measure_pmx_metrics(PMX(f.read()))
            src_eye = sm["eye_y"]
            src_scale = float(np.clip(avg_eye / max(src_eye, 1e-3), 0.3, 3.0))
        elif src_h > 1e-6:
            sh_mmd = src_h / 8.0 if src_h >= 50.0 else src_h
            src_scale = float(np.clip(avg_h / max(sh_mmd, 1e-3), 0.3, 3.0))
            src_eye = avg_eye / max(src_scale, 1e-3)
        if src_eye is not None:
            c_out = cam_out or (os.path.splitext(cam_vmd)[0] + "_multi_fixed.vmd")
            cam_res = transform_camera_vmd(cam_vmd, c_out, avg_eye - src_eye, src_scale)
            log("[共通カメラ補正] 全%d体の平均目高さ=%.2f -> %s (Y補正 %+.3f / 距離倍率 %.3f)" % (
                len(entries), avg_eye, c_out, cam_res["eye_dy"], cam_res["eye_scale"]))
        else:
            log("[共通カメラ補正] --src-pmx または --src-height が未指定のためスキップします")
    log("=== 複数モデル処理 完了 (%d体) ===" % len(outs))
    return outs, cam_res


if __name__ == "__main__":
    main()
