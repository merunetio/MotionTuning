# -*- coding: utf-8 -*-
"""MotionTuning 1ウィンドウ統合 OpenGL GPU レンダラー (pyglet 2.x オフスクリーン描画 / GLSL 330)

- visible=False のオフスクリーン OpenGL コンテキストで GPU 描画し、PPM 画像として Tkinter Canvas へ直接転送する。
- 別ウィンドウを出さず、Win32 SetParent も使わないためクラッシュせず 1 つのプレビュー画面で完結する。
- 胴体・頭・スカートの当たり判定カプセルを v5 と同様の円柱ワイヤーフレームで描画する。
"""
import ctypes
import math

import numpy as np

_VERT_SRC = """#version 330 core
in vec3 position;
in vec4 color;
out vec4 v_color;
uniform mat4 mvp;
void main() {
    gl_Position = mvp * vec4(position, 1.0);
    v_color = color;
}
"""

_FRAG_SRC = """#version 330 core
in vec4 v_color;
out vec4 fragColor;
void main() {
    fragColor = v_color;
}
"""


def is_available():
    try:
        import pyglet  # noqa: F401
        from pyglet.graphics.shader import Shader, ShaderProgram  # noqa: F401
        from pyglet.math import Mat4, Vec3  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def _circle_pts(center, axis, r, n=16):
    a = np.asarray(axis, dtype=float)
    na = float(np.linalg.norm(a))
    a = a / na if na > 1e-6 else np.array([0.0, 1.0, 0.0])
    h = np.array([0.0, 1.0, 0.0]) if abs(a[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(a, h)
    u /= max(float(np.linalg.norm(u)), 1e-9)
    v = np.cross(a, u)
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return (np.asarray(center, dtype=float)[None]
            + float(r) * (np.cos(th)[:, None] * u[None] + np.sin(th)[:, None] * v[None])).astype(np.float32)


class OffscreenGLRenderer:
    """非表示 OpenGL コンテキストで GPU 描画し、PPM バイト列を返す 1ウィンドウ統合レンダラー"""

    def __init__(self, width=760, height=620):
        import pyglet
        pyglet.options["debug_gl"] = False
        from pyglet.gl import (
            GL_BLEND,
            GL_COLOR_ATTACHMENT0,
            GL_COLOR_BUFFER_BIT,
            GL_DEPTH_ATTACHMENT,
            GL_DEPTH_BUFFER_BIT,
            GL_DEPTH_COMPONENT24,
            GL_DEPTH_TEST,
            GL_FRAMEBUFFER,
            GL_FRAMEBUFFER_COMPLETE,
            GL_LINES,
            GL_ONE_MINUS_SRC_ALPHA,
            GL_PACK_ALIGNMENT,
            GL_RENDERBUFFER,
            GL_RGB,
            GL_RGB8,
            GL_SRC_ALPHA,
            GL_UNSIGNED_BYTE,
            GLuint,
            glBindFramebuffer,
            glBindRenderbuffer,
            glBlendFunc,
            glCheckFramebufferStatus,
            glClear,
            glClearColor,
            glDeleteFramebuffers,
            glDeleteRenderbuffers,
            glEnable,
            glFramebufferRenderbuffer,
            glGenFramebuffers,
            glGenRenderbuffers,
            glLineWidth,
            glPixelStorei,
            glReadBuffer,
            glReadPixels,
            glRenderbufferStorage,
            glViewport,
        )
        from pyglet.graphics.shader import Shader, ShaderProgram
        from pyglet.math import Mat4, Vec3

        self._gl = dict(
            GL_BLEND=GL_BLEND, GL_COLOR_ATTACHMENT0=GL_COLOR_ATTACHMENT0,
            GL_COLOR_BUFFER_BIT=GL_COLOR_BUFFER_BIT, GL_DEPTH_ATTACHMENT=GL_DEPTH_ATTACHMENT,
            GL_DEPTH_BUFFER_BIT=GL_DEPTH_BUFFER_BIT, GL_DEPTH_COMPONENT24=GL_DEPTH_COMPONENT24,
            GL_DEPTH_TEST=GL_DEPTH_TEST, GL_FRAMEBUFFER=GL_FRAMEBUFFER,
            GL_FRAMEBUFFER_COMPLETE=GL_FRAMEBUFFER_COMPLETE, GL_LINES=GL_LINES,
            GL_ONE_MINUS_SRC_ALPHA=GL_ONE_MINUS_SRC_ALPHA, GL_PACK_ALIGNMENT=GL_PACK_ALIGNMENT,
            GL_RENDERBUFFER=GL_RENDERBUFFER, GL_RGB=GL_RGB, GL_RGB8=GL_RGB8,
            GL_SRC_ALPHA=GL_SRC_ALPHA, GL_UNSIGNED_BYTE=GL_UNSIGNED_BYTE, GLuint=GLuint,
            glBindFramebuffer=glBindFramebuffer, glBindRenderbuffer=glBindRenderbuffer,
            glBlendFunc=glBlendFunc, glCheckFramebufferStatus=glCheckFramebufferStatus,
            glClear=glClear, glClearColor=glClearColor,
            glDeleteFramebuffers=glDeleteFramebuffers, glDeleteRenderbuffers=glDeleteRenderbuffers,
            glEnable=glEnable, glFramebufferRenderbuffer=glFramebufferRenderbuffer,
            glGenFramebuffers=glGenFramebuffers, glGenRenderbuffers=glGenRenderbuffers,
            glLineWidth=glLineWidth, glPixelStorei=glPixelStorei,
            glReadBuffer=glReadBuffer, glReadPixels=glReadPixels,
            glRenderbufferStorage=glRenderbufferStorage, glViewport=glViewport,
        )
        self._Mat4 = Mat4
        self._Vec3 = Vec3
        self.w = max(int(width), 320)
        self.h = max(int(height), 240)
        self.closed = False

        # visible=False の最小ダミーウィンドウで OpenGL コンテキストだけを作成し、
        # 実描画は任意サイズへリサイズ可能な FBO (Renderbuffer) へ行う
        self.win = pyglet.window.Window(width=64, height=64, visible=False, vsync=False)
        self.win.switch_to()
        self.prog = ShaderProgram(Shader(_VERT_SRC, "vertex"), Shader(_FRAG_SRC, "fragment"))

        self._fbo = GLuint()
        self._rbo_col = GLuint()
        self._rbo_dep = GLuint()
        glGenFramebuffers(1, ctypes.byref(self._fbo))
        glGenRenderbuffers(1, ctypes.byref(self._rbo_col))
        glGenRenderbuffers(1, ctypes.byref(self._rbo_dep))
        self._alloc_fbo(self.w, self.h)

        # 床グリッド VBO
        gp, gc = [], []
        for g in range(-30, 31, 5):
            gp += [float(g), 0.0, -30.0, float(g), 0.0, 30.0, -30.0, 0.0, float(g), 30.0, 0.0, float(g)]
            gc += [0.85, 0.87, 0.90, 0.9] * 4
        self._grid_vlist = self.prog.vertex_list(len(gp) // 3, GL_LINES, position=("f", gp), color=("f", gc))
        self._buf = (ctypes.c_ubyte * (self.w * self.h * 3))()

        self._cache_key = None
        self._thin_vlist = None
        self._thick_vlist = None

    def _alloc_fbo(self, w, h):
        gl = self._gl
        self.win.switch_to()
        gl["glBindFramebuffer"](gl["GL_FRAMEBUFFER"], self._fbo)
        gl["glBindRenderbuffer"](gl["GL_RENDERBUFFER"], self._rbo_col)
        gl["glRenderbufferStorage"](gl["GL_RENDERBUFFER"], gl["GL_RGB8"], w, h)
        gl["glFramebufferRenderbuffer"](
            gl["GL_FRAMEBUFFER"], gl["GL_COLOR_ATTACHMENT0"], gl["GL_RENDERBUFFER"], self._rbo_col)
        gl["glBindRenderbuffer"](gl["GL_RENDERBUFFER"], self._rbo_dep)
        gl["glRenderbufferStorage"](gl["GL_RENDERBUFFER"], gl["GL_DEPTH_COMPONENT24"], w, h)
        gl["glFramebufferRenderbuffer"](
            gl["GL_FRAMEBUFFER"], gl["GL_DEPTH_ATTACHMENT"], gl["GL_RENDERBUFFER"], self._rbo_dep)
        st = gl["glCheckFramebufferStatus"](gl["GL_FRAMEBUFFER"])
        gl["glBindFramebuffer"](gl["GL_FRAMEBUFFER"], 0)
        if st != gl["GL_FRAMEBUFFER_COMPLETE"]:
            raise RuntimeError("OpenGL FBO 作成失敗 (status=0x%x)" % int(st))

    def resize(self, w, h):
        w, h = max(int(w), 320), max(int(h), 240)
        if w == self.w and h == self.h:
            return
        self.w, self.h = w, h
        self._alloc_fbo(w, h)
        self._buf = (ctypes.c_ubyte * (self.w * self.h * 3))()

    def invalidate(self):
        self._cache_key = None

    def _rebuild_geometry(self, viewer, f, fd, margin):
        gl = self._gl
        for vl in (self._thin_vlist, self._thick_vlist):
            if vl is not None:
                vl.delete()
        self._thin_vlist = None
        self._thick_vlist = None

        thin_p, thin_c = [], []
        thick_p, thick_c = [], []

        def add_edges(dst_p, dst_c, p0, p1, rgba):
            n = len(p0)
            if n == 0:
                return
            seg = np.empty((n, 2, 3), dtype=np.float32)
            seg[:, 0, :] = p0
            seg[:, 1, :] = p1
            dst_p.append(seg.reshape(-1))
            dst_c.append(np.broadcast_to(np.asarray(rgba, dtype=np.float32), (n * 2, 4)).reshape(-1))

        def add_polyline(dst_p, dst_c, pts, rgba, closed=False):
            pts = np.asarray(pts, dtype=np.float32)
            if closed and len(pts) >= 2:
                add_edges(dst_p, dst_c, pts, np.roll(pts, -1, axis=0), rgba)
            elif len(pts) >= 2:
                add_edges(dst_p, dst_c, pts[:-1], pts[1:], rgba)

        sc = viewer.scene
        show_orig = bool(viewer.show_orig.get())
        show_fixed = bool(viewer.show_fixed.get())
        show_skel = bool(viewer.show_skel.get())
        show_caps = bool(viewer.show_caps.get())
        show_legs = bool(viewer.show_legs.get())

        # 1) メインモデルの全身スケルトン
        pos_key = "fixed" if ("fixed" in fd["pos"] and show_fixed) else "orig"
        pos = fd["pos"][pos_key].astype(np.float32)
        if show_skel and len(sc.edge_p):
            add_edges(thin_p, thin_c, pos[sc.edge_p], pos[sc.edge_c], (0.76, 0.78, 0.82, 0.9))

        # 2) ボディの当たり判定カプセル (v5 互換の円柱ワイヤーフレーム表示)
        if show_caps:
            for name, a, b, r in fd["caps"]:
                col = (0.94, 0.55, 0.0, 0.95) if name == "head" else (
                    (0.65, 0.42, 0.16, 0.9) if name.startswith("skirt") else (0.20, 0.60, 0.94, 0.9)
                )
                ax = b - a
                rm = r + margin
                if float(np.linalg.norm(ax)) < 1e-4:
                    # 頭などの球カプセル: 3方向の円リングで表示
                    for ax_v in ([0, 1, 0], [1, 0, 0], [0, 0, 1]):
                        add_polyline(thin_p, thin_c, _circle_pts(a, ax_v, rm, 16), col, closed=True)
                else:
                    ca = _circle_pts(a, ax, rm, 16)
                    cb = _circle_pts(b, ax, rm, 16)
                    add_polyline(thin_p, thin_c, ca, col, closed=True)
                    add_polyline(thin_p, thin_c, cb, col, closed=True)
                    # 円柱の側面ライン (8本)
                    add_edges(thin_p, thin_c, ca[::2], cb[::2], col)

        # 3) 補正前・補正後の両腕・両脚
        for key, show, base in (("orig", show_orig, (0.53, 0.55, 0.58, 1.0)),
                                ("fixed", show_fixed, (0.12, 0.44, 0.92, 1.0))):
            v = fd["variants"].get(key)
            if not v or not show:
                continue
            for _, arm in v["arms"].items():
                pen = float(arm["pen"]) + margin
                col = (0.88, 0.19, 0.19, 1.0) if pen > 0.02 else base
                add_polyline(thick_p, thick_c, arm["pts"], col)
            if show_legs:
                fc_pen = sc.foot_contact(v["legs"])
                lcol = (0.88, 0.19, 0.19, 1.0) if fc_pen > 0 else base
                for _, leg in v["legs"].items():
                    add_polyline(thick_p, thick_c, leg["pts"], lcol)

        # 4) シミュレーション (緑)
        if viewer.sim_on.get():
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
                if r is not None:
                    add_polyline(thick_p, thick_c, r["pts"], (0.17, 0.58, 0.28, 1.0))

        # 5) 複数モデル対応: 2体目以降も同じ 3D 空間へ同時描画 (当たり判定円柱含む)
        palette = [
            (0.84, 0.20, 0.42, 1.0),
            (0.17, 0.54, 0.24, 1.0),
            (0.90, 0.47, 0.00, 1.0),
            (0.40, 0.25, 0.85, 1.0),
        ]
        for ei, esc in enumerate(getattr(viewer, "extra_scenes", [])):
            ff = min(f, esc.F - 1)
            off = np.asarray(getattr(esc, "offset", (0.0, 0.0, 0.0)), dtype=np.float32)
            efd = esc.frame(ff)
            vkey = "fixed" if (show_fixed and "fixed" in efd["variants"]) else "orig"
            ewp = efd["pos"][vkey].astype(np.float32) + off[None]
            col = palette[ei % len(palette)]
            if show_skel and len(esc.edge_p):
                add_edges(thin_p, thin_c, ewp[esc.edge_p], ewp[esc.edge_c], (0.74, 0.76, 0.80, 0.85))
            if show_caps:
                for name, a, b, r in efd["caps"]:
                    ax = b - a
                    rm = r + margin
                    a2, b2 = a + off, b + off
                    if float(np.linalg.norm(ax)) < 1e-4:
                        add_polyline(thin_p, thin_c, _circle_pts(a2, [0, 1, 0], rm, 14), col, closed=True)
                    else:
                        ca = _circle_pts(a2, ax, rm, 14)
                        cb = _circle_pts(b2, ax, rm, 14)
                        add_polyline(thin_p, thin_c, ca, col, closed=True)
                        add_polyline(thin_p, thin_c, cb, col, closed=True)
                        add_edges(thin_p, thin_c, ca[::2], cb[::2], col)
            ev = efd["variants"][vkey]
            for _, arm in ev["arms"].items():
                add_polyline(thick_p, thick_c, np.asarray(arm["pts"], dtype=np.float32) + off[None], col)
            if show_legs:
                for _, leg in ev["legs"].items():
                    add_polyline(thick_p, thick_c, np.asarray(leg["pts"], dtype=np.float32) + off[None], col)

        if thin_p:
            tp = np.concatenate(thin_p).tolist()
            tc = np.concatenate(thin_c).tolist()
            self._thin_vlist = self.prog.vertex_list(len(tp) // 3, gl["GL_LINES"], position=("f", tp), color=("f", tc))
        if thick_p:
            kp = np.concatenate(thick_p).tolist()
            kc = np.concatenate(thick_c).tolist()
            self._thick_vlist = self.prog.vertex_list(len(kp) // 3, gl["GL_LINES"], position=("f", kp), color=("f", kc))

    def render_ppm(self, viewer, f, fd, margin):
        """現在のカメラ視点(viewer.yaw/pitch/zoom/center)で FBO へ GPU 描画し、PPM(P6) バイト列を返す"""
        if self.closed:
            return None
        gl = self._gl
        self.win.switch_to()
        w, h = self.w, self.h
        gl["glBindFramebuffer"](gl["GL_FRAMEBUFFER"], self._fbo)
        gl["glViewport"](0, 0, w, h)
        gl["glClearColor"](1.0, 1.0, 1.0, 1.0)
        gl["glClear"](gl["GL_COLOR_BUFFER_BIT"] | gl["GL_DEPTH_BUFFER_BIT"])
        gl["glEnable"](gl["GL_DEPTH_TEST"])
        gl["glEnable"](gl["GL_BLEND"])
        gl["glBlendFunc"](gl["GL_SRC_ALPHA"], gl["GL_ONE_MINUS_SRC_ALPHA"])

        # Viewer の yaw/pitch/zoom/center と完全一致するカメラ行列
        Mat4, Vec3 = self._Mat4, self._Vec3
        dist = 32.0 / max(float(viewer.zoom), 0.15)
        yaw = float(viewer.yaw)
        pitch = float(viewer.pitch)
        cen = np.asarray(viewer.center, dtype=float)
        cx = cen[0] + dist * math.cos(pitch) * math.sin(yaw)
        cy = cen[1] + dist * math.sin(pitch)
        cz = cen[2] - dist * math.cos(pitch) * math.cos(yaw)
        proj = Mat4.perspective_projection(w / float(h), z_near=0.5, z_far=400.0, fov=40.0)
        view = Mat4.look_at(position=Vec3(cx, cy, cz), target=Vec3(cen[0], cen[1], cen[2]), up=Vec3(0.0, 1.0, 0.0))

        self.prog.use()
        self.prog["mvp"] = proj @ view

        gl["glLineWidth"](1.0)
        self._grid_vlist.draw(gl["GL_LINES"])

        ck = (
            f, bool(viewer.show_orig.get()), bool(viewer.show_fixed.get()),
            bool(viewer.show_skel.get()), bool(viewer.show_caps.get()),
            bool(viewer.show_legs.get()), bool(viewer.sim_on.get()),
            round(float(margin), 3), id(viewer.scene), len(getattr(viewer, "extra_scenes", [])),
        )
        if ck != self._cache_key:
            self._rebuild_geometry(viewer, f, fd, margin)
            self._cache_key = ck

        if self._thin_vlist is not None:
            gl["glLineWidth"](1.2)
            self._thin_vlist.draw(gl["GL_LINES"])
        if self._thick_vlist is not None:
            gl["glLineWidth"](3.2)
            self._thick_vlist.draw(gl["GL_LINES"])

        gl["glReadBuffer"](gl["GL_COLOR_ATTACHMENT0"])
        gl["glPixelStorei"](gl["GL_PACK_ALIGNMENT"], 1)
        gl["glReadPixels"](0, 0, w, h, gl["GL_RGB"], gl["GL_UNSIGNED_BYTE"], self._buf)
        gl["glBindFramebuffer"](gl["GL_FRAMEBUFFER"], 0)
        arr = np.frombuffer(self._buf, dtype=np.uint8).reshape((h, w, 3))
        rgb = np.ascontiguousarray(arr[::-1]).tobytes()
        return ("P6 %d %d 255\n" % (w, h)).encode("ascii") + rgb

    def close(self):
        self.closed = True
        for vl in (self._grid_vlist, self._thin_vlist, self._thick_vlist):
            if vl is not None:
                try:
                    vl.delete()
                except Exception:  # noqa: BLE001
                    pass
        self._grid_vlist = self._thin_vlist = self._thick_vlist = None
        try:
            self.win.switch_to()
            self._gl["glDeleteFramebuffers"](1, ctypes.byref(self._fbo))
            self._gl["glDeleteRenderbuffers"](1, ctypes.byref(self._rbo_col))
            self._gl["glDeleteRenderbuffers"](1, ctypes.byref(self._rbo_dep))
        except Exception:  # noqa: BLE001
            pass
        try:
            if not self.win.has_exit:
                self.win.close()
        except Exception:  # noqa: BLE001
            pass


def create_gl_renderer(width=760, height=620):
    return OffscreenGLRenderer(width=width, height=height)
