# -*- coding: utf-8 -*-
"""MotionTuning GUIランチャー v6.0 (Tkinter)"""
import ctypes
import io
import os
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

# Windows で pyglet/OpenGL 起動時に途中から DPI スケーリングが変わって本体縮尺が崩れるのを防ぐ
if sys.platform == "win32":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001
        pass

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)
import MotionTuning_Beta_V1_1 as core

PRESETS = {
    "標準": (2.0, 8, 0.05, 1.5, 0.60),
    "なめらか重視": (3.0, 12, 0.05, 2.0, 0.70),
    "めり込み防止重視": (1.5, 6, 0.12, 1.0, 0.40),
    "モーションキャプチャー": (3.0, 12, 0.05, 1.0, 0.60),
}


class QueueWriter(io.TextIOBase):
    def __init__(self, q):
        self.q = q

    def write(self, s):
        if s:
            self.q.put(s)
        return len(s)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MotionTuning Beta V.1.1")
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w0 = min(980, max(760, sw - 60))
        h0 = min(840, max(540, sh - 90))
        self.geometry("%dx%d" % (w0, h0))
        self.minsize(720, 480)
        self.q = queue.Queue()
        self.last_out = None

        self.pmx, self.vmd = tk.StringVar(), tk.StringVar()
        self.morph_vmd = tk.StringVar()
        self.wav = tk.StringVar()
        self.delay_sec = tk.StringVar(value="")
        self.hi_sdf = tk.BooleanVar(value=False)
        self.src_pmx, self.src_height, self.camera_vmd = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.model = tk.StringVar(value=core.find_model() or "")
        self.model2 = tk.StringVar(value="")
        self.use_ai = tk.BooleanVar(value=True)
        self.fix_arms = tk.BooleanVar(value=True)
        self.wrist_lock = tk.BooleanVar(value=True)
        self.fix_head = tk.BooleanVar(value=True)
        self.fix_cross = tk.BooleanVar(value=True)
        self.fix_hand = tk.BooleanVar(value=True)
        self.fix_feet = tk.BooleanVar(value=True)
        self.use_sdf = tk.BooleanVar(value=True)
        self.traj_opt = tk.BooleanVar(value=True)
        self.coop_shoulder = tk.BooleanVar(value=True)
        self.fit_scale = tk.BooleanVar(value=True)
        self.add_semi_bones = tk.BooleanVar(value=True)
        self.reuse = tk.BooleanVar(value=False)
        self.mocap = tk.BooleanVar(value=False)
        self.twist_distribute = tk.BooleanVar(value=True)
        self.twist_ratio = tk.DoubleVar(value=0.5)
        self.arm_stance_deg = tk.DoubleVar(value=0.0)
        self.arm_stance_timing = tk.StringVar(value="before")
        self.fix_morph = tk.BooleanVar(value=True)
        self.eye_sum_max = tk.DoubleVar(value=1.0)
        self.mouth_sum_max = tk.DoubleVar(value=1.0)
        self.eye_max = tk.DoubleVar(value=1.0)
        self.mouth_max = tk.DoubleVar(value=1.0)
        self.morph_note = tk.StringVar(value="")
        self.morph_map = tk.StringVar(value="")

        self.smooth = tk.DoubleVar(value=2.0)
        self.lead = tk.IntVar(value=8)
        self.margin = tk.DoubleVar(value=0.05)
        self.max_angle = tk.DoubleVar(value=45.0)
        self.motion_scale = tk.DoubleVar(value=1.0)
        self.key_tol = tk.DoubleVar(value=2.0)
        self.deep = tk.DoubleVar(value=core.DEEP_PEN_DEFAULT)
        self.max_step = tk.DoubleVar(value=5.0)
        self.max_accel = tk.DoubleVar(value=2.0)
        self.mocap_smooth = tk.DoubleVar(value=1.2)

        # ---- 下部固定エリア (どの画面サイズでもボタンとログが必ず見える)
        bottom = tk.Frame(self)
        bottom.pack(side="bottom", fill="x", padx=6, pady=(2, 6))

        self.multi_models = []
        self.inter_collision = tk.BooleanVar(value=True)
        mbar = tk.Frame(bottom)
        mbar.pack(fill="x", pady=(2, 0))
        tk.Button(mbar, text="複数モデル管理 (バッチ・同時回避)…", command=self.open_multi_dialog).pack(side="left", padx=4)
        tk.Checkbutton(mbar, text="モデル同士のめり込みも回避する", variable=self.inter_collision).pack(side="left", padx=6)
        self.multi_lbl = tk.Label(mbar, text="現在: 単体モード (0体登録)", fg="gray")
        self.multi_lbl.pack(side="left", padx=6)

        btns = tk.Frame(bottom)
        btns.pack(pady=4)
        self.chat_btn = tk.Button(btns, text="AIと相談して調整…", command=self.open_ai_chat, width=18, bg="#0969da", fg="white")
        self.chat_btn.pack(side="left", padx=4)
        self.btn = tk.Button(btns, text="補正を実行", command=self.run, width=14, bg="#1f6feb", fg="white")
        self.btn.pack(side="left", padx=4)
        self.scale_btn = tk.Button(btns, text="縮尺のみ出力", command=lambda: self.run(scale_only=True), width=14)
        self.scale_btn.pack(side="left", padx=4)
        tk.Button(btns, text="3Dプレビュー (GPU自動)", command=self.preview, width=20).pack(side="left", padx=4)
        tk.Button(btns, text="Logフォルダ", command=self.open_log_dir, width=11).pack(side="left", padx=4)

        self._running = False
        self._run_t0 = 0.0
        self._prog_pct = 0
        self._prog_stage = "待機中"
        self._spin_i = 0
        pbar_f = tk.Frame(bottom)
        pbar_f.pack(fill="x", padx=2, pady=(2, 2))
        self.prog_var = tk.DoubleVar(value=0.0)
        self.pbar = ttk.Progressbar(pbar_f, variable=self.prog_var, maximum=100.0, mode="determinate")
        self.pbar.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.prog_lbl = tk.Label(pbar_f, text="待機中", width=36, anchor="w", fg="#1f6feb")
        self.prog_lbl.pack(side="left")

        self.log = scrolledtext.ScrolledText(bottom, height=13, state="disabled", bg="white", font=("TkDefaultFont", 9))
        self.log.pack(fill="x", padx=2, pady=(2, 0))

        # ---- 上部スクロール可能エリア (小さいノートPC・高DPIでも全項目へアクセス可能)
        top_wrap = tk.Frame(self)
        top_wrap.pack(side="top", fill="both", expand=True)
        self._canvas = tk.Canvas(top_wrap, highlightthickness=0)
        vbar = ttk.Scrollbar(top_wrap, orient="vertical", command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=vbar.set)
        vbar.pack(side="right", fill="y")
        self._canvas.pack(side="left", fill="both", expand=True)
        body = tk.Frame(self._canvas)
        body_id = self._canvas.create_window((0, 0), window=body, anchor="nw")
        body.bind("<Configure>", lambda _e: self._canvas.configure(scrollregion=self._canvas.bbox("all")))
        self._canvas.bind("<Configure>", lambda e: self._canvas.itemconfigure(body_id, width=e.width))
        body.columnconfigure(1, weight=1)

        def _on_wheel(e):
            if e.widget is self.log:
                return
            delta = -1 if (getattr(e, "delta", 0) > 0 or getattr(e, "num", 0) == 4) else 1
            self._canvas.yview_scroll(delta * 2, "units")

        self.bind_all("<MouseWheel>", _on_wheel)
        self.bind_all("<Button-4>", _on_wheel)
        self.bind_all("<Button-5>", _on_wheel)

        for i, (label, var, ext) in enumerate((("PMX", self.pmx, "*.pmx"), ("VMD", self.vmd, "*.vmd"))):
            tk.Label(body, text=label).grid(row=i, column=0, padx=6, pady=3, sticky="e")
            tk.Entry(body, textvariable=var, width=68).grid(row=i, column=1, sticky="ew", padx=2)
            tk.Button(body, text="選択", command=lambda v=var, e=ext: v.set(filedialog.askopenfilename(filetypes=[(e, e)]) or v.get())).grid(row=i, column=2, padx=6, sticky="w")

        tk.Label(body, text="表情VMD (任意)").grid(row=2, column=0, padx=6, pady=3, sticky="e")
        tk.Entry(body, textvariable=self.morph_vmd, width=68).grid(row=2, column=1, sticky="ew", padx=2)
        mv_btns = tk.Frame(body)
        mv_btns.grid(row=2, column=2, padx=4, sticky="w")
        tk.Button(mv_btns, text="選択", command=lambda: self.morph_vmd.set(
            filedialog.askopenfilename(filetypes=[("*.vmd", "*.vmd")]) or self.morph_vmd.get())).pack(side="left", padx=2)
        tk.Button(mv_btns, text="クリア", command=lambda: self.morph_vmd.set("")).pack(side="left", padx=2)

        tk.Label(body, text="カメラVMD (任意)").grid(row=3, column=0, padx=6, pady=3, sticky="e")
        tk.Entry(body, textvariable=self.camera_vmd, width=68).grid(row=3, column=1, sticky="ew", padx=2)
        cam_btns = tk.Frame(body)
        cam_btns.grid(row=3, column=2, padx=4, sticky="w")
        tk.Button(cam_btns, text="選択", command=lambda: self.camera_vmd.set(
            filedialog.askopenfilename(filetypes=[("*.vmd", "*.vmd")]) or self.camera_vmd.get())).pack(side="left", padx=2)
        tk.Button(cam_btns, text="クリア", command=lambda: self.camera_vmd.set("")).pack(side="left", padx=2)

        tk.Label(body, text="BGM WAV (任意)").grid(row=4, column=0, padx=6, pady=3, sticky="e")
        tk.Entry(body, textvariable=self.wav, width=68).grid(row=4, column=1, sticky="ew", padx=2)
        wav_btns = tk.Frame(body)
        wav_btns.grid(row=4, column=2, padx=4, sticky="w")
        tk.Button(wav_btns, text="選択", command=lambda: self.wav.set(
            filedialog.askopenfilename(filetypes=[("*.wav", "*.wav")]) or self.wav.get())).pack(side="left", padx=2)
        tk.Button(wav_btns, text="クリア", command=lambda: self.wav.set("")).pack(side="left", padx=2)
        wav_sub = tk.Frame(body)
        wav_sub.grid(row=5, column=1, sticky="w", padx=2)
        tk.Label(wav_sub, text="追加の遅らせ (秒, 任意):").pack(side="left")
        tk.Entry(wav_sub, textvariable=self.delay_sec, width=7).pack(side="left", padx=4)
        tk.Label(wav_sub, text="※ WAVを指定すると最初の音の立ち上がりを検出し、モーション開始を自動で遅らせます", fg="gray").pack(side="left")

        # ---- 任意参照 (元PMX / 基準身長)
        ref = tk.LabelFrame(body, text="任意参照: 元モデルの高さ・縮尺基準 (空欄なら従来通り単体モデルのみで動作)")
        ref.grid(row=6, column=0, columnspan=3, padx=8, pady=3, sticky="ew")
        tk.Label(ref, text="元PMX (任意):", width=15, anchor="e").grid(row=0, column=0, padx=4, pady=2, sticky="e")
        tk.Entry(ref, textvariable=self.src_pmx, width=58).grid(row=0, column=1, sticky="ew")
        tk.Button(ref, text="選択", command=lambda: self.src_pmx.set(
            filedialog.askopenfilename(filetypes=[("*.pmx", "*.pmx")]) or self.src_pmx.get())).grid(row=0, column=2, padx=3)
        tk.Button(ref, text="クリア", command=lambda: self.src_pmx.set("")).grid(row=0, column=3, padx=3)
        ref.columnconfigure(1, weight=1)
        hrow = tk.Frame(ref)
        hrow.grid(row=1, column=0, columnspan=4, sticky="w", padx=6, pady=2)
        tk.Label(hrow, text="元モデル基準身長 (任意):").pack(side="left")
        tk.Entry(hrow, textvariable=self.src_height, width=8).pack(side="left", padx=4)
        tk.Label(hrow, text="※ 身長をcm(例: 158)で入力。カメラVMD・縮尺合わせの基準になります(元PMX優先)", fg="gray").pack(side="left")

        # ---- ローカルAIモデル
        ai = tk.LabelFrame(body, text="ローカルAIモデル (GGUF)")
        ai.grid(row=7, column=0, columnspan=3, padx=8, pady=3, sticky="ew")
        self.combo = ttk.Combobox(ai, textvariable=self.model, width=64)
        self.combo2 = None
        self.combo.grid(row=0, column=0, padx=6, pady=3, columnspan=3, sticky="ew")
        tk.Button(ai, text="ファイルを選ぶ", command=self.pick_model).grid(row=0, column=3, padx=4)
        tk.Button(ai, text="再検索", command=self.refresh_models).grid(row=0, column=4, padx=4)
        self.dl_choice = tk.StringVar(value=core.MODEL_CHOICES[0][0])
        ttk.Combobox(ai, textvariable=self.dl_choice, values=[c[0] for c in core.MODEL_CHOICES], width=36, state="readonly").grid(row=1, column=0, padx=6, pady=3, sticky="w")
        self.dl_btn = tk.Button(ai, text="ダウンロードして追加", command=self.download)
        self.dl_btn.grid(row=1, column=1, padx=4, sticky="w")
        tk.Button(ai, text="環境別セットアップ", command=self.open_setup).grid(row=1, column=2, padx=4, sticky="w")
        tk.Label(ai, text="※ 空欄なら自動検出 / 読込失敗時は内蔵診断で動作", fg="gray").grid(row=1, column=3, columnspan=2, sticky="w")
        tk.Label(ai, text="セカンドモデル (合議用・任意)").grid(row=2, column=0, padx=6, sticky="w")
        self.combo2 = ttk.Combobox(ai, textvariable=self.model2, width=64)
        self.combo2.grid(row=2, column=1, columnspan=3, padx=6, pady=3, sticky="ew")
        tk.Button(ai, text="ファイルを選ぶ", command=self.pick_model2).grid(row=2, column=4, padx=4)
        tk.Label(ai, text="※ 2つ指定すると合議モード (採用率=平均 / 検品=厳しい方 / 提案=平均)。メモリは2モデル分使います", fg="gray").grid(row=3, column=0, columnspan=5, sticky="w")
        self.refresh_models()

        # ---- 3. 補正オプション (必須機能は標準で常時有効にし、選択が必要な項目だけ表示)
        opts = tk.LabelFrame(body, text="3. 補正オプション (縮尺合わせ・表情破綻補正・SDF・CHOMP・肩協調・捩り分散は標準有効)")
        opts.grid(row=8, column=0, columnspan=3, padx=8, pady=3, sticky="ew")
        cbs = (("頭を避ける", self.fix_head), ("腕どうしのクロス回避", self.fix_cross),
               ("手・指のめり込み回避", self.fix_hand), ("足IK同士を補正", self.fix_feet),
               ("準標準ボーンを自動追加 (_semi.pmx)", self.add_semi_bones),
               ("ローカルAIを使う", self.use_ai),
               ("モーションキャプチャー用設定 (ノイズ除去+反射抑制)", self.mocap),
               ("前回判断(decisions.json)を再利用", self.reuse),
               ("高精度SDF (スカート等を細かく判定・低速)", self.hi_sdf))
        for k, (t, v) in enumerate(cbs):
            tk.Checkbutton(opts, text=t, variable=v).grid(row=k // 3, column=k % 3, sticky="w", padx=6)

        base_r = (len(cbs) + 2) // 3
        v6row = tk.Frame(opts)
        v6row.grid(row=base_r, column=0, columnspan=3, sticky="w", padx=6, pady=(4, 2))
        tk.Label(v6row, text="捩り分散比率:").pack(side="left")
        tk.Spinbox(v6row, textvariable=self.twist_ratio, from_=0.0, to=1.0, increment=0.1, width=5).pack(side="left", padx=(2, 10))
        tk.Label(v6row, text="腕の開き調整(°):").pack(side="left")
        tk.Spinbox(v6row, textvariable=self.arm_stance_deg, from_=-45.0, to=45.0, increment=1.0, width=6).pack(side="left", padx=(2, 4))
        tk.Label(v6row, text="適用:").pack(side="left")
        ttk.Combobox(v6row, textvariable=self.arm_stance_timing, values=("before", "after"), width=7, state="readonly").pack(side="left", padx=(2, 6))
        tk.Label(v6row, text="※ +で腕を外へ開く / -で閉じる (before=補正前, after=補正後)", fg="gray").pack(side="left")

        erow = tk.Frame(opts)
        erow.grid(row=base_r + 1, column=0, columnspan=3, sticky="w", padx=6, pady=2)
        tk.Label(erow, text="目の合計上限:").pack(side="left")
        tk.Spinbox(erow, textvariable=self.eye_sum_max, from_=0.3, to=1.0, increment=0.05, width=5).pack(side="left", padx=(2, 8))
        tk.Label(erow, text="目単体:").pack(side="left")
        tk.Spinbox(erow, textvariable=self.eye_max, from_=0.3, to=1.0, increment=0.05, width=5).pack(side="left", padx=(2, 10))
        tk.Label(erow, text="口の合計上限:").pack(side="left")
        tk.Spinbox(erow, textvariable=self.mouth_sum_max, from_=0.3, to=1.0, increment=0.05, width=5).pack(side="left", padx=(2, 8))
        tk.Label(erow, text="口単体:").pack(side="left")
        tk.Spinbox(erow, textvariable=self.mouth_max, from_=0.3, to=1.0, increment=0.05, width=5).pack(side="left", padx=(2, 8))
        tk.Label(erow, text="※ 1.0=重なりだけ防ぐ / 0.85=少し控えめ (単体は合計以下に自動連動)", fg="gray").pack(side="left")
        self._syncing_caps = False
        self.eye_sum_max.trace_add("write", lambda *_: self._sync_morph_caps("eye_sum"))
        self.eye_max.trace_add("write", lambda *_: self._sync_morph_caps("eye_single"))
        self.mouth_sum_max.trace_add("write", lambda *_: self._sync_morph_caps("mouth_sum"))
        self.mouth_max.trace_add("write", lambda *_: self._sync_morph_caps("mouth_single"))

        nrow = tk.Frame(opts)
        nrow.grid(row=base_r + 2, column=0, columnspan=3, sticky="ew", padx=6, pady=2)
        tk.Label(nrow, text="モーフ調整メモ:").pack(side="left")
        tk.Entry(nrow, textvariable=self.morph_note, width=40).pack(side="left", padx=4)
        tk.Button(nrow, text="クリア", command=lambda: self.morph_note.set("")).pack(side="left", padx=2)
        tk.Label(nrow, text="※ 例: あを「あ2」にして少し弱める。口を控えめに", fg="gray").pack(side="left", padx=4)

        mrow = tk.Frame(opts)
        mrow.grid(row=base_r + 3, column=0, columnspan=3, sticky="ew", padx=6, pady=(2, 4))
        tk.Label(mrow, text="モーフ置換JSON:").pack(side="left")
        tk.Entry(mrow, textvariable=self.morph_map, width=44).pack(side="left", padx=4)
        tk.Button(mrow, text="選択", command=lambda: self.morph_map.set(
            filedialog.askopenfilename(filetypes=[("JSON", "*.json")]) or self.morph_map.get())).pack(side="left", padx=2)
        tk.Button(mrow, text="クリア", command=lambda: self.morph_map.set("")).pack(side="left", padx=2)
        tk.Label(mrow, text="※ 細かく指定したい場合のみ", fg="gray").pack(side="left", padx=4)

        # ---- 閾値・パラメータ (スライダー + プリセット)
        tune = tk.LabelFrame(body, text="閾値・調整 (スライダーで変更 / 3Dプレビューと連動)")
        tune.grid(row=9, column=0, columnspan=3, padx=8, pady=3, sticky="ew")
        pre = tk.Frame(tune)
        pre.grid(row=0, column=0, columnspan=3, sticky="w", padx=6, pady=2)
        tk.Label(pre, text="プリセット:").pack(side="left")
        for name in PRESETS:
            tk.Button(pre, text=name, command=lambda n=name: self.apply_preset(n)).pack(side="left", padx=4)

        specs = [
            ("平滑化 (ブレ抑制)", self.smooth, 0.0, 5.0, 0.1, "高いほど滑らか(標準2.0f)"),
            ("予見フレーム (ゆったり回避)", self.lead, 0, 20, 1, "接触の何f前から避け始めるか(標準8f / 3D連動)"),
            ("マージン (体との隙間)", self.margin, 0.0, 0.35, 0.01, "服の厚み分(標準0.05 / 3D連動)"),
            ("最大補正角 (元ポーズ保護°)", self.max_angle, 15.0, 90.0, 5.0, "腕組み等の崩れ防止(標準45°)"),
            ("動き縮小率 (コンパクト化)", self.motion_scale, 0.65, 1.00, 0.01, "下げると動き全体を小さくする(標準1.00)"),
            ("深貫通閾値 (必ず補正)", self.deep, 0.1, 2.0, 0.05, "この深さ以上は必ず100%補正(標準0.60)"),
            ("補正の最大速度 (°/f)", self.max_step, 1.0, 8.0, 0.5, "補正が1fで動ける上限。小さいほど反射的な急変を抑制(標準5.0)"),
            ("補正の加速度上限 (°/f²)", self.max_accel, 0.3, 5.0, 0.1, "ジャーク抑制。小さいほど滑らか(標準2.0)"),
            ("モキャプ ノイズ除去 (sigma)", self.mocap_smooth, 0.0, 3.0, 0.1, "モキャプ用設定ON時の入力ジッター除去(標準1.2)"),
        ]
        for r, (lbl, var, lo, hi, res, hint) in enumerate(specs, start=1):
            tk.Label(tune, text=lbl, width=24, anchor="w").grid(row=r, column=0, padx=6)
            tk.Scale(tune, variable=var, from_=lo, to=hi, resolution=res, orient="horizontal",
                     length=220, showvalue=True).grid(row=r, column=1, padx=4)
            tk.Label(tune, text=hint, fg="gray", anchor="w").grid(row=r, column=2, padx=6, sticky="w")

        self.after(100, self.poll)
        # アプリ直下に Log フォルダを自動作成しておく
        try:
            os.makedirs(self._log_dir(), exist_ok=True)
        except OSError:
            pass
        # モデル未導入かつ初回起動時は環境別セットアップ画面を自動表示
        flag = os.path.join(core.models_dir(), ".setup_done")
        if not core.list_models() and not os.path.isfile(flag):
            self.after(300, self.open_setup)

    def _log_dir(self):
        """ログ保存先フォルダ (exe またはスクリプトと同じフォルダ直下の Log)"""
        base = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
        return os.path.join(base, "Log")

    def open_log_dir(self):
        """Logフォルダを自動作成してエクスプローラーで開く"""
        d = self._log_dir()
        os.makedirs(d, exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(d)  # noqa: S606
            else:
                import subprocess
                subprocess.Popen(["xdg-open", d])
        except Exception as e:  # noqa: BLE001
            messagebox.showinfo("Logフォルダ", "ログ保存先: %s\n(%s)" % (d, e))

    def open_setup(self):
        """初回・環境別セットアップダイアログ: PCスペック判定 + 公式AIエンジン(Vulkan/CPU) + モデル選択DL"""
        env = core.detect_pc_env()
        rec_i = env["recommended_idx"]
        has_srv = core.find_llama_server() is not None
        win = tk.Toplevel(self)
        win.title("AIエンジン・モデル 環境別セットアップ")
        win.minsize(560, 520)
        win.transient(self)
        tk.Label(win, text="お使いのPC環境を検出しました", font=("TkDefaultFont", 10, "bold")).pack(anchor="w", padx=12, pady=(10, 2))
        tk.Label(win, text="CPU: %dスレッド / メモリ: %.1f GB / AVX2: %s / 公式AIエンジン: %s" % (
            env["cores"], env["ram_gb"], "対応" if env["avx2"] else "非対応",
            "導入済み" if has_srv else "未導入")).pack(anchor="w", padx=12)
        tk.Label(win, text="推奨モデル: %s" % core.MODEL_CHOICES[rec_i][0], fg="#1f6feb").pack(anchor="w", padx=12, pady=(2, 6))

        eng_var = tk.StringVar(value="skip" if has_srv else "vulkan")
        efrm = tk.LabelFrame(win, text="1. 公式AIエンジン (コンパイラ不要・0xc000001d回避)")
        efrm.pack(fill="x", padx=12, pady=4)
        tk.Radiobutton(efrm, text="Vulkan GPU版を導入 (Radeon / NVIDIA / Intel 共通・推奨)", variable=eng_var, value="vulkan").pack(anchor="w", padx=8, pady=1)
        tk.Radiobutton(efrm, text="CPU汎用版を導入 (古いPC・GPU非対応向け)", variable=eng_var, value="cpu").pack(anchor="w", padx=8, pady=1)
        tk.Radiobutton(efrm, text="変更しない (%s)" % ("導入済みを使用" if has_srv else "内蔵診断のみ使用"), variable=eng_var, value="skip").pack(anchor="w", padx=8, pady=1)

        sel = tk.IntVar(value=-2 if core.list_models() else rec_i)
        frm = tk.LabelFrame(win, text="2. ダウンロードするAIモデル (GGUF)")
        frm.pack(fill="x", padx=12, pady=4)
        for i, (lbl, _, _) in enumerate(core.MODEL_CHOICES):
            tag = " ★推奨" if i == rec_i else ""
            tk.Radiobutton(frm, text=lbl + tag, variable=sel, value=i).pack(anchor="w", padx=8, pady=1)
        if core.list_models():
            tk.Radiobutton(frm, text="既存のダウンロード済みモデルをそのまま使う", variable=sel, value=-2).pack(anchor="w", padx=8, pady=1)
        tk.Radiobutton(frm, text="モデルをダウンロードせず内蔵診断だけで使う (0MB)", variable=sel, value=-1).pack(anchor="w", padx=8, pady=1)

        prog_lbl = tk.Label(win, text="")
        prog_lbl.pack(anchor="w", padx=12, pady=(4, 0))
        prog = ttk.Progressbar(win, length=520, mode="determinate")
        prog.pack(padx=12, pady=4)

        def mark_done():
            try:
                open(os.path.join(core.models_dir(), ".setup_done"), "w").close()
            except OSError:
                pass

        def start_dl():
            eng = eng_var.get()
            idx = sel.get()
            mark_done()
            if eng == "skip" and idx < 0:
                if idx == -1:
                    self.use_ai.set(False)
                win.destroy()
                return
            ok_btn.configure(state="disabled")

            def worker():
                try:
                    if eng in ("vulkan", "cpu"):
                        self.after(0, lambda: prog_lbl.configure(text="公式AIエンジン(%s)を導入中..." % eng) if win.winfo_exists() else None)
                        core.download_llama_runtime(
                            eng, lambda s: self.q.put(str(s) + "\n"),
                            progress=lambda g, t: self.after(0, lambda: prog.configure(value=100 * g / max(t, 1)) if win.winfo_exists() else None),
                        )
                    dest = None
                    if idx >= 0:
                        _, fn, url = core.MODEL_CHOICES[idx]
                        self.after(0, lambda: prog_lbl.configure(text="モデルをダウンロード中: " + fn) if win.winfo_exists() else None)
                        dest = core.download_model(
                            url, fn, lambda s: self.q.put(str(s) + "\n"),
                            progress=lambda g, t: self.after(0, lambda: prog.configure(value=100 * g / max(t, 1)) if win.winfo_exists() else None),
                        )
                    def done():
                        self.refresh_models()
                        if dest:
                            self.model.set(dest)
                        if idx != -1:
                            self.use_ai.set(True)
                        core._LLM_BROKEN = False
                        if win.winfo_exists():
                            win.destroy()
                    self.after(0, done)
                except Exception as e:  # noqa: BLE001
                    self.after(0, lambda: (
                        prog_lbl.configure(text="失敗: %s" % e),
                        ok_btn.configure(state="normal"),
                    ) if win.winfo_exists() else None)
            threading.Thread(target=worker, daemon=True).start()

        bf = tk.Frame(win)
        bf.pack(pady=8)
        ok_btn = tk.Button(bf, text="この設定でセットアップ", command=start_dl, bg="#1f6feb", fg="white", width=22)
        ok_btn.pack(side="left", padx=6)
        tk.Button(bf, text="後で行う", command=lambda: (mark_done(), win.destroy()), width=12).pack(side="left", padx=6)

    def apply_preset(self, name):
        s, ld, m, k, d = PRESETS[name]
        self.smooth.set(s)
        self.lead.set(ld)
        self.margin.set(m)
        self.key_tol.set(k)
        self.deep.set(d)
        if name == "モーションキャプチャー":
            self.mocap.set(True)
            self.max_step.set(2.5)
            self.max_accel.set(0.9)
        else:
            self.mocap.set(False)
            self.max_step.set(5.0)
            self.max_accel.set(2.0)

    # ---- モデル
    def refresh_models(self):
        found = core.list_models()
        self.combo.configure(values=found)
        if getattr(self, "combo2", None) is not None:
            self.combo2.configure(values=[""] + found)
        if not self.model.get() and found:
            self.model.set(found[0])

    def pick_model2(self):
        path = filedialog.askopenfilename(filetypes=[("GGUF", "*.gguf")])
        if path:
            self.model2.set(path)
            self.refresh_models()

    def pick_model(self):
        path = filedialog.askopenfilename(filetypes=[("GGUF", "*.gguf")])
        if path:
            self.model.set(path)

    def download(self):
        label = self.dl_choice.get()
        _, fname, url = next(c for c in core.MODEL_CHOICES if c[0] == label)
        self.dl_btn.configure(state="disabled")

        def work():
            try:
                path = core.download_model(url, fname, lambda s: self.q.put(s + "\n"))
                self.model.set(path)
                self.after(0, self.refresh_models)
            except Exception as e:  # noqa: BLE001
                self.q.put("[モデル] ダウンロード失敗: %s\n" % e)
            finally:
                self.dl_btn.configure(state="normal")

        threading.Thread(target=work, daemon=True).start()

    # ---- ログ & 進捗バー
    def _update_stage_from_log(self, s):
        stages = (
            ("PMX読み込み:", 8, "PMX・VMD 読み込み中"),
            ("[縮尺合わせ]", 14, "縮尺合わせ中"),
            ("[実メッシュSDF]", 22, "3D SDF 構築完了 / 準備中"),
            ("[AI]", 28, "AI 初期化・準備中"),
            ("[左] 貫通フレーム:", 35, "左腕 干渉回避・最適化中"),
            ("[左] 時空間軌道最適化", 45, "左腕 AI判定・仕上げ中"),
            ("[左] 2点間補間チェック:", 58, "左腕 キー最適化完了"),
            ("[右] 貫通フレーム:", 65, "右腕 干渉回避・最適化中"),
            ("[右] 時空間軌道最適化", 75, "右腕 AI判定・仕上げ中"),
            ("[右] 2点間補間チェック:", 88, "右腕 キー最適化完了"),
            ("[捩り分散]", 92, "捩り分散・表情補正中"),
            ("[表情破綻補正]", 95, "表情補正・VMD書き出し中"),
            ("完了:", 100, "完了"),
        )
        for kw, pct, label in stages:
            if kw in s and pct >= self._prog_pct:
                self._prog_pct = pct
                self._prog_stage = label
                self.prog_var.set(float(pct))

    def poll(self):
        import time
        try:
            try:
                while True:
                    s = self.q.get_nowait()
                    try:
                        self._update_stage_from_log(s)
                    except Exception:  # noqa: BLE001
                        pass
                    self.log.configure(state="normal")
                    self.log.insert("end", s)
                    self.log.see("end")
                    self.log.configure(state="disabled")
            except queue.Empty:
                pass
            if self._running:
                spins = "|/-\\"
                self._spin_i = (self._spin_i + 1) % len(spins)
                el = time.time() - self._run_t0
                self.prog_lbl.configure(
                    text="%s [%d%%] %s (%.1f秒)" % (spins[self._spin_i], self._prog_pct, self._prog_stage, el)
                )
        finally:
            self.after(100, self.poll)

    # ---- 実行
    def build_argv(self):
        argv = [self.pmx.get(), self.vmd.get()]
        if not self.use_ai.get():
            argv.append("--no-ai")
        elif self.model.get().strip():
            argv += ["--model", self.model.get().strip()]
        if self.use_ai.get() and self.model2.get().strip():
            argv += ["--model2", self.model2.get().strip()]
        for on, flag in ((self.fix_arms, "--no-arms"), (self.wrist_lock, "--no-wrist-lock"),
                         (self.fix_head, "--no-head"), (self.fix_cross, "--no-cross"),
                         (self.fix_hand, "--no-hand"), (self.fix_feet, "--no-feet"),
                         (self.use_sdf, "--no-sdf"), (self.traj_opt, "--no-traj-opt"),
                         (self.coop_shoulder, "--no-coop-shoulder"), (self.fit_scale, "--no-fit-scale"),
                         (self.add_semi_bones, "--no-add-semi-bones")):
            if not on.get():
                argv.append(flag)
        if self.reuse.get():
            argv.append("--reuse-decisions")
        if self.mocap.get():
            argv.append("--mocap")
            argv += ["--mocap-smooth", "%.3f" % self.mocap_smooth.get()]
        if not self.twist_distribute.get():
            argv.append("--no-twist-distribute")
        else:
            try:
                tr = float(self.twist_ratio.get())
            except (tk.TclError, ValueError):
                tr = 0.5
            argv += ["--twist-distribute", "--twist-ratio", "%.3f" % tr]
        try:
            st = float(self.arm_stance_deg.get())
        except (tk.TclError, ValueError):
            st = 0.0
        if abs(st) > 1e-6:
            argv += ["--arm-stance-deg", "%.2f" % st,
                     "--arm-stance-timing", self.arm_stance_timing.get() or "before"]
        if not self.fix_morph.get():
            argv.append("--no-fix-morph")
        else:
            argv.append("--fix-morph")
            for flag, var in (("--eye-sum-max", self.eye_sum_max), ("--mouth-sum-max", self.mouth_sum_max),
                              ("--eye-max", self.eye_max), ("--mouth-max", self.mouth_max)):
                try:
                    val = float(var.get())
                except (tk.TclError, ValueError):
                    val = 1.0
                argv += [flag, "%.3f" % val]
        if self.wav.get().strip():
            argv += ["--wav", self.wav.get().strip()]
        if self.delay_sec.get().strip():
            try:
                ds = float(self.delay_sec.get().strip())
                if ds > 0:
                    argv += ["--delay-sec", "%.3f" % ds]
            except ValueError:
                pass
        if self.hi_sdf.get():
            argv += ["--sdf-res", "38"]
        if self.morph_vmd.get().strip():
            argv += ["--morph-vmd", self.morph_vmd.get().strip()]
        if self.morph_note.get().strip():
            argv += ["--morph-note", self.morph_note.get().strip()]
        if self.morph_map.get().strip():
            argv += ["--morph-map", self.morph_map.get().strip()]
        if self.src_pmx.get().strip():
            argv += ["--src-pmx", self.src_pmx.get().strip()]
        if self.src_height.get().strip():
            try:
                sh = float(self.src_height.get().strip())
                if sh > 0:
                    argv += ["--src-height", "%.3f" % sh]
            except ValueError:
                pass
        if self.camera_vmd.get().strip():
            argv += ["--camera-vmd", self.camera_vmd.get().strip()]
        for flag, var in (("--smooth", self.smooth), ("--margin", self.margin),
                          ("--max-angle", self.max_angle), ("--motion-scale", self.motion_scale),
                          ("--key-tol", self.key_tol), ("--deep", self.deep),
                          ("--max-step-deg", self.max_step), ("--max-accel-deg", self.max_accel)):
            argv += [flag, "%.3f" % var.get()]
        argv += ["--lead", str(int(self.lead.get()))]
        return argv

    def _sync_morph_caps(self, which):
        """目・口の上限を 1.00 以下に保ち、単体上限 <= 合計上限 を自動維持する"""
        if self._syncing_caps:
            return
        self._syncing_caps = True
        try:
            if which.startswith("eye"):
                svar, uvar = self.eye_sum_max, self.eye_max
            else:
                svar, uvar = self.mouth_sum_max, self.mouth_max
            try:
                sv = round(min(1.0, max(0.3, float(svar.get()))), 2)
            except (tk.TclError, ValueError):
                return
            try:
                uv = round(min(1.0, max(0.3, float(uvar.get()))), 2)
            except (tk.TclError, ValueError):
                return
            if sv != float(svar.get()):
                svar.set(sv)
            if uv > sv:
                uvar.set(sv)
        finally:
            self._syncing_caps = False

    def _update_multi_label(self):
        n = len(self.multi_models)
        if n >= 2:
            self.multi_lbl.configure(text="現在: 複数モデルモード (%d体登録)" % n, fg="#1f6feb")
        elif n == 1:
            self.multi_lbl.configure(text="現在: 1体登録 (2体以上で複数モデル連携)", fg="#555")
        else:
            self.multi_lbl.configure(text="現在: 単体モード (0体登録)", fg="gray")

    def open_multi_dialog(self):
        """複数モデルの一括バッチ・相互干渉回避リスト編集ダイアログ"""
        win = tk.Toplevel(self)
        win.title("複数モデル管理 (バッチ・モデル同士の干渉回避)")
        win.minsize(680, 380)
        win.transient(self)
        tk.Label(win, text="2体以上登録すると、モデル同士のめり込み回避・一括補正・共通カメラ補正・3D同時表示が有効になります。",
                 fg="#444").pack(anchor="w", padx=10, pady=(8, 4))
        lb = tk.Listbox(win, width=92, height=10)
        lb.pack(fill="both", expand=True, padx=10, pady=4)

        def refresh():
            lb.delete(0, "end")
            for i, m in enumerate(self.multi_models):
                ox, oy, oz = m["offset"]
                mv_s = (" + 表情:%s" % os.path.basename(m["morph_vmd"])) if m.get("morph_vmd") else ""
                lb.insert("end", "%d) %s  +  %s%s  [位置 X=%.1f, Z=%.1f]" % (
                    i + 1, os.path.basename(m["pmx"]), os.path.basename(m["vmd"]), mv_s, ox, oz))
            self._update_multi_label()

        frm = tk.Frame(win)
        frm.pack(fill="x", padx=10, pady=4)
        pmx_v = tk.StringVar(value=self.pmx.get())
        vmd_v = tk.StringVar(value=self.vmd.get())
        mv_v = tk.StringVar(value=self.morph_vmd.get())
        ox_v, oz_v = tk.DoubleVar(value=0.0), tk.DoubleVar(value=0.0)
        tk.Label(frm, text="PMX:").grid(row=0, column=0, sticky="e")
        tk.Entry(frm, textvariable=pmx_v, width=48).grid(row=0, column=1, padx=4)
        tk.Button(frm, text="選択", command=lambda: pmx_v.set(filedialog.askopenfilename(filetypes=[("*.pmx", "*.pmx")]) or pmx_v.get())).grid(row=0, column=2)
        tk.Label(frm, text="VMD:").grid(row=1, column=0, sticky="e")
        tk.Entry(frm, textvariable=vmd_v, width=48).grid(row=1, column=1, padx=4)
        tk.Button(frm, text="選択", command=lambda: vmd_v.set(filedialog.askopenfilename(filetypes=[("*.vmd", "*.vmd")]) or vmd_v.get())).grid(row=1, column=2)
        tk.Label(frm, text="表情VMD (任意):").grid(row=2, column=0, sticky="e")
        tk.Entry(frm, textvariable=mv_v, width=48).grid(row=2, column=1, padx=4)
        mv_bf = tk.Frame(frm)
        mv_bf.grid(row=2, column=2, sticky="w")
        tk.Button(mv_bf, text="選択", command=lambda: mv_v.set(filedialog.askopenfilename(filetypes=[("*.vmd", "*.vmd")]) or mv_v.get())).pack(side="left", padx=2)
        tk.Button(mv_bf, text="クリア", command=lambda: mv_v.set("")).pack(side="left", padx=2)
        pos_f = tk.Frame(frm)
        pos_f.grid(row=3, column=0, columnspan=3, sticky="w", pady=4)
        tk.Label(pos_f, text="立ち位置オフセット X:").pack(side="left")
        tk.Spinbox(pos_f, textvariable=ox_v, from_=-100.0, to=100.0, increment=1.0, width=6).pack(side="left", padx=4)
        tk.Label(pos_f, text="Z:").pack(side="left")
        tk.Spinbox(pos_f, textvariable=oz_v, from_=-100.0, to=100.0, increment=1.0, width=6).pack(side="left", padx=4)
        tk.Label(pos_f, text="※ MMD上で隣に並べる距離 (例: -8 と +8)", fg="gray").pack(side="left", padx=6)

        def add_item():
            p, v = pmx_v.get().strip(), vmd_v.get().strip()
            mv_p = mv_v.get().strip()
            if not (os.path.isfile(p) and os.path.isfile(v)):
                messagebox.showerror("エラー", "有効な PMX と VMD を指定してください", parent=win)
                return
            if mv_p and not os.path.isfile(mv_p):
                messagebox.showerror("エラー", "指定された表情VMDが見つかりません", parent=win)
                return
            self.multi_models.append({
                "pmx": p, "vmd": v, "morph_vmd": mv_p or None,
                "offset": (float(ox_v.get()), 0.0, float(oz_v.get())), "fixed": None,
            })
            refresh()

        def del_item():
            sel = lb.curselection()
            if sel:
                self.multi_models.pop(sel[0])
                refresh()

        def clear_all():
            self.multi_models.clear()
            refresh()

        bf = tk.Frame(win)
        bf.pack(pady=6)
        tk.Button(bf, text="リストに追加", command=add_item, bg="#1f6feb", fg="white", width=14).pack(side="left", padx=4)
        tk.Button(bf, text="選択を削除", command=del_item, width=12).pack(side="left", padx=4)
        tk.Button(bf, text="全クリア(単体へ戻す)", command=clear_all, width=18).pack(side="left", padx=4)
        tk.Button(bf, text="閉じる", command=win.destroy, width=10).pack(side="left", padx=4)
        refresh()

    def _viewer_controls(self):
        return {
            "smooth": self.smooth, "max_angle": self.max_angle, "motion_scale": self.motion_scale,
            "deep": self.deep, "max_step": self.max_step, "arm_stance_deg": self.arm_stance_deg,
            "fix_head": self.fix_head, "fix_cross": self.fix_cross, "fix_hand": self.fix_hand,
            "fix_feet": self.fix_feet, "twist_distribute": self.twist_distribute, "fix_morph": self.fix_morph,
            "use_sdf": self.use_sdf,
        }

    def _get_sliders_dict(self):
        def _f(var, default):
            try:
                return float(var.get())
            except (tk.TclError, ValueError):
                return float(default)
        return {
            "smooth": round(_f(self.smooth, 2.0), 2),
            "lead": int(round(_f(self.lead, 8))),
            "margin": round(_f(self.margin, 0.05), 2),
            "max_angle": round(_f(self.max_angle, 45.0), 1),
            "motion_scale": round(_f(self.motion_scale, 1.0), 2),
            "deep": round(_f(self.deep, 0.60), 2),
            "max_step": round(_f(self.max_step, 5.0), 1),
            "max_accel": round(_f(self.max_accel, 2.0), 1),
            "arm_stance_deg": round(_f(self.arm_stance_deg, 0.0), 1),
            "mocap": bool(self.mocap.get()),
        }

    def _apply_sliders_dict(self, sl):
        for k, var in (("smooth", self.smooth), ("lead", self.lead), ("margin", self.margin),
                       ("max_angle", self.max_angle), ("motion_scale", self.motion_scale),
                       ("deep", self.deep), ("max_step", self.max_step),
                       ("max_accel", self.max_accel), ("arm_stance_deg", self.arm_stance_deg)):
            if k in sl:
                var.set(int(sl[k]) if k == "lead" else float(sl[k]))
        if "mocap" in sl:
            self.mocap.set(bool(sl["mocap"]))

    def open_ai_chat(self):
        """AIと対話しながらスライダー提案・要望反映を行う専用ウィンドウを開く"""
        try:
            self._open_ai_chat_inner()
        except BaseException as e:  # noqa: BLE001
            import traceback
            self.q.put("エラー(AI相談ウィンドウ): %s\n%s\n" % (e, traceback.format_exc()))
            messagebox.showerror("AI相談エラー", "ウィンドウを開けませんでした: %s" % e)

    def _open_ai_chat_inner(self):
        pmx_p = self.pmx.get().strip()
        vmd_p = self.vmd.get().strip()
        if (not (os.path.isfile(pmx_p) and os.path.isfile(vmd_p))) and self.multi_models:
            pmx_p = self.multi_models[0].get("pmx", "")
            vmd_p = self.multi_models[0].get("vmd", "")
        if not (os.path.isfile(pmx_p) and os.path.isfile(vmd_p)):
            messagebox.showerror("エラー", "先に PMX と VMD を選択してください")
            return

        prev_win = getattr(self, "_ai_chat_win", None)
        if prev_win is not None:
            try:
                if prev_win.winfo_exists():
                    prev_win.lift()
                    prev_win.focus_force()
                    return
            except Exception:  # noqa: BLE001
                pass

        win = tk.Toplevel(self)
        win.title("MotionTuning Beta V.1.1 — AIチューニング相談")
        win.geometry("780x580")
        win.minsize(660, 460)
        win.lift()
        win.focus_force()
        self._ai_chat_win = win

        def _on_close_win():
            self._ai_chat_win = None
            self._ai_chat_notify = None
            if win.winfo_exists():
                win.destroy()

        win.protocol("WM_DELETE_WINDOW", _on_close_win)

        # 上部: 現在のAI提案スライダー一覧
        sf = tk.LabelFrame(win, text="現在の提案スライダー設定")
        sf.pack(fill="x", padx=10, pady=(8, 4))
        sl_lbl = tk.Label(sf, text="モデルとモーションを診断中...", anchor="w", justify="left", fg="#1f6feb")
        sl_lbl.pack(fill="x", padx=8, pady=4)

        # 中央: 会話ログ (大きく見やすい白背景)
        chat = scrolledtext.ScrolledText(win, height=16, state="disabled", bg="white", wrap="word", font=("TkDefaultFont", 10))
        chat.pack(fill="both", expand=True, padx=10, pady=4)

        # 入力エリア
        in_f = tk.Frame(win)
        in_f.pack(fill="x", padx=10, pady=4)
        tk.Label(in_f, text="要望・意見:").pack(side="left")
        msg_var = tk.StringVar()
        ent = tk.Entry(in_f, textvariable=msg_var)
        ent.pack(side="left", fill="x", expand=True, padx=6)
        send_btn = tk.Button(in_f, text="送信", width=10, bg="#0969da", fg="white", state="disabled")
        send_btn.pack(side="left")

        tk.Label(win, text="例: 『いつも滑らかめが好き』『617フレームの腕が離れすぎ』『150-180fがめり込む』『スカートに手が当たる』",
                 fg="gray").pack(anchor="w", padx=12)

        pref_f = tk.Frame(win)
        pref_f.pack(fill="x", padx=12, pady=(2, 0))
        no_mem_var = tk.BooleanVar(value=False)
        tk.Checkbutton(pref_f, text="今回は記録を使わない (普段は好みを自動参照)",
                       variable=no_mem_var).pack(side="left")

        def _clear_mem():
            core.clear_user_memory(self._log_dir())
            state["user_mem"] = None
            _append("システム", "学習した普段の好み・フレーム修正履歴をリセットしました。")

        tk.Button(pref_f, text="学習をリセット", command=_clear_mem, width=14).pack(side="right")

        # 下部アクション
        act_f = tk.Frame(win)
        act_f.pack(fill="x", padx=10, pady=(4, 10))

        orig_sliders = self._get_sliders_dict()
        state = {"diag": None, "ai": None, "sliders": dict(orig_sliders), "history": [], "user_mem": None}

        def _fmt_sl(sl):
            return ("平滑=%.1f  予見=%df  マージン=%.2f  最大角=%.0f°  縮小率=%.2f  深貫通=%.2f  "
                    "最大速度=%.1f  加速度=%.1f  腕開き=%+.1f°  モキャプ=%s") % (
                sl["smooth"], sl["lead"], sl["margin"], sl["max_angle"], sl["motion_scale"],
                sl["deep"], sl["max_step"], sl["max_accel"], sl["arm_stance_deg"],
                "ON" if sl["mocap"] else "OFF")

        def _append(who, text):
            if not win.winfo_exists():
                return
            chat.configure(state="normal")
            chat.insert("end", "【%s】\n%s\n\n" % (who, text.strip()))
            chat.see("end")
            chat.configure(state="disabled")

        def _refresh_sl():
            # 提案・修正のたびに本体画面のスライダーも即座にリアルタイム連動させる
            self._apply_sliders_dict(state["sliders"])
            if win.winfo_exists():
                sl_lbl.configure(text=_fmt_sl(state["sliders"]))

        run_chat_btn = None

        def _apply_only():
            self._apply_sliders_dict(state["sliders"])
            self.q.put("[AI相談] 提案スライダーを本体へ確定反映しました: %s\n" % _fmt_sl(state["sliders"]))
            _on_close_win()

        def _apply_and_run():
            if self._running:
                _append("システム", "現在、補正を実行中です。完了まで少々お待ちください。")
                return
            self._apply_sliders_dict(state["sliders"])
            self.q.put("[AI相談] 提案スライダーを本体へ反映して補正を開始します: %s\n" % _fmt_sl(state["sliders"]))
            if run_chat_btn is not None and win.winfo_exists():
                run_chat_btn.configure(state="disabled", text="補正を実行中...")
            _append("システム", "補正を開始しました。このウィンドウは開いたまま残ります。\n完了後、3DプレビューやMMDで動きを確認して、気になるフレームがあればこのまま教えてください。")
            self.after(50, self.run)

        def _cancel():
            self._apply_sliders_dict(orig_sliders)
            _on_close_win()

        def _notify_run_done(ok, el_sec, out_path, err_msg=None):
            if not win.winfo_exists():
                return
            if run_chat_btn is not None:
                run_chat_btn.configure(state="normal", text="この設定で今すぐ補正を実行")
            if ok:
                name_s = os.path.basename(out_path) if out_path else "出力完了"
                _append("補正完了",
                        "補正が完了しました (%.1f秒 / 出力: %s)。\n"
                        "下の「3Dプレビューで確認」やMMDで動きを確認し、おかしい箇所があればこのまま教えてください。\n"
                        "（例:『617フレームの腕が離れすぎ』『150-180fがめり込む』『もっと滑らかに』）" % (el_sec, name_s))
            else:
                _append("システム", "補正がエラーで停止しました (%.1f秒): %s" % (el_sec, err_msg or "本体ログをご確認ください"))

        self._ai_chat_notify = _notify_run_done

        tk.Button(act_f, text="この設定のまま閉じる", command=_apply_only, width=18).pack(side="left", padx=3)
        run_chat_btn = tk.Button(act_f, text="この設定で今すぐ補正を実行", command=_apply_and_run, width=24, bg="#1a7f37", fg="white")
        run_chat_btn.pack(side="left", padx=3)
        tk.Button(act_f, text="3Dプレビューで確認", command=self.preview, width=18, bg="#0969da", fg="white").pack(side="left", padx=3)
        tk.Button(act_f, text="元に戻してキャンセル", command=_cancel, width=17).pack(side="right", padx=3)

        def _find_dec_path():
            if self.last_out and os.path.isfile(self.last_out + ".decisions.json"):
                return self.last_out + ".decisions.json"
            pmx_stem = os.path.splitext(os.path.basename(pmx_p))[0]
            cand = os.path.splitext(vmd_p)[0] + "_" + pmx_stem + "_fixed.vmd.decisions.json"
            return cand if os.path.isfile(cand) else None

        def _on_send(_ev=None):
            txt = msg_var.get().strip()
            if not txt or state["diag"] is None:
                return
            skip_mem = bool(no_mem_var.get())
            msg_var.set("")
            _append("あなた", txt)
            send_btn.configure(state="disabled")

            def _work_reply():
                try:
                    log_dir = self._log_dir()
                    fb_notes = []
                    # 1) フレーム指定(例: 617フレームがおかしい / 150-180fがめり込む)があれば .decisions.json をピンポイント修正＆学習
                    fb = core.apply_frame_feedback(_find_dec_path(), txt, log_dir=(None if skip_mem else log_dir))
                    if fb is not None:
                        fa, fb_end = fb["frames"]
                        fr_s = ("%df" % fa) if fa == fb_end else ("%d-%df" % (fa, fb_end))
                        if fb["updated_keys"]:
                            fb_notes.append(
                                "【フレーム修正%s】%s (%s)\n・対象区間をピンポイント調整しました: %s\n"
                                "※『前回判断(decisions.json)を再利用』をONにしました。『この設定で今すぐ補正を実行』を押すと他の正常フレームを保ったまま再補正します。" % (
                                    "" if skip_mem else "＆学習", fr_s, fb["kind_jp"], ", ".join(fb["updated_keys"][:5])))
                            self.after(0, lambda: self.reuse.set(True))
                        else:
                            fb_notes.append(
                                "【フレーム確認】%s (%s)%s" % (
                                    fr_s, fb["kind_jp"],
                                    "（記録を使わない設定のため学習保存はスキップしました）" if skip_mem else (
                                        "のフィードバックを学習しました。" + ("" if fb["has_dec"] else "（まず補正を実行すると該当フレームの個別修正も可能になります）"))))
                        if not skip_mem:
                            state["user_mem"] = core.summarize_user_memory(log_dir)

                    sl2, rep, src = state["ai"].suggest_sliders(
                        state["diag"], state["sliders"], user_msg=txt,
                        history=state["history"],
                        learned_hint=(None if skip_mem else state.get("learned")),
                        user_memory=(None if skip_mem else state.get("user_mem")))
                    state["sliders"] = sl2
                    state["history"].append(("user", txt))
                    state["history"].append(("assistant", rep))

                    # 2) 普段（記録を使う設定）で『いつも〜』『普段〜』等の好み発言があれば自動で永続保存
                    auto_pref = (not skip_mem) and any(k in txt for k in ("いつも", "普段", "好み", "毎回", "基本", "覚えて", "記憶"))
                    if auto_pref:
                        core.record_user_preference(log_dir, txt, sl2)
                        state["user_mem"] = core.summarize_user_memory(log_dir)
                        fb_notes.append("【学習しました】普段の好みとして保存しました（次回起動時も自動で参照します）。")

                    full_rep = ("\n\n".join(fb_notes) + "\n\n" + rep) if fb_notes else rep
                    tag = "AI (GPU/Vulkan)" if (src == "ai" and getattr(state["ai"], "gpu", False)) else ("AI (CPU)" if src == "ai" else "内蔵診断")
                    self.after(0, lambda: (_refresh_sl(), _append(tag, full_rep), send_btn.configure(state="normal")))
                except Exception as e:  # noqa: BLE001
                    self.after(0, lambda: (_append("システム", "応答に失敗しました: %s" % e), send_btn.configure(state="normal")))

            threading.Thread(target=_work_reply, daemon=True).start()

        send_btn.configure(command=_on_send)
        ent.bind("<Return>", _on_send)

        # 1) 開いた直後に軽量診断＋初期提案を即座に表示(1秒未満で入力可能)
        # 2) 同時にバックグラウンドでローカルAI(GPU/Vulkan)を先読み起動しておく
        def _init_work():
            import time
            t0 = time.time()
            try:
                diag = core.diagnose_scene_for_ai(pmx_p, vmd_p)
                log_dir = self._log_dir()
                learned = core.summarize_beta_learning(log_dir, diag)
                user_mem = core.summarize_user_memory(log_dir)
                rule_ai = core.AIJudge(False, None, lambda s: None)
                sl0, rep0, _ = rule_ai.suggest_sliders(
                    diag, state["sliders"], learned_hint=learned, user_memory=user_mem)
                state["diag"] = diag
                state["learned"] = learned
                state["user_mem"] = user_mem
                state["ai"] = rule_ai
                state["sliders"] = sl0
                state["history"].append(("assistant", rep0))
                el = time.time() - t0
                learn_blk = ("\n【過去Betaログ学習】\n" + learned["summary_text"] + "\n") if learned else ""
                mem_blk = ("\n" + user_mem["summary_text"] + "\n") if user_mem else ""
                extra_blk = (learn_blk + mem_blk) if (learn_blk or mem_blk) else "\n"
                head = ("診断完了 (%.1f秒): %s + %s (%df / 身長約%.0fcm / スカート比%.2f / 平均キー間隔%.1ff)\n%s%s"
                        "※ 下の入力欄からそのまま要望を送れます (ローカルAIを裏で準備中...)" % (
                    el, diag["pmx_name"], diag["vmd_name"], diag["frames"], diag["height_cm"],
                    diag["skirt_ratio"], diag["avg_key_gap"], rep0, extra_blk))
                self.after(0, lambda: (_refresh_sl(), _append("初期診断", head), send_btn.configure(state="normal"), ent.focus_set()))
            except Exception as e:  # noqa: BLE001
                self.after(0, lambda: (_append("システム", "初期診断に失敗しました: %s" % e), send_btn.configure(state="normal")))
                return

            if not self.use_ai.get():
                return
            ai_logs = []

            def _ai_log(s):
                ai_logs.append(s)
                self.q.put(s + "\n")

            try:
                ai_inst = core.AIJudge(True, self.model.get().strip() or None, _ai_log)
                if ai_inst.ok and self.model2.get().strip():
                    ai_inst.attach_partner(self.model2.get().strip())
                if ai_inst.ok:
                    state["ai"] = ai_inst
                    conn = "ローカルAI接続完了: %s (%s) — これ以降の対話はAIが応答します" % (
                        getattr(ai_inst, "model_name", "GGUF"),
                        "GPU/Vulkan" if getattr(ai_inst, "gpu", False) else "CPU",
                    )
                    self.after(0, lambda: _append("システム", conn))
                else:
                    msg_fb = "内蔵診断モードで動作します (%s)" % (ai_logs[-1] if ai_logs else "モデル未導入")
                    self.after(0, lambda: _append("システム", msg_fb))
            except Exception as e:  # noqa: BLE001
                self.after(0, lambda: _append("システム", "ローカルAI準備スキップ(%s) — 内蔵診断で対話可能です" % e))

        threading.Thread(target=_init_work, daemon=True).start()

    def run(self, viewer_win=None, scale_only=False):
        use_multi = len(self.multi_models) >= 2
        if not use_multi and not (os.path.isfile(self.pmx.get()) and os.path.isfile(self.vmd.get())):
            messagebox.showerror("エラー", "PMXとVMDを選択してください")
            return
        try:
            argv = self.build_argv()
        except BaseException as e:  # noqa: BLE001
            import traceback
            msg = "設定の読み込みに失敗しました: %s\n%s" % (e, traceback.format_exc())
            self.q.put("エラー: " + msg + "\n")
            messagebox.showerror("エラー", "設定の読み込みに失敗しました: %s" % e)
            return
        if scale_only:
            argv.append("--scale-only")
        common_flags = argv[2:]
        import time
        for b_w in (self.btn, self.scale_btn, self.chat_btn):
            b_w.configure(state="disabled")
        self._running = True
        self._run_t0 = time.time()
        self._prog_pct = 2
        self._prog_stage = "開始中..."
        self.prog_var.set(2.0)
        self.prog_lbl.configure(text="| [2%%] %s (0.0秒)" % self._prog_stage, fg="#1f6feb")
        mode_lbl = "縮尺のみ出力" if scale_only else "補正を実行"
        start_msg = "\n=== %s を開始します ===\n" % mode_lbl
        try:
            self.log.configure(state="normal")
            self.log.insert("end", start_msg)
            self.log.see("end")
            self.log.configure(state="disabled")
            self.update_idletasks()
        except Exception:  # noqa: BLE001
            self.q.put(start_msg)
        log_fp = [None]
        log_dir = self._log_dir()
        import datetime
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        try:
            os.makedirs(log_dir, exist_ok=True)
            lp = os.path.join(log_dir, "MotionTuning_%s.log" % ts)
            log_fp[0] = open(lp, "w", encoding="utf-8", buffering=1)
            log_fp[0].write(start_msg.lstrip("\n"))
            log_fp[0].flush()
            self.q.put("[ログ保存先] %s\n" % lp)
        except Exception:  # noqa: BLE001
            log_fp[0] = None
        run_err = [False]
        err_text = [None]

        def _log(msg):
            line = str(msg) + "\n"
            self.q.put(line)
            if log_fp[0] is not None:
                try:
                    log_fp[0].write(line)
                    log_fp[0].flush()
                except Exception:  # noqa: BLE001
                    pass

        def work():
            old = sys.stdout
            old_err = sys.stderr
            qw = QueueWriter(self.q)
            sys.stdout = qw
            sys.stderr = qw
            specs = {}
            try:
                specs = core.collect_pc_specs()
                _log(core.format_pc_specs(specs))
                _log("[GUI] ワーカースレッド起動 (argv=%d件)" % len(argv))
                if use_multi:
                    outs, _ = core.run_multi(self.multi_models, common_flags,
                                             inter_collision=self.inter_collision.get(), log=_log)
                    for m, o_p in zip(self.multi_models, outs):
                        m["fixed"] = o_p
                    self.last_out = outs[0] if outs else None
                    if viewer_win is not None and outs and os.path.isfile(outs[0]):
                        import MotionTuning_viewer_Beta_V1_1 as viewer
                        m0 = self.multi_models[0]
                        sc0 = viewer.load_scene(m0["pmx"], m0["vmd"], m0["fixed"], self.margin.get(), offset=m0["offset"])
                        esc = [viewer.load_scene(m["pmx"], m["vmd"], m.get("fixed"), self.margin.get(), offset=m["offset"])
                               for m in self.multi_models[1:]]
                        self.after(0, lambda: viewer_win.reload_scene(sc0, extra_scenes=esc) if viewer_win.winfo_exists() else None)
                else:
                    self.last_out = core.main(argv, log=_log)
                    if viewer_win is not None and self.last_out and os.path.isfile(self.last_out):
                        import MotionTuning_viewer_Beta_V1_1 as viewer
                        sc = viewer.load_scene(self.pmx.get(), self.vmd.get(), self.last_out, self.margin.get())
                        self.after(0, lambda: viewer_win.reload_scene(sc) if viewer_win.winfo_exists() else None)
            except BaseException as e:  # noqa: BLE001
                import traceback
                run_err[0] = True
                err_text[0] = "%s" % e
                _log("エラー: %s\n%s" % (e, traceback.format_exc()))
                if viewer_win is not None:
                    self.after(0, lambda: viewer_win.fix_btn.configure(state="normal", text="この設定で今すぐ補正して反映")
                               if viewer_win.winfo_exists() and viewer_win.fix_btn else None)
            finally:
                try:
                    bp = core.save_beta_record(log_dir, ts, specs, dict(core.LAST_RUN_META), error=err_text[0])
                    _log("[Beta学習ログ] 保存しました: %s" % bp)
                except Exception:  # noqa: BLE001
                    pass
                sys.stdout = old
                sys.stderr = old_err
                if log_fp[0] is not None:
                    try:
                        log_fp[0].close()
                    except Exception:  # noqa: BLE001
                        pass
                el_f = time.time() - self._run_t0

                def _done():
                    self._running = False
                    for b_w in (self.btn, self.scale_btn, self.chat_btn):
                        b_w.configure(state="normal")
                    if run_err[0]:
                        self.prog_lbl.configure(text="エラー停止 (%.1f秒)" % el_f, fg="#cf222e")
                    else:
                        self._prog_pct = 100
                        self.prog_var.set(100.0)
                        self.prog_lbl.configure(text="完了 [100%%] (%.1f秒)" % el_f, fg="#1a7f37")
                    cb = getattr(self, "_ai_chat_notify", None)
                    if cb is not None:
                        try:
                            cb(not run_err[0], el_f, self.last_out, err_text[0])
                        except Exception:  # noqa: BLE001
                            pass

                self.after(0, _done)

        threading.Thread(target=work, daemon=True).start()

    def preview(self):
        use_multi = len(self.multi_models) >= 2
        if not use_multi and not (os.path.isfile(self.pmx.get()) and os.path.isfile(self.vmd.get())):
            messagebox.showerror("エラー", "PMXとVMDを選択してください")
            return
        try:
            import MotionTuning_viewer_Beta_V1_1 as viewer
            ctrls = self._viewer_controls()
            if use_multi:
                m0 = self.multi_models[0]
                viewer.open_viewer(
                    self, m0["pmx"], m0["vmd"], m0.get("fixed"),
                    margin=self.margin.get(), margin_var=self.margin, deep_var=self.deep,
                    lead_var=self.lead, on_fix=lambda vw: self.run(viewer_win=vw),
                    extra_models=self.multi_models[1:], controls=ctrls, offset=m0["offset"],
                    use_cpu=False,
                )
            else:
                fixed = self.last_out if self.last_out and os.path.isfile(self.last_out) else None
                viewer.open_viewer(
                    self, self.pmx.get(), self.vmd.get(), fixed,
                    margin=self.margin.get(), margin_var=self.margin, deep_var=self.deep,
                    lead_var=self.lead, on_fix=lambda vw: self.run(viewer_win=vw),
                    controls=ctrls, use_cpu=False,
                )
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("3Dプレビュー", "表示に失敗しました: %s" % e)


if __name__ == "__main__":
    App().mainloop()
