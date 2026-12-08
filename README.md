# MotionTuning Beta V.1.1

MMD 用 VMD モーションのサイジング／干渉補正ツールです。
「適用先 PMX」と「VMD」だけを入力し、モーション作成元モデルなしで、腕・ひじ・手首・足のめり込みを自然に補正した新しい VMD を書き出します。処理はすべてローカル PC 上で完結します (クラウド送信なし)。

## 特長

- **実メッシュ 3D SDF 判定** — PMX の実頂点群から符号付き距離場を構築し、胸・フリル・スカートのプリーツなど実際の体形・衣装の凹凸に沿って判定。円柱近似ではできない「スカートや体形を考慮した補正」が可能です
- **CHOMP 型の時空間軌道最適化** — 接触区間全体をまとめて最適化し、深い貫通では迂回ルートを自動選択。腕組みの上下・表裏が入れ替わらない 3D トポロジー制約つき
- **反射のような急な動きを防止** — 対称 slew 制限 + 加速度制限で補正の滑らかさを保証。モーションキャプチャー用プリセット (ノイズ除去込み) も搭載
- **BGM WAV 同期** — WAV の発音開始を自動検出し、モーション開始位置を遅らせて書き出し (`--wav`)
- **ローカル AI 判断 (任意)** — GGUF モデル (llama.cpp) で補正方針の判断・検品・スライダー提案。2 モデル指定で合議モード (採用率=平均 / 検品=厳しい方 / 提案=平均)。モデルが無くても内蔵ルール診断で全機能が動作します
- **3D プレビュー** — 接触箇所を確認できるビューア同梱 (GPU 描画対応)

## 動作環境

- Windows (exe 版) / Python 3.10+ (スクリプト版)
- 依存: numpy, scipy, pyglet (ビューア用)
- ローカル AI を使う場合のみ GGUF モデル (初回に GUI からダウンロード可能)

## 使い方

### exe 版

`build_exe_V1_1.bat` でビルドした `MotionTuning Beta V.1.1.exe` を起動し、PMX と VMD を選んで実行します。

### スクリプト版

```
python MotionTuning_gui_Beta_V1_1.py        # GUI
python MotionTuning_Beta_V1_1.py model.pmx motion.vmd -o out.vmd   # CLI
python MotionTuning_viewer_Beta_V1_1.py model.pmx motion.vmd [corrected.vmd]   # 3Dプレビュー
```

主な CLI オプション:

| オプション | 説明 |
|---|---|
| `--wav bgm.wav` | WAV の発音開始に合わせてモーション開始を遅らせる |
| `--delay-sec 0.5` / `--delay-frames 45` | 手動の追加遅延 |
| `--sdf-res 38` | SDF 解像度を上げて高精度判定 (低速) |
| `--mocap` | モーションキャプチャー用設定 (ノイズ除去+反射抑制) |
| `--model a.gguf --model2 b.gguf` | ローカル AI の合議モード |
| `--no-ai` | AI を使わず内蔵診断のみで処理 |

## ビルド

```
build_exe_V1_1.bat          @ 既定は lite プロファイル (軽量単一 exe)
build_exe_V1_1.bat avx2     @ などプロファイル指定も可能 (build_exe_V1_1.ps1 参照)
```

## ドキュメント

- [ARCHITECTURE.md](ARCHITECTURE.md) — 仕組みの詳細 (公開向けアーキテクチャ説明)
- [CHANGELOG_Beta_V1_1.md](CHANGELOG_Beta_V1_1.md) — 変更履歴

## 注意

- 本ツールはベータ版です。補正結果は元モーション・モデルによって変わります。大切なモーションはバックアップを取ってから処理してください
- ローカル AI 用モデル (Qwen / Gemma 等) は各モデルのライセンスに従ってください
