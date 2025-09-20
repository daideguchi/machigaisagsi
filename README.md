# machigaisagsi - ノスタルジック間違い探しゲーム動画生成システム

昭和のなつかしいアイテムが画面上でDVDロゴのようにバウンスしながら、左右で1つだけ違いを見つける間違い探しゲーム動画を自動生成するシステムです。

## 🎯 概要

**ターゲット**: 日本のシニア層向け
**感情価値**: ノスタルジア・懐かしさ
**用途**: SNS投稿・クイズコンテンツ・認知症予防

## 🎮 ゲーム仕様

- **左パネル**: 6個の昭和アイテム
- **右パネル**: 5個の昭和アイテム（左から1個欠けている）
- **動作**: ランダム反射バウンス（DVDロゴスタイル）
- **時間**: 90秒間の連続動画
- **質問**: 「右に足りないものは何？」

## 📁 ファイル構成

### メインスクリプト
- `generate_nostalgia_real_images.py` - Gemini AIによる超リアルな昭和アイテム画像生成
- `make_bounce_spotdiff.py` - バウンス動画生成システム

### 画像素材
- `nostalgia_images/` - 手描き風ノスタルジックアイテム
- `nostalgia_real_images/` - AI生成リアルアイテム
- `sample_images/` - サンプル画像

### 設定・データ
- `要件` - 技術仕様・実装要件
- `data/` - セッションデータベース

## 🚀 使用方法

### 1. 画像生成（オプション）

```bash
python3 generate_nostalgia_real_images.py --out-dir nostalgia_real_images
```

### 2. 動画生成

```bash
python3 make_bounce_spotdiff.py \
    --images ./nostalgia_images \
    --out ./bounce_spotdiff_90s.mp4 \
    --duration 90 \
    --fps 30 \
    --width 1920 --height 1080 \
    --left-count 6 --right-count 5 \
    --seed 42
```

## 🛠️ 技術仕様

### 依存関係
```bash
pip install pillow moviepy numpy requests
```

### 特徴
- **物理エンジン**: 解析的三角波による滑らかな反射運動
- **画像最適化**: パネル占有率ベースの自動サイズ調整
- **再現性**: 乱数シード指定による同一結果再生成
- **高品質出力**: H.264/MP4形式でCanva対応

### 昭和アイテム
- 黒電話（kurodenwa）
- ちゃぶ台（chabudai）
- そろばん（soroban）
- 柱時計（hashira_dokei）
- レコードプレーヤー（record_player）
- 火鉢（hibachi）
- 銭湯桶（sentou_oke）

## 🎨 技術的特徴

1. **ランダム反射バウンス**
   - DVDロゴスタイルの境界反射
   - フレーム落ち耐性のある解析的計算
   - 重なり許容による自然な動き

2. **AI画像生成**
   - Google Gemini による超リアル画像
   - 透明背景PNG自動生成
   - スタジオライティング品質

3. **動画出力**
   - 1920x1080 Full HD
   - 30fps 滑らか再生
   - H.264エンコード（Canva互換）

## 📈 ビジネス価値

- **完全自動化**: フォルダ配置→コマンド実行で完成
- **Canvaワークフロー統合**: 既存制作環境に即座組み込み
- **スケーラブル設計**: アイテム追加・パラメータ調整容易
- **品質保証**: 物理エンジン・AI生成による安定品質

## 🔧 カスタマイズ

- `--occupancy`: パネル占有率調整（0.2〜0.4推奨）
- `--speed-min/max`: 移動速度範囲設定
- `--seed`: 同じ動きパターンの再現
- `--pad`: 外枠パディング調整
