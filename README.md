# AutoGluonで学ぶAutoML自動化デモ

このプロジェクトでは、**AutoGluon**を使って機械学習モデルの構築を自動化する方法を体験できます。

## 🎯 このプロジェクトで学べること

1. **データの探索的分析（EDA）**
2. **AutoGluonでの自動前処理**（欠損値補完、エンコーディング）
3. **AutoML**：**たった2行のコード**で10種類以上のモデルを自動比較
4. **特徴量重要度の分析**
5. **モデルの自動アンサンブル**
6. **最新アルゴリズムの自動適用**

## 📚 ノートブック一覧

このプロジェクトには2つのチュートリアルノートブックがあります：

### 1. 📊 分類タスク（Classification）
**ファイル名**: [`autogluon_classification_adult_income.ipynb`](autogluon_classification_adult_income.ipynb)

**タスク**: ロジスティック回帰（2値分類）
**データセット**: Adult Income Dataset（収入予測）
**目的**: 年収が5万ドル以上かどうかを予測
**特徴量**: 年齢、学歴、職業、労働時間、人種、性別など
**データ数**: 約48,000件
**評価指標**: Accuracy（正解率）

**学べる内容**:
- カテゴリ変数の多いデータの扱い方
- 分類タスクでのAutoML
- クラス不均衡への対応
- 特徴量重要度の分析

### 2. 📈 回帰タスク（Regression）
**ファイル名**: [`autogluon_regression_car_price.ipynb`](autogluon_regression_car_price.ipynb)

**タスク**: 線形回帰（連続値の予測）
**データセット**: UCI Automobile Dataset（自動車価格予測）
**目的**: 自動車の価格を予測
**特徴量**: メーカー、エンジンサイズ、馬力、燃費など（25個）
**データ数**: 205台
**評価指標**: RMSE（平均二乗誤差）、R²スコア

**学べる内容**:
- UCI Machine Learning Repositoryからのデータ取得
- 回帰タスクでのAutoML
- 欠損値の自動処理
- 予測誤差の可視化と解釈

## 🚀 セットアップ手順

### 1. Pythonのバージョン確認

**Python 3.9以上**が必要です（3.13を推奨）。

```bash
python --version
```

### 2. 仮想環境の作成（推奨）

```bash
# 仮想環境を作成
python3.13 -m venv venv 

# 仮想環境を有効化
# macOS/Linux:
source venv/bin/activate

# Windows:
# venv\Scripts\activate
```

### 3. 必要なパッケージのインストール

```bash
pip install --upgrade pip
pip install -r requirements.txt

# UCIデータセット用のパッケージも追加でインストール
pip install ucimlrepo
```

**所要時間**: AutoGluonのインストールには3〜5分程度かかります。

### 4. Jupyter Notebookの起動

```bash
jupyter notebook
```

ブラウザが自動で開き、Jupyter Notebookの画面が表示されます。

### 5. ノートブックを開く

以下のいずれかを開いて実行してください：

- **分類タスク**: [`autogluon_classification_adult_income.ipynb`](autogluon_classification_adult_income.ipynb)
- **回帰タスク**: [`autogluon_regression_car_price.ipynb`](autogluon_regression_car_price.ipynb)

## 📝 ノートブックの実行方法

### 基本的な実行方法

1. セルを選択して、`Shift + Enter` で実行
2. または、上部メニューの「Cell」→「Run All」で全セルを一括実行

### 実行時の注意点

- **初回実行時**：データのダウンロードとモデルの訓練に時間がかかります（5〜10分程度）
- **メモリ使用量**：8GB以上のRAMを推奨
- **GPU**：不要（CPUで動作します）

## 🎓 各ノートブックの構成

### 分類タスク（Adult Income）

| セクション | 内容 | 実行時間（目安） |
|----------|------|--------------|
| 1-2 | ライブラリのインポートとデータ読み込み | 30秒 |
| 3 | データの探索的分析（EDA） | 1分 |
| 4 | **AutoML実行（たった2行！）** | **5分** |
| 5 | モデルのランキング表示 | 10秒 |
| 6 | 特徴量重要度の分析 | 30秒 |
| 7-9 | テストデータでの予測と評価 | 1分 |

### 回帰タスク（Car Price）

| セクション | 内容 | 実行時間（目安） |
|----------|------|--------------|
| 1-2 | ライブラリのインポートとデータ取得（UCI） | 30秒 |
| 3-4 | データの前処理とEDA | 1分 |
| 5 | データの分割 | 5秒 |
| 6 | **AutoML実行（たった2行！）** | **5分** |
| 7 | モデルのランキング表示 | 10秒 |
| 8 | 特徴量重要度の分析 | 30秒 |
| 9-10 | テストデータでの予測と評価 | 1分 |

## 💡 AutoGluonの主要な機能

### 1. AutoMLの実行（たった2行！）

#### 分類タスクの例
```python
# これだけで10種類以上のモデルを自動訓練・比較！
predictor = TabularPredictor(
    label='class',  # 目的変数
    eval_metric='accuracy'  # 評価指標
).fit(
    train_data,
    time_limit=300  # 5分間
)
```

#### 回帰タスクの例
```python
# 回帰タスクも同じく簡単！
predictor = TabularPredictor(
    label='price',  # 目的変数
    problem_type='regression',  # 回帰タスク
    eval_metric='root_mean_squared_error'  # RMSE
).fit(
    train_data,
    time_limit=300  # 5分間
)
```

**自動で試されるモデル（一部）**：
- ✅ CatBoost
- ✅ XGBoost
- ✅ LightGBM
- ✅ Random Forest
- ✅ Neural Network (MLP, TabPFN)
- ✅ Extra Trees
- ✅ KNN
- ✅ Weighted Ensemble（複数モデルの組み合わせ）

### 2. モデルランキングの表示

```python
# どのモデルが最高精度か自動で表示
leaderboard = predictor.leaderboard(silent=True)
print(leaderboard)
```

### 3. 特徴量重要度

```python
# どの特徴量が重要か自動で分析
feature_importance = predictor.feature_importance(train_data)
print(feature_importance)
```

### 4. 予測

```python
# 新しいデータで予測
predictions = predictor.predict(new_data)

# 確率も取得可能（分類タスクの場合）
pred_proba = predictor.predict_proba(new_data)
```

## 🔍 分類 vs 回帰の違い

| 項目 | 分類（Classification） | 回帰（Regression） |
|------|----------------------|-------------------|
| **予測する値** | カテゴリ（ラベル） | 連続値（数値） |
| **例** | 生存/死亡、高収入/低収入 | 価格、売上、気温 |
| **評価指標** | Accuracy, Precision, Recall, F1 | RMSE, MAE, R² |
| **モデル例** | ロジスティック回帰、SVM | 線形回帰、決定木回帰 |
| **ノートブック** | `autogluon_classification_adult_income.ipynb` | `autogluon_regression_car_price.ipynb` |

## 📦 データセットについて

### Adult Income Dataset（分類）
- **取得元**: AutoGluonが提供するS3バケット
- **取得方法**: `TabularDataset(url)` で自動ダウンロード
- **特徴**: カテゴリ変数が多く、実務的なデータ前処理が学べる

### UCI Automobile Dataset（回帰）
- **取得元**: UCI Machine Learning Repository
- **取得方法**: `ucimlrepo`パッケージで1行で取得
- **特徴**: 欠損値を含むリアルなデータ、25個の多様な特徴量

## 🎯 どちらから始めるべき？

### 初心者の方
→ **分類タスク**（Adult Income）から始めるのがおすすめ
- データが大きく、可視化が豊富
- 正解率という分かりやすい指標
- ビジネス的な解釈がしやすい

### 回帰分析に興味がある方
→ **回帰タスク**（Car Price）から始めるのがおすすめ
- 価格予測という実用的なタスク
- UCI MLリポジトリからのデータ取得方法を学べる
- 予測誤差の可視化が直感的

## 🚀 次のステップ

両方のノートブックを実行した後は：

1. **他のデータセットで試す**
   - Kaggleのデータセット
   - UCI ML Repositoryの他のデータセット

2. **特徴量エンジニアリングを追加**
   - 新しい特徴量の作成
   - 特徴量の変換（log変換、正規化など）

3. **ハイパーパラメータ調整**
   - `hyperparameters`パラメータをカスタマイズ
   - `time_limit`を増やしてより多くのモデルを試す

4. **モデルの解釈**
   - SHAP値による予測の説明
   - 部分依存プロット（PDP）

## 📚 参考リンク

- [AutoGluon公式ドキュメント](https://auto.gluon.ai/)
- [AutoGluon GitHub](https://github.com/autogluon/autogluon)
- [UCI Machine Learning Repository](https://archive.ics.uci.edu/)
- [Kaggle Datasets](https://www.kaggle.com/datasets)

## 🤝 貢献

このプロジェクトへの貢献を歓迎します！Issue や Pull Request をお気軽にどうぞ。

## 📄 ライセンス

このプロジェクトはMITライセンスの下で公開されています。

---

**Happy AutoML! 🎉**
