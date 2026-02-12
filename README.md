# AutoGluonで学ぶAutoML自動化デモ

このプロジェクトでは、**AutoGluon**を使って機械学習モデルの構築を自動化する方法を体験できます。

## 🎯 このプロジェクトで学べること

1. **データの探索的分析（EDA）**
2. **AutoGluonでの自動前処理**（欠損値補完、エンコーディング）
3. **AutoML**：**たった2行のコード**で10種類以上のモデルを自動比較
4. **特徴量重要度の分析**
5. **モデルの自動アンサンブル**
6. **最新アルゴリズムの自動適用**

## 📊 使用するデータセット

**Titanic Dataset**（タイタニック号の生存予測）
- 有名な機械学習の練習データセット
- 目的：乗客が生存したかどうかを予測
- 特徴量：年齢、性別、客室クラス、家族構成、乗船港など
- 欠損値やカテゴリ変数など、実務的な課題を含む
- 分類問題（Binary Classification）

## 🚀 セットアップ手順

### 1. Pythonのバージョン確認

**Python 3.9以上**が必要です（3.11または3.12を推奨）。

```bash
python --version
```

### 2. 仮想環境の作成（推奨）

```bash
# 仮想環境を作成
python3.11 -m venv venv  # または python3.12

# 仮想環境を有効化
# macOS/Linux:
source venv/bin/activate

# Windows:
# venv\\Scripts\\activate
```

### 3. 必要なパッケージのインストール

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**所要時間**: AutoGluonのインストールには3〜5分程度かかります。

### 4. Jupyter Notebookの起動

```bash
jupyter notebook
```

ブラウザが自動で開き、Jupyter Notebookの画面が表示されます。

### 5. ノートブックを開く

**`autogluon_automl_demo.ipynb`** をクリックして開きます。

## 📝 ノートブックの実行方法

### 基本的な実行方法

1. セルを選択して、`Shift + Enter` で実行
2. または、上部メニューの「Cell」→「Run All」で全セルを一括実行

### 実行時の注意点

- **初回実行時**：データのダウンロードとモデルの訓練に時間がかかります（5〜10分程度）
- **メモリ使用量**：8GB以上のRAMを推奨
- **GPU**：不要（CPUで動作します）

## 🎓 ノートブックの構成

| セクション | 内容 | 実行時間（目安） |
|----------|------|--------------|
| 1-3 | ライブラリのインポートとデータ読み込み | 30秒 |
| 4 | データの探索的分析（EDA） | 1分 |
| 5 | **AutoML実行（たった2行！）** | **5分** |
| 6 | モデルのランキング表示 | 10秒 |
| 7 | 特徴量重要度の分析 | 30秒 |
| 8-9 | テストデータでの予測と評価 | 1分 |

## 💡 AutoGluonの主要な機能

### 1. AutoMLの実行（たった2行！）

```python
# これだけで10種類以上のモデルを自動訓練・比較！
predictor = TabularPredictor(
    label='Survived',
    eval_metric='accuracy'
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
leaderboard = predictor.leaderboard(test_data)
print(leaderboard)
```

### 3. 特徴量重要度

```python
# どの特徴量が重要か自動で分析
feature_importance = predictor.feature_importance(test_data)
print(feature_importance)
```

### 4. 予測

```python
# 新しいデータで予測
predictions = predictor.predict(new_data)
```
