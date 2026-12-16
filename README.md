# 予兆検知を用いた株式売買システム（完成版）

低周波分析の予兆検知に類似企業（同業種）の情報を加えた **合成Zスコア** で予兆を検知し、
**TabPFN** で取引案（買い/売り × 利益確定率 5%/7.5%）を選んで売買するシステムです。
寺村さんのTabPFN株取引シミュレーション（ver.0.1.0）をもとにしています。

## このフォルダの設定

| 項目 | 値 | 場所 |
|---|---|---|
| 初期資金 | 4,800,000円 | `src/config.py` の `TradeSettings.initial_capital` |
| 1回の取引額 | 600,000円（初期資金の12.5%） | `src/config.py` の `TradeSettings.share` |
| 予兆検知 | 合成Zスコア（λ = 0.1）、検知 3.0 / 復帰 1.5 | `PeerSettings.lam`, `DetectorSettings` |
| 類似度 | industry一致 1、sectorのみ一致 0.5（業種ラベルはYahoo!ファイナンス） | `config/industry_labels.csv`, `src/similarity.py` |
| 利益確定率 | 5% / 7.5% | `TARGET_BPS = (500, 750)` |
| 取引期限 | 60日 | `TradeSettings.deadline_days` |
| 費用 | 手数料 片道0.1%（米国株は＋為替0.05%）、売りの貸株料 年3% | `Costs` |
| TabPFN | 例題は直近128件、n_estimators 4、random_state 42 | `ModelSettings` |
| 評価期間 | 検証 2026-04-01〜06-30、テスト 2026-07-01〜データ終端 | `VALIDATION_START`, `TEST_START` |

## インストール

WSL2（Ubuntu）で、このフォルダに移動して実行します（Python 3.12 以上）。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "torch==2.14.1+cpu" --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### TabPFNの重みのダウンロード

重みのファイル（約840MB）はGitHubの容量制限を超えるため、リポジトリには入っていません。
次のどちらかの方法でダウンロードし、`tabpfn_3_5/` の直下に置いてください。

- ブラウザから：<https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/tabpfn-v3.5-20260909.safetensors> を開き、ダウンロードボタンから保存する
- コマンドで（このフォルダで実行）：
  ```bash
  wget -O tabpfn_3_5/tabpfn-v3.5-20260909.safetensors \
    https://huggingface.co/Prior-Labs/tabpfn_3_5/resolve/main/tabpfn-v3.5-20260909.safetensors
  ```

置いたあと、`tabpfn_3_5/tabpfn-v3.5-20260909.safetensors` というファイル名になっていることを確認してください（名前が違うと predict で「TabPFN 3.5の重みがありません」と表示されます）。
HuggingFaceでログインや利用条件への同意を求められた場合は、ブラウザでHuggingFaceにログインし、同意してからダウンロードしてください。

## 実行方法

```bash
python -m src.run --stage prepare --run-name stage1_prepare
python -m src.run --stage predict --run-name stage2_predict --prepared-name stage1_prepare
python -m src.run --stage play    --run-name stage3_play    --prepared-name stage2_predict
```

- prepare：合成Zで検知し、特徴量と4つの取引案の損益を計算する
- predict：TabPFNで取引案を選ぶ（時間がかかる）
- play：口座資金で売買をシミュレーションし、`results.csv` に期間ごとの成績を出す
- 同名の出力を確認なしで上書きするときは `--yes` を付ける
- 類似度の確認：`python -m src.similarity`（出力は `output/similarity/`）

### 株価データ

- `data/stock/`：2026-12-03まで延長した株価（既定）
- `data/stock_backup_20261204_111110/`：延長前の株価。下の計算済み結果はこちらで計算した。
  同じ結果を再現するときは、実行前に次を設定する。
  ```bash
  export STOCK_DIR_NAME=stock_backup_20261204_111110
  ```
- 低周波系列（`data/min_frequency/<銘柄>/720FFT.csv`）と検索関心度は2026-10-15まで。

## 計算済みの結果

`output/` に、このフォルダの設定で計算した結果が入っています（`prepared` → `inference` → `reproduction`）。

| 期間 | リターン | 最大下落率 | 取引数 |
|---|---|---|---|
| 検証（2026年4〜6月） | +3.97% | −3.93% | 19 |
| テスト（2026年7月〜データ終端） | +2.07% | −3.82% | 18 |
| 通し | +10.42% | −3.93% | 37 |

予兆検知268件、取引候補212件。同時に持てる取引は8件まで（480万 ÷ 60万）なので、資金不足で見送る取引がある
（検証12件、テスト4件、通し16件）。資金不足の見送りは期間の区切り方で変わるため、通し期間の成績は検証とテストの合計にはならない。

## フォルダ構成

| 場所 | 内容 |
|---|---|
| `src/` | プログラム本体 |
| `config/keyword_table.csv` | 対象123キーワードと銘柄の対応表 |
| `config/industry_labels.csv` | 業種ラベル（Yahoo!ファイナンス） |
| `data/` | 株価・低周波系列・検索関心度・市場指数・為替 |
| `tabpfn_3_5/` | TabPFNの重み |
| `output/` | 計算済みの結果と類似度 |
| `readme_material/` | データ取得用スクリプト（業種ラベル・株価・市場データ）と、計測し直し用スクリプト |

