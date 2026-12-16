"""
FMP(Financial Modeling Prep)の企業プロフィールから業種ラベル(sector / industry)を取得し，
config/industry_labels.csv に保存する．

使い方（プロジェクト直下で実行）
--
1. FMPのAPIキーを用意する．次のいずれかで読み込む（上ほど優先）．
   - 環境変数 FMP_API_KEY
   - プロジェクト直下の .env に `FMP_API_KEY=xxxx`
   - プロジェクト直下の APIkey ファイルにキーだけを書く
   （.env と APIkey はgitに含めない）
2. python readme_material/download_industry_labels.py

出力の列
--
id, keyword, ticker, country : config/keyword_table.csv と同じ（idで結合できる）
company_name, sector, industry : FMPの企業プロフィールの値
source : fmp（FMPから取得） / manual（手入力・確認済み） / manual_draft（下書き・要確認） / missing（未取得）
note   : 取得できなかった理由など

FMPで取得できなかった企業（日本株が多い想定）は sector, industry を手で埋め，
source を manual に書き換えてください．manual の行は再実行しても上書きされません．
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT        = Path(__file__).resolve().parents[1]
MASTER      = ROOT / "config" / "keyword_table.csv"
OUTPUT      = ROOT / "config" / "industry_labels.csv"

ENDPOINTS = [
    "https://financialmodelingprep.com/stable/profile?symbol={ticker}",     # 現行API
    "https://financialmodelingprep.com/api/v3/profile/{ticker}",            # 旧API（予備）
]
COLUMNS = ["id", "keyword", "ticker", "country", "company_name", "sector", "industry", "source", "note"]
WAIT_SECONDS = 0.3      # 連続アクセスを避ける間隔
TIMEOUT = 20


def api_key():
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    key = os.environ.get("FMP_API_KEY", "").strip()
    key_file = ROOT / "APIkey"      # キーだけを書いたファイル（プロジェクト直下）
    if not key and key_file.exists():
        key = key_file.read_text(encoding="utf-8-sig").strip()
    if not key:
        sys.exit("APIキーが見つかりません（APIkeyファイル・.env・環境変数 FMP_API_KEY のいずれかに設定）．")
    return key


def fetch_profile(ticker, key):
    """FMPから1銘柄のプロフィールを取得する．取得できなければ(None, 理由)を返す．"""
    reasons = []
    for template in ENDPOINTS:
        url = template.format(ticker=ticker)
        for attempt in range(3):
            try:
                response = requests.get(url, params={"apikey": key}, timeout=TIMEOUT)
            except requests.RequestException as error:
                reasons.append(f"通信エラー: {type(error).__name__}")
                break
            if response.status_code == 429:         # 回数制限なら少し待って再試行
                time.sleep(5 * (attempt + 1))
                continue
            break
        else:
            reasons.append("HTTP 429（回数制限）")
            continue

        if response.status_code != 200:
            reasons.append(f"HTTP {response.status_code}: {response.text[:80].strip()}")
            continue
        try:
            body = response.json()
        except ValueError:
            reasons.append("JSONでない応答")
            continue
        if isinstance(body, dict):
            reasons.append(str(body.get("Error Message") or body)[:80])
            continue
        if not body:
            reasons.append("該当なし（空の応答）")
            continue

        profile = body[0]
        if not (profile.get("sector") or profile.get("industry")):
            reasons.append("sector/industryが空")
            continue
        return profile, ""
    return None, " / ".join(reasons)


def load_manual_rows():
    """既存ファイルの手入力(manual)・下書き(manual_draft)行を保持する．"""
    if not OUTPUT.exists():
        return {}
    previous = pd.read_csv(OUTPUT, dtype=str).fillna("")
    manual = previous.loc[previous["source"].isin(["manual", "manual_draft"])]
    return {row["id"]: row for _, row in manual.iterrows()}


def main():
    key = api_key()
    master = pd.read_csv(MASTER, dtype=str)
    manual = load_manual_rows()

    cache = {}      # 同じティッカーは1回だけ問い合わせる
    records = []
    for number, row in enumerate(master.itertuples(), 1):
        base = dict(id=row.id, keyword=row.keyword, ticker=row.ticker, country=row.country)

        if row.id in manual:
            kept = manual[row.id]
            records.append({**base, **{c: kept[c] for c in ["company_name", "sector", "industry", "note", "source"]}})
            continue

        if row.ticker not in cache:
            cache[row.ticker] = fetch_profile(row.ticker, key)
            time.sleep(WAIT_SECONDS)
        profile, reason = cache[row.ticker]

        if profile is None:
            records.append({**base, "company_name": "", "sector": "", "industry": "",
                            "source": "missing", "note": reason})
        else:
            records.append({**base,
                            "company_name": profile.get("companyName", ""),
                            "sector": profile.get("sector", ""),
                            "industry": profile.get("industry", ""),
                            "source": "fmp", "note": ""})

        if number % 20 == 0 or number == len(master):
            print(f"【進捗】{number}/{len(master)}社")

    result = pd.DataFrame(records, columns=COLUMNS)
    result.to_csv(OUTPUT, index=False, encoding="utf-8-sig")    # Excelで開いても文字化けしないようBOM付き

    counts = result["source"].value_counts()
    print(f"保存しました：{OUTPUT}")
    print(f"FMP取得 {counts.get('fmp', 0)}社 / 手入力 {counts.get('manual', 0)}社 / 未取得 {counts.get('missing', 0)}社")
    missing = result.loc[result["source"] == "missing", ["keyword", "ticker", "note"]]
    if not missing.empty:
        print("\n未取得の企業（手入力してください）:")
        print(missing.to_string(index=False))


if __name__ == "__main__":
    main()
