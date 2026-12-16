"""
Yahoo!ファイナンス（yfinance）の企業情報から業種ラベル(sector / industry)を取得し，
今の config/industry_labels.csv と比べる．米国株・日本株の全銘柄を同じ基準で取り直すためのもの．

使い方（プロジェクト直下で，仮想環境を有効にして実行）
--
1. 取得して比較だけする（今のラベルは変えない）
       python readme_material/download_industry_labels_yahoo.py
   出力
       config/industry_labels_yahoo.csv    : Yahooのラベル（industry_labels.csv と同じ列．そのまま差し替えられる形）
       output/industry_labels_compare.csv  : 今のラベルとYahooのラベルを並べた比較表（違う行に印）
2. 比較表を確認して問題なければ，Yahooのラベルに差し替える
       python readme_material/download_industry_labels_yahoo.py --apply
   今の industry_labels.csv は config/industry_labels_backup_<日時>.csv に退避してから差し替える．
   Yahooで取得できなかった銘柄は，今のラベルをそのまま残す（note に記録）．
   差し替えたら prepare からやり直す（類似度が変わるため）．

出力の列（industry_labels_yahoo.csv）
--
id, keyword, ticker, country : config/keyword_table.csv と同じ
company_name, sector, industry : Yahooの値（longName / sector / industry）
source : yahoo（取得できた） / missing（取得できなかった）
note   : 取得できなかった理由など
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT     = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.similarity import SAME_COMPANY      # 米国上場分と日本株で同じ会社の組（TM と 7203.T など）

MASTER   = ROOT / "config" / "keyword_table.csv"
CURRENT  = ROOT / "config" / "industry_labels.csv"
YAHOO    = ROOT / "config" / "industry_labels_yahoo.csv"
COMPARE  = ROOT / "output" / "industry_labels_compare.csv"
COLUMNS  = ["id", "keyword", "ticker", "country", "company_name", "sector", "industry", "source", "note"]


def fetch(ticker, retries=3, wait=2.0):
    """1銘柄の企業情報を取得する．戻り値は (会社名, sector, industry, エラー内容)．"""
    import yfinance as yf

    error = ""
    for attempt in range(retries):
        try:
            info = yf.Ticker(ticker).info or {}
            name = info.get("longName") or info.get("shortName") or ""
            sector = info.get("sector") or ""
            industry = info.get("industry") or ""
            if sector and industry:
                return name, sector, industry, ""
            error = "sector/industry が空"
        except Exception as exc:  # 通信エラーなど
            error = f"{type(exc).__name__}: {exc}"
        time.sleep(wait * (attempt + 1))
    return "", "", "", error


def download(master):
    tickers = list(dict.fromkeys(master["ticker"]))     # 同じティッカーは1回だけ取得
    results = {}
    for number, ticker in enumerate(tickers, 1):
        results[ticker] = fetch(ticker)
        status = "OK" if not results[ticker][3] else "取得失敗 " + results[ticker][3]
        print(f"[{number}/{len(tickers)}] {ticker}: {results[ticker][1]} / {results[ticker][2]} {status}")
        time.sleep(0.5)

    rows = []
    for row in master.itertuples():
        name, sector, industry, error = results[row.ticker]
        rows.append(dict(
            id=row.id, keyword=row.keyword, ticker=row.ticker, country=row.country,
            company_name=name, sector=sector, industry=industry,
            source="yahoo" if not error else "missing", note=error,
        ))
    return pd.DataFrame(rows, columns=COLUMNS)


def peer_pairs(table):
    """industry が同じ（w=1）・sector だけ同じ（w=0.5）組の数．目安として表示する．"""
    t = table.loc[table.sector.ne("") & table.industry.ne(""), ["ticker", "sector", "industry"]].drop_duplicates("ticker")
    same_industry = same_sector = 0
    rows = t.to_dict("records")
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if rows[i]["industry"] == rows[j]["industry"]:
                same_industry += 1
            elif rows[i]["sector"] == rows[j]["sector"]:
                same_sector += 1
    return same_industry, same_sector


def compare(current, yahoo):
    merged = current[["id", "keyword", "ticker", "country", "sector", "industry", "source"]].merge(
        yahoo[["id", "sector", "industry", "source"]], on="id", how="outer",
        suffixes=("_current", "_yahoo"), validate="one_to_one",
    )
    merged["sector_same"] = merged.sector_current == merged.sector_yahoo
    merged["industry_same"] = merged.industry_current == merged.industry_yahoo
    merged["changed"] = ~(merged.sector_same & merged.industry_same)
    return merged


def align_same_company(labels):
    """
    同一企業（同じティッカーの別キーワード，SAME_COMPANY の組）はラベルをそろえる必要がある．
    違っていれば，Yahooで取得できた最初の行（なければ最初の行）のラベルに合わせる．
    """
    group = {t: t for t in labels.ticker}
    for a, b in SAME_COMPANY:
        if a in group and b in group:
            group[b] = group[a]
    keys = labels.ticker.map(group)
    for key, members in labels.groupby(keys).groups.items():
        part = labels.loc[members]
        if part[["sector", "industry"]].drop_duplicates().shape[0] <= 1:
            continue
        base = part.loc[part.source.eq("yahoo")].head(1)
        base = base if len(base) else part.head(1)
        sector, industry = base.iloc[0]["sector"], base.iloc[0]["industry"]
        for index in members:
            if (labels.loc[index, "sector"], labels.loc[index, "industry"]) != (sector, industry):
                labels.loc[index, "note"] = (labels.loc[index, "note"] + " / " if labels.loc[index, "note"] else "") + \
                    f"同一企業({base.iloc[0]['ticker']})に合わせた"
                labels.loc[index, ["sector", "industry"]] = [sector, industry]
                print(f"  同一企業のラベルをそろえました：{labels.loc[index, 'keyword']} → {sector} / {industry}")


def apply(yahoo, current):
    """Yahooのラベルに差し替える．取得できなかった行は今のラベルを残す．"""
    labels = yahoo.copy()
    old = current.set_index("id")
    for index, row in labels.loc[labels.source.eq("missing")].iterrows():
        keep = old.loc[row["id"]]
        labels.loc[index, ["company_name", "sector", "industry", "source"]] = [
            keep["company_name"], keep["sector"], keep["industry"], keep["source"]]
        labels.loc[index, "note"] = "Yahooで取得できず今のラベルを維持: " + str(row["note"])
    align_same_company(labels)
    empty = labels.sector.eq("") | labels.industry.eq("")
    if empty.any():
        raise SystemExit(f"sector/industry が空の銘柄があります: {labels.loc[empty, 'keyword'].tolist()}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = CURRENT.with_name(f"industry_labels_backup_{stamp}.csv")
    backup.write_bytes(CURRENT.read_bytes())
    labels.to_csv(CURRENT, index=False, encoding="utf-8-sig")
    print(f"差し替えました：{CURRENT}（元のファイルは {backup.name}）")
    print("類似度が変わるので，prepare からやり直してください．")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="取得済みのYahooラベルで industry_labels.csv を差し替える")
    parser.add_argument("--refetch", action="store_true", help="--apply のときも取得し直す")
    args = parser.parse_args(argv)

    master = pd.read_csv(MASTER, dtype=str)
    current = pd.read_csv(CURRENT, dtype=str, encoding="utf-8-sig").fillna("")

    if args.apply and YAHOO.exists() and not args.refetch:
        yahoo = pd.read_csv(YAHOO, dtype=str, encoding="utf-8-sig").fillna("")
        print(f"取得済みのファイルを使います：{YAHOO}")
    else:
        yahoo = download(master)
        yahoo.to_csv(YAHOO, index=False, encoding="utf-8-sig")
        print(f"\n保存しました：{YAHOO}")

    table = compare(current, yahoo)
    COMPARE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(COMPARE, index=False, encoding="utf-8-sig")

    missing = int(yahoo.source.eq("missing").sum())
    print(f"比較表：{COMPARE}")
    print(f"  取得できなかった銘柄：{missing}件")
    print(f"  sector が違う：{int((~table.sector_same).sum())}件，industry が違う：{int((~table.industry_same).sum())}件")
    for name, frame in (("今のラベル", current), ("Yahooのラベル", yahoo)):
        same_industry, same_sector = peer_pairs(frame)
        print(f"  {name}：industryが同じ組 {same_industry}，sectorだけ同じ組 {same_sector}")

    if args.apply:
        apply(yahoo, current)
    else:
        print("\n比較表を確認して問題なければ --apply を付けて実行すると差し替えます．")


if __name__ == "__main__":
    sys.exit(main())
