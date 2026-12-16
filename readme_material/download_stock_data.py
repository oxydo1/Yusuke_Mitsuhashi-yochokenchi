"""
個別株の時間足を yfinance で取得し，data/stock/ の既存データに新しい期間を継ぎ足す．

形式は既存の data/stock/<file_name>.csv と同じ：
    Datetime（UTC，タイムゾーン表記なし，"%Y-%m-%d %H:%M:%S"）, Adj Close, Close, High, Low, Open, Volume

使い方（プロジェクト直下で．WSL など yfinance が使える環境）
    pip install yfinance
    python readme_material/download_stock_data.py            # 取得して data/stock_update/ に保存（既存データは変えない）
    python readme_material/download_stock_data.py --apply    # 確認後，data/stock/ に反映（元のファイルは data/stock_backup_日付/ に退避）
    python readme_material/download_stock_data.py --tickers AMD 7203.T   # 一部の銘柄だけ

安全のための仕組み
- 既存の行はそのまま残し，既存の最後の時刻より後の行だけを追加する（古いデータを失わない．
  yfinance の時間足は直近約2年分しか取れないため，上書きすると古い期間が消えてしまう）．
- 重なる期間で新旧の終値を比べ，差が大きい（株式分割などで過去の値が調整された）銘柄は追加せず，report に記録する．
- まだ確定していない現在の1時間足は追加しない．
- 結果は data/stock_update/report.csv に一覧で出す．
"""
import argparse
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "config" / "keyword_table.csv"
STOCK_DIR = ROOT / "data" / "stock"
UPDATE_DIR = ROOT / "data" / "stock_update"
COLUMNS = ["Adj Close", "Close", "High", "Low", "Open", "Volume"]
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
MAX_OVERLAP_DIFF = 0.01      # 重なる期間の終値の差がこれ（1%）を超えたら継ぎ足さない
WAIT_SECONDS = 0.5


def download(ticker):
    """yfinance で直近の時間足を取得し，UTC（タイムゾーン表記なし）にそろえて返す．"""
    import yfinance as yf
    frame = yf.Ticker(ticker).history(interval="1h", period="730d", auto_adjust=False, actions=False, prepost=False)
    if frame.empty:
        raise RuntimeError("データを取得できませんでした")
    index = frame.index
    if getattr(index, "tz", None) is None and not all(getattr(t, "tzinfo", None) is not None for t in index):
        raise RuntimeError("タイムゾーンのない時刻が返ってきました（UTCに変換できません）")
    frame.index = pd.DatetimeIndex(pd.to_datetime(index, utc=True)).tz_localize(None)      # どのタイムゾーンでもUTCにそろえる
    frame.index.name = "Datetime"
    frame = frame.loc[:, COLUMNS].sort_index()
    frame = frame.loc[~frame.index.duplicated(keep="last")]
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    return frame.loc[frame.index + pd.Timedelta(hours=1) <= pd.Timestamp(now)]     # 確定した足だけ


def read_existing(path):
    frame = pd.read_csv(path, float_precision="round_trip")      # 既存の値を1桁も変えずに読み書きするため
    frame["Datetime"] = pd.to_datetime(frame["Datetime"])
    return frame.set_index("Datetime").loc[:, COLUMNS].sort_index()


def merge(existing, new):
    """既存はそのまま．既存の最後より後の新しい行だけ足す．戻り値は (結果, 追加行数, 重なりの最大差)．"""
    overlap = existing.index.intersection(new.index)
    if len(overlap):
        a, b = existing.loc[overlap, "Close"], new.loc[overlap, "Close"]
        diff = float(((a - b).abs() / a.abs()).max())
    else:
        diff = float("nan")
    added = new.loc[new.index > existing.index.max()]
    return pd.concat([existing, added]), len(added), diff


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="data/stock/ に反映する（元のファイルは退避）")
    parser.add_argument("--tickers", nargs="*", help="一部の銘柄だけ取得する（ティッカーで指定）")
    args = parser.parse_args(argv)

    master = pd.read_csv(MASTER, dtype=str)
    if args.tickers:
        master = master.loc[master.ticker.isin(args.tickers)]
        if master.empty:
            sys.exit("指定したティッカーがキーワード表にありません")
    UPDATE_DIR.mkdir(parents=True, exist_ok=True)

    cache, report = {}, []
    for number, row in enumerate(master.itertuples(), 1):
        record = dict(keyword=row.keyword, file_name=row.file_name, ticker=row.ticker)
        try:
            if row.ticker not in cache:            # 同じティッカー（Alphabet と google など）は1回だけ取得
                cache[row.ticker] = download(row.ticker)
                time.sleep(WAIT_SECONDS)
            new = cache[row.ticker]
            path = STOCK_DIR / f"{row.file_name}.csv"
            if path.exists():
                existing = read_existing(path)
                merged, added, diff = merge(existing, new)
                record.update(old_last=existing.index.max(), overlap_max_diff=diff)
                if pd.notna(diff) and diff > MAX_OVERLAP_DIFF:
                    record.update(status="skipped_mismatch", added_rows=0, new_last=existing.index.max())
                    report.append(record)
                    print(f"【注意】{row.keyword}（{row.ticker}）：重なる期間の終値が最大{diff:.1%}違うため継ぎ足しません")
                    continue
                if pd.isna(diff):
                    record["note"] = "既存データと新データに重なる期間がありません（間が空いている可能性）"
            else:
                merged, added = new, len(new)
                record.update(old_last=pd.NaT, overlap_max_diff=float("nan"), note="新規ファイル")
            merged.reset_index().to_csv(UPDATE_DIR / f"{row.file_name}.csv", index=False, date_format=TIME_FORMAT)
            record.update(status="ok", added_rows=added, new_last=merged.index.max())
        except Exception as error:
            record.update(status="error", note=f"{type(error).__name__}: {error}")
            print(f"【エラー】{row.keyword}（{row.ticker}）：{error}")
        report.append(record)
        if number % 20 == 0 or number == len(master):
            print(f"【進捗】{number}/{len(master)}銘柄")

    report = pd.DataFrame(report)
    report.to_csv(UPDATE_DIR / "report.csv", index=False, encoding="utf-8-sig")
    print(report.status.value_counts().to_string())
    print(f"結果：{UPDATE_DIR}（一覧は report.csv）")

    if args.apply:
        ok = report.loc[report.status == "ok", "file_name"]
        if ok.empty:
            print("反映できる銘柄がありません")
            return
        backup = ROOT / "data" / f"stock_backup_{datetime.now():%Y%m%d_%H%M%S}"
        backup.mkdir(parents=True)
        for name in ok:
            original = STOCK_DIR / f"{name}.csv"
            if original.exists():
                shutil.copy2(original, backup / original.name)
            shutil.copy2(UPDATE_DIR / f"{name}.csv", original)
        print(f"data/stock/ に {len(ok)} 銘柄を反映しました（元のファイルは {backup}）")


if __name__ == "__main__":
    main()
