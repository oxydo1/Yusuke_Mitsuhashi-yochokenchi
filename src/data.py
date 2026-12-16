import numpy as np
import pandas as pd

from .config import DetectorSettings, MASTER, FX_DIR, STOCK_DIR, MIN_FREQ_DIR, INTEREST_DIR, MARKET_DIR
from .detection import detect
from .peers import composite_detection_events, z_table
from .similarity import load_peer_weights
from .features import backward_asof, min_freq_features, observed_return, price_features, trends_features

def stock_bar(asset, country, fx):
    """
    個別株，海外なら為替を考慮して変換しておく
    """
    bar                 = pd.read_csv(STOCK_DIR / f"{asset}.csv")
    bar["time"]         = pd.to_datetime(bar.Datetime, utc=True)
    bar["close_time"]   = bar["time"] + pd.Timedelta(hours=1)  #実際に使えるのはラベルの時刻を過ぎてから
    bar["prev_volume"]  = bar["Volume"].shift(1)
    bar["fx_open"]      = 1.0
    bar["fx_close"]     = 1.0

    if country == "US":
        #米国株なら為替のカラムを記入
        rate            = fx[["time", "value"]].rename(columns={"value": "fx"})
        bar["fx_open"]  = backward_asof(bar[["time"]], rate)["fx"].to_numpy()
        close_times     = bar[["close_time"]].rename(columns={"close_time": "time"})
        bar["fx_close"] = backward_asof(close_times, rate)["fx"].to_numpy()

    return bar

def daily_series(ticker):
    """
    為替(日次データ)
    """
    path = FX_DIR / f"{ticker}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{ticker}のデータが不足しています．")

    frame = pd.read_csv(path)
    return pd.DataFrame({
        "time"  : pd.to_datetime(frame.iloc[:, 0], utc=True) + pd.Timedelta(days=1),#実際に使えるのはラベルの時刻を過ぎてから
        "value" : pd.to_numeric(frame.Close),
    })

def hourly_index(country):
    """
    市場指数
    """
    name = "Nikkei" if country == "JP" else "sp500"
    frame = pd.read_csv( MARKET_DIR / f"{name}/{name}_JP_1h_max.csv")
    
    frame["time"] = pd.to_datetime(frame["Datetime"], utc=True)

    if frame.time.duplicated().any() or not frame.time.is_monotonic_increasing:
        raise ValueError(f"市場指数の時刻順序が不正です: {name}")

    return pd.DataFrame({
        "time": frame.time + pd.Timedelta(hours=1), #実際に使えるのはラベルの時刻を過ぎてから
        "market5": observed_return(frame, 5),
    })

def map_entries(keyword, detection_features, bars):
    """
    各検知を検知時刻それより後の，最初の株価（Open）と対応づける．予約取引を想定．
    """
    entry_prices = bars[["time", "Open", "fx_open", "prev_volume"]].rename(columns={"fx_open": "fx"})
    mapped = pd.merge_asof(
        detection_features.sort_values("available_at"), entry_prices,
        left_on="available_at", right_on="time", direction="forward",
        allow_exact_matches=False, tolerance=pd.Timedelta(days=7),
    )

    unmatched = mapped["time"].isna()
    if unmatched.any():
        print(f"取引見送り：{keyword}の検知で7日以内に取引開始できなかった件数:{unmatched.sum()}件")

    duplicates = mapped.loc[mapped.duplicated("time", keep=False), "time"].dropna().unique()
    if len(duplicates) > 0:
        print(f"{keyword}の検知で取引開始時刻が重複しました（重複時刻: {duplicates}）．1件の検知として処理します．")
    mapped = mapped.dropna(subset=["time"]).drop_duplicates("time")

    return mapped

def load_dataset(settings=DetectorSettings()):
    master = pd.read_csv(MASTER)

    fx = daily_series('JPY=X')
    indices = {country: hourly_index(country) for country in ("JP", "US")}

    # ===== 1段階目：全社のデータとZスコアを先に用意する（類似企業の情報を使うため） =====
    weights = load_peer_weights()
    if set(weights.index) != set(master.file_name) or len(weights) != len(master):
        raise ValueError("類似度の企業とキーワード表の企業が一致しません")

    bars_by_ticker, inputs, z_by_asset = {}, {}, {}
    for number, row in enumerate(master.itertuples(), 1):
        bars = stock_bar(row.file_name, row.country, fx)
        bars_by_ticker.setdefault(row.ticker, bars)

        min_freq    = pd.read_csv( MIN_FREQ_DIR / f"{row.file_name}/{settings.fft}FFT.csv")
        trends      = pd.read_csv( INTEREST_DIR / f"{row.file_name}.csv")
        states      = detect(min_freq["min_frequency"], settings)      # 予兆検知（企業ごとのμ・σ）

        inputs[row.file_name] = (bars, min_freq, trends, states)
        z_by_asset[row.file_name] = pd.Series(
            states["z"].to_numpy(),
            index=pd.to_datetime(min_freq["date"], utc=True) + pd.Timedelta(hours=1),
        )

        if number % 20 == 0 or number == len(master):
            print(f"【進捗】入力・Zスコア: {number}/{len(master)}系列")

    ztable = z_table(z_by_asset)

    # ===== 2段階目：検知・特徴量 =====
    candidate_parts, event_parts = [], []

    for number, row in enumerate(master.itertuples(), 1):
        bars, min_freq, trends, states = inputs[row.file_name]
        market      = indices[row.country]

        events  = composite_detection_events(row.file_name, row.ticker, ztable, weights, settings)  #合成Zスコアで検知

        event_parts.append(events)

        features = events[["available_at"]].rename(columns={"available_at": "time"})    #backward_asofの定義に合わせるため
        features = backward_asof(features, price_features(bars), "4D")                  #土日祝を考慮して，4日前のデータまで許容
        features = backward_asof(features, min_freq_features(min_freq), "0h")           #毎時間分のデータが存在するはず
        features = backward_asof(features, trends_features(trends), "0h")               #毎時間分のデータが存在するはず
        features = backward_asof(features, market, "7D")                                #市場は参考程度に7日差を許容しておく

        #市場区分
        features["us"]          = int(row.country == "US")

        #検知時の合成Zスコア（参考）
        features = features.merge(
            events[["available_at", "z"]].rename(columns={"available_at": "time", "z": "z_detect"}),
            on="time", how="left", validate="one_to_one",
        )

        features = features.rename(columns={"time": "available_at"})                    #backward_asofの定義から戻す

        candidates              = map_entries(row.keyword, features, bars)   #その取引開始判断に対応する株価時刻．7日後まで待つ．
        candidates["keyword"]   = row.keyword
        candidates["asset"]     = row.file_name
        candidates["ticker"]    = row.ticker
        candidates["country"]   = row.country
        candidate_parts.append(candidates)

        if number % 20 == 0 or number == len(master):
            print(f"【進捗】検知・特徴量: {number}/{len(master)}系列")

    data = pd.concat(candidate_parts, ignore_index=True).sort_values(["time", "asset"]).reset_index(drop=True)
    data["candidate_id"] = np.arange(len(data))
    all_events = pd.concat(event_parts, ignore_index=True)

    return data, bars_by_ticker, all_events
