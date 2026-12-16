import numpy as np
import pandas as pd

def backward_asof(decisions, features, tolerance="7D"):
    """各判断時刻に対して、過去7日(デフォルト値)以内の最新特徴量の時刻を結合する。"""
    return pd.merge_asof(
        decisions.sort_values("time"),
        features.sort_values("time"),
        on="time",
        direction="backward",
        tolerance=pd.Timedelta(tolerance),
    )

def observed_return(frame, lag):
    """
    lag前からの株価変化率を計算
    """
    dates = frame["time"].dt.date
    previous = frame.groupby(dates)["Close"].last().shift(lag)
    return frame.Close / dates.map(previous) - 1

def price_features(bars):
    """
    株価関連の特徴量
    """
    return pd.DataFrame({
        "time":     bars["close_time"],
        "ret24":    bars["Close"].pct_change(24, fill_method=None),
        "own5":     observed_return(bars, 5),
    })

def min_freq_features(min_freq):
    """
    低周波関連の特徴量
    """
    series = min_freq.set_index(pd.to_datetime(min_freq.date, utc=True))["min_frequency"]
    mean = series.rolling("24h", closed="left", min_periods=24).mean()
    current = series.to_numpy()

    return pd.DataFrame({
        "time": series.index + pd.Timedelta(hours=1),
        "min_relative24": (current / mean - 1),
    })

def trends_features(trends):
    """
    検索関心度関連の特徴量
    """
    series = pd.Series(
        pd.to_numeric(trends.iloc[:, 1]).to_numpy(),
        index=pd.to_datetime(trends.date, utc=True),
    )
    mean24  = series.rolling("24h", closed="left", min_periods=24).mean().replace(0, np.nan)
    return pd.DataFrame({
        "time": series.index + pd.Timedelta(hours=1),
        "trends_relative24": (series / mean24 - 1).to_numpy(),
    })