"""
類似企業（同業種）の情報を売買の仕組みに取り入れる処理．

- 合成Zスコア（スライド⑤）
    z~_i(t) = ( z_i(t) + λ Σ_j w'_ij z_j(t) ) / ( 1 + λ Σ_j w'_ij )
    Σ は時刻 t に z_j が計算できている類似企業だけで取る．
    z_i, z_j は各社の検知器（平均μ・分散σ²は企業ごとに更新）で計算した値．

w'_ij は similarity.peer_weights（同一企業は除外済み・重複キーワードは重みを分け合う）．
どの値も時刻 t（= 検知の利用可能時刻 available_at）以前のデータだけで計算する．
"""
import numpy as np
import pandas as pd

from .config import DetectorSettings, PEER


def z_table(z_by_asset):
    """全社のZを時刻でそろえた表（行: 時刻, 列: file_name）．データがない時刻は NaN．"""
    table = pd.DataFrame(z_by_asset)
    if not table.index.is_monotonic_increasing or table.index.duplicated().any():
        raise ValueError("Zスコアの時刻が不正です")
    return table


def weighted_peer_mean(values, weights):
    """
    values : (時刻 × 企業) の値, weights : 企業ごとの w'_ij（1次元）
    NaN の企業は分子・分母の両方から除く．戻り値は (平均, 有効な重みの合計)．
    """
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    w = np.where(valid, np.asarray(weights, dtype=float)[None, :], 0.0)
    total = w.sum(axis=1)
    numerator = np.where(valid, values, 0.0) * w
    mean = np.divide(numerator.sum(axis=1), total, out=np.full(len(total), np.nan), where=total > 0)
    return mean, total


def composite_z(asset, ztable, weights, lam=PEER.lam):
    """会社 asset の合成Zスコア系列と，類似企業Zの平均（peer_z）・有効重み合計を返す．"""
    row = weights.loc[asset]
    peers = row.index[row > 0]
    own = ztable[asset]
    peer_mean, total = weighted_peer_mean(ztable[peers].to_numpy(), row[peers].to_numpy())

    peer_part = np.where(total > 0, peer_mean, 0.0)         # 類似企業がいない時刻は自社のみ
    composite = (own.to_numpy() + lam * total * peer_part) / (1 + lam * total)
    return pd.DataFrame({
        "z_own": own.to_numpy(),
        "z_composite": composite,                            # 自社のZが NaN なら NaN
        "peer_z": peer_mean,
        "peer_z_weight": total,
    }, index=ztable.index)


def threshold_events(scores, settings=DetectorSettings()):
    """
    合成Zに対する2状態の判定（detect と同じ規則）：
    検知していない状態で threshold を超えたら検知し，recovery を下回るまで次の検知をしない．
    """
    events = np.zeros(len(scores), dtype=bool)
    frozen = False
    for index, value in enumerate(np.asarray(scores, dtype=float)):
        if not np.isfinite(value):
            continue
        if frozen and value < settings.recovery:
            frozen = False
        elif not frozen and value > settings.threshold:
            frozen = True
            events[index] = True
    return events


def composite_detection_events(asset, ticker, ztable, weights, settings=DetectorSettings()):
    """合成Zで検知した時刻（detection_events と同じ列構成＋合成の内訳）．"""
    parts = composite_z(asset, ztable, weights)
    hit = threshold_events(parts["z_composite"].to_numpy(), settings)
    events = parts.loc[hit].copy()
    events.index.name = "available_at"
    events = events.reset_index()
    events["z"] = events["z_composite"]
    events["asset"] = asset
    events["ticker"] = ticker
    return events
