import numpy as np
import pandas as pd

from .config import Costs, TradeSettings

def entry_fee_rate(country, costs=Costs()):
    """取引手数料の利率，米国株は割増"""
    return costs.fee_oneway + (costs.fx_oneway if country == "US" else 0.0)

def gross_return(side, entry_price, entry_fx, price, fx):
    """買い(side=1)と売り(side=-1)の場合の為替を考慮した利益率，手数料控除前"""
    price, fx = np.asarray(price), np.asarray(fx)
    if side == 1:
        return price * fx / (entry_price * entry_fx) - 1

    if side == -1:
        return (1 - price / entry_price) * fx / entry_fx

    raise ValueError("side はロング1、ショート-1で指定します")

def net_return(side, entry_price, entry_fx, price, fx, days, country, costs=Costs()):
    """
    取引開始時・終了時の手数料と，空売りの場合には借株料を日割りで控除する
    net_return = gross_return - cost - (資金変化率)*c - borrow_rate * days/365
    """
    ratio   = np.asarray(price) * np.asarray(fx) / (entry_price * entry_fx)
    gross   = gross_return(side, entry_price, entry_fx, price, fx)
    fee     = entry_fee_rate(country, costs)
    borrow = costs.borrow_rate * np.asarray(days) / 365 if side == -1 else 0.0

    return gross - fee - ratio * fee - borrow

def trade_outcome(entry, bars, side, settings=TradeSettings()):
    """
    ある判断に対応する利益率を算出する．
    将来の価格は教師・シミュレーションの結果算出に使用する。
    """
    start = entry["time"]
    deadline = start + pd.Timedelta(days=settings.deadline_days)

    valid = np.isfinite(bars.Close) & np.isfinite(bars.fx_close)
    valid &= (bars.Close > 0) & (bars.fx_close > 0)
    if bars.loc[~valid, 'time'].max() > pd.Timestamp("2025-01-01").tz_localize("UTC"):
        #時次データが取得できる最新分2年弱は有効なはず
        print(f"無効なデータの最終時刻が2025年以降です")
    history = bars.loc[valid]

    closes = history.loc[(history.close_time > start) & (history.close_time <= deadline)]

    #choicesは取引終了の可能性を保持する．最後に取引終了が一番早い選択を採用する
    choices = []

    assert len(history)
    assert len(closes)

    # 元データが取引期限まで存在する場合は，期限以前の最後のCloseを期限決済とする．
    # 元データ末尾が不足しているなら強制決済はしない．
    if history.close_time.max() >= deadline:
        choices.append((closes.iloc[-1], "calendar_deadline", pd.NaT))

    subsequent = closes.loc[        #利益確定はOpenで判定する
        (closes.time > start)
        & np.isfinite(closes.Open)
        & np.isfinite(closes.fx_open)
        & (closes.Open > 0)
        & (closes.fx_open > 0)
    ]
    open_returns = gross_return(    #各時点の利益率を算出（日本なら為替は1が設定済）
        side, entry["Open"], entry["fx"],
        subsequent.Open.to_numpy(), subsequent.fx_open.to_numpy(),
    )

    #目標利益率の超過を判定
    hits = subsequent.loc[open_returns > settings.profit_target + 1e-12]
    if len(hits):
        choices.append((hits.iloc[0], "profit_target", hits.time.iloc[0]))

    if not choices:
        """
        データ末尾までに期限が存在せず，かつ利益確定率も超えない場合
        """
        return dict(
            exit_time=pd.NaT, exit_reason="open_censored", trigger_time=pd.NaT,
            return_gross=np.nan, return_net=np.nan,
        )

    #Openで判定した同時間帯のCloseで，一番近いものを選択．
    #同じCloseなら利益確定の理由を優先する。
    chosen, reason, trigger = min(
        choices, key=lambda item: (item[0].close_time, item[1] != "profit_target"),
    )
    end = chosen.close_time
    days = (end - start).total_seconds() / 86400

    gross = gross_return(side, entry["Open"], entry["fx"], chosen.Close, chosen.fx_close)
    net = net_return(
        side, entry["Open"], entry["fx"], chosen.Close, chosen.fx_close,
        days, entry["country"], settings.costs,
    )

    return dict(
        exit_time=end, exit_reason=reason, trigger_time=trigger,
        exit_price=float(chosen.Close), exit_fx=float(chosen.fx_close),
        return_gross=float(gross), return_net=float(net),
    )
