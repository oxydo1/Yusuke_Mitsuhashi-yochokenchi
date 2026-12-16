import numpy as np
import pandas as pd

from .config import TradeSettings
from .trade import entry_fee_rate

TRADE_COLUMNS = [
    "candidate_id", "ticker", "country", "side", "time", "entry_price", "entry_fx",
    "amount", "exit_time", "exit_reason", "realized_return",
]

def settle_positions(state, now):
    """終了時刻が現在以前の持ち株だけを現金へ戻す。未来の利益は使わない。"""
    for ticker, position in list(state["positions"].items()):
        if pd.isna(position["exit_time"]) or position["exit_time"] > now:
            continue

        #return_netは取引開始の手数料を控除済みの利益率だが，取引開始時点で
        #口座金の方でも既に控除されているので，決算の時点では利益率に控除した分("entry_fee_rate")を戻す
        state["cash"] += position["amount"] * (1 + position["return_net"] + position["entry_fee_rate"])
        del state["positions"][ticker]

def investment_limit(state, row, settings=TradeSettings()):
    desire_amount = settings.initial_capital * settings.share
    if row["ticker"] in state["positions"]:
        return None, "already_held"

    if  min(row["Open"], row["fx"]) <= 0:
        raise ValueError(f"株価・為替データの不正値: 株{row["Open"]}, 為替{row["fx"]}")

    if not np.isfinite([row["Open"], row["fx"]]).all() or min(row["Open"], row["fx"]) <= 0:
        print("株価・為替が存在しない範囲です")
        return None, "price_fx"

    # 出来高が小さい銘柄は自分の取引の影響で株価が大きく変動するため，シミュレーションに適さない．
    # 安全策として，出来高の1%以上の金額になる取引を見送っておく．
    # 修正：日本株の寄り付き（9時）の足では直前の足の出来高が0のことがあり，元はここで例外になっていた．
    # 出来高が分からない取引は流動性を確認できないので見送る．
    if not np.isfinite(row["prev_volume"]) or row["prev_volume"] <= 0:
        return None, "volume_data"

    liquidity = settings.prior_volume_share * row["prev_volume"] * row["Open"] * row["fx"]
    if liquidity < desire_amount:
        return None, "liquidity_limit"

    affordable = state["cash"] / (1 + entry_fee_rate(row["country"], settings.costs))
    if affordable < desire_amount:
        return None, "capital_limit"

    return min(desire_amount, liquidity, affordable), None

def simulate(signals, outcomes, end, settings=TradeSettings()):
    """各取引利益を元に口座資金から取引を実行する．"""

    state = {"cash": float(settings.initial_capital), "positions": {}}  #cashは手持ち現金，postionsは取引中の株
    trades, decisions = [], []

    for row in signals.sort_values(["time", "candidate_id"]).to_dict(orient = 'records'):
        #時間順，同時刻なら候補id順（keyword_table依存）にしてある．
        
        settle_positions(state, row["time"])
        desired_amount = row["desired_amount"]

        upper, reason = investment_limit(state, row, settings)
        decision = dict(
            candidate_id=row["candidate_id"], 
            time=row["time"], 
            ticker=row["ticker"],
            desired_amount=desired_amount, 
            cash_before=state["cash"],
        )

        if reason is not None:
            decisions.append(dict(decision, reason=reason, cash_after=state["cash"]))
            continue

        amount = min(desired_amount, upper)
        result = outcomes[(row["candidate_id"], row["side"])]
        fee = entry_fee_rate(row["country"], settings.costs)

        state["cash"] -= amount * (1 + fee)
        state["positions"][row["ticker"]] = dict(
            amount=amount,
            exit_time=result["exit_time"],
            return_net=result["return_net"], 
            entry_fee_rate=fee,
        )
        decisions.append(dict(
            decision, 
            reason="accepted", 
            amount=amount, 
            feasible_upper=upper,
            capped=amount < desired_amount, 
            cash_after=state["cash"],
        ))

        closed = pd.notna(result["exit_time"]) and result["exit_time"] <= end
        trades.append(dict(
            candidate_id=row["candidate_id"], 
            ticker=row["ticker"], 
            country=row["country"],
            side=row["side"], 
            time=row["time"], 
            entry_price=row["Open"], 
            entry_fx=row["fx"],
            amount=amount, 
            exit_time=result["exit_time"] if closed else pd.NaT,
            exit_reason=result["exit_reason"] if closed else "open_censored",
            realized_return=result["return_net"] if closed else np.nan,
        ))

    return pd.DataFrame(trades, columns=TRADE_COLUMNS), pd.DataFrame(decisions)
