import numpy as np
import pandas as pd
from .config import TradeSettings
from .trade import net_return

def price_history(bars):
    opens   = bars[["time", "Open", "fx_open"]].rename(columns={"Open": "price", "fx_open": "fx"})
    closes  = bars[["close_time", "Close", "fx_close"]].rename(columns={"close_time": "time", "Close": "price", "fx_close": "fx"})

    # 同時刻のCloseと次のOpenがあれば、Openを採用して，株価時系列を作成
    history = pd.concat([opens.assign(kind=1), closes.assign(kind=0)])
    history = history.sort_values(["time", "kind"]).drop_duplicates("time", keep="last")

    return history.loc[np.isfinite(history.price) & np.isfinite(history.fx)]

def evaluate_account(trades, bars_by_ticker, start, end, settings=TradeSettings()):
    """シミュレーション結果から資金・資産などの評価データを組み立てる．"""

    initial = settings.initial_capital
    histories = { ticker: price_history(bars_by_ticker[ticker]).set_index("time") for ticker in trades.ticker.unique()}

    times = pd.DatetimeIndex([start, end])
    for history in histories.values():
        times = times.union(history.index[(history.index >= start) & (history.index <= end)])

    if len(trades):
        #取引開始時間
        times = times.union(pd.DatetimeIndex(trades.time.unique()))

        exits = trades.exit_time.dropna()
        if len(exits):
            #取引終了時間
            times = times.union(pd.DatetimeIndex(exits.unique()))

    times = times.unique().sort_values()

    equity = np.full(len(times), initial)       #総資産額
    committed = np.zeros(len(times))            #投資元本
    holding_count = np.zeros(len(times))        #保有株数
    records = []

    for row in trades.to_dict(orient = "records"):
        closed = pd.notna(row["exit_time"])
        stop = row["exit_time"] if closed else end

        # 決済済みは決済時刻を含まず，未決済は評価期間末まで含める
        if closed:
            hold = (row["time"] <= times) & (times < stop)
        else:
            hold = (row["time"] <= times) & (times <= end)
        hold_times = times[hold]

        history = histories[row["ticker"]]
        quotes = history.reindex(history.index.union(hold_times)).sort_index().ffill().reindex(hold_times)
        days = (hold_times - row["time"]).total_seconds() / 86400

        returns = net_return(   #各時刻での利益率を一気に計算
            row["side"], row["entry_price"], row["entry_fx"],
            quotes.price.to_numpy(), quotes.fx.to_numpy(), days, row["country"], settings.costs,
        )

        equity[hold] += row["amount"] * returns     #各時点で買い戻したとして，取引終了直前までの資産を計算
        committed[hold] += row["amount"]            #各時点での元本の合計
        holding_count[hold] += 1
        if closed:
            equity[times >= stop] += row["amount"] * row["realized_return"] #取引終了以後は利益が残る

        if closed:
            final = row["realized_return"]
        else: 
            #取引がデータ範囲内で終了しなければ，取引最後の時刻で強制決済
            #（修正：元は値を final に代入しておらず，直前の取引の利益率が使われていた）
            final = float(returns[-1]) if len(returns) else np.nan

        records.append(dict(
            **row, 
            return_net=final, 
            pnl=row["amount"] * final,
            days_held=(stop - row["time"]).total_seconds() / 86400,
            mae=float(np.nanmin(returns)) if len(returns) else np.nan,
        ))

    records = pd.DataFrame(records, columns=list(trades.columns) + ["return_net", "pnl", "days_held", "mae"])
    account_history = pd.DataFrame({
        "time": times, "equity": equity, "committed": committed, "positions": holding_count.astype(int),
    })
    closed_trades = records.loc[records.exit_time.notna()]
    summary = dict(
        return_total    =float(equity[-1] / initial - 1),
        max_drawdown    =float((account_history.equity / account_history.equity.cummax().clip(lower=initial) - 1).min()),
        entries         =len(records),
        closed          =len(closed_trades),
        still_hold      =int(records.exit_time.isna().sum()),
        forced_close_net=float(records.loc[records.exit_time.isna(), "pnl"].sum()),
        mean_amount     =float(records.amount.mean()) if len(records) else 0.0,
        minimum_amount  =float(records.amount.min()) if len(records) else 0.0,
        maximum_amount  =float(records.amount.max()) if len(records) else 0.0
    )

    return records, account_history, summary