from dataclasses import replace

import numpy as np
import pandas as pd

from .config import ACTIONS, TradeSettings
from .trade import trade_outcome

def build_action_outcomes(candidates, bars_by_ticker, settings=TradeSettings(), progress=None):
    records = []

    for number, entry in enumerate(candidates.to_dict(orient = 'records'), 1):
        price_and_fx = [entry['Open'], entry['fx']]
        if not np.isfinite(price_and_fx).all() or min(price_and_fx) <= 0:
            print(f"取引見送り：{entry["keyword"]}で，Openあるいは為替に無効な値 {price_and_fx}，判定時刻 {entry["time"]}")
            continue

        for side, bps in ACTIONS:
            rules = replace(settings, profit_target=bps / 10000) #bps は株取引で 0.01% を表す

            #検知に対する取引判断のシミュレーション．その判断を採用した場合の利益率まで出す．
            result = trade_outcome(entry, bars_by_ticker[entry['ticker']], side, rules)
            exit_time = result['exit_time']
            days = (exit_time - entry['time']).total_seconds() / 86400 if pd.notna(exit_time) else np.nan

            records.append(dict(
                candidate_id    =entry['candidate_id'],
                side            =side,
                target_bps      =bps,
                profit_target   =bps / 10000,
                holding_days    =days,
                action_available_at=result['exit_time'],    #取引が終了した時刻から，教師として活用できる
                **result,
            ))

        if progress and number % 40 == 0:
            progress(f'取引結果：{number}/{len(candidates)}検知')

    return pd.DataFrame(records)

def selected_outcomes(predicted, action_outcomes):
    """
    予測に対応する取引の収益データを取得する．
    """
    lookup = {
        (row['candidate_id'], row['side'], row['target_bps']): row
        for row in action_outcomes.to_dict(orient = 'records')
    }

    selected = {}
    for row in predicted.itertuples(index=False):
        key = (row.candidate_id, row.side, row.target_bps)
        selected[(row.candidate_id, row.side)] = lookup[key]

    return selected