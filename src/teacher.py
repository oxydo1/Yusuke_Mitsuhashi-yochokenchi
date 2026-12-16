import numpy as np
import pandas as pd

from .config import ACTIONS, MARKET_FEATURES

def build_teachers(candidates, action_table):
    """教師利用用に利用可能時刻，利用可能状態を追記する"""
    missing = [name for name in MARKET_FEATURES if name not in candidates]
    if missing:
        raise ValueError(f'features.csv に {missing} がありません．prepare からやり直してください')
    records     = []
    statuses    = []
    market      = candidates.set_index('candidate_id')

    #candidate_idが検知単位，これに対して候補の取引判断とその結果がある．
    for candidate_id, group in action_table.groupby('candidate_id', sort=False):
        assert len(group) == len(ACTIONS)

        days    = group.holding_days
        utility = group.return_net      #目的変数：手数料等を引いた実際の利益率

        #その検知に対する取引候補が，すべてデータ存在期間内に終了しているか
        complete = (
            group["action_available_at"].notna().all()
            and np.isfinite(utility).all()
            and (days > 0).all()
        )
        statuses.append(dict(
            candidate_id    =candidate_id,
            complete_actions=int((np.isfinite(utility) & (days > 0)).sum()),
            status          ='complete_group' if complete else 'pending_group',
        ))
        if not complete:
            continue

        #取引が終了している例だけで教師データを作る．テスト期間含め，全期間分作成しておく．
        event = market.loc[candidate_id]                                #検知に対する市場特徴量
        ready = group["action_available_at"].max()                      #その取引候補のシミュレーションがすべて終了した時間
        for row, target in zip(group.to_dict('records'), utility):
            records.append(dict(
                candidate_id        =candidate_id,
                available_at        =event["available_at"],
                time                =event["time"],
                label_available_at  =ready,
                side                =row['side'],
                target_bps          =row['target_bps'],
                profit_target       =row['profit_target'],
                target              =float(target),
                return_net          =row['return_net'],
                holding_days        =row['holding_days'],
                **{name: event[name] for name in MARKET_FEATURES},
            ))

    teachers = pd.DataFrame(records)

    return teachers, pd.DataFrame(statuses)
