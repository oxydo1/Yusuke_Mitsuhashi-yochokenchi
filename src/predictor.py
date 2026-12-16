import time
import numpy as np
import pandas as pd

from .config import FEATURES, ACTIONS, ModelSettings

def expand_actions(signals):
    """検知から予測対象を組み上げる"""
    query = signals.loc[signals.index.repeat(len(ACTIONS))].copy()
    query['side'] = np.tile([side for side, _ in ACTIONS], len(signals))
    query['target_bps'] = np.tile([bps for _, bps in ACTIONS], len(signals))
    query['profit_target'] = query.target_bps / 10000
    return query.reset_index(drop=True)

def choose_actions(signals, values, now):
    """最大予測値の取引を選択する"""
    choices = []
    for index, row in enumerate(signals.to_dict(orient = 'records')):
        begin = index * len(ACTIONS)
        alternatives = values[begin:begin + len(ACTIONS)]
        best = int(np.argmax(alternatives))
        side, bps = ACTIONS[best]
        choices.append(dict(
            **row,
            side=side,
            target_bps=bps,
            profit_target=bps / 10000,
            predicted_utility=float(alternatives[best]),
            decision_time=now
        ))
    return choices


def select_context(teachers, cutoff, capacity=128):
    """
    指定されたカットオフ時刻より前に正解ラベルが確定した教師データから，
    判断時刻が新しい順に最大128検知分を抽出．
    """
    if teachers.empty:
        return teachers.copy()

    eligible = teachers.loc[teachers.label_available_at < cutoff]
    events = eligible[['candidate_id', 'available_at']].drop_duplicates('candidate_id')
    latest_ids = events.sort_values(['available_at', 'candidate_id']).tail(capacity).candidate_id

    selected = eligible.loc[eligible.candidate_id.isin(latest_ids)]
    selected = selected.sort_values(
        ['available_at', 'candidate_id', 'target_bps', 'side'],
        ascending=[True, True, True, False],
    )

    if len(latest_ids) < capacity:
        print(f"教師データ容量に余裕があります（{len(latest_ids)}/{capacity}）")

    return selected.reset_index(drop=True)

def predict_policy(signals, teachers, factory, settings=ModelSettings()):
    """各検知時点で取引判断ごとの利益率を予測"""

    ordered = signals.sort_values(['available_at', 'candidate_id'])
    model = factory()
    fitted_context = pd.DataFrame()

    predictions, predict_histories = [], []

    for now, simultaneous in ordered.groupby('available_at', sort=True):
        context = select_context(teachers, now, settings.context_events)#文脈の更新

        if context.empty:
            raise ValueError(f'{now}：確定した教師がありません')
        if not context.label_available_at.lt(now).all():
            raise ValueError('未来・同時刻の教師を参照しています')
        if set(context.candidate_id) & set(simultaneous.candidate_id):
            raise ValueError('予測対象自身を教師にしています')

        query = expand_actions(simultaneous)

        fit_seconds = 0.0
        if not context.equals(fitted_context):
            #コンテクストが異なる場合だけ更新する，同じ場合にはTabPFNのキャッシュを用いる

            print(f'文脈設定：{now}、{len(context)}行')
            started = time.monotonic()
            model.fit(context[FEATURES], context["target"].to_numpy())          #背景情報に特徴量と目的変数を渡す．
            fit_seconds = time.monotonic() - started
            fitted_context = context.copy()

        started = time.monotonic()
        values = []
        for begin in range(0, len(query), settings.max_query_rows): #買い・売りの各2件ごと
            batch = query.iloc[begin:begin + settings.max_query_rows]
            
            predicted = np.asarray(model.predict(batch[FEATURES]), dtype=float)  #特徴量を渡して予測

            if predicted.shape != (len(batch),) or not np.isfinite(predicted).all():
                raise ValueError('候補ごとの有限な予測値が必要です')
            values.extend(predicted.tolist())

        predict_seconds = time.monotonic() - started

        query['predicted_utility'] = values
        choices = choose_actions(simultaneous, values, now)     #評価値が高い選択を採用する
        groups = context.drop_duplicates('candidate_id')

        predict_history = dict(
            decision_time=str(now), 
            context_events=len(groups),
            context_rows=len(context),
            latest_label_available_at=str(context.label_available_at.max()),
            fit_seconds=fit_seconds,
            predict_seconds=predict_seconds,
            query_events=len(simultaneous),
        )

        predict_histories.append(predict_history)
        predictions.extend(choices)

        print(f'予測完了：{now}、{len(simultaneous)}検知')

    result = pd.DataFrame(predictions)
    for name in ['time', 'available_at', 'decision_time']:
        result[name] = pd.to_datetime(result[name], utc=True, format='mixed')
    result = result.sort_values(['time', 'candidate_id']).reset_index(drop=True)

    return result, pd.DataFrame(predict_histories)
