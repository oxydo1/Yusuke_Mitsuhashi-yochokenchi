from dataclasses import asdict
import pandas as pd

from .config import (
    MASTER, TEST_START, VALIDATION_START, DetectorSettings, ModelSettings, PEER,
)
from .data import daily_series, load_dataset, stock_bar
from .storage import write_json, read_table
from .teacher import build_teachers
from .trade_outcomes import build_action_outcomes

def periods(bars):
    end = max(frame.close_time.max() for frame in bars.values())
    return {
        'validation': (VALIDATION_START, TEST_START - pd.Timedelta('1ns')),     #検証期間
        'test': (TEST_START, end),                                              #テスト期間
        'continuous': (VALIDATION_START, end),                                  #両方
    }

def select_period(candidates, bars, period):
    """シミュレーション期間のTabPFNの予測値を取得する"""
    start, end = periods(bars)[period]
    signals = candidates.loc[candidates.time.between(start, end)].copy()
    return start, end, signals

def load_bars():
    """
    全ての企業の株価データを持ってくる．
    """
    keyword_table = pd.read_csv(MASTER)
    fx = daily_series('JPY=X')

    bars = {}
    for row in keyword_table.itertuples():
        if row.ticker not in bars:
            bars[row.ticker] = stock_bar(row.file_name, row.country, fx)
    return bars

def prepare(folder):
    """元データに書き込まず再計算し、既存の25入力・全取引結果と照合する。"""
    candidates, bars, events = load_dataset()
    actions = build_action_outcomes(candidates, bars)           #全取引の両方向・全利益率の取引結果を先に用意する
    teachers, statuses = build_teachers(candidates, actions)    #全体で教師を作っておく
    if teachers.empty:
        raise ValueError('確定した学習用検知がありません')

    files = {
        'features': candidates, 
        'action_outcomes': actions, 
        'teachers': teachers,
        'detections': events,
    }
    for name, frame in files.items():
        frame.to_csv(folder / f'{name}.csv', index=False)

    write_json(folder / 'prepare_config.json', dict(
        model=asdict(ModelSettings()), 
        detector=asdict(DetectorSettings()),
        peer=asdict(PEER),
        candidate_events=len(candidates),
        complete_teacher_events=teachers.candidate_id.nunique(),
    ))

    print(f'データ準備完了：{len(candidates)}検知、{len(actions)}取引')


def load_prepared(folder):
    """損益と保有日数は共通。加算日数変更時は教師のみ再計算する。"""

    candidates  = read_table(folder / 'features.csv')           #各検知の特徴量
    actions     = read_table(folder / 'action_outcomes.csv')    #各検知時点の選択に対する損益と保有日数の結果
    teachers, _ = build_teachers(candidates, actions)
    bars = load_bars()
    return candidates, bars, actions, teachers