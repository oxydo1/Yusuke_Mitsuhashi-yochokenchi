import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

VALIDATION_START = pd.Timestamp('2026-04-01', tz='UTC')
TEST_START = pd.Timestamp('2026-07-01', tz='UTC')

OUTPUT_ROOT = ROOT / 'output'
SRC_DIR = ROOT / 'src'

MODEL           = ROOT  / 'tabpfn_3_5'
MODEL_WEIGHT    = MODEL / 'tabpfn-v3.5-20260909.safetensors'

MASTER          = ROOT  / "config" / 'keyword_table.csv'

STOCK_DIR   = ROOT / "data" / os.environ.get("STOCK_DIR_NAME", "stock")    #結果の再現時は STOCK_DIR_NAME=stock_backup_20261204_111110
FX_DIR      = ROOT / "data" / "indicator" / "fx"
MARKET_DIR  = ROOT / "data" / "indicator" / "stock_index"

MIN_FREQ_DIR = ROOT / "data" / "min_frequency"
INTEREST_DIR = ROOT / "data" / "search_interest"

@dataclass(frozen=True)
class PeerSettings:
    """類似企業（同業種）の情報を使った予兆検知（合成Zスコア）の設定"""
    lam: float = 0.1                    # λ：類似企業のZスコアの影響の大きさ

    def __post_init__(self):
        if self.lam < 0:
            raise ValueError('λは非負です')

PEER = PeerSettings()

MARKET_FEATURES = [
    # country
    'us',

    # min-frequecy
    'min_relative24',

    # GoogleTrends
    'trends_relative24',

    # stock
    'ret24','own5',

    # market
    'market5',
]
FEATURES = MARKET_FEATURES + ['side', 'profit_target']

# 2方向×2利益確定率の取引判断候補
TARGET_BPS = (500,750)  #bpsはbasis pointで0.01%，(e.g.)500→5.0%（元は(50,75)＝0.5%/0.75%だったが，コメントの意図に合わせて変更）
ACTIONS = tuple((side, bps) for bps in TARGET_BPS for side in (1, -1))

@dataclass(frozen=True)
class DetectorSettings:
    """予兆検知のパラメータ"""
    fft: int = 720
    alpha: float = 1 / 1080
    warmup: int = 2160
    threshold: float = 3.0
    recovery: float = 1.5

    def __post_init__(self):
        if not 0 < self.alpha < 1 or self.warmup < 1:
            raise ValueError('平滑化係数・ウォームアップが不正です')
        if not 0 < self.recovery < self.threshold:
            raise ValueError('復帰閾値は0より大きく検知閾値より小さくします')

@dataclass(frozen=True)
class Costs:
    """取引手数料の設定"""
    fee_oneway: float = 0.001
    fx_oneway: float = 0.0005
    borrow_rate: float = 0.03

    def __post_init__(self):
        values = [self.fee_oneway, self.fx_oneway, self.borrow_rate]
        if not np.isfinite(values).all() or min(values) < 0:
            raise ValueError('費用は有限・非負です')

@dataclass(frozen=True)
class TradeSettings:
    """取引のシミュレーションの設定"""
    initial_capital:    float = 4_800_000.0                     #初期資金（元は100万円）
    share:              float = 600_000 / 4_800_000             #取引金額は初期資金の12.5%，→60万円（元は100万円の5%＝5万円）
    profit_target:      float = float("nan")                    #取引時に上のTARGET_BPSで置き換える         
    deadline_days:      int   = 60                              #強制決済の期限
    prior_volume_share: float = 0.01                            #取引開始時の出来高の制限（SeeAlso simulation.investment_remit()）
    costs:              Costs = field(default_factory=Costs)    #コンストラクタを用いて新しいCostsオブジェクトを生成

@dataclass(frozen=True)
class ModelSettings:
    """TabPFNの設定"""
    context_events:         int = 128       #文脈に最新128件を持つ

    #TabPFN-regressor parameters
    n_estimators:           int = 4
    random_state:           int = 42
    torch_threads:          int = 6
    max_query_rows:         int = 20
    n_preprocessing_jobs:   int = 4

    def __post_init__(self):
        counts = [self.context_events, self.n_estimators, self.torch_threads, self.max_query_rows]
        if min(counts) < 1:
            raise ValueError('文脈件数・推論数・スレッド数は正です')
