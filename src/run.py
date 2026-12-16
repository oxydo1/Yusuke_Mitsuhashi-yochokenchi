import json
import argparse
from dataclasses import asdict
import shutil
import pandas as pd

from .config import (
    FEATURES, OUTPUT_ROOT, SRC_DIR,
    ModelSettings, TradeSettings,
)

from .dataset import load_prepared, prepare, select_period
from .evaluation import evaluate_account
from .plots import plot_history
from .simulation import simulate
from .storage import write_json, read_table 
from .trade_outcomes import selected_outcomes
from .config import PEER

def print_stage_message(stage):
    """実行時のメッセージ"""
    messages = json.loads((SRC_DIR / "stage_messages.json").read_text(encoding="utf-8"))
    print(f"\n{messages[stage]}\n")

def simulate_account(predicted, actions, bars, scenario):   
    """口座(account)資金を用いた取引をシミュレーションする"""

    start, end, selected    = select_period(predicted, bars, scenario)

    selected['desired_amount']  = TradeSettings.initial_capital * TradeSettings.share   #取引希望額を追記
    outcomes                = selected_outcomes(selected, actions)
    trades, decisions       = simulate(selected, outcomes, end)

    #evaluate_accountでは各時点の持ち株の評価額を計算し，資産を評価する．
    records, account_history, summary = evaluate_account(trades, bars, start, end)

    capital_skips=int(decisions["reason"].eq('capital_limit').sum())
    print(f'{scenario}：{summary["return_total"]:+.3%}、資金不足見送り{capital_skips}件')

    return decisions, records, summary, account_history

def predict(prepared, folder, period='continuous'):
    """TabPFNの推論"""

    #lazy import
    from .backend import model_factory
    from .predictor import predict_policy

    settings = ModelSettings()
    data, bars, actions, teachers= load_prepared(prepared)
    factory = model_factory(settings)

    #検証・テスト期間の予測（TabPFNは文脈が用意できれば学習不要）
    _, _, signals = select_period(data, bars, period)   #検証期間以後でデータを切り出す
    predicted, contexts = predict_policy(signals, teachers, factory, settings)

    #===== 記録 =====
    config = dict(
        settings    =asdict(settings), 
        trade       =asdict(TradeSettings()), 
        period      =period, 
        features    =FEATURES, 
        target      ='return_net',
        peer        =asdict(PEER),
    )
    config_path = folder / 'predict_config.json'
    write_json(config_path, config)
    predicted.to_csv(folder / 'predictions.csv', index=False)
    contexts.to_csv(folder / 'contexts.csv', index=False)

    #シミュレーションに必要なpreparedのデータをpredictの結果のディレクトリにコピー
    shutil.copy(prepared / "features.csv", folder / "features.csv")
    shutil.copy(prepared / "action_outcomes.csv", folder / "action_outcomes.csv")

    print(f'TabPFNの取引判断完了：{len(predicted)}判断')

def play(prepared, folder):
    """保存済みTabPFNの予測を用いた，株取引のシミュレーション"""
    data, bars, actions, teachers= load_prepared(prepared)

    config = dict(
        trade           =asdict(TradeSettings()), 
        prepared_data   ={"directory":str(prepared)}
    )
    write_json(folder / 'replay_config.json', config)

    predictions = read_table( prepared / "predictions.csv")

    summaries = []
    for scenario in ['validation', 'test', 'continuous']:
        scenario_folder = folder / scenario
        scenario_folder.mkdir(parents=True, exist_ok=True)

        decisions, records, summary, account_history = simulate_account(predictions, actions, bars, scenario)
        
        summaries.append(summary)
        pd.DataFrame(decisions).to_csv(scenario_folder / 'decisions.csv', index=False)
        pd.DataFrame(records).to_csv(scenario_folder / 'records.csv', index=False)
        plot_history(account_history, scenario_folder)

    #==========書き込み===========
    pd.DataFrame(summaries).to_csv(folder / 'results.csv', index=False)
    
    print(f'取引シミュレーション完了')

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['prepare', 'play', 'predict'], default='prepare')            #実行段階
    parser.add_argument('--run-name', default=None)                                                     #実行名
    parser.add_argument('--prepared-name', default='prepared')                                          #事前推論結果のファイル名（推論時の実行名）
    parser.add_argument('--yes', action='store_true')                                                   #既存の出力を確認なしで上書きする
    args = parser.parse_args(argv)

    # 出力先はreports/tabpfn_reviewの直下に限定する。
    name = args.run_name or dict(prepare='prepared', predict='inference', play='reproduction')[args.stage]    
    folder = OUTPUT_ROOT / name
    if folder.exists() and not args.yes:
        print(f'既にその実行名のデータが存在します：{folder}')
        while True:
            overwrite = input(f'そのまま上書きしますか？ (y/n) ')
            if overwrite.lower() == 'y':
                break
            elif overwrite.lower() == 'n':
                print('中止します。')
                return
            else:
                print('yかnで答えてください。')
    folder.mkdir(parents=True, exist_ok=True)

    prepared = OUTPUT_ROOT / args.prepared_name
    print_stage_message(args.stage)
    if args.stage == 'prepare':
        prepare(folder)
    elif args.stage == 'predict': 
        predict(prepared, folder)
    elif args.stage == 'play':
        play(prepared, folder)

if __name__ == '__main__':
    main()
