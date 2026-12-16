"""
prepare → predict → play を通して実行し，結果を計算済みの結果（output/reproduction）と比べる．
業種ラベルや設定を変えたあとに，結果を計測し直すためのもの．

使い方（プロジェクト直下で，仮想環境を有効にして実行）
--
    python readme_material/rerun_and_compare.py --name yahoo_labels
        出力：output/yahoo_labels_prepare, output/yahoo_labels_predict, output/yahoo_labels_play
    python readme_material/rerun_and_compare.py --name yahoo_labels --reproduce
        2026-12-03時点の株価（data/stock_backup_20261204_111110）で実行する．
        計算済みの結果と同じ株価なので，ラベルや設定の違いだけを比べられる．
    python readme_material/rerun_and_compare.py --name yahoo_labels --from play
        途中の段階から再開する（prepare / predict / play）．predict は時間がかかるので，
        play だけやり直したいときなどに使う．

比べる相手は --baseline で変えられる（既定は output/reproduction）．
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STAGES = ["prepare", "predict", "play"]
REPRODUCE_STOCK = "stock_backup_20261204_111110"
PERIODS = ["validation", "test", "continuous"]
SHOW = ["return_total", "max_drawdown", "entries", "closed", "still_hold"]


def run_stage(stage, name, env):
    folder = f"{name}_{stage}"
    command = [sys.executable, "-m", "src.run", "--stage", stage, "--run-name", folder, "--yes"]
    if stage != "prepare":
        previous = f"{name}_{STAGES[STAGES.index(stage) - 1]}"
        if not (ROOT / "output" / previous).exists():
            raise SystemExit(f"前の段階の出力 output/{previous} がありません．--from を前の段階にしてください．")
        command += ["--prepared-name", previous]
    print(f"\n===== {stage}：{' '.join(command[1:])} =====", flush=True)
    if subprocess.run(command, cwd=ROOT, env=env).returncode != 0:
        raise SystemExit(f"{stage} でエラーが出たので止めました（上のメッセージを確認してください）．")


def count_detections(folder):
    path = ROOT / "output" / folder
    detections = path / "detections.csv"
    features = path / "features.csv"
    if not detections.exists() or not features.exists():
        return None
    return len(pd.read_csv(detections)), len(pd.read_csv(features))


def compare(name, baseline):
    new = pd.read_csv(ROOT / "output" / f"{name}_play" / "results.csv")
    old_path = ROOT / "output" / baseline / "results.csv"
    new.insert(0, "period", PERIODS[:len(new)])

    print("\n===== 結果 =====")
    if not old_path.exists():
        print(new[["period"] + SHOW].to_string(index=False))
        print(f"（比べる相手 {old_path} がありません）")
        return
    old = pd.read_csv(old_path)
    old.insert(0, "period", PERIODS[:len(old)])

    table = new[["period"] + SHOW].merge(old[["period"] + SHOW], on="period", suffixes=("_new", "_old"))
    rows = []
    for row in table.to_dict("records"):
        rows.append({
            "期間": row["period"],
            "リターン(新)": f"{row['return_total_new']:+.2%}",
            "リターン(元)": f"{row['return_total_old']:+.2%}",
            "最大DD(新)": f"{row['max_drawdown_new']:.2%}",
            "最大DD(元)": f"{row['max_drawdown_old']:.2%}",
            "取引数(新/元)": f"{row['entries_new']} / {row['entries_old']}",
            "決済済み(新/元)": f"{row['closed_new']} / {row['closed_old']}",
        })
    print(pd.DataFrame(rows).to_string(index=False))

    counts = count_detections(f"{name}_prepare")
    if counts:
        print(f"\n検知 {counts[0]}件，取引候補 {counts[1]}件（計算済みの結果は検知268件，取引候補212件）")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="今回の実行名（output/<name>_prepare などに出力）")
    parser.add_argument("--reproduce", action="store_true", help=f"data/{REPRODUCE_STOCK} の株価で実行する")
    parser.add_argument("--from", dest="start", choices=STAGES, default="prepare", help="この段階から実行する")
    parser.add_argument("--baseline", default="reproduction", help="比べる相手の play の出力名")
    args = parser.parse_args(argv)

    env = dict(os.environ)
    if args.reproduce:
        env["STOCK_DIR_NAME"] = REPRODUCE_STOCK
    print(f"株価：data/{env.get('STOCK_DIR_NAME', 'stock')}")

    for stage in STAGES[STAGES.index(args.start):]:
        run_stage(stage, args.name, env)
    compare(args.name, args.baseline)


if __name__ == "__main__":
    main()
