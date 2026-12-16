"""
業種ラベルから会社間の類似度 w_ij を計算する．

    同じ industry（細分類）        : 1
    同じ sector（11業界）のみ一致  : 0.5
    それ以外                       : 0
    自分自身・同一企業             : 0（類似企業から外す）

同一企業とは，同じティッカーの別キーワード（例: Alphabet と google）と，
米国上場分と日本株の組（SAME_COMPANY）のこと．
自社の情報を二重に足すことになり「類似企業の情報で判断する」検証が崩れるため外す．

類似度は株価を使わないので，未来の情報は混ざらない．

使い方（プロジェクト直下で）
    python -m src.similarity
出力（output/similarity/）
    similarity_matrix.csv : w_ij の行列（行・列は file_name）
    similarity_pairs.csv  : w_ij > 0 の組の一覧
    peer_summary.csv      : 会社ごとの類似企業数と Σw_ij
"""
import numpy as np
import pandas as pd

from .config import MASTER, OUTPUT_ROOT, ROOT

LABELS = ROOT / "config" / "industry_labels.csv"
OUTPUT = OUTPUT_ROOT / "similarity"

W_INDUSTRY = 1.0
W_SECTOR = 0.5

# 米国上場分（ADR等）と日本株で同じ会社の組（ティッカー同士）
SAME_COMPANY = [
    ("TM", "7203.T"),       # トヨタ
    ("HMC", "7267.T"),      # ホンダ
    ("NSANY", "7201.T"),    # 日産
]


def load_labels():
    """キーワード表と業種ラベルをidで結合する．"""
    master = pd.read_csv(MASTER, dtype=str)
    labels = pd.read_csv(LABELS, dtype=str, encoding="utf-8-sig").fillna("")

    table = master[["id", "keyword", "file_name", "ticker", "country"]].merge(
        labels[["id", "ticker", "sector", "industry", "source"]],
        on="id", how="left", suffixes=("", "_label"), validate="one_to_one",
    )
    if table["source"].isna().any():
        raise ValueError(f"業種ラベルがない企業があります: {table.loc[table.source.isna(), 'keyword'].tolist()}")
    mismatch = table["ticker"] != table["ticker_label"]
    if mismatch.any():
        raise ValueError(f"キーワード表と業種ラベルでティッカーが違います: {table.loc[mismatch, 'keyword'].tolist()}")
    if table["file_name"].duplicated().any():
        raise ValueError("file_nameが重複しています")

    table = table.drop(columns="ticker_label").fillna("")
    empty = table["sector"].eq("") | table["industry"].eq("")
    if empty.any():
        print(f"【注意】sector/industryが空の企業（類似企業なし扱い）: {table.loc[empty, 'keyword'].tolist()}")
    return table.reset_index(drop=True)


def company_groups(table):
    """同一企業に同じ番号を振る（同じティッカー＋SAME_COMPANY）．"""
    parent = {t: t for t in table["ticker"]}

    def find(t):
        while parent[t] != t:
            t = parent[t]
        return t

    for a, b in SAME_COMPANY:
        if a not in parent or b not in parent:
            raise ValueError(f"SAME_COMPANYのティッカーがキーワード表にありません: {a}, {b}")
        parent[find(a)] = find(b)

    roots = table["ticker"].map(find)
    return pd.Series(pd.factorize(roots)[0], index=table.index)


def build_similarity(table):
    """w_ij の行列（行・列は file_name）を返す．"""
    sector = table["sector"].to_numpy()
    industry = table["industry"].to_numpy()
    labeled = (sector != "") & (industry != "")
    group = company_groups(table).to_numpy()

    same_sector = (sector[:, None] == sector[None, :]) & labeled[:, None] & labeled[None, :]
    same_industry = same_sector & (industry[:, None] == industry[None, :])
    same_company = group[:, None] == group[None, :]         # 対角（自分自身）も含む

    w = np.where(same_industry, W_INDUSTRY, np.where(same_sector, W_SECTOR, 0.0))
    w[same_company] = 0.0

    names = table["file_name"]
    return pd.DataFrame(w, index=names, columns=names)


def peer_weights(w, table):
    """
    合成に使う重み w'_ij．同一企業が複数キーワードで入っている場合（HONDA と ホンダ等），
    その会社の重みを人数で割って分け合い，1社分の影響にそろえる．
        w'_ij = w_ij / （j と同一企業のキーワード数）
    行ごとの「会社単位の重みの合計」は w と変わらない．
    """
    group = company_groups(table).to_numpy()
    size = pd.Series(group).map(pd.Series(group).value_counts()).to_numpy()
    weights = w.to_numpy() / size[None, :]
    result = pd.DataFrame(weights, index=w.index, columns=w.columns)

    # チェック：同一企業グループごとの重みの合計が元のwの1社分と一致すること
    for g in np.unique(group):
        members = group == g
        original = w.to_numpy()[:, members].max(axis=1)        # 同一企業内でwは同じ値
        if not np.allclose(weights[:, members].sum(axis=1), original):
            raise AssertionError("同一企業の重みの分け合いに誤りがあります")
        if not np.allclose(w.to_numpy()[:, members].min(axis=1), original):
            raise AssertionError("同一企業なのに業種ラベルが違います")
    return result


def load_peer_weights():
    """売買の仕組みから呼ぶ入口：ラベル読込→w_ij→チェック→w'_ij"""
    table = load_labels()
    w = build_similarity(table)
    check_similarity(w, table)
    return peer_weights(w, table)


def check_similarity(w, table):
    """論理的な矛盾がないか確認する．問題があれば例外を出す．"""
    values = w.to_numpy()
    if not np.array_equal(values, values.T):
        raise AssertionError("w_ij が対称になっていません")
    if not np.all(np.diag(values) == 0):
        raise AssertionError("自分自身が類似企業に含まれています")
    if not np.isin(values, [0.0, W_SECTOR, W_INDUSTRY]).all():
        raise AssertionError("w_ij に 0/0.5/1 以外の値があります")

    group = company_groups(table).to_numpy()
    same = (group[:, None] == group[None, :]) & ~np.eye(len(group), dtype=bool)
    if values[same].any():
        raise AssertionError("同一企業の組に w_ij > 0 があります")

    # industryが同じならsectorも同じはず（ラベルの矛盾チェック）
    pairs = table.groupby("industry")["sector"].nunique()
    conflict = pairs[(pairs > 1) & (pairs.index != "")]
    if not conflict.empty:
        raise AssertionError(f"同じindustryに複数のsectorがあります: {conflict.index.tolist()}")

    print(f"チェック完了：対称・自己除外・値域・同一企業除外（同一企業の組 {int(same.sum() // 2)}組）")


def summarize(w, table):
    info = table.set_index("file_name")[["keyword", "ticker", "sector", "industry"]]

    pairs = w.stack()
    pairs.index.names = ["i", "j"]
    pairs = pairs[pairs > 0].rename("w").reset_index()
    pairs = pairs[pairs.i < pairs.j]
    pairs.insert(1, "keyword_i", pairs.i.map(info.keyword))
    pairs.insert(3, "keyword_j", pairs.j.map(info.keyword))

    summary = info.copy()
    summary["n_industry_peers"] = (w == W_INDUSTRY).sum(axis=1)
    summary["n_sector_peers"] = (w == W_SECTOR).sum(axis=1)
    summary["weight_sum"] = w.sum(axis=1)
    return pairs.reset_index(drop=True), summary.reset_index()


def main():
    table = load_labels()
    w = build_similarity(table)
    check_similarity(w, table)
    pairs, summary = summarize(w, table)
    peer_weights(w, table)      # 同一企業の分け合いもチェックしておく

    OUTPUT.mkdir(parents=True, exist_ok=True)
    w.to_csv(OUTPUT / "similarity_matrix.csv", encoding="utf-8-sig")
    pairs.to_csv(OUTPUT / "similarity_pairs.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUTPUT / "peer_summary.csv", index=False, encoding="utf-8-sig")

    print(f"{len(table)}社：w=1 の組 {int((pairs.w == W_INDUSTRY).sum())}組、w=0.5 の組 {int((pairs.w == W_SECTOR).sum())}組")
    no_industry = summary.loc[summary.n_industry_peers == 0, "keyword"].tolist()
    no_peer = summary.loc[summary.weight_sum == 0, "keyword"].tolist()
    print(f"同じindustryの企業がない会社 {len(no_industry)}社: {no_industry}")
    print(f"類似企業が1社もない会社 {len(no_peer)}社: {no_peer}")
    print(f"保存しました：{OUTPUT}")


if __name__ == "__main__":
    main()
