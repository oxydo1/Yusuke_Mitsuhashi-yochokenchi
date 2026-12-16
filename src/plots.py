from pathlib import Path
from .config import TEST_START, TradeSettings

JAPANESE_FONTS = ["Noto Sans CJK JP", "IPAexGothic", "IPAGothic", "Yu Gothic", "Meiryo", "MS Gothic"]
WINDOWS_FONT_FILES = ["YuGothM.ttc", "meiryo.ttc", "msgothic.ttc"]     # WSLから見えるWindowsのフォント

def japanese_font():
    """使える日本語フォント名を返す．見つからなければWSLのWindowsフォントを登録して使う．"""
    from matplotlib import font_manager
    installed = {font.name for font in font_manager.fontManager.ttflist}
    for name in JAPANESE_FONTS:
        if name in installed:
            return name
    for filename in WINDOWS_FONT_FILES:
        path = Path("/mnt/c/Windows/Fonts") / filename
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            return font_manager.FontProperties(fname=str(path)).get_name()
    print("【注意】日本語フォントが見つかりません．グラフの日本語は表示されない可能性があります")
    return "sans-serif"

def plot_history(history, folder):

    #lazy import 
    import matplotlib.dates as dates
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = japanese_font()

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, constrained_layout=True)
    axes[0].plot(history.time, history.equity / 10000, label='口座評価額')
    axes[0].axhline(TradeSettings().initial_capital / 10000, color='gray', ls='--')
    axes[0].set_ylabel('万円')
    axes[0].legend()

    axes[1].step(history.time, history.committed / 10000, where='post', label='持ち株の投資元本')
    axes[1].set_ylabel('万円')
    axes[1].set_xlabel('UTC')
    axes[1].legend()

    for axis in axes:
        axis.grid(alpha=.25)
        if history.time.min() < TEST_START < history.time.max():
            axis.axvline(TEST_START, color='gray', ls=':')
    axes[1].xaxis.set_major_formatter(dates.DateFormatter('%Y-%m-%d'))
    fig.suptitle(f'TabPFNを用いた投資判断シミュレーション')
    fig.savefig(folder / f'capital_history.png', dpi=300)
    fig.savefig(folder / f'capital_history.svg')
    plt.close(fig)
