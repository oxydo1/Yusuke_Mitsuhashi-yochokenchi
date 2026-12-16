import yfinance as yf

PRICE_COLUMNS = ["Adj Close", "Close", "High", "Low", "Open", "Volume"]
FX_COLUMNS = ["Adj Close", "Close", "Dividends", "High", "Low", "Open","Stock Splits", "Volume"]

def download_frame(symbol, interval):
    options = dict(
        interval=interval, 
        period="max",
        auto_adjust=False, 
        actions=True, 
        prepost=False,
    )
    frame = yf.Ticker(symbol).history(**options)
    if frame.empty:
        raise RuntimeError(f"{symbol}: データを取得できませんでした。")
    if frame.index.tz is not None:
        frame.index = frame.index.tz_localize(None)
    return frame.sort_index()

def main():
    datasets = [
        ("^N225", "Nikkei_JP_1h_max.csv", "1h", PRICE_COLUMNS),
        ("^GSPC", "sp500_JP_1h_max.csv", "1h",  PRICE_COLUMNS),
        ("JPY=X", "JPY=X.csv", "1d", FX_COLUMNS),
    ]
    for symbol, filename, interval, columns in datasets:
        frame = download_frame(symbol, interval=interval)
        frame = frame.loc[:, columns]
        frame.index.name = "Date" if interval == "1d" else "Datetime"
        date_format = "%Y-%m-%d" if interval == "1d" else "%Y-%m-%d %H:%M:%S"
        frame.to_csv(filename, date_format=date_format)
        
if __name__ == "__main__":
    main()
