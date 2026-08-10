import io
import os
import zipfile
from typing import Literal

import matplotlib.pyplot as plt
import pandas as pd
import requests
import statsmodels.api as sm
import yfinance as yf


class AnalytixError(Exception):
    """Custom exception for Analytix errors."""


# Downloads and processes the latest fama-french research factors for FF3
# interval: "weekly" or "daily"
# returns the filename
def download_ff_factors(interval: Literal["daily", "weekly"] = "daily") -> str:
    url = f"https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_{interval}_CSV.zip"

    try:
        res = requests.get(
            url,
            {
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/150.0.0.0 Safari/537.36"
            },
            stream=True,
        )
        res.raise_for_status()
        factors_zip = zipfile.ZipFile(io.BytesIO(res.content))
        with factors_zip.open(f"F-F_Research_Data_Factors_{interval}.csv") as f:
            lines = f.read().decode("utf-8").splitlines()
    except requests.HTTPError as e:
        raise AnalytixError(f"Failed to download Fama-French factors: {e}")

    # The raw file has a description preamble, a header row with no name
    # for the date column, and a trailing copyright disclaimer after the
    # data. Strip the preamble/disclaimer and label the date column.
    header_idx = next(i for i, line in enumerate(lines) if line.startswith(",Mkt-RF"))
    data_lines = ["Date" + lines[header_idx]] + [
        line for line in lines[header_idx + 1 :] if line[:1].isdigit()
    ]

    filename = f"F-F_Research_Data_Factors_{interval}_{pd.Timestamp.now().strftime('%Y%m%d')}.csv"
    with open(filename, "w") as f:
        f.write("\n".join(data_lines) + "\n")

    return filename


def calculate_factors(
    ticker: str,
    start_date: str,
    end_date: str,
    interval: Literal["daily", "weekly"] = "daily",
):
    """
    Calculate the FF3 factors for a stock in a given period using OLS regression.
    @param ticker: stock ticker symbol
    @param start_date: start date for the analysis, in YYYY-MM-DD format
    @param end_date: end date for the analysis, in YYYY-MM-DD format
    @param interval: "daily" or "weekly" for the Fama-French factors and stock returns
    @return: statsmodels regression results
    """
    stock = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        interval="1d" if interval == "daily" else "1wk",
    )
    if stock is None:
        raise AnalytixError(f"Failed to download data on {ticker}")

    stock_returns = stock["Close"].pct_change().dropna()

    # Load Fama-French factors
    today = pd.Timestamp.now().strftime("%Y%m%d")
    factors_file = f"F-F_Research_Data_Factors_{interval}_{today}.csv"
    if not os.path.exists(factors_file):
        download_ff_factors(interval)
    factors = pd.read_csv(factors_file)
    factors = factors.rename(columns={"Mkt-RF": "MKT"})
    factors["Date"] = pd.to_datetime(factors["Date"], format="%Y%m%d")
    factors = factors.set_index("Date") / 100  # Convert % to decimal
    factors = factors.loc[stock_returns.index]

    # Merge data
    data = pd.concat([stock_returns, factors], axis=1).dropna()
    data.columns = [ticker, "MKT", "SMB", "HML", "RF"]

    # excess return
    data[f"{ticker}_EX"] = data[f"{ticker}"] - data["RF"]

    # Set up X (factors) and Y (excess returns)
    X = data[["MKT", "SMB", "HML"]]
    Y = data[f"{ticker}_EX"]
    X = sm.add_constant(X)

    # Run regression
    model = sm.OLS(Y, X)
    res = model.fit()
    return res


def factor_plot(ticker, start_date="2024-01-01", end_date="2026-07-01"):
    results = calculate_factors(ticker, start_date, end_date)
    print(results.summary())
    coefs = results.params[1:]
    coefs.plot(kind="bar")
    plt.title(f"Factor Exposures for {ticker}")
    plt.ylabel("Beta")
    plt.grid(True)
    plt.show()
