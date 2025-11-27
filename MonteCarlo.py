# Portions of this project are based on code from PyQuant Youtube: 2020/001 Oct-Dec/2020-11-24 Value at Risk (VaR) Explained!.ipynb

import numpy as np
import datetime as dt
import matplotlib.pyplot as plt
import yfinance as yf
     

# Import Data
def getData(stocks, start, end):
    stockData = yf.download(stocks, start=start, end=end)
    stockData = stockData['Close']
    returns = stockData.pct_change()
    meanReturns = returns.mean()
    covMatrix = returns.cov()
    return returns, meanReturns, covMatrix

# Portfolio Performance
def portfolioPerformance(weights, meanReturns, covMatrix, Time):
    returns = np.sum(meanReturns*weights)*Time
    std = np.sqrt( np.dot(weights.T, np.dot(covMatrix, weights)) ) * np.sqrt(Time)
    return returns, std

stockList = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'JPM', 'TSLA']
stocks = stockList
endDate = dt.datetime.now()
startDate = endDate - dt.timedelta(days=365)

returns, meanReturns, covMatrix = getData(stocks, start=startDate, end=endDate)
returns = returns.dropna()

weights = np.random.random(len(returns.columns))
weights /= np.sum(weights)


# Monte Carlo Method
mc_sims = 1000 # number of simulations
T = 100 #timeframe in days

meanM = np.full(shape=(T, len(weights)), fill_value=meanReturns)
meanM = meanM.T

portfolio_sims = np.full(shape=(T, mc_sims), fill_value=0.0)

initialPortfolio = 10000

for m in range(0, mc_sims):
    # MC loops
    Z = np.random.normal(size=(T, len(weights)))
    L = np.linalg.cholesky(covMatrix)
    dailyReturns = meanM + np.inner(L, Z)
    portfolio_sims[:,m] = np.cumprod(np.inner(weights, dailyReturns.T)+1)*initialPortfolio
     

plt.plot(portfolio_sims)
plt.ylabel('Portfolio Value (USD)')
plt.xlabel('Days')
plt.title('Monte Carlo Simulation')
plt.show()
