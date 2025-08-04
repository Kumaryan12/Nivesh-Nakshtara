import yfinance as yf

# Download Adani Enterprises stock data from Jan 2020 to now
df = yf.download("ADANIENT.NS", start="2020-01-01", end="2024-12-31")

print(df.head())
