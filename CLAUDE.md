# custom-crypto-alerts

Crypto alert system for Binance USD-M futures (USDT pairs), Oct–Dec 2025. The README title says "ema-crossover-crypto".
- `alert-system/`: asyncio collectors over all symbols plus a Tkinter GUI with an alert bus. Rules in `modules/config.py`:
  15m EMA20 crossings, daily/relative volume thresholds, 5m average-volume spikes.
- `lambdas/`: an AWS Lambda port of the alerts. `analysis/`: notebooks (VWAP bounces etc.).
- Stack: pip `requirements.txt`, `venv/`. `.env` is gitignored. Dormant since Dec 2025.
