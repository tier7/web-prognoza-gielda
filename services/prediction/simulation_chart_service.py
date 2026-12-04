import pandas as pd


def build_simulation_chart(data, result):
    summary = result["model_summary"]
    history = {point["date"]: point for point in summary["equity_history"]}
    dates = set(history)
    columns = ["open", "high", "low", "close"]
    if not dates or any(column not in data for column in ["date"] + columns):
        return {"candles": []}
    candles = data[["date"] + columns].copy()
    candles["date"] = pd.to_datetime(candles["date"], errors="raise").dt.strftime("%Y-%m-%d")
    candles = candles.loc[candles["date"].isin(dates)].sort_values("date")
    candles[columns] = candles[columns].astype(float)
    candles = candles.rename(columns={"date": "time"}).to_dict(orient="records")
    predictions = {point["next_date"]: point for point in result.get("predictions", [])}
    buy_hold = {point["date"]: point["value"] for point in result.get("buyandhold_summary", {}).get("equity_history", [])}
    trades = {}
    for trade in summary.get("trades", []):
        trades.setdefault(trade["date"], []).append(trade)

    sessions = []
    for candle in candles:
        date = candle["time"]
        point = history[date]
        prediction = predictions.get(date, {})
        session_trades = trades.get(date, [])
        shares = point.get("shares")
        decision = session_trades[-1]["type"] if session_trades else ("HOLD" if shares else "CASH")
        initial_cash = summary.get("initial_cash")
        sessions.append({
            "date": date,
            "cash": point.get("cash"),
            "shares": shares,
            "position_value": shares * candle["close"] if shares is not None else None,
            "equity": point["value"],
            "buy_hold_equity": buy_hold.get(date),
            "total_return": point["value"] / initial_cash - 1 if initial_cash else None,
            "decision": decision if shares is not None or session_trades else None,
            "probability_up": prediction.get("probability_up"),
            "predicted_return": prediction.get("predicted_return"),
            "trades": session_trades
        })
    return {"candles": candles, "sessions": sessions}
