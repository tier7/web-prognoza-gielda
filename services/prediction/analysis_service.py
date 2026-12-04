from services.data.data_preparation_service import prediction_calendar
from services.data.prediction_time_service import last_completed_session, normalize_as_of
from services.data.stock_service import load_stock_prices
from services.prediction.model_service import predict_latest, simulate_model
from services.prediction.simulation_chart_service import build_simulation_chart


def run_saved_model_action(ticker, model_id, model_dir, *, simulation=False, start_date=None, end_date=None, initial_cash=10000,
    strategy_config=None, include_explanations=False, include_trade_chart=False, explanation_store=None):
    if not simulation:
        calendar_name = prediction_calendar(ticker)
        closed_session = last_completed_session(normalize_as_of(None), calendar_name).date().isoformat()
        data = load_stock_prices(ticker, completed_session=closed_session)
        return predict_latest(data, model_id, model_dir=model_dir, ticker=ticker, calendar_name=calendar_name)

    data = load_stock_prices(ticker)
    explanation_tokens = []
    def capture_explanation(*args):
        explanation_tokens.append(explanation_store.register(*args))
    options = {"explanation_callback": capture_explanation} if include_explanations else {}
    result = simulate_model(data, model_id, start_date, end_date, initial_cash=initial_cash, strategy_config=strategy_config, model_dir=model_dir, ticker=ticker, **options)
    if explanation_tokens:
        result["explanation_id"] = explanation_tokens[0]
    if include_trade_chart:
        result["trade_chart"] = build_simulation_chart(data, result)
    return result
