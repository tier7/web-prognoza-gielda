(() => {
    const panel = document.querySelector(".stock-tools");
    if (!panel) return;

    const ticker = document.getElementById("stock-chart").dataset.ticker;
    const byId = id => document.getElementById(id);
    const tiles = Array.from(panel.querySelectorAll("[data-model-family]"));
    const task = byId("model-task");
    const horizon = byId("model-horizon");
    const featureInputs = Array.from(panel.querySelectorAll('[name="feature-group"]'));
    const availability = byId("model-availability");
    const availabilityMessage = byId("model-availability-message");
    const trainButton = byId("model-train-button");
    const trainingHorizons = [1, 5, 20];
    let horizons = [...trainingHorizons];
    let catalogLoaded = false;
    const start = byId("start");
    const end = byId("end");
    const runButton = byId("simulation-run-button");
    const status = byId("prediction-result");
    const threshold = byId("confidence-threshold");
    const exitThreshold = byId("exit-threshold");
    const backtestResultsElement = byId("backtest-results");
    const modelStatsElement = byId("model-stats");
    const portfolioChartCard = byId("portfolio-chart-card");
    const portfolioChartElement = byId("portfolio-chart");
    const setupPanel = byId("model-setup-panel");
    const sessionPanel = byId("trade-session-panel");
    const names = {
        random_forest: "Random Forest", mlp: "MLP", lightgbm: "LightGBM"
    };
    let models = [];
    let family = null;
    let busy = false;
    let portfolioChart = null;
    let simulationResult = null;
    let tradeMode = false;
    let explanationMode = false;

    function selectedFeatureGroups() {
        return featureInputs.filter(input => input.checked).map(input => input.value);
    }

    function matchingModels() {
        const groups = selectedFeatureGroups();
        return models.filter(model => model.family === family
            && model.config.task === task.value
            && model.config.horizon === horizons[Number(horizon.value)]
            && model.config.feature_groups.length === groups.length
            && groups.every(group => model.config.feature_groups.includes(group)));
    }

    const selectedModel = () => matchingModels()[0];
    function publishModelVariant() {
        window.dispatchEvent(new CustomEvent("stock-model-variant", {
            detail: { models: matchingModels(), name: names[family] || "Brak modelu" }
        }));
    }
    window.addEventListener("stock-model-variant-request", publishModelVariant);
    const percent = value => value == null ? "—" : `${(Number(value) * 100).toFixed(2)}%`;
    const number = value => value == null ? "—" : Number(value).toFixed(2);
    const percentagePoints = value => value == null ? "—" : `${(Number(value) * 100).toFixed(2)} pp.`;

    function setStatus(message, error = false) {
        status.textContent = message;
        status.dataset.error = String(error);
        if (message) status.scrollIntoView({ block: "nearest" });
    }

    function clearSimulation() {
        window.dispatchEvent(new CustomEvent("stock-simulation-cleared"));
        simulationResult = null;
        backtestResultsElement.hidden = true;
        modelStatsElement.hidden = true;
        portfolioChartCard.hidden = true;
        setStatus("");
    }

    function updateControls() {
        const model = selectedModel();
        panel.setAttribute("aria-busy", String(busy));
        panel.querySelectorAll("input, select").forEach(input => {
            input.disabled = busy;
        });
        tiles.forEach(tile => {
            tile.disabled = busy || !catalogLoaded;
            tile.title = names[tile.dataset.modelFamily];
            tile.setAttribute("aria-pressed", String(tile.dataset.modelFamily === family));
        });
        runButton.disabled = busy || !model;
        const trainable = catalogLoaded && Boolean(family) && !model
            && trainingHorizons.includes(horizons[Number(horizon.value)])
            && selectedFeatureGroups().length > 0;
        trainButton.hidden = !trainable;
        trainButton.disabled = busy || !trainable;
    }

    function describeThreshold() {
        if (Number(threshold.value) < 50) threshold.value = "50";
        const maxExit = Number(threshold.value) - 1;
        if (Number(exitThreshold.value) > maxExit) exitThreshold.value = String(maxExit);
        byId("confidence-threshold-value").value = `${threshold.value}%`;
        threshold.setAttribute("aria-valuetext", `${threshold.value}%`);
        byId("exit-threshold-value").value = `${exitThreshold.value}%`;
        exitThreshold.setAttribute("aria-valuetext", `${exitThreshold.value}%`);
    }

    function updateVariant() {
        clearSimulation();
        const candidates = matchingModels();
        const model = candidates[0];
        const value = horizons[Number(horizon.value)];
        const label = `${value} ${value === 1 ? "sesja" : "sesji"}`;
        byId("model-horizon-value").value = label;
        horizon.setAttribute("aria-valuetext", label);
        byId("classification-parameters").hidden = task.value !== "classification";
        byId("regression-parameters").hidden = task.value !== "regression";
        availability.hidden = Boolean(model);
        availabilityMessage.textContent = selectedFeatureGroups().length
            ? "Brak zapisanego modelu dla wybranej konfiguracji."
            : "Wybierz przynajmniej jedną grupę cech.";
        if (model) {
            start.min = candidates.map(item => item.available_from).sort()[0];
            if (!start.value) start.value = model.available_from;
        } else {
            start.removeAttribute("min");
        }
        describeThreshold();
        updateControls();
        publishModelVariant();
    }

    function selectFamily(value) {
        family = value;
        updateVariant();
    }

    async function fetchJson(url, options = {}) {
        const response = await fetch(url, { cache: "no-store", ...options });
        let data;
        try {
            data = await response.json();
        } catch {
            throw new Error("Serwer nie zwrócił wyników. Sprawdź, czy aplikacja działa.");
        }
        if (!response.ok) throw new Error(data.error || "Nie udało się wykonać operacji.");
        return data;
    }

    async function refreshModelCatalog() {
        const currentHorizon = horizons[Number(horizon.value)];
        const data = await fetchJson("/api/models");
        models = data.models;
        horizons = [...new Set([...trainingHorizons, ...models.map(model => model.config.horizon)])]
            .sort((a, b) => a - b);
        horizon.max = String(horizons.length - 1);
        horizon.value = String(Math.max(0, horizons.indexOf(currentHorizon)));
        catalogLoaded = true;
    }

    async function loadModels() {
        try {
            await refreshModelCatalog();
            const initial = models.find(model => model.family === "random_forest"
                && model.config.task === "classification")
                || models.find(model => model.family === "random_forest") || models[0];
            if (initial) {
                task.value = initial.config.task;
                horizon.value = String(horizons.indexOf(initial.config.horizon));
                featureInputs.forEach(input => {
                    input.checked = initial.config.feature_groups.includes(input.value);
                });
            }
            selectFamily(initial?.family ?? "random_forest");
        } catch (error) {
            availabilityMessage.textContent = "Nie udało się wczytać modeli. Odśwież stronę.";
            setStatus(error.message, true);
            updateControls();
        }
    }

    async function runTraining() {
        if (trainButton.disabled || trainButton.hidden) return;
        const config = {
            algorithm: family,
            task: task.value,
            horizon: horizons[Number(horizon.value)],
            feature_groups: selectedFeatureGroups()
        };

        busy = true;
        trainButton.textContent = "Trwa trening…";
        updateControls();
        setStatus("Trwa trening modelu na danych 77 spółek.");
        try {
            let job = await fetchJson("/api/model-training", {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify(config)
            });
            const jobId = job.job_id;
            while (job.status === "running") {
                await new Promise(resolve => setTimeout(resolve, 1500));
                job = await fetchJson(`/api/model-training/${jobId}`);
            }

            await refreshModelCatalog();
            updateVariant();
            if (!selectedModel()) throw new Error("Nie znaleziono zapisanego modelu w katalogu.");
            setStatus("Model gotowy. Możesz uruchomić prognozę lub symulację.");
        } catch (error) {
            setStatus(error.message, true);
        } finally {
            busy = false;
            trainButton.textContent = "Wytrenuj model";
            updateControls();
        }
    }

    function simulationParameters() {
        if (!start.value || !end.value) throw new Error("Wybierz datę początku i końca symulacji.");
        const model = matchingModels().find(item => item.available_from <= start.value);
        if (!model) throw new Error(`Symulacja dla tej konfiguracji jest dostępna od ${start.min}.`);
        const fields = [start, end, byId("fee-value"), byId("money-value"), byId("slippage-value"), byId("position-value")];
        fields.push(...(model.config.task === "classification" ? [threshold, exitThreshold] : [byId("min-net-return")]));
        for (const input of fields) {
            if (!input.value || !input.checkValidity()) {
                input.reportValidity();
                throw new Error("Uzupełnij poprawnie parametry symulacji.");
            }
        }
        if (start.value >= end.value) throw new Error("Data końcowa musi być późniejsza od początkowej.");
        return {
            model_id: model.model_id, start_date: start.value, end_date: end.value, include_trade_chart: true, include_explanations: true,
            initial_cash: Number(byId("money-value").value),
            fee_rate: Number(byId("fee-value").value) / 100,
            confidence_threshold: Number(threshold.value) / 100,
            exit_threshold: Number(exitThreshold.value) / 100,
            min_net_return: model.config.task === "regression" ? Number(byId("min-net-return").value) / 100 : 0,
            slippage_rate: Number(byId("slippage-value").value) / 100,
            position_fraction: Number(byId("position-value").value) / 100
        };
    }

    function renderPortfolioChart(modelHistory, buyHoldHistory) {
        if (!modelHistory || !buyHoldHistory) return;
        portfolioChartCard.hidden = false;
        if (portfolioChart) portfolioChart.remove();
        portfolioChartElement.replaceChildren();
        portfolioChart = LightweightCharts.createChart(portfolioChartElement, {
            width: portfolioChartElement.clientWidth,
            height: 280,
            layout: { background: { type: "solid", color: "#0b111a" }, textColor: "#d1d4dc" },
            grid: { vertLines: { color: "#1e2735" }, horzLines: { color: "#1e2735" } },
            rightPriceScale: { borderColor: "#263141" },
            timeScale: { borderColor: "#263141" },
            crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
            localization: { priceFormatter: value => Number(value).toFixed(2) }
        });
        for (const [history, color] of [[modelHistory, "#0ecb81"], [buyHoldHistory, "#f0b90b"]]) {
            const options = { color, lineWidth: 2, priceLineVisible: false };
            const series = portfolioChart.addSeries
                ? portfolioChart.addSeries(LightweightCharts.LineSeries, options)
                : portfolioChart.addLineSeries(options);
            series.setData(history.map(point => ({ time: point.date, value: Number(point.value) })));
        }
        portfolioChart.timeScale().fitContent();
    }

    function renderSimulation(data) {
        simulationResult = data;
        const summary = data.model_summary;
        const buyHold = data.buyandhold_summary;
        const metrics = data.task === "classification"
            ? `Skuteczność: ${percent(data.accuracy)}. Log loss: ${data.log_loss == null ? "—" : Number(data.log_loss).toFixed(4)}.`
            : `MAE: ${percentagePoints(data.mae)} RMSE: ${percentagePoints(data.rmse)}`;
        setStatus(`${names[family]} · ${data.effective_test_start_date} – ${data.effective_test_end_date}. ${metrics} Prognozy: ${data.total_predictions}.`);
        const values = {
            "model-return": percent(summary.total_return), "buy-hold-return": percent(buyHold.total_return),
            "model-cagr": percent(summary.cagr), "buy-hold-cagr": percent(buyHold.cagr),
            "model-drawdown": percent(summary.max_drawdown), "buy-hold-drawdown": percent(buyHold.max_drawdown),
            "model-exposure": percent(summary.market_exposure), "buy-hold-exposure": percent(buyHold.market_exposure),
            "model-final-value": number(summary.final_value), "buy-hold-final-value": number(buyHold.final_value),
            "model-transactions": summary.total_transactions, "buy-hold-transactions": buyHold.total_transactions,
            "model-sharpe": number(summary.sharpe), "buy-hold-sharpe": number(buyHold.sharpe),
            "model-closed-transactions": summary.closed_trades.length,
            "model-profitable": summary.profitable_trades, "model-unprofitable": summary.losing_trades,
            "model-break-even": summary.break_even_trades ?? "—",
            "model-winratio": percent(summary.win_rate)
        };
        Object.entries(values).forEach(([id, value]) => { byId(id).textContent = value; });
        backtestResultsElement.hidden = false;
        modelStatsElement.hidden = false;
        renderPortfolioChart(summary.equity_history, buyHold.equity_history);
        window.dispatchEvent(new CustomEvent("stock-simulation-ready", { detail: data }));
        backtestResultsElement.scrollIntoView({ block: "start" });
    }

    function showSession(session) {
        if (!simulationResult) return;
        const labels = { BUY: "Kupno", SELL: "Sprzedaż", HOLD: "Trzymaj akcje", CASH: "Pozostań w gotówce" };
        const decision = byId("session-decision");
        byId("session-date").textContent = session.date;
        byId("session-date").dateTime = session.date;
        decision.textContent = labels[session.decision] || "—";
        decision.dataset.action = session.decision || "";
        const amounts = {
            "session-equity": number(session.equity),
            "session-cash": number(session.cash),
            "session-shares": session.shares == null ? "—" : Number(session.shares).toFixed(4),
            "session-position-value": number(session.position_value),
            "session-return": percent(session.total_return),
            "session-buy-hold": number(session.buy_hold_equity)
        };
        Object.entries(amounts).forEach(([id, value]) => { byId(id).textContent = value; });
        byId("session-return").dataset.direction = session.total_return == null ? "" : (session.total_return >= 0 ? "positive" : "negative");

        const classification = simulationResult.task === "classification";
        const value = classification ? session.probability_up : session.predicted_return;
        byId("session-forecast-value").textContent = value == null ? "Brak prognozy"
            : `${percent(value)} ${classification ? "szans wzrostu" : "oczekiwanego zwrotu"}`;
        byId("explain-session-button").disabled = !simulationResult.explanation_id || value == null;

        const trades = session.trades || [];
        const list = byId("session-trades-list");
        list.replaceChildren();
        byId("session-trades").hidden = !trades.length;
        for (const trade of trades) {
            const item = document.createElement("div");
            const title = document.createElement("strong");
            const details = document.createElement("span");
            item.className = "session-execution";
            title.textContent = `${labels[trade.type]} · ${Number(trade.shares).toFixed(4)} akcji`;
            details.textContent = `Cena: ${number(trade.price)} · Prowizja: ${number(trade.fee)}`;
            item.append(title, details);
            list.appendChild(item);
        }
    }

    function updatePanelVisibility() {
        setupPanel.hidden = tradeMode || explanationMode;
        byId("model-actions").hidden = tradeMode || explanationMode;
        sessionPanel.hidden = !tradeMode || explanationMode;
        byId("trade-session-actions").hidden = !tradeMode || explanationMode;
        byId("explanation-panel").hidden = !explanationMode;
        byId("explanation-actions").hidden = !explanationMode;
        byId("explanation-back").textContent = tradeMode ? "Wróć do szczegółów sesji" : "Wróć do wyboru modelu";
    }

    window.addEventListener("stock-trade-chart-mode", event => {
        tradeMode = event.detail.active;
        explanationMode = false;
        updatePanelVisibility();
        if (tradeMode) {
            sessionPanel.scrollTop = 0;
            byId("trade-chart-back").focus({ preventScroll: true });
        } else {
            setupPanel.scrollTop = 0;
            tiles.find(tile => tile.dataset.modelFamily === family)?.focus({ preventScroll: true });
        }
    });
    window.addEventListener("stock-explanation-mode", event => {
        explanationMode = event.detail.active && (tradeMode || event.detail.source === "forecast");
        updatePanelVisibility();
    });
    window.addEventListener("stock-trade-chart-session", event => showSession(event.detail));

    async function runSimulation() {
        if (busy || !selectedModel()) return;
        let parameters;
        try {
            parameters = simulationParameters();
        } catch (error) {
            setStatus(error.message, true);
            return;
        }
        window.dispatchEvent(new CustomEvent("stock-trade-chart-reset"));
        clearSimulation();
        busy = true;
        updateControls();
        const originalLabel = runButton.textContent;
        runButton.textContent = "Trwa symulacja…";
        setStatus("Przygotowywanie danych i obliczanie wyników. Może to chwilę potrwać.");
        try {
            const data = await fetchJson(`/api/stock/${encodeURIComponent(ticker)}/model-simulation`, {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify(parameters)
            });
            renderSimulation(data);
        } catch (error) {
            setStatus(error.message, true);
        } finally {
            busy = false;
            runButton.textContent = originalLabel;
            updateControls();
        }
    }

    tiles.forEach(tile => tile.addEventListener("click", () => selectFamily(tile.dataset.modelFamily)));
    byId("model-configuration").addEventListener("input", updateVariant);
    panel.querySelectorAll(".simulator-controls input").forEach(input => input.addEventListener("input", () => {
        describeThreshold();
        clearSimulation();
    }));
    trainButton.addEventListener("click", runTraining);
    runButton.addEventListener("click", runSimulation);
    if (typeof ResizeObserver !== "undefined") {
        new ResizeObserver(() => {
            if (portfolioChart && !portfolioChartCard.hidden && !setupPanel.hidden) {
                portfolioChart.applyOptions({ width: portfolioChartElement.clientWidth });
            }
        }).observe(portfolioChartElement);
    }
    describeThreshold();
    loadModels();
})();
