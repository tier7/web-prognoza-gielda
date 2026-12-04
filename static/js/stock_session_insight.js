(() => {
    const sidebar = document.getElementById("session-insight-sidebar");
    if (!sidebar) return;
    const layout = document.querySelector(".stock-layout");
    const ticker = document.getElementById("stock-chart").dataset.ticker;
    const byId = id => document.getElementById(`session-insight-${id}`);
    const percent = value => `${(Number(value) * 100).toFixed(2)}%`;
    let variant = { models: [], name: "Brak modelu" };
    let simulation = null;
    let forecast = null;
    let tradeMode = false;
    let selection = null;
    let controller = null;
    let requestVersion = 0;
    let debounce = null;

    function makeElement(tag, text, className) {
        const element = document.createElement(tag);
        if (text != null) element.textContent = text;
        if (className) element.className = className;
        return element;
    }

    function modelForDate(date) {
        if (tradeMode && simulation?.model_metadata) return simulation.model_metadata;
        return variant.models.find(model => model.available_from <= date) || variant.models[0] || null;
    }

    function resize() {
        requestAnimationFrame(() => {
            window.dispatchEvent(new Event("resize"));
            window.dispatchEvent(new Event("stock-session-insight-layout"));
        });
    }

    function resetPart(name, message) {
        byId(`${name}-status`).textContent = message;
        byId(`${name}-status`).dataset.error = "false";
        byId(`${name}-loading`).hidden = false;
    }

    function showPartStatus(name, part) {
        byId(`${name}-status`).textContent = part.status === "ready" ? "" : part.message;
        byId(`${name}-status`).dataset.error = String(part.status === "error");
        byId(`${name}-loading`).hidden = part.status !== "loading";
    }

    function renderNews(result) {
        const list = byId("news-list");
        list.replaceChildren();
        byId("news-count").textContent = String(result.articles.length);
        for (const label of ["positive", "negative", "neutral"]) {
            byId(`news-${label}-count`).textContent = String(result.articles.filter(article => article.sentiment === label).length);
        }
        byId("news-summary").hidden = false;
        if (!result.articles.length) {
            byId("news-status").textContent = "Brak wiadomości spółki z tego dnia.";
            return;
        }
        const labels = { positive: "Pozytywny", negative: "Negatywny", neutral: "Neutralny" };
        for (const article of result.articles) {
            const card = makeElement("article", null, "session-news-article");
            card.append(makeElement("h5", article.headline, "session-news-headline"));
            const time = new Intl.DateTimeFormat("pl-PL", {
                timeZone: result.timezone, hour: "2-digit", minute: "2-digit"
            }).format(new Date(article.available_at));
            const label = article.sentiment
                ? `${time} · ${labels[article.sentiment]} ${percent(article.probabilities[article.sentiment])}`
                : `${time} · Brak oceny`;
            const sentiment = makeElement("p", label, `session-news-score ${article.sentiment || "unknown"}`);
            if (article.probabilities) {
                sentiment.title = Object.entries(article.probabilities).map(([key, value]) => `${labels[key]}: ${percent(value)}`).join(" · ");
            }
            card.append(sentiment);
            const preview = article.summary || (article.content.length > 280 ? `${article.content.slice(0, 280)}…` : article.content);
            if (preview) card.append(makeElement("p", preview, "session-news-text"));
            if (!article.content && !article.summary) {
                card.append(makeElement("p", "Źródło udostępniło tylko nagłówek.", "explanation-caption"));
            }
            if (article.url && /^https?:\/\//i.test(article.url)) {
                const link = makeElement("a", "Otwórz źródło", "session-news-source");
                link.href = article.url;
                link.target = "_blank";
                link.rel = "noopener noreferrer";
                card.append(link);
            }
            list.append(card);
        }
        byId("news-status").textContent = "";
    }

    async function fetchJson(url, options = {}) {
        const response = await fetch(url, { cache: "no-store", ...options });
        if (!response.headers.get("content-type")?.includes("application/json")) {
            throw new Error(`Nie udało się pobrać podglądu (HTTP ${response.status}).`);
        }
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Nie udało się pobrać podglądu sesji.");
        return data;
    }

    async function loadCandleIndicators(selected, signal, version) {
        try {
            const query = new URLSearchParams({ date: selected.date, interval: selected.interval });
            const { values } = await fetchJson(
                `/api/stock/${encodeURIComponent(ticker)}/indicators?${query}`, { signal }
            );
            if (version !== requestVersion) return;

            const labels = {
                rsi_14: "RSI 14", macd: "MACD", macd_signal: "Sygnał MACD",
                adx_14: "ADX 14", atr_14: "ATR 14",
                sma_12: "SMA 12", sma_26: "SMA 26", ema_12: "EMA 12", ema_26: "EMA 26",
                bollinger_upper: "Górne pasmo Bollingera",
                bollinger_mid: "Środkowe pasmo Bollingera",
                bollinger_lower: "Dolne pasmo Bollingera"
            };
            const format = new Intl.NumberFormat("pl-PL", {
                minimumFractionDigits: 2, maximumFractionDigits: 2
            });
            const grid = byId("indicators-grid");

            for (const [key, label] of Object.entries(labels)) {
                const value = values[key];
                const item = makeElement("div", null, "indicator-item");
                item.append(
                    makeElement("span", label),
                    makeElement("strong", Number.isFinite(value) ? format.format(value) : "Brak")
                );
                grid.append(item);
            }

            showPartStatus("indicators", { status: "ready" });
        } catch (error) {
            if (version !== requestVersion || error.name === "AbortError") return;
            showPartStatus("indicators", { status: "error", message: error.message });
        }
    }

    function simulationForecast(date) {
        const prediction = simulation?.predictions?.find(item => item.next_date === date);
        const output = simulation?.task === "classification" ? "probability_up" : "predicted_return";
        if (!prediction || !Number.isFinite(prediction[output])) {
            return { status: "error", message: "Brak prognozy z symulacji dla wskazanej sesji." };
        }
        return {
            status: "ready",
            result: {
                ...prediction, date, feature_date: prediction.date,
                execution_date: prediction.next_date,
                task: simulation.task, horizon: simulation.horizon,
                model_id: simulation.model_metadata.model_id,
                explanation_id: simulation.explanation_id,
                source: "simulation"
            }
        };
    }

    function renderForecast(part) {
        forecast = null;
        byId("forecast-value").hidden = true;
        byId("explain-button").hidden = true;
        showPartStatus("forecast", part);
        if (part.status !== "ready") return;
        const result = part.result;
        forecast = result;
        byId("forecast-value").textContent = result.task === "classification"
            ? `${percent(result.probability_up)} szans na wzrost`
            : `${percent(result.predicted_return)} prognozowanego zwrotu`;
        byId("forecast-value").dataset.direction = result.task === "classification"
            ? (result.probability_up > 0.5 ? "positive" : result.probability_up < 0.5 ? "negative" : "neutral")
            : "neutral";
        byId("forecast-value").hidden = false;
        byId("explain-button").hidden = false;
        byId("explain-button").disabled = !result.explanation_id;
        byId("explain-button").title = result.explanation_error || "";
    }

    async function load(selected) {
        const model = modelForDate(selected.date);
        const fromSimulation = tradeMode;
        selection = selected;
        const version = ++requestVersion;
        controller?.abort();
        controller = new AbortController();
        const signal = controller.signal;
        sidebar.hidden = false;
        layout.classList.add("has-session-insight");
        resize();
        byId("date").textContent = selected.date;
        byId("model").textContent = variant.name;
        byId("forecast-value").hidden = true;
        forecast = null;
        byId("explain-button").hidden = true;
        byId("news-list").replaceChildren();
        byId("news-count").textContent = "";
        byId("news-summary").hidden = true;
        resetPart("forecast", "Obliczanie prognozy…");
        resetPart("news", "Przygotowywanie wiadomości…");
        if (fromSimulation) renderForecast(simulationForecast(selected.date));
        if (window.innerWidth <= 760) sidebar.scrollIntoView({ block: "start", behavior: "auto" });
        loadCandleIndicators(selected, signal, version);
        try {
            const data = await fetchJson(`/api/stock/${encodeURIComponent(ticker)}/session-insight`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                signal,
                body: JSON.stringify({
                    date: selected.date,
                    interval: fromSimulation ? "1d" : selected.interval,
                    model_id: model?.model_id || null,
                    include_forecast: !fromSimulation
                })
            });

            if (version !== requestVersion) return;

            if (!fromSimulation) renderForecast(data.forecast);
            showPartStatus("news", data.news);

            if (data.news.status === "ready") {
                renderNews(data.news.result);
            }

        } catch (error) {
            if (version !== requestVersion || error.name === "AbortError") return;
            for (const name of ["forecast", "news"]) {
                if (!byId(`${name}-loading`).hidden) showPartStatus(name, { status: "error", message: error.message });
            }
        }
    }

    function scheduleLoad(selected) {
        window.dispatchEvent(new Event("stock-forecast-explanation-close"));
        forecast = null;
        byId("explain-button").hidden = true;
        selection = selected;
        clearTimeout(debounce);
        requestVersion += 1;
        controller?.abort();
        byId("indicators-grid").replaceChildren();
        const intervals = { "1d": "1D", "1w": "1W", "1mo": "1M" };
        byId("indicators-title").textContent = `Wskaźniki techniczne (${intervals[selected.interval]})`;
        resetPart("indicators", "Ładowanie wskaźników…");
        if (!sidebar.hidden) {
            byId("date").textContent = selected.date;
            byId("forecast-value").hidden = true;
            byId("news-list").replaceChildren();
            byId("news-count").textContent = "";
            byId("news-summary").hidden = true;
            resetPart("forecast", "Obliczanie prognozy…");
            resetPart("news", "Przygotowywanie wiadomości…");
        }
        debounce = setTimeout(() => load(selected), 120);
    }

    window.addEventListener("stock-candle-selected", event => scheduleLoad(event.detail));
    window.addEventListener("stock-model-variant", event => {
        variant = event.detail;
        if (selection && !sidebar.hidden) scheduleLoad(selection);
    });
    window.addEventListener("stock-simulation-ready", event => {
        simulation = event.detail;
        if (tradeMode && selection && !sidebar.hidden) scheduleLoad(selection);
    });
    window.addEventListener("stock-simulation-cleared", () => {
        simulation = null;
        if (tradeMode && selection && !sidebar.hidden) scheduleLoad(selection);
    });
    window.addEventListener("stock-trade-chart-mode", event => {
        tradeMode = event.detail.active;
        if (selection && !sidebar.hidden) scheduleLoad(selection);
    });
    byId("explain-button").addEventListener("click", () => {
        if (forecast?.explanation_id) {
            if (forecast.source === "simulation") {
                window.dispatchEvent(new CustomEvent("stock-trade-chart-selected", { detail: { date: forecast.date } }));
            } else {
                window.dispatchEvent(new CustomEvent("stock-forecast-explanation", { detail: forecast }));
            }
        }
    });
    byId("close").addEventListener("click", () => {
        window.dispatchEvent(new Event("stock-forecast-explanation-close"));
        forecast = null;
        clearTimeout(debounce);
        requestVersion += 1;
        controller?.abort();
        selection = null;
        sidebar.hidden = true;
        layout.classList.remove("has-session-insight");
        resize();
    });
    window.dispatchEvent(new Event("stock-model-variant-request"));
})();
