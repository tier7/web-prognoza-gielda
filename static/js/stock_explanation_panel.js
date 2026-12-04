(() => {
    const byId = id => document.getElementById(id);
    const panel = byId("explanation-panel");
    if (!panel) return;
    const ticker = byId("stock-chart").dataset.ticker;
    const status = byId("explanation-status");
    const progress = byId("explanation-progress");
    const groups = { technical: "Techniczne", news: "FinBERT", market: "Rynek", sector: "Sektor", calendar: "Kalendarz", other: "Pozostałe" };
    const percent = value => `${(Number(value) * 100).toFixed(2)}%`;
    const pp = value => `${value > 0 ? "+" : ""}${(Number(value) * 100).toFixed(3)}`;
    const numeric = value => Number(value).toLocaleString("pl-PL", { maximumSignificantDigits: 6 });
    let simulation = null;
    let forecast = null;
    let source = "simulation";
    let hoveredSession = null;
    let selectedDate = null;
    let summary = null;
    let requestVersion = 0;
    let controller = null;

    function cancelRequest() {
        requestVersion += 1;
        controller?.abort();
        progress.hidden = true;
    }

    function bars(element, items, signed) {
        element.replaceChildren();
        const max = Math.max(...items.map(item => Math.abs(item.value)), 1e-12);
        for (const item of items) {
            const row = document.createElement("div");
            const heading = document.createElement("div");
            const label = document.createElement("span");
            const value = document.createElement("strong");
            const track = document.createElement("div");
            const fill = document.createElement("span");
            row.className = "explanation-row";
            heading.className = "explanation-row-heading";
            label.textContent = item.label;
            label.title = item.description || item.label;
            value.textContent = signed ? pp(item.value) : (item.value * 100).toFixed(3);
            track.className = `explanation-track${signed ? " is-signed" : ""}`;
            fill.className = item.value < 0 ? "is-negative" : "is-positive";
            fill.style.width = `${Math.abs(item.value) / max * (signed ? 50 : 100)}%`;
            fill.style.left = `${signed ? 50 + Math.min(0, item.value / max * 50) : 0}%`;
            heading.append(label, value);
            track.append(fill);
            row.append(heading, track);
            element.append(row);
        }
    }

    function dependence(feature) {
        if (!feature) return;
        const create = (name, attributes, text) => {
            const element = document.createElementNS("http://www.w3.org/2000/svg", name);
            Object.entries(attributes).forEach(([key, value]) => element.setAttribute(key, String(value)));
            if (text != null) element.textContent = text;
            return element;
        };
        const points = feature.points;
        let minX = Math.min(...points.map(point => point.value));
        let maxX = Math.max(...points.map(point => point.value));
        if (minX === maxX) { minX -= 0.5; maxX += 0.5; }
        let minY = Math.min(0, ...points.map(point => point.contribution * 100));
        let maxY = Math.max(0, ...points.map(point => point.contribution * 100));
        const padding = (maxY - minY || 0.01) * 0.15;
        minY -= padding;
        maxY += padding;
        const x = value => 45 + (value - minX) / (maxX - minX) * 270;
        const y = value => 165 - (value - minY) / (maxY - minY) * 135;
        const svg = create("svg", { viewBox: "0 0 350 210", role: "img", "aria-label": `${feature.feature}: wartość a wkład SHAP` });
        svg.append(create("line", { x1: 45, x2: 315, y1: y(0), y2: y(0), class: "explanation-zero" }));
        for (const point of points) {
            const circle = create("circle", { cx: x(point.value), cy: y(point.contribution * 100), r: 4, class: point.contribution < 0 ? "is-negative" : "is-positive" });
            circle.append(create("title", {}, `${point.date} · ${numeric(point.value)} · ${pp(point.contribution)} pp.`));
            svg.append(circle);
        }
        svg.append(
            create("text", { x: 45, y: 185 }, numeric(minX)),
            create("text", { x: 315, y: 185, "text-anchor": "end" }, numeric(maxX)),
            create("text", { x: 180, y: 205, "text-anchor": "middle" }, "Wartość cechy"),
            create("text", { x: 5, y: 20 }, "Wkład (pp.)"),
            create("text", { x: 40, y: 36, "text-anchor": "end" }, maxY.toFixed(2)),
            create("text", { x: 40, y: 166, "text-anchor": "end" }, minY.toFixed(2))
        );
        byId("explanation-dependence").replaceChildren(svg);
    }

    function render(data) {
        const local = data.scope === "session";
        byId("explanation-local").hidden = !local;
        byId("explanation-period").hidden = local;
        byId("explanation-context").textContent = local ? data.date
            : `${data.ticker} · ${data.start_date} – ${data.end_date} · próbka ${data.sample_rows}/${data.total_rows} sesji`;
        if (local) {
            byId("explanation-base").textContent = percent(data.base_value);
            byId("explanation-prediction").textContent = percent(data.prediction);
            bars(byId("explanation-contributions"), [...data.features]
                .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
                .map(item => ({ label: item.feature, value: item.contribution, description: `Wartość cechy: ${numeric(item.value)}` })), true);
        } else {
            summary = data;
            bars(byId("explanation-groups"), data.groups.map(item => ({ label: groups[item.group], value: item.importance })), false);
            const ranked = data.features.slice(0, 10);
            byId("explanation-ranking-title").textContent = `Najważniejsze cechy (${ranked.length}/${data.features.length})`;
            bars(byId("explanation-ranking"), ranked.map(item => ({ label: item.feature, value: item.importance })), false);
            byId("explanation-feature").replaceChildren(...data.features.map(item => {
                const option = document.createElement("option");
                option.value = item.feature;
                option.textContent = item.feature;
                return option;
            }));
            dependence(data.features[0]);
        }
    }

    async function load(scope) {
        cancelRequest();
        const version = requestVersion;
        controller = new AbortController();
        byId("explanation-local").hidden = true;
        byId("explanation-period").hidden = true;
        byId("explanation-session-tab").setAttribute("aria-pressed", String(scope === "session"));
        byId("explanation-period-tab").setAttribute("aria-pressed", String(scope === "period"));
        byId("explanation-context").textContent = scope === "session" ? selectedDate : "Analiza okresu symulacji";
        const context = source === "forecast" ? forecast : simulation;
        if (!context?.explanation_id) {
            status.textContent = "Ponownie wybierz świecę lub uruchom symulację, aby udostępnić dane SHAP.";
            return;
        }
        status.textContent = "Obliczanie SHAP…";
        progress.hidden = false;
        progress.value = 0;
        panel.scrollTop = 0;
        try {
            for (let attempt = 0; attempt < 360; attempt += 1) {
                const endpoint = source === "forecast" ? "forecast-explanations" : "explanations";
                const response = await fetch(`/api/stock/${encodeURIComponent(ticker)}/${endpoint}/${context.explanation_id}`, {
                    method: "POST", headers: { "Content-Type": "application/json" }, signal: controller.signal,
                    body: JSON.stringify({ scope, ...(scope === "session" ? { date: selectedDate } : {}) })
                });
                const data = await response.json();
                if (version !== requestVersion) return;
                if (!response.ok || data.status === "failed") throw new Error(data.error || "Nie udało się obliczyć SHAP.");
                if (data.status === "completed") {
                    render(data.result);
                    status.textContent = "";
                    progress.hidden = true;
                    return;
                }
                progress.max = data.total;
                progress.value = data.completed;
                status.textContent = `Obliczanie SHAP… ${data.completed}/${data.total} sesji`;
                await new Promise(resolve => setTimeout(resolve, 500));
                if (version !== requestVersion) return;
            }
            throw new Error("Obliczenia nadal trwają. Wybierz ponownie zakres, aby sprawdzić wynik.");
        } catch (error) {
            if (version !== requestVersion || error.name === "AbortError") return;
            status.textContent = error.message;
            progress.hidden = true;
        }
    }

    function openSession(session) {
        source = "simulation";
        byId("explanation-session-tab").parentElement.hidden = false;
        selectedDate = session.date;
        window.dispatchEvent(new CustomEvent("stock-explanation-mode", { detail: { active: true } }));
        load("session");
        byId("explanation-title").scrollIntoView({ block: "nearest" });
    }

    window.addEventListener("stock-simulation-ready", event => {
        cancelRequest();
        simulation = event.detail;
        summary = null;
    });
    window.addEventListener("stock-simulation-cleared", () => {
        if (source === "simulation") cancelRequest();
        simulation = null;
        hoveredSession = null;
    });
    window.addEventListener("stock-forecast-explanation", event => {
        source = "forecast";
        forecast = event.detail;
        selectedDate = forecast.date;
        summary = null;
        byId("explanation-session-tab").parentElement.hidden = true;
        window.dispatchEvent(new CustomEvent("stock-explanation-mode", { detail: { active: true, source } }));
        load("session");
        byId("explanation-title").scrollIntoView({ block: "nearest" });
    });
    window.addEventListener("stock-forecast-explanation-close", () => {
        if (source !== "forecast") return;
        cancelRequest();
        forecast = null;
        window.dispatchEvent(new CustomEvent("stock-explanation-mode", { detail: { active: false } }));
    });
    window.addEventListener("stock-trade-chart-session", event => { hoveredSession = event.detail; });
    window.addEventListener("stock-trade-chart-selected", event => openSession(event.detail));
    window.addEventListener("stock-trade-chart-mode", event => { if (!event.detail.active) cancelRequest(); });
    byId("explain-session-button").addEventListener("click", () => { if (hoveredSession) openSession(hoveredSession); });
    byId("explanation-session-tab").addEventListener("click", () => load("session"));
    byId("explanation-period-tab").addEventListener("click", () => load("period"));
    byId("explanation-feature").addEventListener("change", event => dependence(summary?.features.find(item => item.feature === event.target.value)));
    byId("explanation-back").addEventListener("click", () => {
        cancelRequest();
        window.dispatchEvent(new CustomEvent("stock-explanation-mode", { detail: { active: false } }));
    });
})();
