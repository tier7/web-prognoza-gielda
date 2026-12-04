const chartElement = document.getElementById("stock-chart");
const stockChartCardElement = document.querySelector(".stock-layout .chart-card");
const stockToolsElement = document.querySelector(".stock-tools");
let stockLayoutResizeObserver = null;

function syncStockToolsHeight() {
    if (!stockChartCardElement || !stockToolsElement) {
        return;
    }

    if (window.innerWidth <= 760) {
        stockToolsElement.style.removeProperty("height");
        document.querySelector(".session-insight-card")?.style.removeProperty("height");
        return;
    }

    const panelTop = Math.max(20, stockToolsElement.getBoundingClientRect().top);
    const availableHeight = Math.max(380, window.innerHeight - panelTop - 20);
    stockToolsElement.style.height = `${Math.min(stockChartCardElement.offsetHeight, availableHeight)}px`;
    const insight = document.querySelector(".session-insight-card");
    if (insight) {
        if (window.innerWidth > 1150) insight.style.height = stockToolsElement.style.height;
        else insight.style.removeProperty("height");
    }
}

if (chartElement) {
    const ticker = chartElement.dataset.ticker;
    const chart = LightweightCharts.createChart(chartElement, {
        width: chartElement.clientWidth,
        height: 650,

        layout: {
            background: {
                type: "solid",
                color: "#0b0e11"
            },
            textColor: "#d1d4dc"
        },

        grid: {
            vertLines: {
                color: "#1e2329"
            },
            horzLines: {
                color: "#1e2329"
            }
        },

        rightPriceScale: {
            borderColor: "#2b3139",
            scaleMargins: {
                top: 0.08,
                bottom: 0.08
            }
        },

        timeScale: {
            borderColor: "#2b3139",
            timeVisible: true,
            secondsVisible: false,
            minBarSpacing: 0.01,
            rightOffset: 3
        },

        crosshair: {
            mode: LightweightCharts.CrosshairMode.Normal
        },

        handleScroll: {
            mouseWheel: true,
            pressedMouseMove: true,
            horzTouchDrag: true,
            vertTouchDrag: false
        },

        handleScale: {
            axisPressedMouseMove: true,
            mouseWheel: true,
            pinch: true
        }
    });

    const candleOptions = {
        upColor: "#0ecb81",
        downColor: "#f6465d",
        borderUpColor: "#0ecb81",
        borderDownColor: "#f6465d",
        wickUpColor: "#0ecb81",
        wickDownColor: "#f6465d"
    };

    const candleSeries = chart.addSeries
        ? chart.addSeries(LightweightCharts.CandlestickSeries, candleOptions)
        : chart.addCandlestickSeries(candleOptions);

    const tooltip = document.createElement("div");
    let suppressTooltipAfterLayout = false;
    window.addEventListener("stock-session-insight-layout", () => {
        suppressTooltipAfterLayout = true;
        tooltip.style.display = "none";
    });
    chartElement.addEventListener("mousemove", () => { suppressTooltipAfterLayout = false; });
    tooltip.className = "chart-tooltip";
    chartElement.appendChild(tooltip);
    const chartLegend = document.getElementById("chart-legend");

    let currentInterval = "1d";
    let simulationChartActive = false;
    let simulationChart = null;
    let lastRange = "1Y";
    let candlesRequest = 0;
    let tradeMarkers = null;
    let selectedSessionDate = null;
    const indicatorsCache = {};
    const indicatorSeries = {};
    const indicatorDefinitions = {
        sma_12: ["sma_12"],
        sma_26: ["sma_26"],
        ema_12: ["ema_12"],
        ema_26: ["ema_26"],
        bollinger_bands: ["bollinger_upper", "bollinger_mid", "bollinger_lower"]
    };
    const indicatorStyles = {
        sma_12: {
            color: "#f0b90b",
            lineWidth: 2
        },
        sma_26: {
            color: "#f6465d",
            lineWidth: 2
        },
        ema_12: {
            color: "#0ecb81",
            lineWidth: 2
        },
        ema_26: {
            color: "#3f8cff",
            lineWidth: 2
        },
        bollinger_upper: {
            color: "#b7c0cc",
            lineWidth: 1
        },
        bollinger_mid: {
            color: "#f0b90b",
            lineWidth: 1
        },
        bollinger_lower: {
            color: "#b7c0cc",
            lineWidth: 1
        }
    };
    const indicatorLegendLabels = {
        sma_12: "Średnia krocząca z 12 sesji",
        sma_26: "Średnia krocząca z 26 sesji",
        ema_12: "Wykładnicza średnia krocząca z 12 sesji",
        ema_26: "Wykładnicza średnia krocząca z 26 sesji",
        bollinger_upper: "Bollinger górne pasmo",
        bollinger_mid: "Bollinger średnia z 20 sesji",
        bollinger_lower: "Bollinger dolne pasmo"
    };

    function updateIndicatorLegend() {
        if (!chartLegend) {
            return;
        }

        chartLegend.replaceChildren();

        Object.values(indicatorSeries).flat().forEach(item => {
            const style = indicatorStyles[item.name] || {};
            const legendItem = document.createElement("span");
            const legendLine = document.createElement("span");
            const legendLabel = document.createElement("span");

            legendItem.className = "chart-legend-item";
            legendLine.className = "chart-legend-line";
            legendLine.style.borderTopColor = style.color || "#b7c0cc";
            legendLine.style.borderTopWidth = `${style.lineWidth || 2}px`;
            legendLabel.textContent = indicatorLegendLabels[item.name] || item.name;

            legendItem.append(legendLine, legendLabel);
            chartLegend.appendChild(legendItem);
        });
    }

    function createLineSeries(options) {
        return chart.addSeries
            ? chart.addSeries(LightweightCharts.LineSeries, options)
            : chart.addLineSeries(options);
    }

    function removeLineSeries(series) {
        if (chart.removeSeries) {
            chart.removeSeries(series);
            return;
        }

        series.setData([]);
    }
    function formatPrice(value) {
        if (value === undefined || value === null) {
            return "-";
        }

        return Number(value).toFixed(2);
    }

    chart.subscribeCrosshairMove(param => {
        if (suppressTooltipAfterLayout) {
            tooltip.style.display = "none";
            return;
        }
        if (
            !param.point ||
            param.point.x < 0 ||
            param.point.y < 0 ||
            param.point.x > chartElement.clientWidth ||
            param.point.y > chartElement.clientHeight
        ) {
            tooltip.style.display = "none";
            return;
        }

        const candle = param.seriesData.get(candleSeries);

        if (!candle) {
            tooltip.style.display = "none";
            return;
        }

        if (simulationChartActive && selectedSessionDate !== candle.time) {
            selectedSessionDate = candle.time;
            const session = simulationChart.sessions.get(candle.time);
            if (session) window.dispatchEvent(new CustomEvent("stock-trade-chart-session", { detail: session }));
        }

        tooltip.innerHTML = `
            <strong>${candle.time}</strong><br>
            Open: ${formatPrice(candle.open)}<br>
            High: ${formatPrice(candle.high)}<br>
            Low: ${formatPrice(candle.low)}<br>
            Close: ${formatPrice(candle.close)}
        `;
        if (simulationChartActive && simulationChart) {
            for (const trade of simulationChart.trades.filter(item => item.date === candle.time)) {
                const label = trade.type === "BUY" ? "Kupno" : "Sprzedaż";
                tooltip.innerHTML += `<br>${label}: ${formatPrice(trade.price)} · prowizja ${formatPrice(trade.fee)}`;
            }
        }
        tooltip.style.display = "block";

        let left = param.point.x + 15;
        let top = param.point.y + 15;

        if (left + 170 > chartElement.clientWidth) {
            left = param.point.x - 180;
        }

        if (top + tooltip.offsetHeight > chartElement.clientHeight) {
            top = Math.max(0, param.point.y - tooltip.offsetHeight - 10);
        }

        tooltip.style.left = `${left}px`;
        tooltip.style.top = `${top}px`;
        tooltip.style.display = "block";
    });

    chart.subscribeClick(param => {
        const candle = param.seriesData.get(candleSeries);
        if (!candle) return;
        const time = candle.time;
        const date = typeof time === "string" ? time : typeof time === "number"
            ? new Date(time * 1000).toISOString().slice(0, 10)
            : `${time.year}-${String(time.month).padStart(2, "0")}-${String(time.day).padStart(2, "0")}`;
        window.dispatchEvent(new CustomEvent("stock-candle-selected", {
            detail: { date, interval: simulationChartActive ? "1d" : currentInterval }
        }));
        if (!simulationChartActive) return;
        const session = candle && simulationChart.sessions.get(candle.time);
        if (session) window.dispatchEvent(new CustomEvent("stock-trade-chart-selected", { detail: session }));
    });

    const rangeConfig = {
        "1M": {
            interval: "1d",
            days: 30
        },
        "6M": {
            interval: "1d",
            days: 180
        },
        "1Y": {
            interval: "1d",
            days: 365
        },
        "5Y": {
            interval: "1w",
            days: 365 * 5
        },
        "ALL": {
            interval: "1mo",
            days: null
        }};

    const intervalLabels = {
    "1d": "1D",
    "1w": "1W",
    "1mo": "1M"
    };

    const rangeLabel = document.getElementById("chart-range-label");
    const candleLabel = document.getElementById("chart-candle-label");

    function updateChartLabels(range, interval) {
        if (rangeLabel) {
            rangeLabel.textContent = `Widok: ${range}`;
            rangeLabel.style.display = "inline";
        }

        if (candleLabel) {
            candleLabel.textContent = `Świece: ${intervalLabels[interval]}`;
            candleLabel.style.display = "inline";
        }
    }

    function hideRangeLabel() {
        if (!rangeLabel) {
            return;
        }

        rangeLabel.style.display = "none";
    }
    chartElement.addEventListener("wheel", hideRangeLabel, {
        passive: true
    });

    chartElement.addEventListener("mousedown", hideRangeLabel);

    chartElement.addEventListener("touchstart", hideRangeLabel, {
        passive: true
    });

    function setVisibleDays(data, days) {
        if (!data || data.length === 0) {
            return;
        }

        const lastIndex = data.length - 1;
        const lastDate = new Date(data[lastIndex].time);

        const startDate = new Date(lastDate);
        startDate.setDate(startDate.getDate() - days);

        let fromIndex = data.findIndex(candle => {
            return new Date(candle.time) >= startDate;
        });

        if (fromIndex === -1) {
            fromIndex = 0;
        }

        chart.timeScale().setVisibleLogicalRange({
            from: fromIndex,
            to: lastIndex
        });
    }

    function loadCandles(range) {
        const config = rangeConfig[range];

        if (!config) {
            return;
        }

        const requestId = ++candlesRequest;
        lastRange = range;
        updateChartLabels(range, config.interval);

        fetch(`/api/stock/${ticker}/candles?interval=${config.interval}`)
            .then(response => {
                if (!response.ok) {
                    throw new Error("Nie udało się pobrać danych dla tego tickera");
                }

                return response.json();
            })
            .then(data => {
                if (simulationChartActive || requestId !== candlesRequest) return;
                currentInterval = config.interval;
                candleSeries.setData(data);

                if (range === "ALL") {
                    chart.timeScale().fitContent();
                } else {
                    setVisibleDays(data, config.days);
                }

                refreshActiveIndicators();
            })
            .catch(error => {
                if (simulationChartActive || requestId !== candlesRequest) return;
                console.error("Chart data loading error:", error);
                chartElement.innerHTML = "<p style='color: white;'>Nie znaleziono danych dla tego tickera.</p>";
            });
    }

    function loadIndicators(interval) {
        if (indicatorsCache[interval]) {
            return Promise.resolve(indicatorsCache[interval]);
        }

        return fetch(`/api/stock/${ticker}/indicators?interval=${interval}`, {
            cache: "no-store"
        })
            .then(response => {
                if (!response.ok) {
                    throw new Error("Nie udało się pobrać wskaźników");
                }

                return response.json();
            })
            .then(data => {
                indicatorsCache[interval] = data;
                return indicatorsCache[interval];
            })
            .catch(error => {
                console.error("Indicators loading error:", error);
                return null;
            });
    }

    function toggleIndicator(indicatorName, button) {
        if (indicatorSeries[indicatorName]) {
            indicatorSeries[indicatorName].forEach(item => {
                removeLineSeries(item.series);
            });

            delete indicatorSeries[indicatorName];
            updateIndicatorLegend();
            button.classList.remove("active");
            return;
        }

        button.classList.add("loading");

        loadIndicators(currentInterval).then(data => {
            if (simulationChartActive) return;
            const seriesNames = indicatorDefinitions[indicatorName] || [indicatorName];

            if (!data || seriesNames.some(seriesName => !data[seriesName])) {
                return;
            }

            indicatorSeries[indicatorName] = seriesNames.map(seriesName => {
                const lineSeries = createLineSeries(indicatorStyles[seriesName] || {});
                lineSeries.setData(data[seriesName]);

                return {
                    name: seriesName,
                    series: lineSeries
                };
            });

            updateIndicatorLegend();
            button.classList.add("active");
        }).finally(() => {
            button.classList.remove("loading");
        });
    }

    function refreshActiveIndicators() {
        if (simulationChartActive) return;
        const activeIndicatorNames = Object.keys(indicatorSeries);

        if (activeIndicatorNames.length === 0) {
            return;
        }

        loadIndicators(currentInterval).then(data => {
            if (!data || simulationChartActive) {
                return;
            }

            activeIndicatorNames.forEach(indicatorName => {
                indicatorSeries[indicatorName].forEach(item => {
                    if (data[item.name]) {
                        item.series.setData(data[item.name]);
                    }
                });
            });
        });
    }

    const buttons = document.querySelectorAll(".range-buttons button");

    buttons.forEach(button => {
        button.addEventListener("click", () => {
            const range = button.dataset.range;

            buttons.forEach(btn => btn.classList.remove("active"));
            button.classList.add("active");

            loadCandles(range);
        });
    });

    const indicatorButtons = document.querySelectorAll(".indicator-tabs button[data-indicator]");

    function setTradeMarkers(trades) {
        const markers = trades.map(trade => ({
            time: trade.date,
            position: trade.type === "BUY" ? "belowBar" : "aboveBar",
            color: trade.type === "BUY" ? "#0ecb81" : "#f6465d",
            shape: trade.type === "BUY" ? "arrowUp" : "arrowDown",
            text: trade.type === "BUY" ? "KUP" : "SPRZEDAJ"
        }));
        if (LightweightCharts.createSeriesMarkers) {
            if (!tradeMarkers) tradeMarkers = LightweightCharts.createSeriesMarkers(candleSeries, []);
            tradeMarkers.setMarkers(markers);
        } else if (candleSeries.setMarkers) candleSeries.setMarkers(markers);
    }

    const tradeChartControls = document.getElementById("trade-chart-controls");
    const tradeChartToggle = document.getElementById("trade-chart-toggle");

    function resetTradeChart() {
        if (!simulationChartActive) return;
        simulationChartActive = false;
        selectedSessionDate = null;
        tooltip.style.display = "none";
        stockChartCardElement.classList.remove("is-trade-preview");
        setTradeMarkers([]);
        buttons.forEach(button => { button.disabled = false; });
        indicatorButtons.forEach(button => { button.disabled = false; });
        Object.values(indicatorSeries).flat().forEach(item => item.series.applyOptions({ visible: true }));
        chartLegend.hidden = false;
        loadCandles(lastRange);
        window.dispatchEvent(new CustomEvent("stock-trade-chart-mode", { detail: { active: false } }));
    }

    window.addEventListener("stock-simulation-cleared", () => {
        resetTradeChart();
        simulationChart = null;
        tradeChartControls.hidden = true;
    });
    window.addEventListener("stock-trade-chart-reset", resetTradeChart);
    window.addEventListener("stock-simulation-ready", event => {
        resetTradeChart();
        const result = event.detail;
        simulationChart = {
            candles: result.trade_chart?.candles || [],
            trades: result.model_summary.trades || [],
            sessions: new Map((result.trade_chart?.sessions || []).map(session => [session.date, session]))
        };
        tradeChartControls.hidden = false;
        tradeChartToggle.disabled = !simulationChart.candles.length;
        tradeChartToggle.title = simulationChart.candles.length ? "" : "Brak świec dla zakresu symulacji";
    });
    tradeChartToggle.addEventListener("click", () => {
        if (simulationChartActive) return;
        if (!simulationChart?.candles.length) return;
        simulationChartActive = true;
        candlesRequest += 1;
        stockChartCardElement.classList.add("is-trade-preview");
        tooltip.style.display = "none";
        buttons.forEach(button => { button.disabled = true; });
        indicatorButtons.forEach(button => { button.disabled = true; });
        Object.values(indicatorSeries).flat().forEach(item => {
            item.series.applyOptions({ visible: false });
            item.series.setData([]);
        });
        chartLegend.hidden = true;
        candleSeries.setData(simulationChart.candles);
        setTradeMarkers(simulationChart.trades);
        updateChartLabels("Symulacja", "1d");
        chart.timeScale().setVisibleLogicalRange({ from: -2, to: simulationChart.candles.length + 1 });
        window.dispatchEvent(new CustomEvent("stock-trade-chart-mode", { detail: { active: true } }));
        const firstDate = simulationChart.candles[0].time;
        const session = simulationChart.sessions.get(firstDate);
        if (session) {
            selectedSessionDate = firstDate;
            window.dispatchEvent(new CustomEvent("stock-trade-chart-session", { detail: session }));
        }
        stockChartCardElement.scrollIntoView({ block: "nearest" });
    });
    document.getElementById("trade-chart-back").addEventListener("click", resetTradeChart);

    indicatorButtons.forEach(button => {
        button.addEventListener("click", event => {
            event.preventDefault();
            toggleIndicator(button.dataset.indicator, button);
        });
    });

    const defaultRange = "1Y";
    const defaultButton = document.querySelector(`.range-buttons button[data-range="${defaultRange}"]`);

    if (defaultButton) {
        defaultButton.classList.add("active");
    }

    loadCandles(defaultRange);
    syncStockToolsHeight();
    window.addEventListener("scroll", syncStockToolsHeight, { passive: true });

    if (typeof ResizeObserver !== "undefined" && stockChartCardElement) {
        stockLayoutResizeObserver = new ResizeObserver(syncStockToolsHeight);
        stockLayoutResizeObserver.observe(stockChartCardElement);
    }

    window.addEventListener("resize", () => {
        syncStockToolsHeight();

        chart.applyOptions({
            width: chartElement.clientWidth
        });
    });
}
