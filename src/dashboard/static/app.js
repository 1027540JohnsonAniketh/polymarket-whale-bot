// ── Constants ─────────────────────────────────────────────────────
const REFRESH_MS = 5000;
const TRADES_PER_PAGE = 50;
const API = {
    positions: "/api/positions",
    trades: "/api/trades",
    signals: "/api/signals",
    pnlSummary: "/api/pnl/summary",
    risk: "/api/risk",
    orderbook: "/api/orderbook/latest",
    config: "/api/config",
    health: "/api/health",
};

// ── State ─────────────────────────────────────────────────────────
let currentTab = "dashboard";
let tradesPage = 0;
let tradesTotal = 0;
let refreshInterval = null;

// ── Helpers ───────────────────────────────────────────────────────

function $(id) { return document.getElementById(id); }

function formatUSD(v) {
    if (v == null) return "$0.00";
    const sign = v >= 0 ? "+" : "";
    return sign + "$" + Math.abs(v).toFixed(2);
}

function pnlColor(v) {
    if (v > 0) return "color: #22c55e";
    if (v < 0) return "color: #ef4444";
    return "color: #9ca3af";
}

function truncate(s, n) {
    if (!s) return "-";
    return s.length > n ? s.slice(0, n) + "..." : s;
}

function formatTime(iso) {
    if (!iso) return "-";
    try {
        const d = new Date(iso);
        return d.toLocaleString(undefined, {
            month: "short", day: "numeric",
            hour: "2-digit", minute: "2-digit", second: "2-digit",
        });
    } catch { return iso; }
}

function barColorClass(ratio) {
    if (ratio > 0.8) return "background: #ef4444";
    if (ratio > 0.5) return "background: #eab308";
    return "background: #22c55e";
}

function sideBadge(side) {
    const s = (side || "").toUpperCase();
    if (s === "BUY") return '<span class="badge-buy">BUY</span>';
    if (s === "SELL") return '<span class="badge-sell">SELL</span>';
    if (s === "YES") return '<span class="badge-yes">YES</span>';
    if (s === "NO") return '<span class="badge-no">NO</span>';
    return s;
}

function signalBadge(type) {
    const t = (type || "").toUpperCase();
    if (t.includes("BULLISH")) return '<span class="badge-bullish">Bullish Flow</span>';
    if (t.includes("BEARISH")) return '<span class="badge-bearish">Bearish Flow</span>';
    if (t.includes("DARK_POOL")) return '<span class="badge-dark-pool">' + t.replace(/_/g, " ") + "</span>";
    if (t.includes("CONGRESS")) return '<span class="badge-congress">' + t.replace(/_/g, " ") + "</span>";
    if (t.includes("INSIDER")) return '<span class="badge-insider">' + t.replace(/_/g, " ") + "</span>";
    return '<span class="badge-strategy">' + t + "</span>";
}

function dirArrow(dir) {
    const d = (dir || "").toUpperCase();
    if (d === "UP") return '<span class="dir-up">&#9650; UP</span>';
    if (d === "DOWN") return '<span class="dir-down">&#9660; DOWN</span>';
    return '<span class="dir-neutral">&#9644; NEUTRAL</span>';
}

function confidenceBar(v) {
    const pct = Math.round((v || 0) * 100);
    let color = "#22c55e";
    if (v < 0.4) color = "#ef4444";
    else if (v < 0.7) color = "#eab308";
    return '<span class="confidence-bar"><span class="confidence-bar-fill" style="width:' + pct + '%;background:' + color + '"></span></span>' + pct + "%";
}

async function fetchJSON(url) {
    try {
        const res = await fetch(url);
        if (!res.ok) throw new Error("HTTP " + res.status);
        return await res.json();
    } catch (err) {
        console.error("Fetch failed:", url, err);
        return null;
    }
}

// ── Tab Navigation ────────────────────────────────────────────────

document.querySelectorAll(".tab-btn").forEach(function(btn) {
    btn.addEventListener("click", function() {
        switchTab(btn.dataset.tab);
    });
});

function switchTab(tab) {
    currentTab = tab;
    document.querySelectorAll(".tab-btn").forEach(function(b) {
        b.classList.toggle("active", b.dataset.tab === tab);
    });
    document.querySelectorAll(".tab-content").forEach(function(el) {
        el.classList.toggle("hidden", el.id !== "tab-" + tab);
    });
    refreshCurrentTab();
}

// ── Dashboard Tab ─────────────────────────────────────────────────

async function refreshDashboard() {
    const [pnlData, posData, tradeData, riskData] = await Promise.all([
        fetchJSON(API.pnlSummary),
        fetchJSON(API.positions),
        fetchJSON(API.trades + "?limit=10"),
        fetchJSON(API.risk),
    ]);

    // PnL cards
    if (pnlData) {
        const today = pnlData.today || {};
        const all = pnlData.all || {};
        const todayEl = $("pnl-today");
        todayEl.textContent = formatUSD(today.total_pnl || 0);
        todayEl.style = pnlColor(today.total_pnl);

        const totalEl = $("pnl-total");
        totalEl.textContent = formatUSD(all.total_pnl || 0);
        totalEl.style = pnlColor(all.total_pnl);

        $("pnl-winrate").textContent = ((all.win_rate || 0) * 100).toFixed(1) + "%";
        $("pnl-trades").textContent = all.num_trades || 0;

        // Performance details
        renderPnLDetails(all);
    }

    // Positions
    if (posData) {
        renderPositions(posData.positions || []);
    }

    // Recent trades
    if (tradeData) {
        renderRecentTrades(tradeData.trades || []);
    }

    // Risk
    if (riskData) {
        renderRiskMetrics(riskData);
    }
}

function renderPnLDetails(all) {
    const el = $("pnl-details");
    if (!el) return;
    const rows = [
        ["Realized PnL", formatUSD(all.realized_pnl), pnlColor(all.realized_pnl)],
        ["Unrealized PnL", formatUSD(all.unrealized_pnl), pnlColor(all.unrealized_pnl)],
        ["Sharpe Ratio", (all.sharpe_ratio || 0).toFixed(2), ""],
        ["Profit Factor", all.profit_factor === Infinity ? "Inf" : (all.profit_factor || 0).toFixed(2), ""],
        ["Avg Win", formatUSD(all.avg_win), "color: #22c55e"],
        ["Avg Loss", formatUSD(all.avg_loss), "color: #ef4444"],
        ["Largest Win", formatUSD(all.largest_win), "color: #22c55e"],
        ["Largest Loss", formatUSD(all.largest_loss), "color: #ef4444"],
        ["Max Drawdown", (all.max_drawdown_pct * 100).toFixed(2) + "%", "color: #ef4444"],
    ];
    el.innerHTML = rows.map(function(r) {
        return '<div class="flex justify-between py-1 text-sm"><span class="text-gray-400">' + r[0] + '</span><span style="' + r[2] + '">' + r[1] + "</span></div>";
    }).join("");
}

function renderPositions(positions) {
    const tbody = $("positions-body");
    if (!positions.length) {
        tbody.innerHTML = '<tr><td colspan="6" class="text-center py-6 text-gray-500">No open positions</td></tr>';
        return;
    }
    tbody.innerHTML = positions.map(function(p) {
        return "<tr class='border-b border-bot-border/30'>" +
            '<td class="py-2 pr-4 text-bot-cyan">' + truncate(p.market_id, 24) + "</td>" +
            '<td class="text-center px-2">' + sideBadge(p.side) + "</td>" +
            '<td class="text-right px-2">$' + (p.entry_price || 0).toFixed(4) + "</td>" +
            '<td class="text-right px-2">$' + (p.current_price || 0).toFixed(4) + "</td>" +
            '<td class="text-right px-2">' + (p.size || 0).toFixed(2) + "</td>" +
            '<td class="text-right pl-2" style="' + pnlColor(p.unrealized_pnl) + '">' + formatUSD(p.unrealized_pnl) + "</td>" +
            "</tr>";
    }).join("");
}

function renderRecentTrades(trades) {
    const tbody = $("recent-trades-body");
    if (!trades.length) {
        tbody.innerHTML = '<tr><td colspan="6" class="text-center py-6 text-gray-500">No trades yet</td></tr>';
        return;
    }
    tbody.innerHTML = trades.map(function(t) {
        return "<tr class='border-b border-bot-border/30'>" +
            '<td class="py-2 pr-4 text-gray-400 text-xs">' + formatTime(t.timestamp) + "</td>" +
            '<td class="px-2 text-bot-cyan">' + truncate(t.market_id, 20) + "</td>" +
            '<td class="text-center px-2">' + sideBadge(t.side) + "</td>" +
            '<td class="text-right px-2">$' + (t.price || 0).toFixed(4) + "</td>" +
            '<td class="text-right px-2">' + (t.size || 0).toFixed(2) + "</td>" +
            '<td class="text-right pl-2" style="' + pnlColor(t.pnl) + '">' + formatUSD(t.pnl) + "</td>" +
            "</tr>";
    }).join("");
}

function renderRiskMetrics(risk) {
    const el = $("risk-metrics");
    if (!el) return;

    var posUtil = risk.position_utilization || 0;
    var ddPct = risk.current_drawdown_pct || 0;
    var maxDD = risk.max_drawdown_pct || 0.05;
    var ddRatio = maxDD > 0 ? ddPct / maxDD : 0;
    var expRatio = risk.max_total_exposure_usd > 0 ? risk.total_exposure / risk.max_total_exposure_usd : 0;

    var items = [
        {
            label: "Positions",
            display: risk.open_positions + " / " + risk.max_open_positions,
            ratio: posUtil,
        },
        {
            label: "Drawdown",
            display: (ddPct * 100).toFixed(2) + "% / " + (maxDD * 100).toFixed(1) + "%",
            ratio: ddRatio,
        },
        {
            label: "Exposure",
            display: "$" + risk.total_exposure.toFixed(0) + " / $" + risk.max_total_exposure_usd.toFixed(0),
            ratio: expRatio,
        },
    ];

    el.innerHTML = items.map(function(item) {
        return '<div class="mb-3">' +
            '<div class="flex justify-between text-xs mb-1"><span class="text-gray-400">' + item.label + '</span><span class="text-gray-300">' + item.display + "</span></div>" +
            '<div class="risk-bar-track"><div class="risk-bar-fill" style="width:' + Math.min(item.ratio * 100, 100) + "%;" + barColorClass(item.ratio) + '"></div></div>' +
            "</div>";
    }).join("");
}

// ── Markets Tab ───────────────────────────────────────────────────

async function refreshMarkets() {
    var data = await fetchJSON(API.orderbook + "?limit=30");
    var tbody = $("markets-body");
    if (!data || !data.snapshots || !data.snapshots.length) {
        tbody.innerHTML = '<tr><td colspan="7" class="text-center py-6 text-gray-500">No orderbook data. Run the bot to collect snapshots.</td></tr>';
        return;
    }
    tbody.innerHTML = data.snapshots.map(function(s) {
        return "<tr class='border-b border-bot-border/30'>" +
            '<td class="py-2 pr-4 text-bot-cyan">' + truncate(s.market_id, 28) + "</td>" +
            '<td class="text-right px-2 text-bot-green">$' + (s.best_bid || 0).toFixed(4) + "</td>" +
            '<td class="text-right px-2 text-bot-red">$' + (s.best_ask || 0).toFixed(4) + "</td>" +
            '<td class="text-right px-2">' + ((s.spread || 0) * 100).toFixed(2) + "%</td>" +
            '<td class="text-right px-2">' + (s.bid_depth || 0).toFixed(0) + "</td>" +
            '<td class="text-right px-2">' + (s.ask_depth || 0).toFixed(0) + "</td>" +
            '<td class="pl-4 text-gray-400 text-xs">' + formatTime(s.timestamp) + "</td>" +
            "</tr>";
    }).join("");
}

// ── Signals Tab ───────────────────────────────────────────────────

async function refreshSignals() {
    var filter = $("signal-type-filter").value;
    var url = API.signals + "?limit=50";
    if (filter) url += "&signal_type=" + filter;
    var data = await fetchJSON(url);
    var tbody = $("signals-body");
    if (!data || !data.signals || !data.signals.length) {
        tbody.innerHTML = '<tr><td colspan="5" class="text-center py-6 text-gray-500">No signals recorded.</td></tr>';
        return;
    }
    tbody.innerHTML = data.signals.map(function(s) {
        return "<tr class='border-b border-bot-border/30'>" +
            '<td class="py-2 pr-4 text-gray-400 text-xs">' + formatTime(s.timestamp) + "</td>" +
            '<td class="px-2">' + signalBadge(s.signal_type) + "</td>" +
            '<td class="text-center px-2 font-mono font-semibold">' + (s.ticker || "-") + "</td>" +
            '<td class="text-center px-2">' + dirArrow(s.direction) + "</td>" +
            '<td class="text-right pl-2">' + confidenceBar(s.confidence) + "</td>" +
            "</tr>";
    }).join("");
}

// Signal filter change triggers refresh
document.addEventListener("DOMContentLoaded", function() {
    var el = $("signal-type-filter");
    if (el) el.addEventListener("change", refreshSignals);
});

// ── Trades Tab ────────────────────────────────────────────────────

async function refreshTrades() {
    var filter = $("trade-strategy-filter").value;
    var url = API.trades + "?limit=" + TRADES_PER_PAGE + "&offset=" + (tradesPage * TRADES_PER_PAGE);
    if (filter) url += "&strategy=" + filter;

    var data = await fetchJSON(url);
    var tbody = $("trades-body");

    if (!data || !data.trades || !data.trades.length) {
        tbody.innerHTML = '<tr><td colspan="7" class="text-center py-6 text-gray-500">No trades yet</td></tr>';
        tradesTotal = 0;
        updateTradesPagination();
        return;
    }

    tradesTotal = data.total || data.trades.length;
    tbody.innerHTML = data.trades.map(function(t) {
        return "<tr class='border-b border-bot-border/30'>" +
            '<td class="py-2 pr-4 text-gray-400 text-xs">' + formatTime(t.timestamp) + "</td>" +
            '<td class="px-2 text-bot-cyan">' + truncate(t.market_id, 20) + "</td>" +
            '<td class="text-center px-2">' + sideBadge(t.side) + "</td>" +
            '<td class="text-right px-2">$' + (t.price || 0).toFixed(4) + "</td>" +
            '<td class="text-right px-2">' + (t.size || 0).toFixed(2) + "</td>" +
            '<td class="text-right px-2" style="' + pnlColor(t.pnl) + '">' + formatUSD(t.pnl) + "</td>" +
            '<td class="pl-4"><span class="badge-strategy">' + (t.strategy || "-") + "</span></td>" +
            "</tr>";
    }).join("");

    updateTradesPagination();
}

function updateTradesPagination() {
    var start = tradesPage * TRADES_PER_PAGE + 1;
    var end = Math.min(start + TRADES_PER_PAGE - 1, tradesTotal);
    $("trades-showing").textContent = tradesTotal > 0
        ? "Showing " + start + "-" + end + " of " + tradesTotal
        : "Showing 0 of 0";

    $("trades-prev").disabled = tradesPage === 0;
    $("trades-next").disabled = end >= tradesTotal;
}

document.addEventListener("DOMContentLoaded", function() {
    var prevBtn = $("trades-prev");
    var nextBtn = $("trades-next");
    var stratFilter = $("trade-strategy-filter");

    if (prevBtn) prevBtn.addEventListener("click", function() {
        if (tradesPage > 0) { tradesPage--; refreshTrades(); }
    });
    if (nextBtn) nextBtn.addEventListener("click", function() {
        if ((tradesPage + 1) * TRADES_PER_PAGE < tradesTotal) { tradesPage++; refreshTrades(); }
    });
    if (stratFilter) stratFilter.addEventListener("change", function() {
        tradesPage = 0;
        refreshTrades();
    });
});

// ── Settings Tab ──────────────────────────────────────────────────

async function refreshSettings() {
    var data = await fetchJSON(API.config);
    var el = $("settings-content");
    if (!data) {
        el.innerHTML = '<p class="text-sm text-gray-500">Failed to load config.</p>';
        return;
    }

    var sections = Object.keys(data);
    el.innerHTML = sections.map(function(section) {
        var obj = data[section];
        var rows = Object.keys(obj).map(function(key) {
            var val = obj[key];
            if (Array.isArray(val)) val = val.join(", ");
            if (typeof val === "boolean") val = val ? "true" : "false";
            if (val === null || val === undefined) val = "-";
            return '<div class="config-row"><span class="config-key">' + key + '</span><span class="config-val">' + val + "</span></div>";
        }).join("");
        return '<div class="config-card"><h4>' + section + "</h4>" + rows + "</div>";
    }).join("");
}

// ── Health Check ──────────────────────────────────────────────────

async function checkHealth() {
    var badge = $("health-badge");
    var data = await fetchJSON(API.health);
    if (data && data.status === "ok") {
        badge.textContent = "OK";
        badge.className = "text-xs px-2 py-0.5 rounded bg-green-900/50 text-green-300";
    } else {
        badge.textContent = "ERR";
        badge.className = "text-xs px-2 py-0.5 rounded bg-red-900/50 text-red-300";
    }
}

// ── Refresh Loop ──────────────────────────────────────────────────

async function refreshCurrentTab() {
    $("last-refresh").textContent = new Date().toLocaleTimeString();
    checkHealth();

    switch (currentTab) {
        case "dashboard": await refreshDashboard(); break;
        case "markets": await refreshMarkets(); break;
        case "signals": await refreshSignals(); break;
        case "trades": await refreshTrades(); break;
        case "settings": await refreshSettings(); break;
    }
}

document.addEventListener("DOMContentLoaded", function() {
    refreshCurrentTab();
    refreshInterval = setInterval(refreshCurrentTab, REFRESH_MS);
});
