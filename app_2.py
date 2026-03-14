"""
app.py  –  Stock Market Trend Analyzer
Run:  python app.py
Open: http://127.0.0.1:8050
"""

# ── Standard library ──────────────────────────────────────────────────────────
import traceback

# ── Third-party ───────────────────────────────────────────────────────────────
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import dash
from dash import dcc, html, Input, Output, State, callback_context

# ── Local modules ─────────────────────────────────────────────────────────────
from data_fetcher    import fetch_stock_data, get_ticker_info
from indicators      import compute_all_indicators
from signal_generator import generate_signal


# ═══════════════════════════════════════════════════════════════════════════════
#  DESIGN TOKENS  (dark terminal / trading-terminal aesthetic)
# ═══════════════════════════════════════════════════════════════════════════════

C = {
    "bg":          "#0a0e17",
    "surface":     "#111827",
    "surface2":    "#1a2236",
    "border":      "#1e2d45",
    "accent":      "#00d4ff",
    "accent2":     "#7c3aed",
    "green":       "#00e676",
    "red":         "#ff1744",
    "yellow":      "#ffd600",
    "text":        "#e2e8f0",
    "text_muted":  "#64748b",
    "ma50":        "#f59e0b",
    "ma200":       "#818cf8",
    "macd_line":   "#00d4ff",
    "macd_sig":    "#f97316",
    "macd_hist_p": "#00e676",
    "macd_hist_n": "#ff1744",
    "bb_band":     "rgba(124,58,237,0.15)",
    "bb_line":     "rgba(124,58,237,0.5)",
    "candle_up":   "#00e676",
    "candle_down": "#ff1744",
}

FONT_MONO = "'JetBrains Mono', 'Fira Code', 'Courier New', monospace"
FONT_SANS = "'Space Grotesk', 'Segoe UI', sans-serif"

POPULAR_TICKERS = [
    {"label": "Apple (AAPL)",        "value": "AAPL"},
    {"label": "Tesla (TSLA)",        "value": "TSLA"},
    {"label": "Microsoft (MSFT)",    "value": "MSFT"},
    {"label": "NVIDIA (NVDA)",       "value": "NVDA"},
    {"label": "Amazon (AMZN)",       "value": "AMZN"},
    {"label": "Reliance (RELIANCE.NS)", "value": "RELIANCE.NS"},
    {"label": "TCS (TCS.NS)",        "value": "TCS.NS"},
    {"label": "Infosys (INFY.NS)",   "value": "INFY.NS"},
]

TIMEFRAMES = ["1M", "3M", "6M", "1Y", "2Y", "5Y"]


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOTLY TEMPLATE
# ═══════════════════════════════════════════════════════════════════════════════

def dark_layout_defaults(**extra) -> dict:
    base = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=C["surface"],
        font=dict(family=FONT_MONO, color=C["text"], size=11),
        margin=dict(l=12, r=12, t=36, b=12),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor=C["border"],
            borderwidth=1,
            font=dict(size=11),
        ),
        xaxis=dict(
            gridcolor=C["border"],
            linecolor=C["border"],
            tickfont=dict(size=10),
            showspikes=True,
            spikecolor=C["accent"],
            spikethickness=1,
        ),
        yaxis=dict(
            gridcolor=C["border"],
            linecolor=C["border"],
            tickfont=dict(size=10),
            showspikes=True,
            spikecolor=C["accent"],
            spikethickness=1,
        ),
        hoverlabel=dict(
            bgcolor=C["surface2"],
            bordercolor=C["border"],
            font=dict(family=FONT_MONO, size=11),
        ),
    )
    base.update(extra)
    return base


# ═══════════════════════════════════════════════════════════════════════════════
#  CHART BUILDERS
# ═══════════════════════════════════════════════════════════════════════════════

def build_main_chart(df: pd.DataFrame, show_ma: bool, show_bb: bool, ticker: str) -> go.Figure:
    """Candlestick + optional MA lines + optional Bollinger Bands."""
    fig = go.Figure()

    # Bollinger Bands (behind candles)
    if show_bb and "BB_Upper" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_Upper"],
            name="BB Upper", line=dict(color=C["bb_line"], width=1, dash="dot"),
            fill=None, mode="lines",
        ))
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_Lower"],
            name="BB Lower", line=dict(color=C["bb_line"], width=1, dash="dot"),
            fill="tonexty", fillcolor=C["bb_band"], mode="lines",
        ))

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"], high=df["High"],
        low=df["Low"],   close=df["Close"],
        name=ticker,
        increasing=dict(line=dict(color=C["candle_up"],   width=1), fillcolor=C["candle_up"]),
        decreasing=dict(line=dict(color=C["candle_down"], width=1), fillcolor=C["candle_down"]),
    ))

    # Moving Averages
    if show_ma and "MA50" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["MA50"],
            name="MA 50",  line=dict(color=C["ma50"],  width=1.5),
        ))
        fig.add_trace(go.Scatter(
            x=df.index, y=df["MA200"],
            name="MA 200", line=dict(color=C["ma200"], width=1.5),
        ))

    layout = dark_layout_defaults(
        title=dict(text=f"<b>{ticker}</b> — Price", font=dict(size=14)),
        xaxis_rangeslider_visible=False,
    )
    layout["xaxis"]["type"] = "date"
    fig.update_layout(**layout)
    return fig


def build_rsi_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    # Overbought / oversold bands
    for level, lbl, clr in [(70, "Overbought 70", C["red"]), (30, "Oversold 30", C["green"])]:
        fig.add_hline(
            y=level, line_dash="dash", line_color=clr, line_width=1, opacity=0.6,
            annotation_text=lbl, annotation_font_size=10,
            annotation_font_color=clr,
        )
    # Neutral zone fill
    fig.add_hrect(y0=30, y1=70, fillcolor="rgba(255,255,255,0.02)", line_width=0)

    if "RSI" in df.columns:
        rsi = df["RSI"]
        # Colour by zone
        colors = [
            C["red"] if v > 70 else C["green"] if v < 30 else C["accent"]
            for v in rsi.fillna(50)
        ]
        fig.add_trace(go.Scatter(
            x=df.index, y=rsi,
            name="RSI (14)",
            line=dict(color=C["accent"], width=2),
            fill="tozeroy",
            fillcolor="rgba(0,212,255,0.06)",
        ))

    layout = dark_layout_defaults(
        title=dict(text="<b>RSI</b> (14)", font=dict(size=13)),
        yaxis=dict(range=[0, 100], gridcolor=C["border"], linecolor=C["border"]),
    )
    fig.update_layout(**layout)
    return fig


def build_macd_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    if "MACD" in df.columns:
        hist   = df["MACD_Hist"]
        colors = [C["macd_hist_p"] if v >= 0 else C["macd_hist_n"] for v in hist.fillna(0)]

        fig.add_trace(go.Bar(
            x=df.index, y=hist,
            name="Histogram",
            marker_color=colors,
            opacity=0.7,
        ))
        fig.add_trace(go.Scatter(
            x=df.index, y=df["MACD"],
            name="MACD", line=dict(color=C["macd_line"], width=2),
        ))
        fig.add_trace(go.Scatter(
            x=df.index, y=df["MACD_Signal"],
            name="Signal", line=dict(color=C["macd_sig"], width=1.5, dash="dot"),
        ))

    fig.update_layout(**dark_layout_defaults(
        title=dict(text="<b>MACD</b>", font=dict(size=13)),
        barmode="relative",
    ))
    return fig


def build_volume_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    if "Volume" in df.columns and "Close" in df.columns:
        colors = []
        closes = df["Close"].values
        for i in range(len(closes)):
            if i == 0:
                colors.append(C["accent"])
            else:
                colors.append(C["candle_up"] if closes[i] >= closes[i-1] else C["candle_down"])

        fig.add_trace(go.Bar(
            x=df.index, y=df["Volume"],
            name="Volume",
            marker_color=colors,
            opacity=0.65,
        ))

    fig.update_layout(**dark_layout_defaults(
        title=dict(text="<b>Volume</b>", font=dict(size=13)),
    ))
    return fig


EMPTY_FIG = go.Figure().update_layout(**dark_layout_defaults())


# ═══════════════════════════════════════════════════════════════════════════════
#  SIGNAL BADGE COMPONENT
# ═══════════════════════════════════════════════════════════════════════════════

def signal_badge(signal_dict: dict) -> html.Div:
    signal     = signal_dict.get("signal",     "HOLD")
    confidence = signal_dict.get("confidence", 0)
    reasons    = signal_dict.get("reasons",    [])
    latest     = signal_dict.get("latest",     {})

    colour_map = {"BUY": C["green"], "SELL": C["red"], "HOLD": C["yellow"]}
    icon_map   = {"BUY": "▲", "SELL": "▼", "HOLD": "◆"}
    sig_color  = colour_map.get(signal, C["yellow"])
    sig_icon   = icon_map.get(signal, "◆")

    # Indicator pills
    pill_items = []
    for k, v in latest.items():
        pill_items.append(html.Span(
            f"{k}: {v}",
            style={
                "background":    C["surface2"],
                "border":        f"1px solid {C['border']}",
                "borderRadius":  "4px",
                "padding":       "3px 8px",
                "fontSize":      "11px",
                "fontFamily":    FONT_MONO,
                "color":         C["text_muted"],
                "marginRight":   "6px",
                "marginBottom":  "6px",
                "display":       "inline-block",
            }
        ))

    reason_items = [
        html.Li(r, style={"marginBottom": "4px", "color": C["text_muted"], "fontSize": "12px"})
        for r in reasons
    ]

    return html.Div([
        # Big signal label
        html.Div([
            html.Span(sig_icon + " ", style={"fontSize": "28px"}),
            html.Span(signal, style={"fontSize": "32px", "fontWeight": "800", "letterSpacing": "3px"}),
        ], style={"color": sig_color, "fontFamily": FONT_MONO, "marginBottom": "8px"}),

        # Confidence bar
        html.Div([
            html.Span("Confidence  ", style={"fontSize": "11px", "color": C["text_muted"]}),
            html.Span(f"{confidence}%", style={"fontSize": "11px", "color": sig_color, "fontFamily": FONT_MONO}),
            html.Div(style={
                "marginTop": "4px", "height": "4px", "background": C["border"],
                "borderRadius": "2px", "overflow": "hidden",
            }, children=[
                html.Div(style={
                    "width": f"{confidence}%", "height": "100%",
                    "background": sig_color, "transition": "width 0.5s ease",
                })
            ]),
        ], style={"marginBottom": "12px"}),

        # Latest indicators
        html.Div(pill_items, style={"marginBottom": "10px"}),

        # Reasons
        html.Ul(reason_items, style={"paddingLeft": "16px", "margin": "0"}),

    ], style={
        "background":    C["surface"],
        "border":        f"1px solid {sig_color}",
        "borderRadius":  "8px",
        "padding":       "18px 20px",
        "boxShadow":     f"0 0 20px {sig_color}22",
    })


# ═══════════════════════════════════════════════════════════════════════════════
#  APP LAYOUT
# ═══════════════════════════════════════════════════════════════════════════════

external_stylesheets = [
    "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;600&family=Space+Grotesk:wght@400;600;700;800&display=swap"
]

app = dash.Dash(
    __name__,
    external_stylesheets=external_stylesheets,
    title="Stock Trend Analyzer",
    suppress_callback_exceptions=True,
)

# ── Shared style helpers ──────────────────────────────────────────────────────

CARD = {
    "background":   C["surface"],
    "border":       f"1px solid {C['border']}",
    "borderRadius": "8px",
    "padding":      "16px",
    "marginBottom": "14px",
}

LABEL_STYLE = {
    "fontSize":     "10px",
    "fontFamily":   FONT_MONO,
    "color":        C["text_muted"],
    "textTransform":"uppercase",
    "letterSpacing":"1.5px",
    "marginBottom": "6px",
    "display":      "block",
}

INPUT_STYLE = {
    "background":   C["surface2"],
    "border":       f"1px solid {C['border']}",
    "borderRadius": "6px",
    "color":        C["text"],
    "fontFamily":   FONT_MONO,
    "fontSize":     "13px",
    "padding":      "8px 12px",
    "width":        "100%",
    "boxSizing":    "border-box",
    "outline":      "none",
}

BTN_STYLE = {
    "background":    C["accent"],
    "color":         C["bg"],
    "border":        "none",
    "borderRadius":  "6px",
    "padding":       "10px 24px",
    "fontFamily":    FONT_MONO,
    "fontWeight":    "700",
    "fontSize":      "12px",
    "letterSpacing": "1px",
    "cursor":        "pointer",
    "width":         "100%",
    "marginTop":     "4px",
}


def tf_button(label: str, active: bool) -> html.Button:
    return html.Button(
        label,
        id={"type": "tf-btn", "index": label},
        n_clicks=0,
        style={
            "background":    C["accent"] if active else C["surface2"],
            "color":         C["bg"]     if active else C["text_muted"],
            "border":        f"1px solid {C['accent'] if active else C['border']}",
            "borderRadius":  "4px",
            "padding":       "5px 12px",
            "fontFamily":    FONT_MONO,
            "fontSize":      "11px",
            "cursor":        "pointer",
            "fontWeight":    "600" if active else "400",
            "marginRight":   "4px",
            "marginBottom":  "4px",
        }
    )


app.layout = html.Div([

    # ── Google Fonts (backup inline) ─────────────────────────────────────────
    # Header ──────────────────────────────────────────────────────────────────
    html.Div([
        html.Div([
            html.Span("◈ ", style={"color": C["accent"], "fontSize": "22px"}),
            html.Span("STOCK TREND ANALYZER", style={
                "fontFamily":    FONT_MONO,
                "fontWeight":    "600",
                "fontSize":      "18px",
                "letterSpacing": "4px",
                "color":         C["text"],
            }),
        ]),
        html.Div("Technical Analysis Dashboard  |  Not financial advice",
            style={"fontFamily": FONT_MONO, "fontSize": "10px", "color": C["text_muted"],
                   "letterSpacing": "1px", "marginTop": "3px"}),
    ], style={
        "borderBottom": f"1px solid {C['border']}",
        "padding":      "16px 24px 14px",
        "display":      "flex",
        "alignItems":   "center",
        "justifyContent": "space-between",
        "background":   C["surface"],
        "marginBottom": "0",
    }),

    # ── Body ─────────────────────────────────────────────────────────────────
    html.Div([

        # LEFT SIDEBAR ───────────────────────────────────────────────────────
        html.Div([

            # Ticker input
            html.Div([
                html.Label("Ticker Symbol", style=LABEL_STYLE),
                dcc.Dropdown(
                    id="ticker-dropdown",
                    options=POPULAR_TICKERS,
                    value="AAPL",
                    clearable=False,
                    searchable=True,
                    style={
                        "background": C["surface2"],
                        "border":     f"1px solid {C['border']}",
                        "color":      C["text"],
                    },
                    className="dark-dropdown",
                ),
                html.Div("or type any ticker below", style={
                    "fontSize": "9px", "color": C["text_muted"],
                    "fontFamily": FONT_MONO, "margin": "6px 0 4px",
                }),
                dcc.Input(
                    id="ticker-input",
                    type="text",
                    placeholder="e.g. GOOGL, NFLX, HDFCBANK.NS",
                    debounce=True,
                    style=INPUT_STYLE,
                ),
            ], style=CARD),

            # Time range
            html.Div([
                html.Label("Time Range", style=LABEL_STYLE),
                html.Div(
                    [tf_button(tf, tf == "6M") for tf in TIMEFRAMES],
                    id="tf-buttons-container",
                    style={"display": "flex", "flexWrap": "wrap"},
                ),
                dcc.Store(id="selected-tf", data="6M"),
            ], style=CARD),

            # Overlay toggles
            html.Div([
                html.Label("Overlays", style=LABEL_STYLE),
                dcc.Checklist(
                    id="overlays",
                    options=[
                        {"label": "  MA50 / MA200",     "value": "ma"},
                        {"label": "  Bollinger Bands",  "value": "bb"},
                    ],
                    value=["ma"],
                    labelStyle={"display": "block", "fontFamily": FONT_MONO,
                                "fontSize": "12px", "marginBottom": "6px",
                                "color": C["text"]},
                    inputStyle={"accentColor": C["accent"], "marginRight": "6px"},
                ),
            ], style=CARD),

            # Fetch button
            html.Button(
                "⟳  ANALYZE",
                id="fetch-btn",
                n_clicks=0,
                style=BTN_STYLE,
            ),

            # Stock info card
            html.Div(id="stock-info-card", style={"marginTop": "14px"}),

        ], style={
            "width":    "220px",
            "minWidth": "220px",
            "padding":  "16px",
            "borderRight": f"1px solid {C['border']}",
        }),

        # MAIN CONTENT ────────────────────────────────────────────────────────
        html.Div([

            # Error banner
            html.Div(id="error-banner"),

            # Signal output (top)
            html.Div(id="signal-output", style={"marginBottom": "14px"}),

            # Candlestick chart
            dcc.Graph(
                id="candlestick-chart",
                figure=EMPTY_FIG,
                config={"displayModeBar": True, "displaylogo": False},
                style={"height": "360px", "marginBottom": "10px"},
            ),

            # RSI + MACD row
            html.Div([
                html.Div([
                    dcc.Graph(
                        id="rsi-chart",
                        figure=EMPTY_FIG,
                        config={"displayModeBar": False},
                        style={"height": "200px"},
                    ),
                ], style={"flex": "1", "marginRight": "8px"}),

                html.Div([
                    dcc.Graph(
                        id="macd-chart",
                        figure=EMPTY_FIG,
                        config={"displayModeBar": False},
                        style={"height": "200px"},
                    ),
                ], style={"flex": "1"}),
            ], style={"display": "flex", "marginBottom": "10px"}),

            # Volume chart
            dcc.Graph(
                id="volume-chart",
                figure=EMPTY_FIG,
                config={"displayModeBar": False},
                style={"height": "140px"},
            ),

        ], style={
            "flex":     "1",
            "padding":  "16px",
            "overflowY":"auto",
        }),

    ], style={"display": "flex", "flex": "1", "overflow": "hidden"}),

    # Loading overlay
    dcc.Loading(
        id="loading-overlay",
        type="circle",
        color=C["accent"],
        children=html.Div(id="loading-trigger"),
    ),

], style={
    "background":  C["bg"],
    "minHeight":   "100vh",
    "color":       C["text"],
    "fontFamily":  FONT_SANS,
    "display":     "flex",
    "flexDirection":"column",
    "overflow":    "hidden",
})


# ── Dropdown custom CSS via clientside (injected as style tag) ─────────────────
app.index_string = '''
<!DOCTYPE html>
<html>
<head>
{%metas%}
<title>{%title%}</title>
{%favicon%}
{%css%}
<style>
  * { box-sizing: border-box; }
  body { margin: 0; padding: 0; background: #0a0e17; }
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: #111827; }
  ::-webkit-scrollbar-thumb { background: #1e2d45; border-radius: 3px; }

  /* Dash Dropdown dark overrides */
  .dark-dropdown .Select-control,
  .dark-dropdown .Select-menu-outer {
    background-color: #1a2236 !important;
    border-color: #1e2d45 !important;
    color: #e2e8f0 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12px !important;
  }
  .dark-dropdown .Select-menu-outer { z-index: 9999 !important; }
  .dark-dropdown .Select-option       { background-color: #1a2236 !important; color: #e2e8f0 !important; }
  .dark-dropdown .Select-option.is-focused { background-color: #1e2d45 !important; }
  .dark-dropdown .Select-value-label   { color: #e2e8f0 !important; }
  .dark-dropdown .Select-arrow         { border-top-color: #64748b !important; }

  /* Plotly chart transparent bg */
  .js-plotly-plot .plotly .main-svg { background: transparent !important; }
  .dash-graph { background: transparent !important; }
</style>
</head>
<body>
{%app_entry%}
<footer>
{%config%}
{%scripts%}
{%renderer%}
</footer>
</body>
</html>
'''


# ═══════════════════════════════════════════════════════════════════════════════
#  CALLBACKS
# ═══════════════════════════════════════════════════════════════════════════════

# ── Timeframe selection ───────────────────────────────────────────────────────
@app.callback(
    Output("selected-tf", "data"),
    [Input({"type": "tf-btn", "index": tf}, "n_clicks") for tf in TIMEFRAMES],
    prevent_initial_call=True,
)
def update_selected_tf(*n_clicks):
    ctx = callback_context
    if not ctx.triggered:
        return "6M"
    btn_id = ctx.triggered[0]["prop_id"].split(".")[0]
    import json
    return json.loads(btn_id)["index"]


# ── Re-style timeframe buttons ────────────────────────────────────────────────
@app.callback(
    Output("tf-buttons-container", "children"),
    Input("selected-tf", "data"),
)
def restyle_tf_buttons(selected):
    return [tf_button(tf, tf == selected) for tf in TIMEFRAMES]


# ── Main data + chart update ──────────────────────────────────────────────────
@app.callback(
    Output("candlestick-chart", "figure"),
    Output("rsi-chart",         "figure"),
    Output("macd-chart",        "figure"),
    Output("volume-chart",      "figure"),
    Output("signal-output",     "children"),
    Output("stock-info-card",   "children"),
    Output("error-banner",      "children"),
    Output("loading-trigger",   "children"),
    Input("fetch-btn",    "n_clicks"),
    Input("selected-tf",  "data"),
    State("ticker-dropdown", "value"),
    State("ticker-input",    "value"),
    State("overlays",        "value"),
)
def update_dashboard(n_clicks, timeframe, ticker_dd, ticker_input, overlays):
    ticker = (ticker_input or ticker_dd or "AAPL").strip().upper()
    overlays = overlays or []

    try:
        df   = fetch_stock_data(ticker, timeframe)
        df   = compute_all_indicators(df)
        sig  = generate_signal(df)
        info = get_ticker_info(ticker)

        show_ma = "ma" in overlays
        show_bb = "bb" in overlays

        fig_candle = build_main_chart(df, show_ma, show_bb, ticker)
        fig_rsi    = build_rsi_chart(df)
        fig_macd   = build_macd_chart(df)
        fig_vol    = build_volume_chart(df)

        # Signal panel
        sig_panel = signal_badge(sig)

        # Stock info card
        pct_chg = None
        if len(df) >= 2:
            pct_chg = (df["Close"].iloc[-1] / df["Close"].iloc[-2] - 1) * 100
        pct_color = C["green"] if (pct_chg or 0) >= 0 else C["red"]
        pct_text  = f"{'▲' if (pct_chg or 0) >= 0 else '▼'} {abs(pct_chg):.2f}%" if pct_chg is not None else ""

        info_card = html.Div([
            html.Div(info["name"], style={
                "fontFamily":  FONT_SANS, "fontWeight": "700", "fontSize": "13px",
                "color": C["text"], "marginBottom": "6px",
            }),
            html.Div([
                html.Span(f"{df['Close'].iloc[-1]:.2f}", style={
                    "fontFamily": FONT_MONO, "fontSize": "18px",
                    "fontWeight": "700", "color": C["accent"],
                }),
                html.Span(f"  {info['currency']}", style={
                    "fontSize": "10px", "color": C["text_muted"], "fontFamily": FONT_MONO,
                }),
            ]),
            html.Div(pct_text, style={"color": pct_color, "fontFamily": FONT_MONO, "fontSize": "12px"}),
            html.Div(f"{info['sector']}  ·  {info['exchange']}",
                style={"fontSize": "10px", "color": C["text_muted"],
                       "fontFamily": FONT_MONO, "marginTop": "4px"}),
        ], style=CARD)

        return fig_candle, fig_rsi, fig_macd, fig_vol, sig_panel, info_card, None, None

    except Exception as exc:
        tb = traceback.format_exc()
        print(tb)
        error_msg = str(exc)
        banner = html.Div([
            html.Span("⚠  ", style={"color": C["red"], "fontWeight": "bold"}),
            html.Span(f"Error: {error_msg}", style={"fontFamily": FONT_MONO, "fontSize": "12px"}),
        ], style={
            "background":   "#1a0a0a",
            "border":       f"1px solid {C['red']}",
            "borderRadius": "6px",
            "padding":      "10px 16px",
            "marginBottom": "12px",
            "color":        C["red"],
        })
        return EMPTY_FIG, EMPTY_FIG, EMPTY_FIG, EMPTY_FIG, None, None, banner, None


# ═══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "═" * 52)
    print("  STOCK TREND ANALYZER  —  starting…")
    print("  Open:  http://127.0.0.1:8050")
    print("═" * 52 + "\n")
    app.run(debug=True, host="127.0.0.1", port=8050)
