"""Streamlit app: Karachi Property Investment Analyzer.

Reads the three cleaned files AS THEY ARE (it never writes to them):
    snapshot_clean.csv, monthly_clean.csv, properties_clean.csv
Put them in the same folder as this file, then run:
    streamlit run app.py

Only pandas, numpy and matplotlib do the analysis; Streamlit draws the page.
"""
import base64
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent

APP_NAME = "GharScope Karachi"          # change the app name here
APP_TAGLINE = "Property Investment Analyzer: where in Karachi should your money go?"

HOUSE_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900" preserveAspectRatio="xMidYMid slice">
  <defs>
    <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#cfe8f7"/>
      <stop offset="0.7" stop-color="#eef6fb"/>
      <stop offset="1" stop-color="#f7f3ea"/>
    </linearGradient>
  </defs>
  <rect width="1600" height="900" fill="url(#sky)"/>
  <circle cx="1330" cy="150" r="70" fill="#fff4c9" opacity="0.9"/>
  <g fill="#ffffff" opacity="0.85">
    <ellipse cx="300" cy="140" rx="120" ry="30"/><ellipse cx="370" cy="120" rx="80" ry="28"/>
    <ellipse cx="900" cy="210" rx="140" ry="32"/><ellipse cx="980" cy="188" rx="90" ry="28"/>
  </g>
  <!-- far row of small houses -->
  <g fill="#c9d9e4">
    <path d="M60 760 V690 L120 640 L180 690 V760Z"/><path d="M230 760 V700 L290 655 L350 700 V760Z"/>
    <path d="M1180 760 V695 L1240 650 L1300 695 V760Z"/><path d="M1350 760 V700 L1410 655 L1470 700 V760Z"/>
    <rect x="1500" y="640" width="70" height="120"/><rect x="520" y="650" width="60" height="110"/>
  </g>
  <!-- main house -->
  <g>
    <rect x="560" y="500" width="480" height="270" fill="#f2e3cf"/>
    <path d="M520 505 L800 330 L1080 505Z" fill="#b5533c"/>
    <rect x="960" y="380" width="46" height="90" fill="#9c4733"/>
    <rect x="610" y="560" width="110" height="90" fill="#bfe0f2" stroke="#8aa9ba" stroke-width="6"/>
    <rect x="880" y="560" width="110" height="90" fill="#bfe0f2" stroke="#8aa9ba" stroke-width="6"/>
    <line x1="665" y1="560" x2="665" y2="650" stroke="#8aa9ba" stroke-width="4"/>
    <line x1="935" y1="560" x2="935" y2="650" stroke="#8aa9ba" stroke-width="4"/>
    <rect x="750" y="600" width="100" height="170" rx="6" fill="#7a5a43"/>
    <circle cx="832" cy="690" r="6" fill="#f0c36b"/>
    <circle cx="800" cy="470" r="26" fill="#bfe0f2" stroke="#8aa9ba" stroke-width="6"/>
  </g>
  <!-- trees -->
  <g>
    <rect x="440" y="680" width="14" height="90" fill="#7a5a43"/><circle cx="447" cy="660" r="55" fill="#8fbf8a"/>
    <rect x="1126" y="690" width="14" height="80" fill="#7a5a43"/><circle cx="1133" cy="670" r="48" fill="#9bc796"/>
  </g>
  <!-- ground -->
  <rect y="770" width="1600" height="130" fill="#d9e8cf"/>
  <rect y="800" width="1600" height="12" fill="#ffffff" opacity="0.5"/>
</svg>"""

st.set_page_config(page_title=APP_NAME, page_icon="🏠", layout="wide")

bg = "data:image/svg+xml;base64," + base64.b64encode(HOUSE_SVG.encode("utf-8")).decode("ascii")
st.markdown(
    f"""
    <style>
    .stApp {{ background-image: url("{bg}"); background-size: cover;
              background-position: center bottom; background-attachment: fixed; }}
    [data-testid="stHeader"] {{ background: transparent; }}
    .block-container {{ background: rgba(255,255,255,0.92); border-radius: 16px;
                        padding: 1.5rem 2rem 2rem 2rem; margin-top: 1rem; }}
    .hero {{ background-image: url("{bg}"); background-size: 150% auto;
             background-position: 0% 64%; border-radius: 14px;
             padding: 22px 26px; margin-bottom: 14px; min-height: 190px; }}
    .hero-box {{ display: inline-block; background: rgba(255,255,255,0.88);
                 border-radius: 12px; padding: 10px 18px; }}
    .hero-box h1 {{ margin: 0; padding: 0; color: #14324a; font-size: 2.1rem; }}
    .hero-box p {{ margin: 2px 0 0 0; color: #35566e; }}
    </style>
    <div class="hero"><div class="hero-box">
      <h1>🏠 {APP_NAME}</h1><p>{APP_TAGLINE}</p>
    </div></div>
    """,
    unsafe_allow_html=True,
)
st.caption("Listing (asking) prices from Zameen.com. Data analysis only, not financial advice.")


@st.cache_data
def load_data():
    snapshot = pd.read_csv(HERE / "snapshot_clean.csv")
    monthly = pd.read_csv(HERE / "monthly_clean.csv", parse_dates=["month"])
    properties = pd.read_csv(HERE / "properties_clean.csv", parse_dates=["month"])
    return snapshot, monthly, properties


def scale01(s):
    return (s - s.min()) / (s.max() - s.min())


def make_score(df, w):
    afford = 1 - scale01(np.log(df["price_lakh"]))
    s = (w["growth"] * scale01(df["growth_1y_pct"])
         + w["momentum"] * scale01(df["momentum"])
         + w["afford"] * afford
         - w["risk"] * scale01(df["inconsistency"]))
    return 100 * s


def trend_forecast(monthly, months=12):
    rows = []
    for place, g in monthly.sort_values("month").groupby("place"):
        x = np.arange(len(g))
        slope, intercept = np.polyfit(x, np.log(g["price_lakh"].to_numpy()), 1)
        forecast = np.exp(intercept + slope * np.arange(len(g), len(g) + months))
        last = g["price_lakh"].iloc[-1]
        rows.append({"place": place,
                     "trend_pct_per_month": (np.exp(slope) - 1) * 100,
                     "last_lakh": last,
                     "forecast_lakh": forecast[-1],
                     "forecast_change_pct": (forecast[-1] / last - 1) * 100,
                     "last_3m_change_pct": (last / g["price_lakh"].iloc[-4] - 1) * 100,
                     "volatility_pct_per_year": g["mom_pct"].std() * np.sqrt(12)})
    out = pd.DataFrame(rows)
    out["low_confidence"] = np.sign(out["forecast_change_pct"]) != np.sign(out["last_3m_change_pct"])
    return out


snapshot, monthly, properties = load_data()
trend = trend_forecast(monthly)

# ---------- sidebar ----------
st.sidebar.header("Your preferences")
w_growth = st.sidebar.slider("Growth", 0, 100, 45)
w_momentum = st.sidebar.slider("Momentum (recent speed)", 0, 100, 25)
w_afford = st.sidebar.slider("Affordability", 0, 100, 15)
w_risk = st.sidebar.slider("Risk (penalty)", 0, 100, 15)
total = max(w_growth + w_momentum + w_afford + w_risk, 1)
weights = {"growth": w_growth / total, "momentum": w_momentum / total,
           "afford": w_afford / total, "risk": w_risk / total}

all_groups = sorted(snapshot["group"].unique())
groups = st.sidebar.multiselect("Area type", all_groups, default=all_groups)
price_max = int(snapshot["price_lakh"].max())
max_price = st.sidebar.slider("Max average price (Lakh PKR)", 10, price_max, price_max)
top_n = st.sidebar.slider("Show top N", 3, 20, 10)

# ---------- score (in memory only) and filter ----------
view = snapshot.copy()
view["score"] = make_score(view, weights)
view = view[view["group"].isin(groups) & (view["price_lakh"] <= max_price)]
ranking = view.sort_values("score", ascending=False)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Ranking", "Growth vs momentum", "Price trend", "Properties", "About / limits"])

with tab1:
    if ranking.empty:
        st.warning("No area matches these filters.")
    else:
        best = ranking.iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Best match", best["place"])
        c2.metric("1y growth", f"{best['growth_1y_pct']:.0f}%")
        c3.metric("Average price", f"{best['price_lakh']:.0f} Lakh")
        show = ranking.head(top_n)[["place", "group", "group_name", "price_lakh", "growth_1y_pct",
                                    "momentum", "trend_label", "score"]].round(1)
        st.dataframe(show, width="stretch", hide_index=True)
        fig, ax = plt.subplots(figsize=(8, 4))
        top = ranking.head(top_n).iloc[::-1]
        ax.barh(top["place"], top["score"])
        ax.set_xlabel("Score (0-100)")
        st.pyplot(fig)
        st.download_button("Download this ranking (CSV)", ranking.to_csv(index=False), "ranking.csv")
        if (ranking["is_outlier"]).any():
            st.caption("Outlier areas (very high average price): "
                       + ", ".join(ranking.loc[ranking["is_outlier"], "place"]))

with tab2:
    if ranking.empty:
        st.warning("No area matches these filters.")
    else:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for name, g in ranking.groupby("group_name"):
            ax.scatter(g["growth_1y_pct"], g["momentum"], s=np.sqrt(g["price_lakh"]) * 8,
                       alpha=0.7, label=name)
        for _, r in ranking.iterrows():
            ax.annotate(r["place"], (r["growth_1y_pct"], r["momentum"]), fontsize=7)
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.set_xlabel("1-year growth (%)")
        ax.set_ylabel("Momentum")
        ax.legend()
        st.pyplot(fig)
        st.caption("Top-right = growing and speeding up. Bottom = cooling. Dot size = price. "
                   "Group names come from your file; K-means groups use price, growth and momentum "
                   "together, so a group name may not describe every member's price.")

with tab3:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for place, g in monthly.sort_values("month").groupby("place"):
        x = np.arange(len(g))
        slope, intercept = np.polyfit(x, np.log(g["price_lakh"].to_numpy()), 1)
        line, = ax.plot(g["month"], g["price_lakh"], marker="o", label=place)
        fx = np.arange(len(g) - 1, len(g) + 12)
        fm = pd.date_range(g["month"].iloc[-1], periods=13, freq="MS")
        ax.plot(fm, np.exp(intercept + slope * fx), linestyle="--", color=line.get_color())
    ax.set_yscale("log")
    ax.set_ylabel("Price (Lakh, log scale)")
    ax.legend()
    st.pyplot(fig)
    st.dataframe(trend.round(2), width="stretch", hide_index=True)
    st.caption("Low confidence = the 12-month forecast disagrees with the last 3 months.")

with tab4:
    p = properties.copy()
    p["gross_yield_pct"] = p["monthly_rent_pkr"] * 12 / p["price_pkr"] * 100   # NaN where no rent
    cols = ["place", "type", "size", "price_lakh", "monthly_rent_pkr", "gross_yield_pct", "notes"]
    st.dataframe(p[cols].round(2), width="stretch", hide_index=True)
    st.caption(f"Only {int(p['monthly_rent_pkr'].notna().sum())} of {len(p)} properties has a real rent, "
               "so yield is shown for that one only. Blank means no data, not zero.")

with tab5:
    st.markdown(
        "- Prices are **listing (asking) prices**, not final sale prices.\n"
        "- **No rent data** for most areas, so rental yield is not in the score.\n"
        "- 20 areas (one snapshot each) and 3 societies of monthly data.\n"
        "- Ranking depends on the weights. Move the sliders and see how the order changes.\n"
        "- Past trend is not a guarantee. This is data analysis, not financial advice."
    )
