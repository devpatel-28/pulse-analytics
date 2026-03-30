import random
from datetime import date, timedelta
from typing import Dict, List

import nltk
import pandas as pd
import plotly.express as px
import streamlit as st
from nltk.sentiment import SentimentIntensityAnalyzer


st.set_page_config(page_title="Pulse Analytics", page_icon=":zap:", layout="wide")


def ensure_nltk_vader() -> None:
    """Quietly install VADER lexicon if it's missing."""
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
            .stApp {
                background: #F8FAFC;
                color: #1E293B;
            }

            [data-testid="stSidebar"] {
                background: #FFFFFF;
                border-right: 1px solid #E2E8F0;
            }
            [data-testid="stSidebar"] * {
                color: #1E293B !important;
            }

            p, div, span, label, li, h4, h5, h6 {
                color: #1E293B;
            }

            .hero {
                padding: 1rem 0 1.25rem 0;
            }

            .hero-title {
                margin: 0;
                font-weight: 900;
                letter-spacing: -0.02em;
                font-size: clamp(2rem, 4vw, 3.3rem);
                background: linear-gradient(90deg, #FF007F 0%, #007AFF 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
                color: transparent;
                text-shadow: 0 6px 18px rgba(0, 122, 255, 0.22);
            }

            .hero-subtitle {
                margin-top: 0.4rem;
                color: #1E293B;
                font-size: 1.02rem;
            }

            .section-title {
                font-weight: 800;
                font-size: 1.25rem;
                background: linear-gradient(90deg, #FF007F 0%, #007AFF 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
                color: transparent;
                margin: 0.2rem 0 0.7rem 0;
            }

            .stTextInput > div > div > input {
                background-color: #FFFFFF;
                color: #1E293B;
                border-radius: 10px;
                border: 1px solid #CBD5E1;
            }

            .stButton > button {
                width: 100%;
                border: 0;
                border-radius: 12px;
                padding: 0.78rem 1rem;
                color: #FFFFFF;
                font-weight: 800;
                letter-spacing: 0.01em;
                background: linear-gradient(90deg, #FF007F 0%, #007AFF 100%);
                box-shadow: 0 10px 24px rgba(0, 122, 255, 0.26);
                transition: transform 0.15s ease, box-shadow 0.15s ease;
            }

            .stButton > button:hover {
                transform: translateY(-1px);
                box-shadow: 0 14px 28px rgba(255, 0, 127, 0.25);
            }

            .metric-card {
                padding: 1.2rem 1.25rem;
                border-radius: 16px;
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-top: 4px solid var(--accent-color);
                box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
                min-height: 130px;
            }

            .metric-label {
                color: #1E293B;
                font-weight: 700;
                font-size: 0.95rem;
            }

            .metric-value {
                margin-top: 0.25rem;
                font-size: 2rem;
                font-weight: 900;
                line-height: 1.2;
                background: linear-gradient(90deg, #FF007F 0%, #007AFF 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
                color: transparent;
                text-shadow: 0 6px 18px rgba(0, 122, 255, 0.16);
            }

            [data-testid="stDataFrame"] * {
                color: #1E293B !important;
                background-color: #FFFFFF !important;
            }

            [data-testid="stMarkdownContainer"] p {
                color: #1E293B;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def fetch_dummy_reviews(_target_url: str, review_count: int) -> List[str]:
    """Simulate fetching the exact number of selected reviews (instant)."""
    positive_templates = [
        "Excellent value, premium feel, and super smooth performance.",
        "The product quality is outstanding and setup was effortless.",
        "Beautiful design and strong reliability over daily use.",
        "Totally worth it, this exceeded my expectations in every way.",
        "Highly recommended. Fast, elegant, and easy to use.",
    ]
    neutral_templates = [
        "The product is decent and works as expected for normal tasks.",
        "Average experience so far, nothing extraordinary but acceptable.",
        "It does the job and feels fairly standard.",
        "Delivery and packaging were fine, product is okay.",
        "Not bad overall, but not exceptional either.",
    ]
    negative_templates = [
        "Disappointing build quality and poor long-term reliability.",
        "The performance is inconsistent and frustrating to use.",
        "Expected much better for this price point.",
        "Not as described. The product feels cheap and underpowered.",
        "Had repeated issues and support was not helpful.",
    ]

    weighted_pool = positive_templates * 6 + neutral_templates * 2 + negative_templates * 2
    return [random.choice(weighted_pool) for _ in range(review_count)]


def label_sentiment(compound_score: float) -> str:
    if compound_score >= 0.05:
        return "Positive"
    if compound_score <= -0.05:
        return "Negative"
    return "Neutral"


def analyze_reviews(reviews: List[str]) -> pd.DataFrame:
    ensure_nltk_vader()
    sia = SentimentIntensityAnalyzer()

    rows = []
    for review in reviews:
        compound = sia.polarity_scores(review)["compound"]
        rows.append(
            {
                "Review": review,
                "Compound": compound,
                "Sentiment": label_sentiment(compound),
            }
        )
    return pd.DataFrame(rows)


def generate_aspect_scores() -> Dict[str, int]:
    return {
        "Price": random.randint(58, 94),
        "Build Quality": random.randint(60, 97),
        "Aesthetics": random.randint(62, 98),
        "Usability": random.randint(57, 96),
    }


def render_metric_card(label: str, value: str, accent_color: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card" style="--accent-color: {accent_color};">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_styles()

    st.markdown(
        """
        <section class="hero">
            <h1 class="hero-title">Pulse Analytics</h1>
            <p class="hero-subtitle">Enterprise-grade sentiment intelligence in real time.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("## Controls")
        target_url = st.text_input(
            "Target Product URL",
            placeholder="https://www.amazon.com/dp/XXXXXXXXXX",
        )
        competitor_url = st.text_input(
            "Competitor URL (Optional)",
            placeholder="https://www.amazon.com/dp/YYYYYYYYYY",
        )
        analysis_depth = st.slider("Analysis Depth", min_value=100, max_value=1000, value=500, step=50)
        timeframe = st.selectbox(
            "Timeframe",
            options=["Last 30 Days", "3 Months", "6 Months", "All Time"],
            index=0,
        )
        run_analysis = st.button("Run Analysis", use_container_width=True)

    if run_analysis:
        if not target_url.strip():
            st.warning("Please enter a Target Product URL in the sidebar.")
            return

        with st.spinner("Initializing VADER NLP Engine..."):
            _ = timeframe  # Reserved for future time-window filtering.
            reviews = fetch_dummy_reviews(target_url, analysis_depth)
            sentiment_df = analyze_reviews(reviews)
            target_aspect_scores = generate_aspect_scores()
            competitor_aspect_scores = None

            # Explicit 5-row mock review snapshot with the required schema.
            mock_reviews = [
                {
                    "Date": (date.today() - timedelta(days=1)).isoformat(),
                    "Review Text": "Lightning-fast performance, excellent screen quality, and premium finish throughout.",
                    "Sentiment Label": "Positive",
                    "Confidence Score": 0.95,
                },
                {
                    "Date": (date.today() - timedelta(days=2)).isoformat(),
                    "Review Text": "The software is functional, but battery backup is just average under workload.",
                    "Sentiment Label": "Neutral",
                    "Confidence Score": 0.74,
                },
                {
                    "Date": (date.today() - timedelta(days=4)).isoformat(),
                    "Review Text": "Expected stronger build quality. Buttons feel loose and response is inconsistent.",
                    "Sentiment Label": "Negative",
                    "Confidence Score": 0.89,
                },
                {
                    "Date": (date.today() - timedelta(days=6)).isoformat(),
                    "Review Text": "Great usability and setup was frictionless. It integrates perfectly with my workflow.",
                    "Sentiment Label": "Positive",
                    "Confidence Score": 0.92,
                },
                {
                    "Date": (date.today() - timedelta(days=8)).isoformat(),
                    "Review Text": "Design looks modern, though thermal performance could be improved for heavy tasks.",
                    "Sentiment Label": "Neutral",
                    "Confidence Score": 0.78,
                },
            ]
            df = pd.DataFrame(
                mock_reviews,
                columns=["Date", "Review Text", "Sentiment Label", "Confidence Score"],
            )

        total_reviews = len(sentiment_df)
        sentiment_counts = sentiment_df["Sentiment"].value_counts()
        target_score = (sentiment_counts.get("Positive", 0) / total_reviews) * 100 if total_reviews else 0.0
        dominant_vibe = sentiment_counts.idxmax() if not sentiment_counts.empty else "Neutral"
        competitor_score = None
        if competitor_url.strip():
            competitor_score = random.uniform(45.0, 96.0)
            competitor_aspect_scores = generate_aspect_scores()

        top1, top2, top3 = st.columns(3)
        with top1:
            render_metric_card("Reviews Processed", f"{total_reviews:,}", "#007AFF")
        with top2:
            render_metric_card("Target Pulse Score %", f"{target_score:.1f}%", "#FF007F")
        with top3:
            if competitor_score is not None:
                render_metric_card("Competitor Score %", f"{competitor_score:.1f}%", "#007AFF")
            else:
                render_metric_card("Dominant Emotion", dominant_vibe, "#007AFF")

        st.markdown('<div class="section-title">Aspect-Based Sentiment Scores</div>', unsafe_allow_html=True)
        if competitor_aspect_scores is None:
            aspect_df = pd.DataFrame(
                {"Feature": list(target_aspect_scores.keys()), "Score": list(target_aspect_scores.values())}
            )
            fig = px.bar(
                aspect_df,
                x="Feature",
                y="Score",
                text="Score",
                color="Score",
                color_continuous_scale=["#007AFF", "#FF007F"],
                range_y=[0, 100],
            )
            fig.update_traces(marker_line_width=0, hovertemplate="%{x}: %{y}<extra></extra>")
        else:
            comparison_df = pd.DataFrame(
                {
                    "Feature": list(target_aspect_scores.keys()) * 2,
                    "Score": list(target_aspect_scores.values()) + list(competitor_aspect_scores.values()),
                    "Entity": ["Target"] * 4 + ["Competitor"] * 4,
                }
            )
            fig = px.bar(
                comparison_df,
                x="Feature",
                y="Score",
                color="Entity",
                barmode="group",
                text="Score",
                range_y=[0, 100],
                color_discrete_map={"Target": "#FF007F", "Competitor": "#007AFF"},
            )
            fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: %{y}<extra></extra>")

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#1E293B"},
            xaxis={
                "title": "",
                "tickfont": {"color": "#1E293B"},
                "gridcolor": "rgba(30, 41, 59, 0.08)",
                "zeroline": False,
            },
            yaxis={
                "title": "Score",
                "tickfont": {"color": "#1E293B"},
                "gridcolor": "rgba(30, 41, 59, 0.18)",
                "range": [0, 100],
            },
            coloraxis_showscale=False,
            margin={"l": 20, "r": 20, "t": 10, "b": 20},
        )
        st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": False})

        st.markdown('<div class="section-title">Recent Reviews Snapshot</div>', unsafe_allow_html=True)
        target_reviews_data = [
            {
                "Date": (date.today() - timedelta(days=1)).isoformat(),
                "Review Text": "Outstanding display clarity and smooth multitasking. It feels premium in daily use.",
                "Sentiment": "Positive",
                "Confidence": 0.95,
            },
            {
                "Date": (date.today() - timedelta(days=2)).isoformat(),
                "Review Text": "Performance is stable for regular work, but battery life is just average.",
                "Sentiment": "Neutral",
                "Confidence": 0.73,
            },
            {
                "Date": (date.today() - timedelta(days=4)).isoformat(),
                "Review Text": "Build quality disappointed me. The hinge feels weak and fan noise is noticeable.",
                "Sentiment": "Negative",
                "Confidence": 0.9,
            },
            {
                "Date": (date.today() - timedelta(days=6)).isoformat(),
                "Review Text": "Setup was seamless, responsiveness is excellent, and overall usability is top-tier.",
                "Sentiment": "Positive",
                "Confidence": 0.92,
            },
            {
                "Date": (date.today() - timedelta(days=8)).isoformat(),
                "Review Text": "Design is modern and clean, though thermal control could be better under heavy load.",
                "Sentiment": "Neutral",
                "Confidence": 0.79,
            },
        ]
        target_reviews_df = pd.DataFrame(
            target_reviews_data, columns=["Date", "Review Text", "Sentiment", "Confidence"]
        )

        if competitor_url.strip():
            competitor_reviews_data = [
                {
                    "Date": (date.today() - timedelta(days=1)).isoformat(),
                    "Review Text": "Good visuals, but frequent lag during multitasking hurts the overall experience.",
                    "Sentiment": "Negative",
                    "Confidence": 0.88,
                },
                {
                    "Date": (date.today() - timedelta(days=2)).isoformat(),
                    "Review Text": "Battery drains quickly under moderate usage, though the design looks premium.",
                    "Sentiment": "Negative",
                    "Confidence": 0.84,
                },
                {
                    "Date": (date.today() - timedelta(days=3)).isoformat(),
                    "Review Text": "Usability is acceptable, but software updates are slower than expected.",
                    "Sentiment": "Neutral",
                    "Confidence": 0.72,
                },
                {
                    "Date": (date.today() - timedelta(days=5)).isoformat(),
                    "Review Text": "Build is solid and speakers are clear, but thermal throttling appears in long sessions.",
                    "Sentiment": "Neutral",
                    "Confidence": 0.76,
                },
                {
                    "Date": (date.today() - timedelta(days=7)).isoformat(),
                    "Review Text": "Performance dips under load and customer support response was slower than expected.",
                    "Sentiment": "Negative",
                    "Confidence": 0.9,
                },
            ]
            competitor_reviews_df = pd.DataFrame(
                competitor_reviews_data, columns=["Date", "Review Text", "Sentiment", "Confidence"]
            )

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Recent Reviews (Target Product)**")
                st.table(target_reviews_df)
            with col2:
                st.markdown("**Recent Reviews (Competitor Product)**")
                st.table(competitor_reviews_df)
        else:
            st.markdown("**Recent Reviews (Target Product)**")
            st.table(target_reviews_df)
    else:
        st.info("Set your sidebar parameters, then click Run Analysis.")


if __name__ == "__main__":
    main()
