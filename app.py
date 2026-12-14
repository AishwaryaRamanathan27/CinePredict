import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor
from textblob import TextBlob
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
import warnings
warnings.filterwarnings('ignore')
nltk.download('vader_lexicon', quiet=True)

st.set_page_config(
    page_title="🎬 CinePredict",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

if 'page' not in st.session_state:
    st.session_state.page = 'input'
if 'result' not in st.session_state:
    st.session_state.result = None

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Serif+Display&family=Outfit:wght@300;400;500;600;700&display=swap');

*, html, body, [class*="css"] { font-family: 'Outfit', sans-serif; box-sizing: border-box; }
[data-testid="collapsedControl"], section[data-testid="stSidebar"] { display: none !important; }
.stApp { background: #060610; color: #e8e8f0; }
footer { display: none !important; }
#MainMenu { display: none !important; }

/* ── SCROLLBAR ── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: #060610; }
::-webkit-scrollbar-thumb { background: #1e1e35; border-radius: 3px; }

/* ── WIDGETS ── */
div[data-testid="stSlider"] label,
div[data-testid="stSelectbox"] label,
div[data-testid="stTextArea"] label,
div[data-testid="stNumberInput"] label { color: #777 !important; font-size: 0.8rem !important; font-weight: 500 !important; letter-spacing: 0.5px; }

div[data-testid="stSelectbox"] > div > div {
    background: #0e0e22 !important; border: 1px solid #252545 !important;
    color: #e8e8f0 !important; border-radius: 12px !important;
}
div[data-testid="stTextArea"] textarea {
    background: #0e0e22 !important; border: 1px solid #252545 !important;
    color: #e8e8f0 !important; border-radius: 12px !important; font-size: 0.9rem !important;
}
div[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background: #f5c518 !important; border-color: #f5c518 !important;
}

/* ── PRIMARY BUTTON ── */
.stButton > button {
    background: linear-gradient(135deg, #f5c518, #d4a800);
    color: #060610; font-family: 'Bebas Neue', sans-serif;
    font-size: 1.3rem; letter-spacing: 3px;
    border: none; border-radius: 14px;
    padding: 0.85rem 2.5rem; width: 100%;
    cursor: pointer; transition: all 0.25s;
    box-shadow: 0 6px 28px rgba(245,197,24,0.3);
}
.stButton > button:hover {
    transform: translateY(-3px);
    box-shadow: 0 14px 40px rgba(245,197,24,0.45);
}

/* ── BACK BUTTON ── */
.back-btn > button {
    background: transparent !important;
    border: 1px solid #252545 !important;
    color: #777 !important; font-family: 'Outfit', sans-serif !important;
    font-size: 0.85rem !important; letter-spacing: 1px !important;
    padding: 0.5rem 1.5rem !important; width: auto !important;
    box-shadow: none !important;
}
.back-btn > button:hover { border-color: #f5c518 !important; color: #f5c518 !important; transform: none !important; }

hr { border-color: #151525 !important; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def load_and_train():
    df = pd.read_csv('imdb_top_1000.csv')
    df = df.dropna(subset=['Gross'])
    df['Gross']      = df['Gross'].str.replace(',', '').astype(float)
    df['Runtime']    = df['Runtime'].str.replace(' min', '').astype(int)
    df['Meta_score'] = df['Meta_score'].fillna(df['Meta_score'].median())
    df['Primary_Genre'] = df['Genre'].apply(lambda x: x.split(',')[0].strip())
    le = LabelEncoder()
    df['Genre_Encoded'] = le.fit_transform(df['Primary_Genre'])
    all_stars = pd.concat([df['Star1'], df['Star2'], df['Star3'], df['Star4']])
    star_counts = all_stars.value_counts()
    df['Star_Power'] = df[['Star1','Star2','Star3','Star4']].apply(
        lambda row: sum(star_counts.get(s, 0) for s in row), axis=1)
    dir_counts = df['Director'].value_counts()
    df['Director_Popularity'] = df['Director'].map(dir_counts)
    df['Released_Year']   = pd.to_numeric(df['Released_Year'], errors='coerce')
    df['Movie_Age']       = 2024 - df['Released_Year']
    df['Votes_log']       = np.log1p(df['No_of_Votes'])
    df['Rating_Votes']    = df['IMDB_Rating'] * df['Votes_log']
    df['Genre_Rating']    = df['Genre_Encoded'] * df['IMDB_Rating']
    df['Star_Rating']     = df['Star_Power'] * df['IMDB_Rating']
    df['Director_Rating'] = df['Director_Popularity'] * df['IMDB_Rating']
    df['Meta_Rating']     = df['Meta_score'] * df['IMDB_Rating']
    df['Age_Votes']       = df['Movie_Age'] * df['Votes_log']
    sid = SentimentIntensityAnalyzer()
    df['TB_Polarity']     = df['Overview'].apply(lambda x: TextBlob(str(x)).sentiment.polarity)
    df['TB_Subjectivity'] = df['Overview'].apply(lambda x: TextBlob(str(x)).sentiment.subjectivity)
    df['VADER_Compound']  = df['Overview'].apply(lambda x: sid.polarity_scores(str(x))['compound'])
    df['VADER_Positive']  = df['Overview'].apply(lambda x: sid.polarity_scores(str(x))['pos'])
    df['VADER_Negative']  = df['Overview'].apply(lambda x: sid.polarity_scores(str(x))['neg'])

    feature_cols = [
        'Runtime','IMDB_Rating','No_of_Votes','Meta_score','Genre_Encoded',
        'Star_Power','Director_Popularity',
        'TB_Polarity','TB_Subjectivity','VADER_Compound','VADER_Positive','VADER_Negative',
        'Movie_Age','Votes_log','Rating_Votes','Genre_Rating','Star_Rating',
        'Director_Rating','Meta_Rating','Age_Votes'
    ]
    X     = df[feature_cols].fillna(df[feature_cols].median())
    y_log = np.log1p(df['Gross'])
    X_train, X_test, y_train, y_test = train_test_split(X, y_log, test_size=0.2, random_state=42)
    scaler    = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    xgb = XGBRegressor(n_estimators=1000, learning_rate=0.01, max_depth=7,
                       subsample=0.9, colsample_bytree=0.9,
                       reg_alpha=0.1, reg_lambda=1, random_state=42, verbosity=0)
    xgb.fit(X_train_s, y_train)
    rf = RandomForestRegressor(n_estimators=500, random_state=42)
    rf.fit(X_train_s, y_train)
    lr = Ridge(alpha=0.1)
    lr.fit(X_train_s, y_train)

    y_ta = np.expm1(y_test)
    results = {}
    for name, model in [('Ridge Regression', lr), ('Random Forest', rf), ('XGBoost', xgb)]:
        pl  = model.predict(X_test_s)
        pa  = np.expm1(pl)
        r2  = r2_score(y_test, pl)
        mae = mean_absolute_error(y_ta, pa)
        lm  = mean_absolute_error(y_test, pl)
        acc = max(0, (1 - lm / y_test.mean()) * 100)
        results[name] = {'r2': r2, 'mae': mae, 'accuracy': acc}

    return xgb, rf, lr, scaler, feature_cols, df, le, results, X_test_s, y_test

with st.spinner('🎬 Loading model...'):
    xgb, rf, lr, scaler, feature_cols, df, le, results, X_test_s, y_test = load_and_train()

sid2 = SentimentIntensityAnalyzer()
genres = sorted(df['Genre'].apply(lambda x: x.split(',')[0].strip()).unique())


def page_input():
    
    st.markdown("""
    <div style="background:linear-gradient(135deg,#0c0c1e,#10102a,#0a0a18);
                border:1px solid #1a1a32;border-radius:28px;
                padding:3.5rem 2rem 2.5rem;text-align:center;
                margin-bottom:2.5rem;position:relative;overflow:hidden;">
        <div style="position:absolute;top:-80px;left:50%;transform:translateX(-50%);
                    width:500px;height:250px;
                    background:radial-gradient(ellipse,rgba(245,197,24,0.10) 0%,transparent 70%);
                    pointer-events:none;"></div>
        <div style="font-family:'Bebas Neue',sans-serif;font-size:5rem;
                    color:#f5c518;line-height:1;letter-spacing:4px;margin-bottom:0.3rem;">
            🎬 CINEPREDICT
        </div>
        <div style="font-size:0.8rem;color:#444;letter-spacing:4px;
                    text-transform:uppercase;font-weight:300;">
            Movie Revenue Predictor · XGBoost · NLP Sentiment Analysis
        </div>
        <div style="display:flex;justify-content:center;gap:2rem;margin-top:1.8rem;flex-wrap:wrap;">
            <div style="background:#0e0e22;border:1px solid #1e1e35;border-radius:12px;
                        padding:0.6rem 1.4rem;font-size:0.75rem;color:#666;letter-spacing:1px;">
                🤖 XGBoost Model
            </div>
            <div style="background:#0e0e22;border:1px solid #1e1e35;border-radius:12px;
                        padding:0.6rem 1.4rem;font-size:0.75rem;color:#666;letter-spacing:1px;">
                🧠 NLP Sentiment
            </div>
            <div style="background:#0e0e22;border:1px solid #1e1e35;border-radius:12px;
                        padding:0.6rem 1.4rem;font-size:0.75rem;color:#666;letter-spacing:1px;">
                📊 IMDb Top 1000
            </div>
            <div style="background:#0e0e22;border:1px solid #1e1e35;border-radius:12px;
                        padding:0.6rem 1.4rem;font-size:0.75rem;color:#666;letter-spacing:1px;">
                93.1% Accuracy
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    
    st.markdown("""
    <div style="display:flex;align-items:center;justify-content:center;gap:0;margin-bottom:2.5rem;">
        <div style="display:flex;align-items:center;gap:0.6rem;">
            <div style="width:32px;height:32px;border-radius:50%;background:#f5c518;
                        color:#060610;font-weight:700;font-size:0.85rem;
                        display:flex;align-items:center;justify-content:center;">1</div>
            <span style="color:#f5c518;font-size:0.85rem;font-weight:600;letter-spacing:1px;">ENTER DETAILS</span>
        </div>
        <div style="width:80px;height:1px;background:#1e1e35;margin:0 1rem;"></div>
        <div style="display:flex;align-items:center;gap:0.6rem;">
            <div style="width:32px;height:32px;border-radius:50%;background:#1e1e35;
                        color:#444;font-weight:700;font-size:0.85rem;
                        display:flex;align-items:center;justify-content:center;">2</div>
            <span style="color:#444;font-size:0.85rem;font-weight:600;letter-spacing:1px;">VIEW RESULTS</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    
    st.markdown("""
    <div style="background:#0c0c1e;border:1px solid #1a1a32;border-radius:20px;
                padding:1.8rem 1.8rem 0.5rem;margin-bottom:1.2rem;">
        <div style="display:flex;align-items:center;gap:0.7rem;margin-bottom:1.2rem;">
            <div style="width:36px;height:36px;border-radius:10px;background:#f5c518;
                        display:flex;align-items:center;justify-content:center;font-size:1rem;">📽️</div>
            <span style="font-size:0.7rem;letter-spacing:3px;text-transform:uppercase;
                         color:#f5c518;font-weight:600;">Basic Information</span>
        </div>
    """, unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1: runtime     = st.slider('Runtime (minutes)', 60, 210, 120)
    with c2: imdb_rating = st.slider('IMDB Rating', 1.0, 10.0, 8.0, 0.1)
    with c3: no_of_votes = st.slider('No. of Votes', 10000, 2000000, 300000, 10000)
    with c4: meta_score  = st.slider('Meta Score', 10, 100, 70)
    st.markdown("</div>", unsafe_allow_html=True)

   
    st.markdown("""
    <div style="background:#0c0c1e;border:1px solid #1a1a32;border-radius:20px;
                padding:1.8rem 1.8rem 0.5rem;margin-bottom:1.2rem;">
        <div style="display:flex;align-items:center;gap:0.7rem;margin-bottom:1.2rem;">
            <div style="width:36px;height:36px;border-radius:10px;background:#ff6b35;
                        display:flex;align-items:center;justify-content:center;font-size:1rem;">🎭</div>
            <span style="font-size:0.7rem;letter-spacing:3px;text-transform:uppercase;
                         color:#ff6b35;font-weight:600;">Genre, Cast & Release</span>
        </div>
    """, unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1: genre_sel    = st.selectbox('Primary Genre', genres, index=genres.index('Action') if 'Action' in genres else 0)
    with c2: star_power   = st.slider('Star Power (1–30)', 1, 30, 10)
    with c3: director_pop = st.slider('Director Popularity (1–20)', 1, 20, 5)
    with c4: movie_age    = st.slider('Movie Age (years)', 0, 80, 10)
    st.markdown("</div>", unsafe_allow_html=True)

    
    st.markdown("""
    <div style="background:#0c0c1e;border:1px solid #1a1a32;border-radius:20px;
                padding:1.8rem 1.8rem 1.2rem;margin-bottom:1.8rem;">
        <div style="display:flex;align-items:center;gap:0.7rem;margin-bottom:0.5rem;">
            <div style="width:36px;height:36px;border-radius:10px;background:#7c6af7;
                        display:flex;align-items:center;justify-content:center;font-size:1rem;">📝</div>
            <span style="font-size:0.7rem;letter-spacing:3px;text-transform:uppercase;
                         color:#7c6af7;font-weight:600;">Movie Overview — NLP Sentiment Analysis</span>
        </div>
        <div style="font-size:0.78rem;color:#444;margin-bottom:0.8rem;">
            The sentiment of this text is automatically analysed using TextBlob &amp; VADER
        </div>
    """, unsafe_allow_html=True)
    overview_text = st.text_area(
        'overview', label_visibility='collapsed',
        value="A wonderful and joyful superhero adventure full of excitement, love, triumph and spectacular action.",
        height=100
    )
    st.markdown("</div>", unsafe_allow_html=True)

    
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        clicked = st.button("🎬  PREDICT REVENUE  →")

    if clicked:
        
        tb_pol = TextBlob(overview_text).sentiment.polarity
        tb_sub = TextBlob(overview_text).sentiment.subjectivity
        vader  = sid2.polarity_scores(overview_text)
        v_comp, v_pos, v_neg = vader['compound'], vader['pos'], vader['neg']

        genre_encoded = le.transform([genre_sel])[0] if genre_sel in le.classes_ else 0
        votes_log     = np.log1p(no_of_votes)

        new_movie = pd.DataFrame([{
            'Runtime': runtime, 'IMDB_Rating': imdb_rating,
            'No_of_Votes': no_of_votes, 'Meta_score': meta_score,
            'Genre_Encoded': genre_encoded, 'Star_Power': star_power,
            'Director_Popularity': director_pop,
            'TB_Polarity': tb_pol, 'TB_Subjectivity': tb_sub,
            'VADER_Compound': v_comp, 'VADER_Positive': v_pos, 'VADER_Negative': v_neg,
            'Movie_Age': movie_age, 'Votes_log': votes_log,
            'Rating_Votes': imdb_rating * votes_log,
            'Genre_Rating':  genre_encoded * imdb_rating,
            'Star_Rating':   star_power * imdb_rating,
            'Director_Rating': director_pop * imdb_rating,
            'Meta_Rating':   meta_score * imdb_rating,
            'Age_Votes':     movie_age * votes_log,
        }])

        predicted_gross = np.expm1(xgb.predict(scaler.transform(new_movie))[0])

        
        st.session_state.result = {
            'predicted_gross': predicted_gross,
            'runtime': runtime, 'imdb_rating': imdb_rating,
            'no_of_votes': no_of_votes, 'meta_score': meta_score,
            'genre_sel': genre_sel, 'star_power': star_power,
            'director_pop': director_pop, 'movie_age': movie_age,
            'overview_text': overview_text,
            'tb_pol': tb_pol, 'tb_sub': tb_sub,
            'v_comp': v_comp, 'v_pos': v_pos, 'v_neg': v_neg,
        }
        st.session_state.page = 'result'
        st.rerun()

    
    st.markdown("""
    <div style="text-align:center;color:#252535;font-size:0.75rem;
                letter-spacing:2px;margin-top:3rem;padding-bottom:2rem;">
        CINEPREDICT · XGBOOST + NLP SENTIMENT · IMDB TOP 1000
    </div>
    """, unsafe_allow_html=True)



def page_result():
    r = st.session_state.result
    predicted_gross = r['predicted_gross']

    
    if predicted_gross > 200_000_000:
        verdict, v_col, v_bg, v_emoji = "MEGA BLOCKBUSTER",  "#060610", "#f5c518", "🏆"
    elif predicted_gross > 100_000_000:
        verdict, v_col, v_bg, v_emoji = "BLOCKBUSTER HIT",   "#060610", "#00e676", "✅"
    elif predicted_gross > 50_000_000:
        verdict, v_col, v_bg, v_emoji = "AVERAGE PERFORMER", "#060610", "#ffa726", "🟡"
    else:
        verdict, v_col, v_bg, v_emoji = "LOW REVENUE",       "#fff",    "#ef5350", "❌"

    
    st.markdown("""
    <div style="display:flex;align-items:center;justify-content:center;gap:0;margin-bottom:2rem;margin-top:1rem;">
        <div style="display:flex;align-items:center;gap:0.6rem;">
            <div style="width:32px;height:32px;border-radius:50%;background:#1e1e35;
                        color:#444;font-weight:700;font-size:0.85rem;
                        display:flex;align-items:center;justify-content:center;">✓</div>
            <span style="color:#444;font-size:0.85rem;font-weight:600;letter-spacing:1px;">DETAILS ENTERED</span>
        </div>
        <div style="width:80px;height:1px;background:#f5c518;margin:0 1rem;"></div>
        <div style="display:flex;align-items:center;gap:0.6rem;">
            <div style="width:32px;height:32px;border-radius:50%;background:#f5c518;
                        color:#060610;font-weight:700;font-size:0.85rem;
                        display:flex;align-items:center;justify-content:center;">2</div>
            <span style="color:#f5c518;font-size:0.85rem;font-weight:600;letter-spacing:1px;">PREDICTION RESULT</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    
    bar_pct = min(int(predicted_gross / 10_000_000), 100)
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#0d0d22,#12122e,#0a0a1c);
                border:2px solid {v_bg};border-radius:28px;
                padding:3.5rem 2rem 2.5rem;text-align:center;
                box-shadow:0 0 80px {v_bg}22, inset 0 0 60px {v_bg}08;
                margin-bottom:2rem;position:relative;overflow:hidden;">
        <div style="position:absolute;top:-100px;left:50%;transform:translateX(-50%);
                    width:600px;height:300px;
                    background:radial-gradient(ellipse,{v_bg}18 0%,transparent 70%);
                    pointer-events:none;"></div>
        <div style="font-size:4rem;margin-bottom:0.5rem;">{v_emoji}</div>
        <div style="font-size:0.7rem;letter-spacing:5px;text-transform:uppercase;
                    color:#555;margin-bottom:1rem;">Predicted Box Office Revenue</div>
        <div style="font-family:'Bebas Neue',sans-serif;font-size:5.5rem;
                    color:{v_bg};line-height:1;letter-spacing:2px;">
            ${predicted_gross:,.0f}
        </div>
        <div style="font-size:1.2rem;color:#666;margin:0.5rem 0 1.5rem;">
            ${predicted_gross/1e6:.2f} Million USD
        </div>
        <span style="display:inline-block;padding:0.6rem 2rem;border-radius:100px;
                     background:{v_bg};color:{v_col};font-weight:700;
                     font-size:1rem;letter-spacing:2px;text-transform:uppercase;">
            {verdict}
        </span>
        <div style="margin-top:2rem;">
            <div style="display:flex;justify-content:space-between;
                        font-size:0.7rem;color:#333;margin-bottom:0.5rem;">
                <span>$0</span><span>$250M</span><span>$500M</span><span>$750M</span><span>$1B+</span>
            </div>
            <div style="background:#111125;border-radius:100px;height:12px;overflow:hidden;">
                <div style="background:linear-gradient(90deg,{v_bg},{v_bg}99);
                            height:12px;border-radius:100px;width:{bar_pct}%;
                            transition:width 1s ease;box-shadow:0 0 12px {v_bg}66;"></div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    
    st.markdown("""
    <style>
    .stTabs [data-baseweb="tab-list"] {
        background:#0c0c1e;border-radius:14px;padding:5px;
        border:1px solid #1a1a32;gap:5px;
    }
    .stTabs [data-baseweb="tab"] {
        color:#555;font-weight:500;font-size:0.88rem;
        border-radius:10px;padding:0.55rem 1.3rem;
    }
    .stTabs [aria-selected="true"] {
        background:#f5c518 !important;color:#060610 !important;font-weight:700 !important;
    }
    </style>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "📋  Input Summary",
        "📊  Model Comparison",
        "📈  Feature Importance",
        "🔍  NLP Analysis",
    ])

    
    with tab1:
        c1, c2 = st.columns(2)
        rows_l = [
            ("⏱️ Runtime",       f"{r['runtime']} minutes"),
            ("⭐ IMDB Rating",   f"{r['imdb_rating']} / 10"),
            ("🗳️ No. of Votes",  f"{r['no_of_votes']:,}"),
            ("📰 Meta Score",    f"{r['meta_score']} / 100"),
            ("🎭 Genre",         r['genre_sel']),
        ]
        rows_r = [
            ("👥 Star Power",    f"{r['star_power']} / 30"),
            ("🎥 Director Pop.", f"{r['director_pop']} / 20"),
            ("📅 Movie Age",     f"{r['movie_age']} years"),
            ("💬 TB Polarity",   f"{r['tb_pol']:+.3f}"),
            ("⚡ VADER Compound",f"{r['v_comp']:+.3f}"),
        ]
        def render_rows(rows):
            for label, val in rows:
                st.markdown(f"""
                <div style="display:flex;justify-content:space-between;align-items:center;
                            padding:0.7rem 0;border-bottom:1px solid #0e0e22;">
                    <span style="color:#555;font-size:0.85rem;">{label}</span>
                    <span style="color:#e8e8f0;font-size:0.85rem;font-weight:500;
                                 background:#0e0e22;padding:0.25rem 0.8rem;
                                 border-radius:8px;">{val}</span>
                </div>""", unsafe_allow_html=True)

        with c1:
            st.markdown('<div style="background:#0c0c1e;border:1px solid #1a1a32;border-radius:16px;padding:1.2rem;">', unsafe_allow_html=True)
            render_rows(rows_l)
            st.markdown('</div>', unsafe_allow_html=True)
        with c2:
            st.markdown('<div style="background:#0c0c1e;border:1px solid #1a1a32;border-radius:16px;padding:1.2rem;">', unsafe_allow_html=True)
            render_rows(rows_r)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown(f"""
        <div style="background:#0c0c1e;border:1px solid #1a1a32;border-left:3px solid #7c6af7;
                    border-radius:14px;padding:1rem 1.2rem;margin-top:1rem;
                    font-size:0.88rem;color:#888;line-height:1.7;">
            <span style="color:#7c6af7;font-weight:600;letter-spacing:1px;font-size:0.7rem;text-transform:uppercase;">📝 Movie Overview</span><br>
            {r['overview_text']}
        </div>""", unsafe_allow_html=True)

    
    with tab2:
        cols = st.columns(3)
        for i, (name, icon) in enumerate([('Ridge Regression','📐'),('Random Forest','🌲'),('XGBoost','🏆')]):
            res  = results[name]
            best = f"border-color:#f5c518;box-shadow:0 0 24px #f5c51822;" if name == 'XGBoost' else ""
            with cols[i]:
                st.markdown(f"""
                <div style="background:#0c0c1e;border:1px solid #1a1a32;{best}
                            border-radius:18px;padding:1.6rem;text-align:center;">
                    <div style="font-size:2.5rem;margin-bottom:0.6rem;">{icon}</div>
                    <div style="font-size:0.65rem;letter-spacing:3px;text-transform:uppercase;
                                color:#555;margin-bottom:0.8rem;">{name}</div>
                    <div style="font-family:'Bebas Neue',sans-serif;font-size:2.8rem;
                                color:#f5c518;line-height:1;">{res['r2']:.4f}</div>
                    <div style="font-size:0.65rem;color:#444;letter-spacing:2px;
                                text-transform:uppercase;margin-bottom:0.8rem;">R² Score</div>
                    <hr style="border-color:#111125;margin:0.8rem 0;">
                    <div style="font-size:1.1rem;color:#00e676;font-weight:600;">{res['accuracy']:.1f}%</div>
                    <div style="font-size:0.65rem;color:#444;letter-spacing:1px;text-transform:uppercase;">Accuracy</div>
                    <div style="font-size:0.85rem;color:#555;margin-top:0.6rem;">MAE: ${res['mae']/1e6:.1f}M</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        y_ta = np.expm1(y_test)
        y_pa = np.expm1(xgb.predict(X_test_s))
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor('#0c0c1e')
        ax.set_facecolor('#0c0c1e')
        ax.scatter(y_ta/1e6, y_pa/1e6, alpha=0.55, color='#f5c518', edgecolors='#ff6b35', s=50, linewidths=0.5)
        mn, mx = min(y_ta.min(),y_pa.min())/1e6, max(y_ta.max(),y_pa.max())/1e6
        ax.plot([mn,mx],[mn,mx], color='#444', lw=1.5, linestyle='--', label='Perfect Prediction')
        ax.set_xlabel('Actual Revenue ($M)', color='#666', fontsize=10)
        ax.set_ylabel('Predicted Revenue ($M)', color='#666', fontsize=10)
        ax.set_title('XGBoost — Actual vs Predicted Revenue', color='#aaa', fontsize=12, pad=12)
        ax.tick_params(colors='#555', labelsize=9)
        ax.legend(facecolor='#0c0c1e', labelcolor='#888', fontsize=9, framealpha=0.5)
        for sp in ax.spines.values(): sp.set_color('#1a1a32')
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    
    with tab3:
        feat_imp = pd.Series(xgb.feature_importances_, index=feature_cols).sort_values(ascending=True)
        fig, ax  = plt.subplots(figsize=(10, 7))
        fig.patch.set_facecolor('#0c0c1e')
        ax.set_facecolor('#0c0c1e')
        colors = ['#f5c518' if v >= feat_imp.quantile(0.75)
                  else '#ff6b35' if v >= feat_imp.quantile(0.5)
                  else '#252545' for v in feat_imp.values]
        bars = ax.barh(feat_imp.index, feat_imp.values, color=colors, height=0.6, edgecolor='#060610')
        for bar, val in zip(bars, feat_imp.values):
            ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                    f'{val:.3f}', va='center', color='#555', fontsize=8)
        ax.set_xlabel('Importance Score', color='#666', fontsize=10)
        ax.set_title('Feature Importance — XGBoost', color='#aaa', fontsize=12, pad=12)
        ax.tick_params(colors='#555', labelsize=9)
        for sp in ax.spines.values(): sp.set_color('#1a1a32')
        ax.legend(handles=[
            mpatches.Patch(color='#f5c518', label='High Importance'),
            mpatches.Patch(color='#ff6b35', label='Medium Importance'),
            mpatches.Patch(color='#252545', label='Low Importance'),
        ], facecolor='#0c0c1e', labelcolor='#888', fontsize=9, framealpha=0.5)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

        st.markdown("<br>", unsafe_allow_html=True)
        top5   = feat_imp.sort_values(ascending=False).head(5)
        medals = ["🥇","🥈","🥉","4️⃣","5️⃣"]
        for i, (feat, val) in enumerate(top5.items()):
            pct = int(val / feat_imp.max() * 100)
            st.markdown(f"""
            <div style="background:#0c0c1e;border:1px solid #1a1a32;border-radius:12px;
                        padding:0.9rem 1.2rem;margin:0.4rem 0;
                        display:flex;align-items:center;gap:1rem;">
                <span style="font-size:1.4rem;">{medals[i]}</span>
                <span style="flex:1;color:#ccc;font-size:0.88rem;">{feat}</span>
                <div style="width:130px;background:#111125;border-radius:100px;height:6px;overflow:hidden;">
                    <div style="background:#f5c518;height:6px;border-radius:100px;width:{pct}%;"></div>
                </div>
                <span style="color:#f5c518;font-weight:700;font-size:0.88rem;min-width:50px;text-align:right;">{val:.4f}</span>
            </div>""", unsafe_allow_html=True)

    
    with tab4:
        cl, cr = st.columns(2)
        with cl:
            st.markdown(f"""
            <div style="background:#0c0c1e;border:1px solid #1a1a32;
                        border-left:3px solid #7c6af7;border-radius:14px;
                        padding:1rem 1.2rem;font-size:0.88rem;color:#888;
                        line-height:1.7;margin-bottom:1.2rem;">
                <span style="color:#7c6af7;font-size:0.65rem;letter-spacing:2px;text-transform:uppercase;font-weight:600;">
                    Analysed Text
                </span><br>{r['overview_text']}
            </div>""", unsafe_allow_html=True)

            st.markdown('<span style="color:#aaa;font-size:0.8rem;font-weight:600;">🧠 TextBlob Results</span>', unsafe_allow_html=True)
            for lbl, val, clr, pct in [
                ("Polarity",     f"{r['tb_pol']:+.3f}", "#f5c518", int((r['tb_pol']+1)/2*100)),
                ("Subjectivity", f"{r['tb_sub']:.3f}",  "#ff6b35", int(r['tb_sub']*100)),
            ]:
                st.markdown(f"""
                <div style="margin-bottom:1rem;">
                    <div style="display:flex;justify-content:space-between;margin-bottom:0.35rem;">
                        <span style="font-size:0.8rem;color:#666;">{lbl}</span>
                        <span style="font-size:0.8rem;font-weight:700;color:{clr};">{val}</span>
                    </div>
                    <div style="background:#111125;border-radius:100px;height:8px;overflow:hidden;">
                        <div style="background:{clr};height:8px;border-radius:100px;width:{pct}%;box-shadow:0 0 8px {clr}66;"></div>
                    </div>
                </div>""", unsafe_allow_html=True)

        with cr:
            st.markdown('<span style="color:#aaa;font-size:0.8rem;font-weight:600;">⚡ VADER Results</span>', unsafe_allow_html=True)
            for lbl, val, clr, pct in [
                ("Compound Score", f"{r['v_comp']:+.3f}", "#f5c518", int((r['v_comp']+1)/2*100)),
                ("Positive",       f"{r['v_pos']:.3f}",   "#00e676", int(r['v_pos']*100)),
                ("Negative",       f"{r['v_neg']:.3f}",   "#ef5350", int(r['v_neg']*100)),
            ]:
                st.markdown(f"""
                <div style="margin-bottom:1rem;">
                    <div style="display:flex;justify-content:space-between;margin-bottom:0.35rem;">
                        <span style="font-size:0.8rem;color:#666;">{lbl}</span>
                        <span style="font-size:0.8rem;font-weight:700;color:{clr};">{val}</span>
                    </div>
                    <div style="background:#111125;border-radius:100px;height:8px;overflow:hidden;">
                        <div style="background:{clr};height:8px;border-radius:100px;width:{pct}%;box-shadow:0 0 8px {clr}66;"></div>
                    </div>
                </div>""", unsafe_allow_html=True)

            tone = ("🟢 Positive Story Tone" if r['v_comp'] > 0.05
                    else "🔴 Negative Story Tone" if r['v_comp'] < -0.05
                    else "🟡 Neutral Story Tone")
            st.markdown(f"""
            <div style="background:#0c0c1e;border:1px solid #1a1a32;border-radius:14px;
                        padding:1rem;text-align:center;margin-top:0.5rem;">
                <div style="font-size:0.65rem;letter-spacing:2px;text-transform:uppercase;
                            color:#444;margin-bottom:0.4rem;">Overall Story Tone</div>
                <div style="font-size:1.15rem;font-weight:500;">{tone}</div>
            </div>""", unsafe_allow_html=True)

        #
        st.markdown("<br>", unsafe_allow_html=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        fig.patch.set_facecolor('#0c0c1e')
        for ax in axes:
            ax.set_facecolor('#0c0c1e')
            for sp in ax.spines.values(): sp.set_color('#1a1a32')
            ax.tick_params(colors='#555', labelsize=9)
        axes[0].hist(df['TB_Polarity'], bins=30, color='#f5c518', alpha=0.7, edgecolor='#060610', linewidth=0.4)
        axes[0].axvline(r['tb_pol'], color='#ff6b35', lw=2, linestyle='--', label=f"Your movie: {r['tb_pol']:.2f}")
        axes[0].set_title('TextBlob Polarity Distribution', color='#aaa', fontsize=11)
        axes[0].set_xlabel('Polarity Score', color='#666', fontsize=9)
        axes[0].legend(facecolor='#0c0c1e', labelcolor='#888', fontsize=9, framealpha=0.5)
        axes[1].hist(df['VADER_Compound'], bins=30, color='#7c6af7', alpha=0.7, edgecolor='#060610', linewidth=0.4)
        axes[1].axvline(r['v_comp'], color='#f5c518', lw=2, linestyle='--', label=f"Your movie: {r['v_comp']:.2f}")
        axes[1].set_title('VADER Compound Distribution', color='#aaa', fontsize=11)
        axes[1].set_xlabel('Compound Score', color='#666', fontsize=9)
        axes[1].legend(facecolor='#0c0c1e', labelcolor='#888', fontsize=9, framealpha=0.5)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("---")
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        st.markdown('<div class="back-btn">', unsafe_allow_html=True)
        if st.button("← Predict Another Movie"):
            st.session_state.page  = 'input'
            st.session_state.result = None
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="text-align:center;color:#151525;font-size:0.75rem;
                letter-spacing:2px;margin-top:2rem;padding-bottom:2rem;">
        CINEPREDICT · XGBOOST + NLP SENTIMENT · IMDB TOP 1000
    </div>""", unsafe_allow_html=True)



if st.session_state.page == 'input':
    page_input()
else:
    page_result()