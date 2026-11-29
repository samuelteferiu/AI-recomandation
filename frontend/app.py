import html
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend" / "script"))
import hybrid_recommender as recommender  # noqa: E402

TMDB_API = "https://api.themoviedb.org/3"
TMDB_IMAGE = "https://image.tmdb.org/t/p"

st.set_page_config(page_title="CineAI", page_icon="🎞️", layout="wide")

# ----------------------------------------------------------------------------
# STYLE  (warm "cinema lobby" look: ink black, cream, ticket amber, film grain)
# ----------------------------------------------------------------------------
GRAIN = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'>"
    "<filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='2'/>"
    "<feColorMatrix values='0 0 0 0 1  0 0 0 0 1  0 0 0 0 1  0 0 0 .5 0'/></filter>"
    "<rect width='100%' height='100%' filter='url(%23n)' opacity='.5'/></svg>"
)

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:wght@400;500;700&family=Fraunces:ital,wght@1,400;1,600&display=swap');
:root{{--ink:#0d0c0b;--panel:#171512;--line:#2c2823;--cream:#f2e8d5;--muted:#9b9183;--amber:#ffb000;--red:#ff4d2e}}
html,body,[class*="css"]{{font-family:'DM Sans',sans-serif}}
.stApp{{background:var(--ink);color:var(--cream)}}
.stApp::before{{content:"";position:fixed;inset:0;background:url("{GRAIN}");opacity:.06;pointer-events:none;z-index:0}}
[data-testid="stHeader"]{{background:transparent}}
[data-testid="stToolbar"],[data-testid="stDecoration"],footer{{display:none!important}}
.block-container{{max-width:1400px;padding-top:1.2rem;padding-bottom:4rem}}
h1,h2,h3{{color:var(--cream)}}

/* sidebar */
[data-testid="stSidebar"]{{background:#100f0d;border-right:1px solid var(--line)}}
.brand{{font-family:'Bebas Neue';font-size:44px;letter-spacing:3px;line-height:1;color:var(--cream)}}
.brand b{{color:var(--amber);font-weight:400}}
.tag{{font-family:'Fraunces';font-style:italic;color:var(--muted);font-size:14px;margin-bottom:10px}}
[data-testid="stSidebar"] [role="radiogroup"]{{gap:2px}}
[data-testid="stSidebar"] [role="radiogroup"] label{{padding:9px 12px;border-radius:8px;border-left:3px solid transparent;transition:.15s}}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{{background:#1c1a16}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){{background:#1f1b14;border-left-color:var(--amber)}}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child{{display:none}}
.mix{{font-size:12px;color:var(--muted);margin:8px 0 3px;display:flex;justify-content:space-between}}
.bar{{height:5px;border-radius:3px;background:#26221d;overflow:hidden}}
.bar i{{display:block;height:100%;background:linear-gradient(90deg,var(--amber),var(--red))}}

/* hero */
.hero{{position:relative;border-radius:18px;overflow:hidden;padding:54px 48px 46px;margin:4px 0 26px;
  background:radial-gradient(120% 140% at 0% 0%,#2a1d0c 0%,#15120e 55%,#0d0c0b 100%);border:1px solid var(--line)}}
.hero .bd{{position:absolute;inset:0;background-size:cover;background-position:center 25%;opacity:.38;filter:saturate(.8)}}
.hero .fade{{position:absolute;inset:0;background:linear-gradient(90deg,#0d0c0b 18%,rgba(13,12,11,.55) 60%,rgba(13,12,11,.2))}}
.hero .in{{position:relative}}
.hero::after{{content:"";position:absolute;left:0;right:0;bottom:0;height:12px;
  background:repeating-linear-gradient(90deg,transparent 0 14px,#0d0c0b 14px 28px);opacity:.9}}
.kicker{{font-family:'Fraunces';font-style:italic;color:var(--amber);font-size:17px}}
.hero h1{{font-family:'Bebas Neue';font-weight:400;font-size:84px;line-height:.92;letter-spacing:1px;margin:8px 0 14px}}
.hero p{{color:#cfc4b1;max-width:560px;font-size:16px;margin:0}}

/* stats as ticket stubs */
.stubs{{display:flex;gap:16px;flex-wrap:wrap;margin-bottom:10px}}
.stub{{flex:1;min-width:190px;background:var(--panel);border:1px dashed #4a4236;border-radius:12px;padding:14px 18px;position:relative}}
.stub::before,.stub::after{{content:"";position:absolute;top:50%;width:14px;height:14px;border-radius:50%;background:var(--ink);transform:translateY(-50%)}}
.stub::before{{left:-8px}}.stub::after{{right:-8px}}
.stub .n{{font-family:'Bebas Neue';font-size:38px;letter-spacing:1px;color:var(--amber);line-height:1}}
.stub .l{{font-size:11px;letter-spacing:2px;text-transform:uppercase;color:var(--muted)}}

/* section titles */
.sec{{display:flex;align-items:baseline;gap:14px;margin:34px 0 14px}}
.sec h2{{font-family:'Bebas Neue';font-weight:400;font-size:34px;letter-spacing:1.5px;margin:0}}
.sec span{{font-family:'Fraunces';font-style:italic;color:var(--muted)}}
.sec::after{{content:"";flex:1;height:1px;background:linear-gradient(90deg,var(--line),transparent)}}

/* poster grid */
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(168px,1fr));gap:24px 20px}}
.card{{position:relative}}
.poster{{position:relative;aspect-ratio:2/3;border-radius:10px;overflow:hidden;background:#1b1914;
  box-shadow:0 10px 24px rgba(0,0,0,.45);transition:transform .25s,box-shadow .25s}}
.card:hover .poster{{transform:translateY(-6px) rotate(-.6deg);box-shadow:0 18px 34px rgba(255,176,0,.18)}}
.poster img{{width:100%;height:100%;object-fit:cover;display:block}}
.badge{{position:absolute;right:8px;top:8px;background:rgba(13,12,11,.82);color:var(--amber);font-weight:700;
  font-size:12px;padding:3px 8px;border-radius:20px;border:1px solid #4a3a14;backdrop-filter:blur(4px)}}
.match{{position:absolute;left:0;right:0;bottom:0;padding:18px 10px 8px;font-size:11px;font-weight:700;letter-spacing:1px;
  text-transform:uppercase;background:linear-gradient(transparent,rgba(13,12,11,.92));color:var(--cream)}}
.rank{{position:absolute;left:-4px;bottom:-14px;font-family:'Bebas Neue';font-size:78px;line-height:1;
  color:transparent;-webkit-text-stroke:2px var(--cream);opacity:.9;z-index:2;text-shadow:0 4px 12px rgba(0,0,0,.6)}}
.ct{{font-weight:700;font-size:14px;line-height:1.3;margin-top:10px;color:var(--cream)}}
.cm{{font-size:11.5px;color:var(--muted);margin-top:2px}}

/* detail panel */
.detail{{display:flex;gap:26px;background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:20px;margin:12px 0 18px}}
.detail img{{width:170px;border-radius:10px;flex-shrink:0}}
.detail h3{{font-family:'Bebas Neue';font-weight:400;font-size:40px;letter-spacing:1px;margin:0}}
.chips{{display:flex;gap:6px;flex-wrap:wrap;margin:8px 0}}
.chip{{font-size:11px;padding:3px 10px;border-radius:20px;border:1px solid #4a4236;color:#d9cdb8}}
.note{{background:#1a160f;border-left:3px solid var(--amber);border-radius:8px;padding:14px 18px;color:#d9cdb8;font-size:14px;margin:6px 0 16px}}
.note b{{color:var(--amber)}}

.stButton>button{{border-radius:10px;font-weight:700;min-height:44px;border:1px solid #4a4236;background:#1c1a16;color:var(--cream)}}
.stButton>button[kind="primary"]{{background:linear-gradient(90deg,var(--amber),#ff8a00);color:#1a1100;border:0}}
.stButton>button:hover{{border-color:var(--amber);color:var(--amber)}}
.stButton>button[kind="primary"]:hover{{color:#1a1100;filter:brightness(1.08)}}
.stTextInput input,.stNumberInput input{{background:#15130f;border-radius:10px}}
@media(max-width:700px){{.hero h1{{font-size:54px}}.hero{{padding:34px 24px}}.detail{{flex-direction:column}}}}
</style>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# TMDB  (poster lookup)
# ----------------------------------------------------------------------------
# Why posters were missing before:
#  1. MovieLens titles look like "Shawshank Redemption, The (1994)". TMDB can't
#     match that, so we now clean the title ("The Shawshank Redemption") first.
#  2. A failed request used to be cached for 24 hours by @st.cache_data. Failures
#     are now never cached; only real answers are.
#  3. Posters were fetched one by one. They are now fetched in parallel.


def get_tmdb_key():
    try:
        key = st.secrets.get("TMDB_API_KEY", "")
    except Exception:
        key = ""
    return (key or os.environ.get("TMDB_API_KEY", "")).strip()


def tmdb_request(path, params, key):
    """Supports both the v3 API key (32 chars) and the v4 read-access token (JWT)."""
    headers = {}
    params = dict(params)
    if key.startswith("eyJ") or len(key) > 40:
        headers["Authorization"] = f"Bearer {key}"
    else:
        params["api_key"] = key
    return requests.get(f"{TMDB_API}{path}", params=params, headers=headers, timeout=8)


@st.cache_resource
def _store():
    return {"data": {}, "lock": threading.Lock()}


ARTICLES = ("The", "A", "An", "La", "Le", "Les", "El", "Il", "Das", "Der", "Die", "L'")


def clean_title(raw, year=""):
    """'Shawshank Redemption, The (1994)' -> ('The Shawshank Redemption', '1994')."""
    title = str(raw or "").strip()
    found = re.search(r"\((\d{4})\)\s*$", title)
    if found:
        year = year or found.group(1)
        title = title[: found.start()].strip()
    # drop alternate titles in trailing parentheses: "City of Lost Children, The (Cité ...)"
    title = re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()
    for art in ARTICLES:
        suffix = f", {art}"
        if title.endswith(suffix):
            title = (f"{art} {title[: -len(suffix)]}") if art != "L'" else f"L'{title[: -len(suffix)]}"
            break
    return title, str(year)[:4] if year else ""


def tmdb_lookup(title, year, key):
    if not key or not title:
        return {}
    name, yr = clean_title(title, year)
    ck = (name.lower(), yr)
    store = _store()
    if ck in store["data"]:
        return store["data"][ck]
    base = {"query": name, "include_adult": "false"}
    try:
        items = []
        if yr:
            r = tmdb_request("/search/movie", {**base, "year": yr}, key)
            if r.status_code in (401, 403):
                store["data"]["_error"] = "TMDB rejected the key (401). Check TMDB_API_KEY."
                return {}
            r.raise_for_status()
            items = r.json().get("results", [])
        if not items:
            r = tmdb_request("/search/movie", base, key)
            r.raise_for_status()
            items = r.json().get("results", [])
    except requests.RequestException as exc:
        store["data"]["_error"] = f"Network problem reaching TMDB: {exc.__class__.__name__}"
        return {}  # NOT cached, so it retries next run
    store["data"].pop("_error", None)
    best = {}
    if items:
        best = items[0]
        if yr:
            for it in items:
                ry = str(it.get("release_date", ""))[:4]
                if ry.isdigit() and abs(int(ry) - int(yr)) <= 1:
                    best = it
                    break
    store["data"][ck] = best
    return best


def prefetch(frame, key, limit):
    """Fetch TMDB data for many movies at once."""
    if not key or frame is None or frame.empty:
        return
    rows = [(str(r.get("title", "")), year_of(r)) for _, r in frame.head(limit).iterrows()]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda t: tmdb_lookup(t[0], t[1], key), rows))


def placeholder(title):
    name, _ = clean_title(title)
    letter = html.escape(name[:1].upper() or "?")
    short = html.escape(name[:34])
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' width='300' height='450' viewBox='0 0 300 450'>"
        "<defs><linearGradient id='g' x1='0' y1='0' x2='1' y2='1'>"
        "<stop offset='0' stop-color='#2b2013'/><stop offset='1' stop-color='#120f0b'/></linearGradient></defs>"
        "<rect width='300' height='450' fill='url(#g)'/>"
        "<rect x='14' y='14' width='272' height='422' rx='8' fill='none' stroke='#4a3a14' stroke-dasharray='6 6'/>"
        f"<text x='150' y='235' font-size='150' text-anchor='middle' fill='#ffb000' opacity='.25' font-family='Georgia'>{letter}</text>"
        f"<text x='150' y='400' font-size='17' text-anchor='middle' fill='#f2e8d5' font-family='Arial'>{short}</text>"
        "</svg>"
    )
    return "data:image/svg+xml;utf8," + quote(svg)


def info(title, year=""):
    return tmdb_lookup(title, year, get_tmdb_key())


def poster_src(title, year=""):
    it = info(title, year)
    return f"{TMDB_IMAGE}/w342{it['poster_path']}" if it.get("poster_path") else placeholder(title)


def backdrop_src(title, year=""):
    it = info(title, year)
    return f"{TMDB_IMAGE}/w1280{it['backdrop_path']}" if it.get("backdrop_path") else ""


@st.cache_data(ttl=600, show_spinner=False)
def check_key(key):
    if not key:
        return "missing"
    try:
        r = tmdb_request("/configuration", {}, key)
        return "ok" if r.status_code == 200 else ("invalid" if r.status_code in (401, 403) else f"http {r.status_code}")
    except requests.RequestException:
        return "offline"


# ----------------------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------------------
def year_of(movie):
    value = movie.get("year", "")
    if value is not None and not pd.isna(value) and str(value).strip() not in ("", "nan"):
        return str(value)[:4]
    found = re.search(r"\((\d{4})\)\s*$", str(movie.get("title", "")))
    return found.group(1) if found else ""


def fmt_rating(v):
    try:
        return f"{float(v):.1f}"
    except (TypeError, ValueError):
        return "—"


def fmt_count(v):
    try:
        return f"{int(v):,}"
    except (TypeError, ValueError):
        return "0"


def section(title, sub=""):
    extra = f"<span>{html.escape(sub)}</span>" if sub else ""
    st.markdown(f'<div class="sec"><h2>{html.escape(title)}</h2>{extra}</div>', unsafe_allow_html=True)


def card_html(movie, rank=None, show_score=False):
    raw = str(movie.get("title", "Unknown"))
    name, _ = clean_title(raw)
    yr = year_of(movie)
    genres = str(movie.get("genres", "") or "").replace("|", " · ")
    parts = [
        '<div class="card"><div class="poster">',
        f'<img loading="lazy" alt="{html.escape(name)}" src="{poster_src(raw, yr)}" '
        f"onerror=\"this.onerror=null;this.src='{placeholder(raw)}'\">",
        f'<div class="badge">★ {fmt_rating(movie.get("average_rating"))}</div>',
    ]
    if show_score and "hybrid_score" in movie.index:
        try:
            parts.append(f'<div class="match">{float(movie["hybrid_score"]) * 100:.0f}% match</div>')
        except (TypeError, ValueError):
            pass
    parts.append("</div>")
    if rank is not None:
        parts.append(f'<div class="rank">{rank}</div>')
    parts.append(f'<div class="ct">{html.escape(name)}</div>')
    parts.append(f'<div class="cm">{html.escape(yr)} · {html.escape(genres[:42])}</div></div>')
    return "".join(parts)


def poster_grid(data, title, sub="", score=False, limit=12, ranked=False):
    if data is None or data.empty:
        st.info("No movies found.")
        return
    data = data.head(limit)
    section(title, sub)
    prefetch(data, get_tmdb_key(), limit)
    cards = [card_html(m, rank=(i + 1) if ranked else None, show_score=score) for i, (_, m) in enumerate(data.iterrows())]
    st.markdown('<div class="grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)


def hero(kicker, headline, text, backdrop=""):
    bd = f'<div class="bd" style="background-image:url({backdrop})"></div><div class="fade"></div>' if backdrop else ""
    st.markdown(
        f'<div class="hero">{bd}<div class="in"><div class="kicker">{html.escape(kicker)}</div>'
        f"<h1>{headline}</h1><p>{html.escape(text)}</p></div></div>",
        unsafe_allow_html=True,
    )


def stubs(items):
    body = "".join(f'<div class="stub"><div class="n">{n}</div><div class="l">{l}</div></div>' for l, n in items)
    st.markdown(f'<div class="stubs">{body}</div>', unsafe_allow_html=True)


def search_movies(query, limit=50):
    return recommender.search_movies(model, query, limit=limit)


# ----------------------------------------------------------------------------
# MODEL
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading recommendation model...")
def load_model():
    return recommender.load_hybrid_model()


try:
    model = load_model()
except Exception as error:
    st.error("The recommendation model could not be loaded.")
    st.exception(error)
    st.stop()

movies = model["movies"]
ratings = model["ratings"]
api_key = get_tmdb_key()

# ----------------------------------------------------------------------------
# SIDEBAR  (the only navigation)
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="brand">CINE<b>AI</b></div><div class="tag">a cinema lobby for your taste</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigate",
        ["Home", "Discover", "Because You Liked…", "Taste Profiles", "Search", "Engine"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**How picks are made**")
    for label, w in (
        ("Content (what it's like)", recommender.CONTENT_WEIGHT),
        ("Collaborative (who liked it)", recommender.COLLABORATIVE_WEIGHT),
        ("Popularity", recommender.POPULARITY_WEIGHT),
    ):
        st.markdown(
            f'<div class="mix"><span>{label}</span><span>{w:.0%}</span></div><div class="bar"><i style="width:{w * 100:.0f}%"></i></div>',
            unsafe_allow_html=True,
        )
    st.markdown("---")
    status = check_key(api_key)
    if status == "ok":
        st.caption("🟢 TMDB connected — posters on")
    elif status == "missing":
        st.warning("No TMDB key found. Add `TMDB_API_KEY` to `.streamlit/secrets.toml` (next to where you run `streamlit run`).")
    elif status == "invalid":
        st.error("TMDB rejected your key. Use the **API Key (v3)** from your TMDB account settings.")
    else:
        st.warning(f"Can't reach TMDB right now ({status}).")
    last_error = _store()["data"].get("_error")
    if last_error:
        st.caption(last_error)
    st.caption("MovieLens data · TMDB images")

# ----------------------------------------------------------------------------
# PAGES
# ----------------------------------------------------------------------------
if page == "Home":
    popular = movies.sort_values(["rating_count", "average_rating"], ascending=False)
    bd = ""
    if api_key and not popular.empty:
        top = popular.iloc[0]
        bd = backdrop_src(str(top["title"]), year_of(top))
    hero("Tonight's feature presentation", "FIND THE FILM<br>YOU DIDN'T KNOW<br>YOU NEEDED", "Content analysis, audience patterns and popularity, blended into one set of picks.", bd)
    stubs([("Movies", f"{len(movies):,}"), ("Ratings", f"{len(ratings):,}"), ("Raters", f"{ratings['userId'].nunique():,}")])
    poster_grid(popular, "Most watched", "ranked by number of ratings", limit=10, ranked=True)
    high = movies[movies["rating_count"] >= 100].sort_values("average_rating", ascending=False)
    poster_grid(high, "Critically loved", "100+ ratings, highest average", limit=10, ranked=True)

elif page == "Discover":
    hero("Browse the archive", "PICK A GENRE,<br>PICK A MOOD", "Filter the MovieLens collection and sort it your way.")
    genres = sorted({g.strip() for val in movies["genres"].dropna().astype(str) for g in val.split("|") if g.strip() and g.strip() != "(no genres listed)"})
    c1, c2 = st.columns(2)
    genre = c1.selectbox("Genre", ["All genres"] + genres)
    sorting = c2.selectbox("Sort by", ["Popular", "Highest rated", "Most rated", "Newest"])
    data = movies.copy()
    if genre != "All genres":
        data = data[data["genres"].astype(str).str.split("|").apply(lambda g: genre in g)]
    if sorting == "Popular":
        data = data.sort_values(["rating_count", "average_rating"], ascending=False)
    elif sorting == "Highest rated":
        data = data[data["rating_count"] >= 50].sort_values("average_rating", ascending=False)
    elif sorting == "Most rated":
        data = data.sort_values("rating_count", ascending=False)
    elif "year" in data.columns:
        data = data.sort_values("year", ascending=False)

    state_key = f"limit_{genre}_{sorting}"
    st.session_state.setdefault(state_key, 20)
    poster_grid(data, genre if genre != "All genres" else "Everything", f"{len(data):,} films", limit=st.session_state[state_key])
    if st.session_state[state_key] < len(data):
        if st.button("Show more films", use_container_width=True):
            st.session_state[state_key] += 20
            st.rerun()

elif page == "Because You Liked…":
    hero("Start from one film", "ONE MOVIE.<br>MANY NEW FAVORITES.", "Pick a film you love. The hybrid model finds films that feel similar and that similar audiences enjoyed.")
    query = st.text_input("Find a starting movie", placeholder="e.g. Inception")
    if query:
        results = search_movies(query, limit=100)
        if results is not None and not results.empty:
            results = results.copy()
            results["label"] = results["title"] + " (" + results["movieId"].astype(str) + ")"
            label = st.selectbox("Choose a movie", results["label"].tolist())
            sel = results[results["label"] == label].iloc[0]
            raw, yr = str(sel["title"]), year_of(sel)
            meta = info(raw, yr)
            chips = "".join(f'<span class="chip">{html.escape(g)}</span>' for g in str(sel.get("genres", "")).split("|") if g)
            overview = html.escape(meta.get("overview", "") or "")
            st.markdown(
                f'<div class="detail"><img src="{poster_src(raw, yr)}"><div>'
                f"<h3>{html.escape(clean_title(raw)[0])} <span style='color:#9b9183;font-size:24px'>{yr}</span></h3>"
                f'<div class="chips">{chips}</div>'
                f'<div style="color:#ffb000;font-weight:700">★ {fmt_rating(sel.get("average_rating"))} '
                f'<span style="color:#9b9183;font-weight:400">· {fmt_count(sel.get("rating_count"))} ratings</span></div>'
                f'<p style="color:#cfc4b1;margin-top:10px">{overview}</p></div></div>',
                unsafe_allow_html=True,
            )
            n = st.slider("How many suggestions?", 5, 30, 10, 5)
            if st.button("Find my next movie", type="primary", use_container_width=True):
                with st.spinner("Finding similar films..."):
                    recs = recommender.recommend_for_movie(model, int(sel["movieId"]), top_n=n)
                poster_grid(recs, "Because you liked it", clean_title(raw)[0], True, n)
        else:
            st.warning("No matching movie found.")

elif page == "Taste Profiles":
    hero("Personalized picks", "WHOSE TASTE<br>SHALL WE READ?", "Recommendations built from one MovieLens rater's history and the people who rate like them.")
    st.markdown(
        '<div class="note"><b>What is a User ID?</b><br>'
        "MovieLens is a public dataset of ratings collected from real people. To keep them anonymous, every person was given a number "
        "(1 to {max}). It is <b>not</b> your account and there is no login in this app. "
        "Pick any number, or press <i>Surprise me</i>, and the app reads that person's ratings, works out their taste, "
        "and recommends films they haven't rated yet. It's a way to demo personalization without needing you to rate hundreds of movies.</div>".format(max=f"{ratings['userId'].nunique():,}"),
        unsafe_allow_html=True,
    )
    user_map = model["collaborative_model"]["user_to_index"]
    st.session_state.setdefault("uid", 1)
    c1, c2 = st.columns([3, 1])
    with c2:
        st.write("")
        st.write("")
        if st.button("🎲 Surprise me", use_container_width=True):
            st.session_state["uid"] = int(ratings["userId"].sample(1).iloc[0])
            st.rerun()
    with c1:
        user_id = st.number_input("MovieLens user number", min_value=1, step=1, key="uid")

    if int(user_id) in user_map:
        history = ratings[ratings["userId"] == int(user_id)]
        rated = history.merge(movies[["movieId", "title", "genres", "year", "average_rating"]], on="movieId", how="left")
        fav = (
            rated.assign(g=rated["genres"].astype(str).str.split("|")).explode("g")
            .query("g != '(no genres listed)' and rating >= 4")["g"].value_counts().head(4).index.tolist()
        )
        stubs([
            ("Movies rated", f"{len(history):,}"),
            ("Average score", fmt_rating(history["rating"].mean())),
            ("Loves", " / ".join(fav) if fav else "—"),
        ])
        n = st.slider("Recommendations", 5, 30, 10, 5, key="user_recs")
        if st.button("Build recommendations", type="primary", use_container_width=True):
            with st.spinner("Learning this taste..."):
                recs = recommender.recommend_for_user(model, int(user_id), top_n=n)
            poster_grid(recs, "Next on their list", f"for rater #{int(user_id)}", True, n)
        fav_movies = rated.sort_values("rating", ascending=False).head(10).copy()
        fav_movies["average_rating"] = fav_movies["rating"]
        poster_grid(fav_movies, "Their favorites", "badge shows THEIR rating", limit=10)
    else:
        st.warning(f"No rater #{int(user_id)} in this dataset.")

elif page == "Search":
    hero("The library", "SEARCH<br>YOUR NEXT WATCH", "Find any title in the collection.")
    query = st.text_input("Movie title", placeholder="Type a title...")
    if query:
        results = search_movies(query, limit=50)
        if results is None or results.empty:
            st.warning("No matches.")
        else:
            poster_grid(results, "Results", f"{len(results)} found", limit=24)

elif page == "Engine":
    hero("Under the hood", "THE<br>ENGINE ROOM", "Monitor the dataset and rebuild the hybrid model when needed.")
    stubs([("Movies", f"{len(movies):,}"), ("Ratings", f"{len(ratings):,}"), ("Users", f"{ratings['userId'].nunique():,}")])
    st.warning("Retraining rebuilds the model and may take several minutes.")
    if st.button("Retrain recommendation model", type="primary", use_container_width=True):
        with st.spinner("Retraining..."):
            try:
                recommender.train_hybrid_model()
                load_model.clear()
                st.success("Model rebuilt.")
                st.rerun()
            except Exception as error:
                st.error("Retraining failed.")
                st.exception(error)

st.markdown(
    '<div style="text-align:center;color:#6f675b;font-size:11px;margin-top:50px">CineAI · MovieLens recommendations · '
    "This product uses the TMDB API but is not endorsed or certified by TMDB.</div>",
    unsafe_allow_html=True,
)