"""ShopMind - live demo (Streamlit).

E-commerce product recommendation system built with the Data Mining course algorithms.
Run locally:   streamlit run streamlit_app.py
It reads the results that `python -m recsys.pipeline` wrote to artifacts/.
"""
from __future__ import annotations

import base64
import html
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"

st.set_page_config(page_title="ShopMind · Product recommendations", page_icon="🛍️", layout="wide",
                   initial_sidebar_state="expanded")

# =============================================================================== style
COBALT, MINT, AMBER, ROSE, SKY, VIOLET = "#7B8AFF", "#34D8A4", "#FFCB3D", "#FF7A9C", "#5CC8FF", "#C39BFF"
SEG_COLORS = [COBALT, MINT, AMBER, ROSE, SKY, VIOLET, "#FF9F5A", "#9BE15D"]

def _font_css() -> str:
    """Embed the bundled fonts as base64 so they work on any host (no static file serving needed)."""
    out = []
    for fam, file, weight in [("Bricolage Grotesque", "bricolage.woff2", "200 800"), ("IBM Plex Sans", "plex-400.woff2", "400"),
                              ("IBM Plex Sans", "plex-500.woff2", "500"), ("IBM Plex Sans", "plex-600.woff2", "600")]:
        f = ROOT / "static" / file
        if f.exists():
            b64 = base64.b64encode(f.read_bytes()).decode()
            out.append(f"@font-face {{ font-family:'{fam}'; src:url(data:font/woff2;base64,{b64}) format('woff2'); font-weight:{weight}; font-display:swap; }}")
    return "\n".join(out)


st.markdown("<style>" + _font_css() + "</style>", unsafe_allow_html=True)
st.markdown("""
<style>
:root { --ink:#EEF1FC; --soft:#A8B0CE; --faint:#747D9E; --line:rgba(255,255,255,.09); --glass:rgba(255,255,255,.045); }
html, body, [class*="css"], .stMarkdown, p, li, label, .stTextInput input, .stSelectbox, button { font-family:'IBM Plex Sans',system-ui,sans-serif; }
h1, h2, h3, h4 { font-family:'Bricolage Grotesque',system-ui,sans-serif !important; letter-spacing:-.02em; color:var(--ink) !important; }
.stApp {
  background:
    radial-gradient(42rem 42rem at 8% -6%, rgba(80,96,255,.30), transparent 60%),
    radial-gradient(36rem 36rem at 96% 18%, rgba(32,200,170,.14), transparent 60%),
    radial-gradient(40rem 30rem at 60% 108%, rgba(255,190,60,.10), transparent 60%),
    #070A16;
  background-attachment: fixed;
}
[data-testid="stHeader"] { background: rgba(7,10,22,.55); backdrop-filter: blur(18px); }
[data-testid="stSidebar"] { background: rgba(10,14,30,.72); backdrop-filter: blur(22px); border-right:1px solid var(--line); }
.block-container { padding-top: 2.2rem; max-width: 1320px; }
/* glass containers */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {
  background: var(--glass); border:1px solid var(--line) !important; border-radius:18px;
  backdrop-filter: blur(18px) saturate(150%); box-shadow: 0 24px 60px -24px rgba(0,0,0,.75), inset 0 1px 0 rgba(255,255,255,.06);
}
div[data-testid="stMetric"] { background:var(--glass); border:1px solid var(--line); border-radius:16px; padding:14px 16px; backdrop-filter:blur(18px); }
div[data-testid="stMetricValue"] { font-family:'Bricolage Grotesque',sans-serif; color:var(--ink); font-size:1.7rem; }
div[data-testid="stMetricValue"] > div { overflow:visible; text-overflow:clip; white-space:nowrap; }
.stButton > button, .stDownloadButton > button {
  border-radius:12px; border:1px solid rgba(255,255,255,.12); background:rgba(255,255,255,.05); color:var(--ink);
  transition: all .15s ease;
}
.stButton > button:hover { background:#7B8AFF; color:#0B0F22; border-color:transparent; box-shadow:0 0 0 1px rgba(123,138,255,.55), 0 10px 40px -12px rgba(123,138,255,.65); }
.stButton > button[kind="primary"] { background:#7B8AFF; color:#0B0F22; border:none; box-shadow:0 10px 40px -12px rgba(123,138,255,.65); }
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:14px; overflow:hidden; }
.stTabs [data-baseweb="tab-list"] { gap:6px; }
.stTabs [data-baseweb="tab"] { background:var(--glass); border:1px solid var(--line); border-radius:999px; padding:6px 16px; height:auto; }
.stTabs [aria-selected="true"] { background:#7B8AFF !important; color:#0B0F22 !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }
/* hero */
.hero { position:relative; overflow:hidden; border-radius:28px; padding:42px 46px; margin:6px 0 22px;
  background: linear-gradient(140deg, rgba(123,138,255,.22), rgba(255,255,255,.035) 45%, rgba(52,216,164,.08));
  border:1px solid rgba(255,255,255,.10); box-shadow:0 30px 80px -30px rgba(0,0,0,.8), inset 0 1px 0 rgba(255,255,255,.10);
  backdrop-filter: blur(24px); display:grid; grid-template-columns: 1.6fr 1fr; gap:32px; }
.hero .kicker { color:rgba(255,255,255,.7); font-size:15px; display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
.hero .chip { border:1px solid rgba(255,255,255,.16); background:rgba(255,255,255,.07); border-radius:999px; padding:3px 12px; font-size:12px; color:rgba(255,255,255,.85); }
.hero h1 { font-size: clamp(2.4rem, 5.2vw, 4.4rem) !important; line-height:.95 !important; margin:.35em 0 .3em !important; font-weight:800 !important; }
.hero h1 .hl { color:#FFCB3D; text-shadow:0 0 40px rgba(255,203,61,.35); }
.hero p.lead { color:rgba(255,255,255,.72); max-width:60ch; margin:0; }
.hero dl { border-left:1px solid rgba(255,255,255,.1); padding-left:32px; display:grid; gap:16px; align-content:end; margin:0; }
.hero dt { color:rgba(255,255,255,.6); font-size:13px; } .hero dd { margin:0; font-family:'Bricolage Grotesque'; font-size:2rem; font-weight:700; color:#fff; }
.hero dd.small { font-size:1.05rem; font-family:'IBM Plex Sans'; font-weight:500; }
@media (max-width: 900px) { .hero { grid-template-columns: 1fr; padding:28px; } .hero dl { border-left:0; padding-left:0; border-top:1px solid rgba(255,255,255,.1); padding-top:18px; } }
/* product card */
.pcard .plate { background: radial-gradient(circle at 50% 35%, #ffffff, #e9ebf3); border-radius:13px; aspect-ratio: 4/4.4; display:flex; align-items:center; justify-content:center; overflow:hidden; position:relative; }
.pcard .plate img { width:100%; height:100%; object-fit:contain; padding:14px; mix-blend-mode:multiply; }
.pcard .noimg { width:100%; height:100%; display:flex; align-items:flex-end; padding:14px; font-family:'Bricolage Grotesque'; font-weight:800; font-size:1.25rem; line-height:1; }
.pcard .sticker { position:absolute; top:10px; right:8px; background:#FFCB3D; color:#141B34; font-weight:700; font-size:12.5px; padding:3px 8px; border-radius:7px; transform:rotate(-4deg); box-shadow:0 6px 18px -6px rgba(255,203,61,.7); }
.pcard .title { color:var(--ink); font-weight:500; line-height:1.3; margin:10px 0 4px; height:2.6em; overflow:hidden; display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; }
.pcard .row { display:flex; justify-content:space-between; align-items:center; }
.pcard .stars { color:var(--soft); font-size:13.5px; } .pcard .stars b { color:var(--ink); font-weight:500; }
.pcard .price { font-family:'Bricolage Grotesque'; font-weight:700; font-size:1.15rem; color:var(--ink); }
.pcard .why { color:var(--soft); font-size:12.5px; line-height:1.35; margin-top:6px; height:2.7em; overflow:hidden; }
.pcard .why b { color:var(--ink); font-weight:500; }
.pcard .metric { margin-top:6px; display:flex; gap:6px; flex-wrap:wrap; }
.pcard .metric span { border:1px solid var(--line); background:rgba(255,255,255,.04); border-radius:8px; padding:2px 7px; font-size:11.5px; color:var(--soft); }
.pcard .metric span b { color:var(--ink); }
.muted { color:var(--soft); } .faint { color:var(--faint); font-size:13px; }
.section-title { margin: 26px 0 4px; } .section-sub { color:var(--faint); margin-bottom:12px; font-size:14px; }
.brand { display:flex; align-items:center; gap:10px; margin:4px 0 14px; }
.brand .logo { width:38px; height:38px; border-radius:11px; display:grid; place-items:center; color:#fff; font-family:'Bricolage Grotesque'; font-weight:800; font-size:20px;
  background:linear-gradient(135deg,#8E9BFF,#4D5CF5); box-shadow:0 0 0 1px rgba(123,138,255,.55), 0 10px 40px -12px rgba(123,138,255,.65); }
.brand .name { font-family:'Bricolage Grotesque'; font-weight:800; font-size:22px; color:#fff; }
pre.rules { background:rgba(0,0,0,.3); border:1px solid var(--line); border-radius:12px; padding:14px; color:var(--soft); font-size:12.5px; max-height:360px; overflow:auto; }
</style>
""", unsafe_allow_html=True)


# =============================================================================== data
@st.cache_data(show_spinner="Loading ShopMind data…")
def load():
    j = lambda n: json.loads((ART / n).read_text(encoding="utf-8"))  # noqa: E731
    items = {it["id"]: it for it in j("items.json")}
    return {
        "items": items, "popular": j("popular.json"), "trending": j("trending.json"),
        "sim_content": j("similar_content.json"), "sim_cf": j("similar_cf.json"), "bundles": j("bundles.json"),
        "rules": j("rules.json"), "users": {u["user_id"]: u for u in j("users.json")},
        "recs": j("recommendations.json"), "report": j("report.json"),
    }


if not (ART / "items.json").exists():
    st.error("No results found in artifacts/. Run `python -m recsys.pipeline` first.")
    st.stop()
D = load()
ITEMS, REPORT = D["items"], D["report"]
ALGOS = {
    "hybrid": ("Hybrid", "L11 + L12", "Weighted mix of item-item CF, user-user CF, content-based and personalised PageRank."),
    "item_item_baseline": ("Item-Item CF + Baseline", "L11", "Global baseline (μ + bₓ + bᵢ) corrected by the k most similar items the shopper rated."),
    "item_item": ("Item-Item CF", "L11 / L7", "Weighted average of the shopper's ratings on the k most similar items (centred cosine)."),
    "user_user": ("User-User CF", "L11 / L7", "Mean-centred weighted ratings of the k most similar shoppers."),
    "content": ("Content-Based", "L11", "TF-IDF item profiles matched against the shopper's rating-weighted profile."),
    "pagerank": ("Personalised PageRank", "L12", "Random walk on the co-purchase graph that teleports back to products the shopper liked."),
    "popularity": ("Most Popular", "L11", "Most-rated products, the same for everybody (not personalised)."),
}
PLOT = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="IBM Plex Sans", color="#A8B0CE"), margin=dict(l=10, r=10, t=36, b=10))

if "cart" not in st.session_state:
    st.session_state.cart = []
if "product" not in st.session_state:
    st.session_state.product = None


def money(v):
    return f"${v:,.2f}"


def esc(s):
    return html.escape(str(s or ""))


COVERS = [("#1A2150", "#9AA6FF"), ("#0F2E2A", "#5BE3B6"), ("#2A2140", "#C9A8FF"), ("#2B2412", "#FFCB3D"), ("#142236", "#7CCBFF")]


def card_html(it, match=None, because=None, metrics=None):
    bg, fg = COVERS[sum(map(ord, it["id"])) % len(COVERS)]
    img = (f'<img src="{esc(it["image"])}" alt="" loading="lazy" '
           f'onerror="this.style.display=\'none\'">' if it.get("image") else
           f'<div class="noimg" style="background:{bg};color:{fg}">{esc(" ".join(it["title"].split()[:3]))}</div>')
    sticker = f'<span class="sticker">{round(match * 100)}% match</span>' if match is not None else ""
    why = f'<div class="why">Because you liked <b>{esc(because)}</b></div>' if because else ""
    met = ""
    if metrics:
        met = '<div class="metric">' + "".join(f"<span><b>{esc(v)}</b> {esc(k)}</span>" for k, v in metrics.items()) + "</div>"
    return (f'<div class="pcard"><div class="plate">{img}{sticker}</div>'
            f'<div class="title">{esc(it["title"])}</div>'
            f'<div class="row"><span class="stars">★ <b>{it["rating"]:.1f}</b> ({it["n_ratings"]})</span>'
            f'<span class="price">{money(it["price"])}</span></div>{why}{met}</div>')


def add_to_cart(pid):
    if pid not in st.session_state.cart:
        st.session_state.cart.append(pid)
        st.toast(f"Added to cart: {ITEMS[pid]['title'][:60]}", icon="🛒")


def open_product(pid):
    st.session_state.product = pid
    st.session_state.goto = "product"          # page switch happens after the callback (see bottom)


def grid(entries, key, cols=5):
    """entries: list of dicts {id, match?, because?, metrics?}"""
    entries = [e for e in entries if e["id"] in ITEMS]
    for start in range(0, len(entries), cols):
        row = st.columns(cols, gap="small")
        for col, e in zip(row, entries[start:start + cols]):
            with col:
                with st.container(border=True):
                    st.markdown(card_html(ITEMS[e["id"]], e.get("match"), e.get("because"), e.get("metrics")), unsafe_allow_html=True)
                    a, b = st.columns(2, gap="small")
                    a.button("View", key=f"{key}-d-{e['id']}", on_click=open_product, args=(e["id"],), width="stretch")
                    b.button("Add", key=f"{key}-a-{e['id']}", on_click=add_to_cart, args=(e["id"],), width="stretch", type="primary")


def section(title, sub=None):
    st.markdown(f'<h3 class="section-title">{esc(title)}</h3>' + (f'<div class="section-sub">{esc(sub)}</div>' if sub else ""),
                unsafe_allow_html=True)


def bundle_suggestions(cart_ids, n=6):
    """Live association-rule lookup (rules are sorted by lift): IF cart contains X THEN suggest Y."""
    cart = set(cart_ids)
    out = {}
    for r in D["rules"]:
        if set(r["antecedent"]) <= cart:
            for c in r["consequent"]:
                if c not in cart and c not in out and c in ITEMS:
                    out[c] = r
        if len(out) >= n:
            break
    return out


def shopper_label(uid):
    u = D["users"][uid]
    return f'{u["name"]} · {u["segment"] or "—"} · {u["n_ratings"]} ratings'


# =============================================================================== sidebar
with st.sidebar:
    st.markdown('<div class="brand"><div class="logo">S</div><div class="name">ShopMind</div></div>', unsafe_allow_html=True)
    st.caption("E-commerce product recommendations built with Data Mining algorithms · Amazon Reviews 2023 (Video Games)")


# =============================================================================== pages
def page_store():
    uids = list(D["users"])
    with st.sidebar:
        uid = st.selectbox("Shopping as", uids, format_func=shopper_label, key="shopper")
    u = D["users"][uid]
    words = u["interests"][:4] or ["a bit of everything"]
    taste = "".join(f'<span class="{"hl" if i % 2 else ""}">{esc(w)}{", " if i < len(words) - 1 else "."}</span>' for i, w in enumerate(words))
    seg = f'<span class="chip" title="K-Means segment (Lecture 9)">Segment: {esc(u["segment"])}</span>' if u.get("segment") else ""
    st.markdown(f"""
    <div class="hero"><div>
      <div class="kicker">{esc(u['name'])} is into {seg}</div>
      <h1>{taste}</h1>
      <p class="lead">These words come from the TF-IDF profile of the {u['n_ratings']} products {esc(u['name'])} rated.
      Every shelf below is built from that history by a different algorithm.</p></div>
      <dl><div><dt>Ratings given</dt><dd>{u['n_ratings']}</dd></div>
          <div><dt>Average rating</dt><dd>{u['avg_rating']:.2f} ★</dd></div>
          <div><dt>Favourite product</dt><dd class="small">{esc(u['favourite'])}</dd></div></dl>
    </div>""", unsafe_allow_html=True)

    algo = st.segmented_control("Recommend with", list(ALGOS), format_func=lambda k: ALGOS[k][0], default="hybrid", key="algo")
    algo = algo or "hybrid"
    name, lec, desc = ALGOS[algo]
    st.markdown(f'<div class="muted" style="margin:-4px 0 6px"><b style="color:#EEF1FC">{name}</b> ({lec}): {desc}</div>', unsafe_allow_html=True)
    lst = D["recs"][uid][algo][:10]
    sc = [s for _, s, _ in lst] or [1]
    lo, hi = min(sc), max(sc)
    entries = [{"id": i, "match": 0.6 + 0.39 * ((s - lo) / (hi - lo)) if hi > lo else 0.9,
                "because": ITEMS[b]["title"] if b in ITEMS else None} for i, s, b in lst]
    section("Picked for you", f"Ranked by {name}")
    grid(entries, f"rec-{algo}")

    fav = next((i for i, r in u["history"] if r >= 4 and i in D["sim_cf"]), None)
    if fav:
        section(f"Because you liked {ITEMS[fav]['title'][:60]}", "Item-item collaborative filtering · centred cosine")
        grid([{"id": i, "metrics": {"similarity": f"{s:.2f}"}} for i, s in D["sim_cf"][fav][:5]], "because")
    section("Trending now", "PageRank on the co-purchase graph")
    grid([{"id": i} for i in D["trending"]["All"][:5]], "trend")
    with st.expander(f"Shopping history of {u['name']} (what the algorithms learned from)"):
        hist = pd.DataFrame([{"Product": ITEMS[i]["title"], "Rating": "★" * int(r), "Category": ITEMS[i]["category"]}
                             for i, r in u["history"] if i in ITEMS])
        st.dataframe(hist, hide_index=True, width="stretch")


def page_taste():
    st.markdown('<h1>Build your taste</h1>', unsafe_allow_html=True)
    st.markdown('<p class="muted">Pick a few games you like. Recommendations are computed live from the item-item similarity '
                'graph (collaborative filtering), the TF-IDF content similarity and the association rules.</p>', unsafe_allow_html=True)
    titles = {it["id"]: it["title"] for it in sorted(ITEMS.values(), key=lambda x: -x["n_ratings"])}
    c1, c2 = st.columns([3, 1.2])
    with c1:
        liked = st.multiselect("Games you like", list(titles), format_func=lambda i: titles[i],
                               default=list(titles)[:0], placeholder="Search 3,000 products, e.g. Zelda, Kinect, FIFA…", max_selections=10)
    with c2:
        w_cf = st.slider("Collaborative vs content", 0.0, 1.0, 0.7, 0.05,
                         help="1 = only 'shoppers who liked this also liked', 0 = only 'similar description'")
    if not liked:
        st.info("Start by picking 2–3 games above. Try a Nintendo Switch game and an Amiibo, or a Kinect game.")
        section("Popular starting points", "Most-rated products")
        grid([{"id": i} for i in D["popular"]["most_popular"][:10]], "start")
        return
    score, reason = defaultdict(float), {}
    for i in liked:
        for j, s in D["sim_cf"].get(i, []):
            score[j] += w_cf * s
            reason.setdefault(j, i)
        for j, s in D["sim_content"].get(i, []):
            score[j] += (1 - w_cf) * s
            reason.setdefault(j, i)
    rules = bundle_suggestions(liked, 20)
    for j, r in rules.items():
        score[j] += 0.15 * min(r["lift"], 50) / 50          # small boost from association rules
        reason.setdefault(j, r["antecedent"][0])
    ranked = [(j, s) for j, s in sorted(score.items(), key=lambda kv: -kv[1]) if j not in liked][:15]
    if not ranked:
        st.warning("No neighbours found for these products. Try other games.")
        return
    hi = ranked[0][1]
    section("Recommended for your taste", f"Top {len(ranked)} · score = Σ similarities to the games you picked")
    grid([{"id": j, "match": 0.55 + 0.44 * s / hi, "because": ITEMS[reason[j]]["title"] if reason.get(j) in ITEMS else None}
          for j, s in ranked], "taste")
    if rules:
        section("Frequently bought together with your picks", "Association rules mined with FP-Growth")
        grid([{"id": j, "metrics": {"lift": f"{r['lift']:.1f}", "conf": f"{100 * r['confidence']:.0f}%"}} for j, r in list(rules.items())[:5]], "taste-rules")


def page_browse():
    st.markdown('<h1>Browse</h1>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns([2.2, 1.3, 1.2])
    q = c1.text_input("Search", placeholder="Search games, consoles, brands", label_visibility="collapsed")
    cats = ["All categories"] + [c for c, _ in pd.Series([it["category"] for it in ITEMS.values()]).value_counts().head(12).items()]
    cat = c2.selectbox("Category", cats, label_visibility="collapsed")
    sort = c3.selectbox("Sort", ["Most popular", "Top rated", "PageRank", "Price: low to high", "Price: high to low"], label_visibility="collapsed")
    items = list(ITEMS.values())
    if q:
        words = q.lower().split()
        items = [it for it in items if all(w in (it["title"] + " " + it["store"]).lower() for w in words)]
    if cat != "All categories":
        items = [it for it in items if it["category"] == cat]
    key = {"Most popular": lambda it: -it["n_ratings"], "Top rated": lambda it: -it["weighted_rating"], "PageRank": lambda it: it["pagerank_rank"],
           "Price: low to high": lambda it: it["price"], "Price: high to low": lambda it: -it["price"]}[sort]
    items.sort(key=key)
    st.caption(f"{len(items):,} products")
    per = 20
    pages = max(1, (len(items) + per - 1) // per)
    page = st.number_input("Page", 1, pages, 1, key="bpage") if pages > 1 else 1
    grid([{"id": it["id"]} for it in items[(page - 1) * per: page * per]], f"browse-{page}")


def page_product():
    pid = st.session_state.product
    titles = {it["id"]: it["title"] for it in sorted(ITEMS.values(), key=lambda x: -x["n_ratings"])}
    pick = st.selectbox("Product", list(titles), index=list(titles).index(pid) if pid in titles else 0, format_func=lambda i: titles[i])
    st.session_state.product = pick
    p = ITEMS[pick]
    a, b = st.columns([1, 1.25], gap="large")
    with a:
        with st.container(border=True):
            st.markdown(card_html(p).split('<div class="title">')[0] + "</div>", unsafe_allow_html=True)
    with b:
        st.markdown(f'<div class="faint">{esc(p["store"] or "Unknown brand")} · {esc(p["category"])}</div>'
                    f'<h1 style="font-size:2.3rem;margin:.2em 0">{esc(p["title"])}</h1>', unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        m3, m4 = st.columns(2)
        m1.metric("Price", money(p["price"]), help="Estimated from the category median" if p["price_estimated"] else None)
        m2.metric("Rating", f'{p["rating"]:.2f} ★', f'{p["n_ratings"]} ratings', delta_color="off", delta_arrow="off")
        m3.metric("PageRank", f'#{p["pagerank_rank"]}', "in store", delta_color="off", delta_arrow="off")
        m4.metric("Price band", p["price_bin"])
        st.button("Add to cart", type="primary", on_click=add_to_cart, args=(pick,))
        if p["features"] or p["description"]:
            st.markdown(f'<p class="muted" style="max-width:68ch">{esc((p["features"] + " " + p["description"])[:700])}</p>', unsafe_allow_html=True)
    bundles = D["bundles"].get(pick, [])
    if bundles:
        section("Frequently bought together", "Association rules (FP-Growth). Lift > 1: bought together more often than chance.")
        grid([{"id": x["item_id"], "metrics": {"lift": f'{x["lift"]:.1f}', "conf": f'{100 * x["confidence"]:.0f}%', "support": f'{100 * x["support"]:.2f}%'}}
              for x in bundles[:5]], "bund")
    section("Shoppers who liked this also liked", "Item-item collaborative filtering · centred cosine")
    grid([{"id": i, "metrics": {"similarity": f"{s:.2f}"}} for i, s in D["sim_cf"].get(pick, [])[:5]], "pcf")
    section("Similar by description", "Content-based · TF-IDF cosine")
    grid([{"id": i, "metrics": {"cosine": f"{s:.2f}"}} for i, s in D["sim_content"].get(pick, [])[:5]], "pcb")


def page_cart():
    st.markdown('<h1>Your cart</h1>', unsafe_allow_html=True)
    cart = [c for c in st.session_state.cart if c in ITEMS]
    if not cart:
        st.info("Your cart is empty. Add products from the Store or Browse pages to see live 'frequently bought together' suggestions.")
        return
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        for pid in cart:
            it = ITEMS[pid]
            with st.container(border=True):
                c1, c2, c3 = st.columns([0.9, 3, 1])
                if it["image"]:
                    c1.markdown(f'<div class="pcard"><div class="plate" style="aspect-ratio:1"><img src="{esc(it["image"])}" alt=""></div></div>',
                                unsafe_allow_html=True)
                c2.markdown(f'**{esc(it["title"])}**  \n{money(it["price"])}')
                c3.button("Remove", key=f"rm-{pid}", on_click=st.session_state.cart.remove, args=(pid,))
        st.metric("Total", money(sum(ITEMS[c]["price"] for c in cart)), f"{len(cart)} items", delta_color="off", delta_arrow="off")
        st.button("Clear cart", on_click=lambda: st.session_state.cart.clear())
        st.caption("Demo store: no real checkout.")
    with right:
        sugg = bundle_suggestions(cart)
        if sugg:
            section("Frequently bought together", "Association rules found live for the products in your cart")
            for j, r in sugg.items():
                with st.container(border=True):
                    c1, c2 = st.columns([3, 1])
                    because = " + ".join(ITEMS[a]["title"][:30] for a in r["antecedent"] if a in ITEMS)
                    c1.markdown(f'**{esc(ITEMS[j]["title"])}**  \n<span class="faint">IF {esc(because)} → lift {r["lift"]:.1f}, '
                                f'confidence {100 * r["confidence"]:.0f}%, support {100 * r["support"]:.2f}%</span>', unsafe_allow_html=True)
                    c2.button("Add", key=f"sg-{j}", on_click=add_to_cart, args=(j,), type="primary", width="stretch")
        else:
            section("Shoppers who liked these also liked", "No association rule covers this cart yet, so item-item CF neighbours are shown")
            seen, out = set(cart), []
            for c in cart:
                for j, s in D["sim_cf"].get(c, [])[:4]:
                    if j not in seen:
                        seen.add(j)
                        out.append({"id": j, "metrics": {"similarity": f"{s:.2f}"}})
            grid(out[:6], "cartcf", cols=3)


def page_lab():
    st.markdown('<h1>Algorithm Lab</h1>', unsafe_allow_html=True)
    e = REPORT["eda"]
    st.markdown(f'<p class="muted">How every shelf in the store is made, and how well each algorithm works. Data: {e["shape"]["users"]:,} shoppers × '
                f'{e["shape"]["items"]:,} products, {e["shape"]["ratings"]:,} ratings ({e["shape"]["sparsity_pct"]:.2f}% of the utility matrix is empty).</p>',
                unsafe_allow_html=True)
    tabs = st.tabs(["📊 Data", "🏆 Recommenders", "🔗 Association rules", "🕸️ PageRank", "👥 Segments", "🌳 Classification"])

    with tabs[0]:  # ---------------------------------------------------------------- data
        raw = e["raw"]
        m = st.columns(4)
        m[0].metric("Ratings downloaded", f'{raw["raw_reviews"]:,}', "official 5-core file", delta_color="off", delta_arrow="off")
        m[1].metric("Ratings kept", f'{e["shape"]["ratings"]:,}', f'{e["shape"]["items"]:,} products', delta_color="off", delta_arrow="off")
        m[2].metric("Matrix empty", f'{e["shape"]["sparsity_pct"]:.2f}%', "sparsity", delta_color="off", delta_arrow="off")
        m[3].metric("Ratings on top 20% products", f'{e["long_tail"]["share_of_ratings_pct"]}%', "long tail", delta_color="off", delta_arrow="off")
        a, b = st.columns([1.3, 1])
        dist = e["rating_distribution"]
        fig = go.Figure(go.Bar(x=[f"{k}★" for k in dist], y=list(dist.values()), marker_color=COBALT, marker_line_width=0))
        fig.update_layout(**PLOT, title="Rating distribution", height=330)
        a.plotly_chart(fig, width="stretch")
        rows = {k: v for k, v in e["rating_stats"].items()}
        b.markdown("**Central tendency & dispersion (ratings)**")
        b.dataframe(pd.DataFrame({"value": rows}).T, width="stretch")
        fn = e.get("five_number", {})
        if fn:
            b.markdown("**Five-number summary + 1.5×IQR outliers**")
            b.dataframe(pd.DataFrame(fn).T.round(2), width="stretch")

    with tabs[1]:  # ---------------------------------------------------------------- recommenders
        mt = pd.DataFrame(REPORT["metrics"])
        show = mt[["Model", "RMSE", "MAE", "Precision@10", "Recall@10", "HitRate@10", "Coverage"]].copy()
        st.dataframe(show, hide_index=True, width="stretch", column_config={
            "RMSE": st.column_config.NumberColumn(format="%.4f"), "MAE": st.column_config.NumberColumn(format="%.4f"),
            "Precision@10": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=float(show["Precision@10"].max())),
            "Recall@10": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=float(show["Recall@10"].max())),
            "HitRate@10": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=float(show["HitRate@10"].max())),
            "Coverage": st.column_config.NumberColumn(format="percent")})
        st.caption(f"{REPORT['split']['test']:,} ratings (20% of every shopper) were hidden. RMSE/MAE check predicted stars; top-10 metrics check whether hidden products rated 4★+ appear in the list.")
        a, b = st.columns(2)
        r = mt.dropna(subset=["RMSE"]).sort_values("RMSE")
        best = r.RMSE.min()
        fig = go.Figure(go.Bar(x=r.RMSE, y=r.Model, orientation="h", marker_color=[MINT if v == best else COBALT for v in r.RMSE],
                               text=[f"{v:.4f}" for v in r.RMSE], textposition="outside"))
        fig.update_layout(**PLOT, title="RMSE (lower is better)", height=380, xaxis_range=[r.RMSE.min() * 0.95, r.RMSE.max() * 1.03])
        fig.update_yaxes(autorange="reversed")
        a.plotly_chart(fig, width="stretch")
        h = mt.sort_values("HitRate@10")
        fig = go.Figure(go.Bar(x=h["HitRate@10"], y=h.Model, orientation="h", marker_color=[MINT if v == h["HitRate@10"].max() else AMBER for v in h["HitRate@10"]],
                               text=[f"{100 * v:.1f}%" for v in h["HitRate@10"]], textposition="outside"))
        fig.update_layout(**PLOT, title="Hit rate @10 (higher is better)", height=380, xaxis_tickformat=".0%")
        b.plotly_chart(fig, width="stretch")
        if REPORT.get("cv_item_k"):
            cv = pd.DataFrame(REPORT["cv_item_k"])
            fig = go.Figure(go.Scatter(x=cv.k, y=cv.cv_rmse, mode="lines+markers", line=dict(color=COBALT, width=3), marker=dict(size=9)))
            fig.add_vline(x=REPORT["chosen_k"], line_dash="dash", line_color="#747D9E")
            fig.update_layout(**PLOT, title=f"Choosing k by 3-fold cross validation → k = {REPORT['chosen_k']}", height=300,
                              xaxis_title="k (neighbours)", yaxis_title="CV RMSE", yaxis_tickformat=".4f")
            st.plotly_chart(fig, width="stretch")
        best_m = r.iloc[0]
        st.markdown(f"**Confusion matrix of the best rating model ({best_m.Model}): predicted ≥ 4★ vs truly ≥ 4★**")
        cm = [[best_m.cls_TP, best_m.cls_FN], [best_m.cls_FP, best_m.cls_TN]]
        fig = go.Figure(go.Heatmap(z=cm, x=["Predicted like", "Predicted not"], y=["Liked", "Not liked"], colorscale=[[0, "#1A2150"], [1, COBALT]],
                                   text=[[f"{int(v):,}" for v in row] for row in cm], texttemplate="%{text}", showscale=False))
        fig.update_layout(**PLOT, height=260)
        fig.update_yaxes(autorange="reversed")
        c1, c2 = st.columns([1, 1.3])
        c1.plotly_chart(fig, width="stretch")
        c2.metric("Accuracy", f"{100 * best_m.cls_accuracy:.1f}%")
        c2.metric("Precision / Recall", f"{100 * best_m.cls_precision:.1f}% / {100 * best_m.cls_recall:.1f}%")

    with tabs[2]:  # ---------------------------------------------------------------- association rules
        A = REPORT["association"]
        m = st.columns(4)
        m[0].metric("Baskets", f'{A["transactions"]:,}', f'{A["avg_basket"]:.1f} products each', delta_color="off", delta_arrow="off")
        m[1].metric("Frequent itemsets", f'{A["itemsets_fpgrowth"]:,}', f'min support count {A["min_support_count"]}', delta_color="off", delta_arrow="off")
        m[2].metric("Apriori", f'{A["apriori_seconds"]} s')
        m[3].metric("FP-Growth", f'{A["fpgrowth_seconds"]} s', f'{A["apriori_seconds"] / max(A["fpgrowth_seconds"], 1e-3):.0f}× faster, identical result', delta_color="normal", delta_arrow="off")
        a, b = st.columns([1, 1.4])
        lv = pd.DataFrame(A["apriori_levels"]).rename(columns={"k": "Itemset size k", "candidates": "Candidates Cₖ", "frequent": "Frequent Lₖ"})
        a.markdown("**Apriori level by level** (candidates with an infrequent subset are pruned)")
        a.dataframe(lv, hide_index=True, width="stretch")
        rules = pd.DataFrame(D["rules"])
        with b:
            s1, s2, s3 = st.columns(3)
            min_lift = s1.slider("Min lift", 1.0, float(min(rules.lift.max(), 300)), 1.0, 0.5)
            min_conf = s2.slider("Min confidence", 0.05, 1.0, 0.05, 0.05)
            q = s3.text_input("Product contains", placeholder="e.g. Zelda")
        f = rules[(rules.lift >= min_lift) & (rules.confidence >= min_conf)].copy()
        f["IF a shopper buys"] = f.antecedent.apply(lambda a: " + ".join(ITEMS[i]["title"] for i in a if i in ITEMS))
        f["THEN they also buy"] = f.consequent.apply(lambda c: " + ".join(ITEMS[i]["title"] for i in c if i in ITEMS))
        if q:
            f = f[(f["IF a shopper buys"] + f["THEN they also buy"]).str.contains(q, case=False)]
        fig = go.Figure(go.Scatter(x=f.support, y=f.confidence, mode="markers",
                                   marker=dict(size=7, color=np.log(f.lift), colorscale="Plasma", showscale=True, colorbar=dict(title="log lift")),
                                   text=f["IF a shopper buys"].str[:60] + " → " + f["THEN they also buy"].str[:60],
                                   hovertemplate="%{text}<br>support %{x:.4f}<br>confidence %{y:.2f}<extra></extra>"))
        fig.update_layout(**PLOT, title=f"{len(f):,} rules (hover a point)", height=380, xaxis_title="support", yaxis_title="confidence", xaxis_type="log")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(f[["IF a shopper buys", "THEN they also buy", "support", "confidence", "lift"]].head(200), hide_index=True, width="stretch",
                     column_config={"support": st.column_config.NumberColumn(format="%.4f"), "confidence": st.column_config.NumberColumn(format="percent"),
                                    "lift": st.column_config.NumberColumn(format="%.2f")})

    with tabs[3]:  # ---------------------------------------------------------------- pagerank
        P = REPORT["pagerank"]
        m = st.columns(4)
        m[0].metric("Products (nodes)", f'{P["nodes"]:,}')
        m[1].metric("Links (edges)", f'{P["edges"]:,}')
        m[2].metric("Dead ends", f'{P["dead_ends"]:,}')
        m[3].metric("Iterations", P["iterations"], "until L1 change < 1e-10", delta_color="off", delta_arrow="off")
        a, b = st.columns([1, 1.15])
        fig = go.Figure(go.Scatter(y=P["convergence"], mode="lines", line=dict(color=COBALT, width=3)))
        fig.update_layout(**PLOT, title="Power iteration convergence", yaxis_type="log", height=380, xaxis_title="iteration", yaxis_title="|r_new − r_old|₁")
        a.plotly_chart(fig, width="stretch")
        g = REPORT.get("pagerank_graph")
        if g:
            nodes = [n for n in g["nodes"] if n["id"] in ITEMS]
            ids = [n["id"] for n in nodes]
            pos = {}
            for k, nid in enumerate(ids):
                ring, idx, cnt = (1.0, k, min(6, len(ids))) if k < 6 else (2.2, k - 6, len(ids) - 6)
                ang = 2 * np.pi * idx / cnt
                pos[nid] = (ring * np.cos(ang), ring * np.sin(ang))
            edges = sorted(g["edges"], key=lambda e: -e["weight"])[:70]
            ex, ey = [], []
            for e2 in edges:
                if e2["source"] in pos and e2["target"] in pos:
                    ex += [pos[e2["source"]][0], pos[e2["target"]][0], None]
                    ey += [pos[e2["source"]][1], pos[e2["target"]][1], None]
            mx = max(n["score"] for n in nodes)
            fig = go.Figure([go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="rgba(201,208,255,.18)", width=1), hoverinfo="skip"),
                             go.Scatter(x=[pos[i][0] for i in ids], y=[pos[i][1] for i in ids], mode="markers+text",
                                        text=[str(k + 1) if k < 6 else "" for k in range(len(ids))], textfont=dict(color="#0B0F22", size=11),
                                        marker=dict(size=[12 + 30 * n["score"] / mx for n in nodes], color=[COBALT if k < 6 else AMBER for k in range(len(ids))],
                                                    line=dict(color="#0B0F22", width=2)),
                                        hovertext=[f'#{k + 1} {ITEMS[i]["title"]}<br>PageRank {n["score"]:.5f}' for k, (i, n) in enumerate(zip(ids, nodes))],
                                        hoverinfo="text")])
            fig.update_layout(**PLOT, title="The 30 most important products (hover a node)", height=380, showlegend=False,
                              xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"))
            b.plotly_chart(fig, width="stretch")

            st.markdown("**PageRank playground**: change β and watch the ranking of the top-30 sub-graph change (power iteration runs live).")
            beta = st.slider("β (probability of following a link; 1 − β = teleport)", 0.05, 0.99, 0.85, 0.01)
            n = len(ids)
            idx = {nid: k for k, nid in enumerate(ids)}
            W = np.zeros((n, n))
            for e2 in g["edges"]:
                if e2["source"] in idx and e2["target"] in idx:
                    W[idx[e2["source"]], idx[e2["target"]]] += e2["weight"]
            out = W.sum(1)
            M = np.divide(W, out[:, None], out=np.zeros_like(W), where=out[:, None] > 0).T
            rvec, its = np.full(n, 1 / n), 0
            for its in range(1, 300):
                new = beta * M @ rvec
                new += (1 - new.sum()) / n                    # teleport + dead ends
                if np.abs(new - rvec).sum() < 1e-12:
                    rvec = new
                    break
                rvec = new
            order = np.argsort(-rvec)[:10]
            fig = go.Figure(go.Bar(x=rvec[order], y=[ITEMS[ids[k]]["title"][:55] for k in order], orientation="h", marker_color=COBALT))
            fig.update_layout(**PLOT, height=360, title=f"Top 10 with β = {beta:.2f} (converged in {its} iterations)")
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, width="stretch")

    with tabs[4]:  # ---------------------------------------------------------------- segments
        sg = REPORT.get("segments")
        if sg:
            st.markdown(f'<p class="muted">K-Means (from scratch) on z-scored shopper features; k = {sg["k"]} chosen with the SSE elbow and silhouette. '
                        f'The map shows shoppers on the first two principal components (PCA from scratch).</p>', unsafe_allow_html=True)
            a, b = st.columns([1.3, 1])
            pts = pd.DataFrame(sg["points"])
            fig = go.Figure()
            for c, prof in enumerate(sg["profiles"]):
                pp = pts[pts.c == c]
                fig.add_trace(go.Scattergl(x=pp.x, y=pp.y, mode="markers", name=prof["segment"],
                                           marker=dict(size=5, color=SEG_COLORS[c % len(SEG_COLORS)], opacity=.75)))
            ev = sg["pca_explained"]
            fig.update_layout(**PLOT, height=440, title="Segment map (PCA)", xaxis_title=f"PC1 ({100 * ev[0]:.0f}% variance)",
                              yaxis_title=f"PC2 ({100 * ev[1]:.0f}%)", legend=dict(orientation="h", y=-0.18))
            a.plotly_chart(fig, width="stretch")
            overall = sg.get("overall_shares", {})
            total = sum(p["size"] for p in sg["profiles"])
            with b:
                for c, p in enumerate(sg["profiles"]):
                    sig = max(p["top_shares"].items(), key=lambda kv: kv[1] - overall.get(kv[0], 0))
                    with st.container(border=True):
                        st.markdown(f'<span style="color:{SEG_COLORS[c % len(SEG_COLORS)]}">●</span> **{p["segment"]}** '
                                    f'<span class="faint">· {100 * p["size"] / total:.0f}% of shoppers</span><br>'
                                    f'<span class="faint">{p["avg_ratings"]:.1f} ratings, {p["avg_stars"]:.2f}★ average, ${p["avg_price"]:.0f}/product · '
                                    f'{sig[0]}: {100 * sig[1]:.0f}% vs {100 * overall.get(sig[0], 0):.0f}% average</span>', unsafe_allow_html=True)
            cv = pd.DataFrame(sg["curve"])
            fig = go.Figure([go.Scatter(x=cv.k, y=cv.sse, name="SSE", line=dict(color=COBALT, width=3)),
                             go.Scatter(x=cv.k, y=cv.silhouette, name="Silhouette", yaxis="y2", line=dict(color=MINT, width=3))])
            fig.update_layout(**PLOT, height=300, title="Choosing k: SSE elbow and silhouette", xaxis_title="k",
                              yaxis2=dict(overlaying="y", side="right"), legend=dict(orientation="h", y=1.15))
            st.plotly_chart(fig, width="stretch")

    with tabs[5]:  # ---------------------------------------------------------------- classification
        c = REPORT.get("classification")
        if c:
            st.markdown(f'<p class="muted">Will a shopper like a product (4★+)? Features come only from past ratings. {100 * c["liked_share"]:.1f}% of test pairs are liked, '
                        f'so always answering "like" (ZeroR) already scores that accuracy but finds no dislikes; models are compared on '
                        f'<b>balanced accuracy</b> = (recall + specificity) / 2.</p>', unsafe_allow_html=True)
            res = pd.DataFrame(c["results"])
            st.dataframe(res[["Model", "accuracy", "precision", "recall", "specificity", "f1", "balanced_accuracy"]], hide_index=True, width="stretch",
                         column_config={k: st.column_config.NumberColumn(format="percent") for k in ["accuracy", "precision", "recall", "specificity", "f1"]} |
                         {"balanced_accuracy": st.column_config.ProgressColumn("balanced accuracy", format="percent", min_value=0, max_value=1)})
            a, b = st.columns([1.3, 1])
            a.markdown("**Rules of the explainer decision tree (entropy / information gain, without the CF feature)**")
            a.markdown(f'<pre class="rules">{esc(c["tree_rules"].replace("class: 1", "class: like").replace("class: 0", "class: not like"))}</pre>', unsafe_allow_html=True)
            dcv = pd.DataFrame(c["depth_cv"])
            fig = go.Figure(go.Scatter(x=dcv.depth, y=dcv.cv_balanced_accuracy, mode="lines+markers", line=dict(color=COBALT, width=3)))
            fig.add_vline(x=c["chosen_depth"], line_dash="dash", line_color="#747D9E")
            fig.update_layout(**PLOT, height=260, title=f"Tree depth by 5-fold CV → {c['chosen_depth']}", xaxis_title="max depth", yaxis_tickformat=".1%")
            b.plotly_chart(fig, width="stretch")
            imp = c["tree_importance"]
            fig = go.Figure(go.Bar(x=list(imp.values()), y=list(imp.keys()), orientation="h", marker_color=MINT))
            fig.update_layout(**PLOT, height=200, title="Feature importance (information gain share)", xaxis_tickformat=".0%")
            fig.update_yaxes(autorange="reversed")
            b.plotly_chart(fig, width="stretch")


def page_about():
    st.markdown('<h1>About ShopMind</h1>', unsafe_allow_html=True)
    st.markdown("""
<p class="muted">Data Mining course project, BS Data Science (DS-01), Institute of Space Technology, Islamabad.<br>
Group: <b style="color:#EEF1FC">Abdullah Tahir</b> (241201045) · <b style="color:#EEF1FC">Sidra Noor</b> (241201008) · <b style="color:#EEF1FC">Haleema Mudassar</b> (241201033)</p>
""", unsafe_allow_html=True)
    lec = pd.DataFrame([
        ["L1–L2 Introduction, Know your data", "Attribute types, central tendency, five-number summary, boxplots, sparsity, long tail"],
        ["L3 Preprocessing", "Cleaning (missing/invalid/duplicates), 5-core reduction, integration, min-max & z-score, binning, chi-square, correlation, PCA, sampling"],
        ["L4 Apriori", "Frequent itemsets level by level with pruning (from scratch)"],
        ["L5 FP-Growth", "FP-tree + conditional trees (from scratch) → 'Frequently bought together'"],
        ["L6 Decision tree", "Entropy / information gain, depth by 5-fold CV, readable rules"],
        ["L7 KNN", "k nearest users/items in CF, KNN regression, KNN classifier, k by CV"],
        ["L8 Naive Bayes", "'Will they like it?' classifier from scratch with Laplace smoothing"],
        ["L9 Unsupervised learning", "K-Means (from scratch), SSE elbow, silhouette, hierarchical clustering, similarity measures"],
        ["L10 Model evaluation", "Holdout, K-fold CV, RMSE, MAE, confusion matrix, precision, recall, F1, balanced accuracy, precision@10"],
        ["L11 Recommender systems", "Popularity, content-based (TF-IDF), user-user CF, item-item CF, global baseline + CF, hybrid"],
        ["L12 PageRank", "Co-purchase graph, power iteration, teleports, topic-specific & personalised PageRank"],
    ], columns=["Lecture", "Where it is used"])
    st.dataframe(lec, hide_index=True, width="stretch")
    st.caption("Dataset: Amazon Reviews 2023 (McAuley Lab, UCSD), category Video_Games, official 5-core ratings + product metadata.")


PAGES = {
    "store": st.Page(page_store, title="Store", icon="🏠", default=True),
    "taste": st.Page(page_taste, title="Build your taste", icon="✨", url_path="taste"),
    "browse": st.Page(page_browse, title="Browse", icon="🔎", url_path="browse"),
    "product": st.Page(page_product, title="Product", icon="🎮", url_path="product"),
    "cart": st.Page(page_cart, title="Cart", icon="🛒", url_path="cart"),
    "lab": st.Page(page_lab, title="Algorithm Lab", icon="🧪", url_path="lab"),
    "about": st.Page(page_about, title="About", icon="ℹ️", url_path="about"),
}
nav = st.navigation(list(PAGES.values()))
if st.session_state.pop("goto", None) == "product":
    st.switch_page(PAGES["product"])
with st.sidebar:
    n = len(st.session_state.cart)
    if n:
        st.markdown(f'<div class="faint" style="margin-top:8px">🛒 {n} item{"s" if n > 1 else ""} in cart · '
                    f'{money(sum(ITEMS[c]["price"] for c in st.session_state.cart if c in ITEMS))}</div>', unsafe_allow_html=True)
nav.run()
