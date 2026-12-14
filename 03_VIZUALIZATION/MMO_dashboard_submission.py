"""MMO E ангиллын интерактив dashboard. Run: python -m streamlit run MMO_dashboard_submission.py"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="ММО | E ангилал", layout="wide")
BLUE, TEAL, ORANGE, PURPLE = "#497D96", "#58A190", "#C48A60", "#8075A7"
COLORS = [BLUE, TEAL, ORANGE, PURPLE, "#6D8495", "#A5A5A5"]
REGIONS = ["Улаанбаатар", "Төвийн бүс", "Баруун бүс", "Зүүн бүс", "Говийн бүс", "Тодорхойгүй"]
REGION_COLORS = dict(zip(REGIONS, COLORS))
YEARS = [2024, 2025, 2026]
YEAR_COLORS = dict(zip(map(str, YEARS), [BLUE, TEAL, PURPLE]))
ROUNDS = ["I", "II.1", "II.2", "III"]
Q = [f"Q{i}" for i in range(1, 13)]
HERE = Path(__file__).resolve().parent

@st.cache_data(show_spinner=False)
def load_data(source):
    d = pd.read_csv(source, dtype={"student_id": "string"})
    required = {"year", "round", "round_scope", "student_id", "total_score", "score_pct", "max_score", "region", "school_key", "province_district", *Q}
    if missing := required.difference(d.columns):
        raise ValueError("Дутуу багана: " + ", ".join(sorted(missing)))
    d["year"] = pd.to_numeric(d["year"], errors="raise").astype(int)
    for c in ["total_score", "score_pct", "max_score", *Q]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["region"] = d["region"].fillna("Тодорхойгүй")
    d["zero_score"] = d["total_score"].eq(0)
    d["year_label"] = d["year"].astype(str)
    return d


def style(fig, height=350, legend=True):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=15, r=20, t=55, b=25),
                      paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
                      font=dict(family="Arial, sans-serif", size=13, color="#24384A"),
                      title=dict(font=dict(size=16), x=0.02), showlegend=legend,
                      legend_title_text="", hoverlabel=dict(namelength=-1))
    fig.update_xaxes(automargin=True, gridcolor="#E8EDF0")
    fig.update_yaxes(automargin=True, gridcolor="#E8EDF0")
    return fig


def plot(fig, height=350, legend=True):
    st.plotly_chart(style(fig, height, legend), use_container_width=True, theme=None, config={"displaylogo": False})


def summarize(d, groups):
    return d.groupby(groups, observed=True, dropna=False).agg(
        n=("total_score", "size"), mean=("score_pct", "mean"),
        zero=("zero_score", "mean")
    ).reset_index().assign(zero=lambda x: x.zero * 100)


def score_range(d, col="mean"):
    # Баганан график тэгээс эхэлнэ. Бодит утгыг огтлохгүй.
    return [0, max(20, min(100, float(d[col].max()) * 1.15 + 1))]

# 2026 оны урьдчилсан таамаглал (II.1-д оролцсон нөхцөлд)
PRED_FEATURES = ["score_pct", "percentile", "school_mean", "school_count", "region"]
SNAP_COLS = ["student_id", "year", "train_year", "created_utc", "model", "first_score", "predicted_pct", "baseline_pct"]


def unique_ids(frame, label):
    frame = frame.copy()
    frame["student_id"] = frame["student_id"].astype("string").str.strip()
    if frame.student_id.isna().any() or frame.student_id.eq("").any() or not frame.student_id.is_unique:
        raise ValueError(f"{label}: ID дутуу эсвэл давхардсан. Эх өгөгдлөө нягтална уу.")
    return frame


def prediction_features(data, year):
    f = unique_ids(data.loc[data.year.eq(year) & data["round"].eq("I")], f"{year} I")
    if f.empty or f.score_pct.isna().any() or not f.score_pct.between(0, 100).all():
        raise ValueError(f"{year} оны I давааны онооны мэдээлэл дутуу эсвэл буруу байна.")
    f["percentile"] = f.score_pct.rank(pct=True) * 100
    f["school_mean"] = f.groupby("school_key").score_pct.transform("mean")
    f["school_count"] = f.groupby("school_key").student_id.transform("count")
    return f


@st.cache_data(show_spinner=False)
def forecast_2026(data):
    from datetime import datetime, timezone
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    first = prediction_features(data, 2025)
    future = prediction_features(data, 2026)
    second = unique_ids(data.loc[data.year.eq(2025) & data["round"].eq("II.1")], "2025 II.1")
    if second.empty or not second.total_score.between(0, 42).all() or not second.max_score.eq(42).all():
        raise ValueError("2025 оны II.1 давааны 42 онооны өгөгдлийг шалгана уу.")
    train = first.merge(second[["student_id", "total_score"]].rename(columns={"total_score":"second_score"}), on="student_id", validate="one_to_one")
    if len(train) < 20:
        raise ValueError("Холбогдсон сургалтын бүртгэл хангалтгүй.")
    y = train.second_score / 42 * 100
    pre = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), PRED_FEATURES[:4]),
        ("region", OneHotEncoder(handle_unknown="ignore"), ["region"])
    ])
    model = Pipeline([("preprocessor", pre), ("model", GradientBoostingRegressor(n_estimators=100, max_depth=2, random_state=42))])
    model.fit(train[PRED_FEATURES], y)
    raw = model.predict(future[PRED_FEATURES])
    pred = future[["student_id", "total_score", "school_key", "region"]].rename(columns={"total_score":"first_score"}).copy()
    pred["year"] = 2026
    pred["train_year"] = 2025
    pred["created_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    pred["model"] = "GradientBoosting_100_depth2_seed42_clip0_100"
    pred["predicted_pct"] = np.clip(raw, 0, 100)
    pred["baseline_pct"] = float(y.mean())
    return pred, len(train), int(((raw < 0) | (raw > 100)).sum())


def actual_2026(frame):
    required = {"year", "round", "student_id", "total_score"}
    if not required.issubset(frame.columns):
        raise ValueError("Бодит үр дүнгийн CSV-д year, round, student_id, total_score багана шаардлагатай.")
    a = frame.loc[pd.to_numeric(frame.year, errors="coerce").eq(2026) & frame["round"].astype(str).str.strip().eq("II.1")].copy()
    a = unique_ids(a, "2026 II.1")
    a["total_score"] = pd.to_numeric(a.total_score, errors="coerce")
    if a.empty or not a.total_score.between(0, 42).all():
        raise ValueError("2026 оны II.1 давааны бодит 0–42 оноо бүхий бүртгэл шаардлагатай.")
    if "max_score" in a and not pd.to_numeric(a.max_score, errors="coerce").eq(42).all():
        raise ValueError("2026 II.1-ийн дээд оноо 42 биш байна. Хэмжүүрийг дахин тохируулна уу.")
    return a[["student_id", "total_score"]].assign(actual_pct=lambda x: x.total_score / 42 * 100)


def evaluate_snapshot(snapshot, actual):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    if not set(SNAP_COLS).issubset(snapshot.columns):
        raise ValueError("Өмнө хадгалсан таамаглалын CSV-г сонгоно уу.")
    s = unique_ids(snapshot, "Таамаглал")
    if s.empty or not pd.to_numeric(s.year, errors="coerce").eq(2026).all() or not pd.to_numeric(s.train_year, errors="coerce").eq(2025).all():
        raise ValueError("2025 → 2026 таамаглалын файл шаардлагатай.")
    if s.created_utc.nunique() != 1 or pd.to_datetime(s.created_utc, errors="coerce", utc=True).isna().any() or not s.model.eq("GradientBoosting_100_depth2_seed42_clip0_100").all():
        raise ValueError("Таамаглалын хувилбар эсвэл огноо зөрсөн байна.")
    for c in ["predicted_pct", "baseline_pct"]:
        s[c] = pd.to_numeric(s[c], errors="coerce")
        if not s[c].between(0, 100).all():
            raise ValueError("Таамаглалын утга 0–100% байх ёстой.")
    m = s.merge(actual, on="student_id", validate="one_to_one")
    metrics = []
    if not m.empty:
        for name, col in [("Baseline", "baseline_pct"), ("Gradient Boosting", "predicted_pct")]:
            y, p = m.actual_pct, m[col]
            metrics.append({"Загвар":name, "MAE":mean_absolute_error(y,p), "RMSE":np.sqrt(mean_squared_error(y,p)), "R²":r2_score(y,p) if len(m)>1 and y.nunique()>1 else np.nan})
    return m, pd.DataFrame(metrics), len(s), len(actual)


def show_forecast(data):
    st.subheader("2026 | II.1 давааны гүйцэтгэлийн урьдчилсан таамаглал")
    st.caption("2025 оны хоёр даваанд ID-аар холбогдсон бүртгэлээр сургана. 2026 оны I давааны мэдээллээр таамаглана. Үндсэн шүүлтүүр энэ табд үйлчлэхгүй.")
    st.warning("Туршилтын таамаглал: II.1-д оролцсон нөхцөлд авах оноо. Шалгарах эсэхийг таамаглахгүй. Өмнөх жил дамнасан загварын үр дүн сул байсан; бүх I давааны оролцогчдод хэрэглэхэд алдаа их байж болно. Шалгаруулалт, сурагчийн үнэлгээнд ашиглахгүй.")
    actual_upload = st.file_uploader("II.1-ийн бодит үр дүн гарсны дараа CSV оруулах (2026)", type="csv", key="forecast_actual")
    has_actual = bool((data.year.eq(2026) & data["round"].eq("II.1")).any())
    if not has_actual and actual_upload is None:
        try:
            pred, n_train, n_clip = forecast_2026(data)
            c1,c2,c3 = st.columns(3)
            c1.metric("Сургалтын бүртгэл (2025)", f"{n_train:,}")
            c2.metric("Таамагласан бүртгэл (2026)", f"{len(pred):,}")
            c3.metric("Дундаж таамаглал", f"{pred.predicted_pct.mean()*42/100:.1f} / 42")
            pred["predicted_score"] = pred.predicted_pct * 42 / 100
            pred["baseline_score"] = pred.baseline_pct * 42 / 100
            a,b = st.columns(2)
            with a:
                fig = px.histogram(pred, x="predicted_score", nbins=21, color_discrete_sequence=[BLUE], title="Таамагласан II.1 онооны тархалт", labels={"predicted_score":"II.1 таамагласан оноо / 42"})
                fig.update_xaxes(range=[0,42]); fig.update_yaxes(title="Бүртгэлийн тоо", rangemode="tozero")
                plot(fig, 370, False)
            with b:
                summary = pred.groupby("first_score").predicted_score.agg(["median", "min", "max", "size"]).reset_index()
                fig = go.Figure(go.Scatter(x=summary.first_score, y=summary["median"], mode="markers+lines", marker=dict(color=TEAL, size=8), error_y=dict(type="data", symmetric=False, array=summary["max"]-summary["median"], arrayminus=summary["median"]-summary["min"], color=BLUE), customdata=summary["size"], hovertemplate="I: %{x}/12<br>II.1 медиан: %{y:.1f}/42<br>n: %{customdata}<extra></extra>"))
                fig.update_layout(title="I оноо ба II.1 таамаглал", xaxis_title="I давааны оноо / 12", yaxis_title="II.1 таамагласан оноо / 42")
                fig.update_xaxes(range=[-.3,12.3], dtick=2); fig.update_yaxes(range=[0,42]); plot(fig,370,False)
                st.caption("Цэг = медиан; босоо шугам = тухайн I онооны бүлгийн таамагласан хамгийн бага–их утга. Итгэлцлийн интервал биш.")
            st.caption(f"Дээд оноог 42 гэж үзсэн. Хязгаараас гарсан {n_clip} таамаглалыг 0–100%-д хязгаарлав. Таамаглалын файл үүсгэсэн UTC огноо: {pred.created_utc.iloc[0]}.")
            st.markdown("**Хувийн хэрэглээ — нэг сурагчийн таамаглал шалгах**")
            sid = st.text_input("Сурагчийн ID (зөвхөн өөрийн компьютерт)", type="password", key="forecast_id")
            if sid.strip():
                p = pred.loc[pred.student_id.eq(sid.strip())]
                if p.empty: st.info("ID тохирохгүй байна.")
                else: st.metric("II.1 таамагласан оноо (оролцсон нөхцөлд)", f"{p.predicted_score.iloc[0]:.1f} / 42")
            st.markdown("**Таамаглалыг одоо хадгалах**")
            st.caption("CSV нь дараа нь тулгах сурагчийн ID агуулна. Хувийн компьютерт хадгал; олон нийтэд, GitHub-д эсвэл нийтэд нээлттэй Dashboard-д байршуулж болохгүй. Үр дүн гарахаас өмнөх эх хувийг өөрчлөлгүй хадгал.")
            st.download_button("2026 оны таамаглал CSV хадгалах", pred[SNAP_COLS].to_csv(index=False, float_format="%.10g").encode("utf-8-sig"), file_name="MMO_2026_prediction_snapshot.csv", mime="text/csv", key="forecast_download")
        except Exception as e:
            st.error(f"Таамаглал гаргахад алдаа: {e}")
    else:
        st.info("II.1-ийн бодит өгөгдөл орсон тул шинэ урьдчилсан таамаглал үүсгэхгүй. Өмнө хадгалсан CSV-г ашиглана.")
    st.divider()
    st.subheader("Дараа нь бодит оноотой тулгах")
    snapshot_upload = st.file_uploader("Өмнө хадгалсан MMO_2026_prediction_snapshot.csv", type="csv", key="forecast_snapshot")
    if snapshot_upload is None or (actual_upload is None and not has_actual):
        st.caption("Таамаглалын эх CSV болон 2026 II.1 бодит үр дүн бэлэн болмогц энд MAE, RMSE, R², хос онооны график гарна.")
        return
    try:
        snapshot = pd.read_csv(snapshot_upload, dtype={"student_id":"string"})
        actual = actual_2026(pd.read_csv(actual_upload, dtype={"student_id":"string"}) if actual_upload is not None else data)
        m, metrics, ns, na = evaluate_snapshot(snapshot, actual)
        a,b,c = st.columns(3)
        a.metric("Холбогдсон бүртгэл", f"{len(m):,}")
        b.metric("Бодит бүртгэлээс холбогдоогүй", f"{na-len(m):,}")
        c.metric("Таамаглалаас бодит бүртгэлгүй", f"{ns-len(m):,}")
        st.caption(f"Хадгалсан файл дахь үүсгэсэн UTC огноо: {snapshot.created_utc.iloc[0]}. Огноо нь дангаараа урьдчилан хадгалсны баталгаа биш. ID-гаар холбогдсон II.1 оролцогчдыг л үнэлнэ; холбогдоогүйг 0 оноо гэж үзэхгүй.")
        if m.empty:
            st.warning("Хоёр файлд ижил ID олдсонгүй.")
            return
        st.dataframe(metrics.round(3), hide_index=True, use_container_width=True)
        st.caption("MAE, RMSE = хувийн пункт. R² өндөр байх нь сайн; нэг буюу тогтмол бодит утгад тодорхойгүй. Baseline = 2025 оны сургалтын дундаж.")
        freq = m.assign(actual_score=m.actual_pct*42/100, predicted_score=m.predicted_pct*42/100).groupby(["actual_score","predicted_score"]).size().reset_index(name="n")
        fig = px.scatter(freq, x="actual_score", y="predicted_score", size="n", size_max=18, opacity=.55, color_discrete_sequence=[BLUE], title="2026 | Бодит ба өмнө таамагласан оноо", labels={"actual_score":"Бодит II.1 оноо / 42", "predicted_score":"Таамагласан II.1 оноо / 42", "n":"Давтамж"})
        fig.update_traces(marker=dict(sizemin=3), name="Хос оноо", showlegend=True)
        fig.add_scatter(x=[0,42], y=[0,42], mode="lines", line=dict(color=ORANGE,dash="dash"), name="Төгс таамаглал (y = x)")
        fig.update_xaxes(range=[-1,43]); fig.update_yaxes(range=[-1,43], scaleanchor="x", scaleratio=1)
        plot(fig,480)
        st.caption("Цэгийн хэмжээ = ижил хос онооны давтамж. Жишиг шулуунаас хол байх тусам алдаа их.")
        sid = st.text_input("Бодит ба таамагласан оноог хувийн ID-аар шалгах", type="password", key="forecast_compare_id")
        if sid.strip():
            p = m.loc[m.student_id.eq(sid.strip())]
            if p.empty: st.info("Холбогдсон бүртгэл байхгүй.")
            else:
                a,b,c=st.columns(3)
                a.metric("Таамагласан / 42", f"{p.predicted_pct.iloc[0]*42/100:.1f}")
                b.metric("Бодит / 42", f"{p.total_score.iloc[0]:.0f}")
                c.metric("Абсолют алдаа / 42", f"{abs(p.predicted_pct.iloc[0]*42/100-p.total_score.iloc[0]):.1f}")
    except Exception as e:
        st.error(f"Бодит үр дүнтэй тулгахад алдаа: {e}")



st.title("Монголын математикийн олимпиад | E ангилал")
st.caption("9–10-р анги · ММО-61, 62, 63 · Олимпиад эхэлсэн оноор (2024–2026)")
st.sidebar.header("Өгөгдөл")
paths = [HERE.parent / "01_DATA/clean/MMO_E_clean.csv", HERE.parent / "01_Data/clean/MMO_E_clean.csv",
         HERE / "MMO_E_clean.csv", Path.cwd() / "01_DATA/clean/MMO_E_clean.csv"]
local = next((p for p in paths if p.is_file()), None)
upload = st.sidebar.file_uploader("Цэвэрлэсэн CSV (шаардлагатай бол)", type=["csv"])
if upload is None and local is None:
    st.info("MMO_E_clean.csv файлыг зүүн талын цонхоор оруулна уу. Эсвэл төслийн 01_DATA/clean хавтаст хадгална.")
    st.stop()
try:
    df = load_data(upload if upload is not None else str(local))
except Exception as e:
    st.error(f"Өгөгдөл уншихад алдаа гарлаа: {e}")
    st.stop()

st.sidebar.header("Үндсэн шүүлтүүр")
years = st.sidebar.multiselect("Олимпиадын он", sorted(df.year.unique()), default=sorted(df.year.unique()))
round_options = [r for r in ROUNDS if r in df[df.year.isin(years)]["round"].unique()]
if not round_options:
    st.warning("Дор хаяж нэг он сонгоно уу.")
    st.stop()
stage = st.sidebar.selectbox("Даваа", round_options)
d = df[df.year.isin(years) & df["round"].eq(stage)].copy()
scopes = sorted(d.round_scope.dropna().unique())
if len(scopes) > 1:
    scope = st.sidebar.selectbox("Давааны төрөл", scopes)
    d = d[d.round_scope.eq(scope)]
else:
    scope = scopes[0] if scopes else "—"
regions = st.sidebar.multiselect("Бүс нутаг", sorted(d.region.unique()), default=sorted(d.region.unique()))
d = d[d.region.isin(regions)]
min_n = st.sidebar.slider("Сургуулийн хамгийн бага бүртгэл", 5, 100, 30, 5)
st.sidebar.caption("Үндсэн шүүлтүүр эхний 3 табд үйлчилнэ. Даваа хоорондын шилжилт, ML тусдаа он сонголттой; 2026 таамаглал бүх I давааг ашиглана.")
st.sidebar.caption("Эх сурвалж: mmo.mn, цэвэрлэсэн MMO_E_clean.csv. Сурагчийн ID-г дэлгэцэд харуулахгүй.")

# Оролцогчийн тоо нь бүртгэлийн тоо: өөр оны нэг сурагч давтан оролцож болно.
t1, t2, t3, t4, t5, t6, t7 = st.tabs(["Тойм", "Бүс нутаг ба сургууль", "Бодлогын чанар", "Даваа хооронд", "Machine Learning", "2026 | Таамаглал", "Шийдлийн зураг төсөл"])

with t1:
    st.subheader(f"{stage} даваа | {scope}")
    if d.empty:
        st.info("Сонгосон шүүлтүүрт өгөгдөл байхгүй.")
    else:
        a, b, c, e = st.columns(4)
        a.metric("Оролцогчийн бүртгэл", f"{len(d):,}")
        b.metric("Дундаж гүйцэтгэл", f"{d.score_pct.mean():.1f}%")
        c.metric("0 онооны хувь", f"{d.zero_score.mean()*100:.1f}%")
        e.metric("Медиан гүйцэтгэл", f"{d.score_pct.median():.1f}%")
        yearly = summarize(d, "year_label").sort_values("year_label")
        yearly["nonzero"] = yearly.n - (yearly.n * yearly.zero / 100).round().astype(int)
        yearly["zero_n"] = yearly.n - yearly.nonzero
        a, b = st.columns(2)
        with a:
            fig = go.Figure()
            fig.add_bar(x=yearly.year_label, y=yearly.nonzero, name="Оноотой", marker_color=BLUE)
            fig.add_bar(x=yearly.year_label, y=yearly.zero_n, name="0 оноотой", marker_color=ORANGE)
            fig.update_layout(barmode="stack", title="Оролцоо ба 0 оноотой бүртгэл", xaxis_title="Он", yaxis_title="Бүртгэлийн тоо")
            fig.update_xaxes(type="category")
            plot(fig)
        with b:
            fig = go.Figure()
            fig.add_scatter(x=yearly.year_label, y=yearly["mean"], mode="lines+markers+text", text=[f"{v:.1f}%" for v in yearly["mean"]], textposition="top center", name="Дундаж", line=dict(color=BLUE, width=3))
            med = d.groupby("year_label").score_pct.median().reindex(yearly.year_label)
            fig.add_scatter(x=yearly.year_label, y=med, mode="lines+markers", name="Медиан", line=dict(color=TEAL, dash="dash"))
            fig.update_layout(title="Гүйцэтгэлийн өөрчлөлт", xaxis_title="Он", yaxis_title="Гүйцэтгэл (%)", yaxis_range=[0, 100])
            fig.update_xaxes(type="category")
            plot(fig)
        a, b = st.columns(2)
        with a:
            hist = px.histogram(d, x="score_pct", color="year_label", barnorm=None, histnorm="percent", barmode="overlay", opacity=.60, nbins=13, color_discrete_map=YEAR_COLORS, title="Онооны тархалт (жил тус бүрийн хувь)", labels={"score_pct":"Гүйцэтгэл (%)", "year_label":"Он"})
            hist.update_traces(xbins=dict(start=-4.17 if stage == "I" else -2.5, end=104.2, size=100/12 if stage == "I" else 5))
            hist.update_xaxes(range=[-4.5, 104.5], tickvals=list(range(0,101,20)))
            hist.update_yaxes(title="Бүртгэлийн хувь (%)", rangemode="tozero")
            plot(hist)
        with b:
            fig = px.box(d, x="year_label", y="score_pct", color="year_label", color_discrete_map=YEAR_COLORS, points=False, title="Гүйцэтгэлийн тархалтын хураангуй", labels={"year_label":"Он", "score_pct":"Гүйцэтгэл (%)"})
            fig.update_yaxes(range=[0,100])
            plot(fig, legend=False)
        st.caption("Жилүүдийн бодлого, оролцогчдын бүрэлдэхүүн ялгаатай. Онооны өөрчлөлт нь чадварын өөрчлөлтийг дангаараа батлахгүй.")

with t2:
    if d.empty:
        st.info("Сонгосон шүүлтүүрт өгөгдөл байхгүй.")
    else:
        reg = summarize(d, ["year_label", "region"])
        a, b = st.columns(2)
        with a:
            fig = px.bar(reg, x="year_label", y="n", color="region", barmode="group", color_discrete_map=REGION_COLORS, title="Бүс нутгийн оролцоо", labels={"year_label":"Он", "n":"Бүртгэлийн тоо", "region":"Бүс"}, hover_data={"mean":":.1f", "zero":":.1f"})
            plot(fig)
        with b:
            fig = px.bar(reg, x="year_label", y="mean", color="region", barmode="group", color_discrete_map=REGION_COLORS, title="Бүс нутгийн дундаж гүйцэтгэл", labels={"year_label":"Он", "mean":"Гүйцэтгэл (%)", "region":"Бүс", "n":"Бүртгэл"}, hover_data={"n":True, "zero":":.1f"})
            fig.update_yaxes(range=score_range(reg))
            plot(fig)
        # Өмнөх notebook-ийн geoBoundaries файлыг дахин ашиглана.
        map_path = HERE / "mongolia.geojson"
        if map_path.is_file():
            with st.expander("Аймгийн газрын зураг", expanded=True):
                try:
                    geo = json.loads(map_path.read_text(encoding="utf-8"))
                    iso = {"Увс":"MN-046", "Ховд":"MN-043", "Завхан":"MN-057", "Булган":"MN-067", "Дорноговь":"MN-063", "Улаанбаатар":"MN-1", "Говьсүмбэр":"MN-064", "Сүхбаатар":"MN-051", "Говь-Алтай":"MN-065", "Орхон":"MN-035", "Архангай":"MN-073", "Баянхонгор":"MN-069", "Дундговь":"MN-059", "Өмнөговь":"MN-053", "Өвөрхангай":"MN-055", "Төв":"MN-047", "Дорнод":"MN-061", "Сэлэнгэ":"MN-049", "Хөвсгөл":"MN-041", "Баян-Өлгий":"MN-071", "Дархан-Уул":"MN-037", "Хэнтий":"MN-039"}
                    map_year = st.selectbox("Газрын зургийн он", sorted(d.year.unique()), key="map_year")
                    md = d.copy()
                    md["province"] = md.province_district.str.replace(" аймаг", "", regex=False)
                    if "area" in md:
                        md.loc[md.area.eq("Нийслэл"), "province"] = "Улаанбаатар"
                    md["iso"] = md.province.map(iso)
                    mp = summarize(md[md.iso.notna()], ["year", "province", "iso"])
                    if not mp.empty:
                        ymax = max(40, min(100, np.ceil(mp["mean"].max()/10)*10))
                        mp = mp[mp.year.eq(map_year)]
                        fig = px.choropleth(mp, geojson=geo, locations="iso", featureidkey="properties.shapeISO", color="mean", hover_name="province", hover_data={"n":True,"zero":":.1f","iso":False}, color_continuous_scale="Blues", range_color=[0,ymax], labels={"mean":"Гүйцэтгэл (%)","n":"Бүртгэл","zero":"0 оноо (%)"}, title=f"{map_year} | Аймгийн дундаж гүйцэтгэл")
                        fig.update_geos(fitbounds="locations", visible=False, showcountries=False)
                        plot(fig, 480, False)
                    st.caption(f"Газрын зурагт холбогдоогүй бүртгэл: {md.loc[md.year.eq(map_year),'iso'].isna().sum():,}. Өнгөний масштаб сонгосон онуудад ижил. Хил: geoBoundaries ADM1.")
                except Exception as e:
                    st.warning(f"Газрын зураг унших боломжгүй: {e}")
        else:
            st.caption("Газрын зураг харуулахын тулд notebook-ийн mongolia.geojson файлыг dashboard-тай нэг хавтаст хадгална уу.")
        st.subheader("Сургуулийн харьцуулалт")
        schools = summarize(d, "school_key")
        schools = schools[schools.school_key.notna()].copy()
        top = schools[schools.n.ge(min_n)].nlargest(15,"mean").sort_values("mean")
        if top.empty:
            st.info("Сонгосон босгыг хангах сургуулийн бүртгэл байхгүй.")
        else:
            a, b = st.columns([1, 1.15])
            with a:
                fig = px.scatter(schools, x="n", y="mean", size="zero", size_max=22, opacity=.65, log_x=True,
                    color_discrete_sequence=[BLUE], title="Оролцоо, гүйцэтгэл ба 0 оноо", hover_name="school_key",
                    hover_data={"zero":":.1f", "mean":":.1f"}, labels={"n":"Бүртгэлийн тоо (log)", "mean":"Гүйцэтгэл (%)", "zero":"0 онооны хувь (%)"})
                fig.update_yaxes(range=[0,100])
                fig.update_traces(marker=dict(sizemin=3))
                plot(fig, 440, False)
                st.caption("Цэгийн хэмжээ = 0 онооны хувь; цөөн бүртгэлтэй сургуулийн дундаж хэлбэлзэл их.")
            with b:
                fig = px.bar(top, x="mean", y="school_key", orientation="h", text=top["mean"].map(lambda v:f"{v:.1f}%"), color_discrete_sequence=[BLUE], title=f"Өндөр гүйцэтгэлтэй {len(top)} сургууль", labels={"mean":"Гүйцэтгэл (%)", "school_key":"Сургуулийн бүртгэл"}, hover_data={"n":True,"zero":":.1f"})
                fig.add_vline(x=d.score_pct.mean(), line_dash="dash", line_color=ORANGE, annotation_text="Сонгосон өгөгдлийн дундаж", annotation_position="top left")
                fig.update_xaxes(range=score_range(top)); fig.update_yaxes(title=None)
                fig.update_traces(textposition="outside", cliponaxis=False)
                plot(fig, 540, False)
            st.caption(f"Эрэмбэд {min_n} ба түүнээс дээш бүртгэлтэй сургуулийг хамруулсан. Энэ нь сургалтын чанарын эрэмбэ биш; нэршлийн үлдсэн зөрүү байж болно.")
        st.dataframe(reg.rename(columns={"year_label":"Он", "region":"Бүс", "n":"Бүртгэл", "mean":"Дундаж (%)", "zero":"0 оноо (%)"}).round(2), hide_index=True, use_container_width=True)

with t3:
    st.subheader("Бодлого тус бүрийн статистик")
    if d.empty:
        st.info("Сонгосон шүүлтүүрт өгөгдөл байхгүй.")
    else:
        records = []
        for (year, stage_i, scope_i), g in d.groupby(["year", "round", "round_scope"], observed=True):
            scores = g[Q].dropna(axis=1, how="all")
            if scores.empty: continue
            item_max = g.max_score.iloc[0] / len(scores.columns)
            for q in scores.columns:
                records.append({"year":str(year), "problem":q, "p":scores[q].mean()/item_max*100, "r":scores[q].corr(g.total_score-scores[q]), "n":scores[q].count()})
        items = pd.DataFrame(records)
        if items.empty:
            st.info("Бодлогын мэдээлэл байхгүй.")
        else:
            # Өргөн талбайд 12 бодлогыг багтааж, оныг текстэн ангилал болгоно.
            for metric, title, scale, bounds in [
                ("p", "Хүндрэлийн индекс: дундаж оноо (%)", "Blues", [0,100]),
                ("r", "Ялгах чадвар: item-rest Pearson r", "RdBu", [-1,1])
            ]:
                z = items.pivot(index="year", columns="problem", values=metric).reindex(columns=[q for q in Q if q in items.problem.unique()]).sort_index()
                year_labels = [f"{yr} он" for yr in z.index]
                text = [["—" if pd.isna(v) else f"{v:.1f}" if metric == "p" else f"{v:.2f}" for v in row] for row in z.to_numpy()]
                fig = go.Figure(go.Heatmap(
                    z=z.to_numpy(), x=z.columns.tolist(), y=year_labels,
                    zmin=bounds[0], zmax=bounds[1], colorscale=scale,
                    text=text, xgap=2, ygap=2,
                    hovertemplate="%{y}<br>Бодлого: %{x}<br>Утга: %{text}<extra></extra>",
                    colorbar=dict(title="%" if metric == "p" else "r", thickness=15)
                ))
                for i, yr in enumerate(year_labels):
                    for j, q in enumerate(z.columns):
                        v = z.iloc[i, j]
                        dark = pd.notna(v) and (v > 65 if metric == "p" else abs(v) > .65)
                        fig.add_annotation(x=q, y=yr, xref="x", yref="y", text=text[i][j], showarrow=False,
                                           font=dict(size=13, color="white" if dark else "#24384A"))
                fig.update_layout(title=title, xaxis_title="Бодлогын дугаар", yaxis_title="Олимпиадын он")
                fig.update_xaxes(type="category", categoryorder="array", categoryarray=z.columns.tolist(), tickangle=0)
                fig.update_yaxes(type="category", categoryorder="array", categoryarray=year_labels, autorange="reversed")
                plot(fig, max(290, 70*len(year_labels)+145), False)
            fig = px.scatter(items, x="p", y="r", color="year", symbol="year", hover_name="problem", color_discrete_map=YEAR_COLORS, title="Хүндрэл ба ялгах чадварын хамаарал", labels={"p":"Дундаж оноо (%) — өндөр бол хялбар", "r":"Item-rest Pearson r", "year":"Он", "n":"Бүртгэл"}, hover_data={"n":True})
            fig.add_hline(y=0, line_dash="dash", line_color="#888888", annotation_text="r = 0", annotation_position="bottom right")
            fig.update_xaxes(range=[0,100]); fig.update_yaxes(range=[-1,1])
            plot(fig, 400)
            st.caption("Хүндрэлийн индекс өндөр бол илүү хялбар бодлого. Ялгах чадвар нь тухайн бодлогын оноо болон бусад бодлогын нийлбэрийн Pearson r. Тогтмол оноотой бодлогын r тодорхойгүй (—). Жил бүрийн Q дугаар ижил бодлого гэсэн үг биш.")

with t4:
    st.subheader("Даваа хоорондын бүртгэлийн холбоос")
    available = [y for y in YEARS if set(ROUNDS).issubset(set(df.loc[df.year.eq(y),"round"]))]
    if not available:
        st.info("Бүх давааны мэдээлэлтэй он байхгүй.")
    else:
        yr = st.selectbox("Шилжилтийн он", available, key="transition_year")
        cohort = df[df.year.eq(yr)]
        sets = {r:set(cohort.loc[cohort["round"].eq(r),"student_id"].dropna()) for r in ROUNDS}
        I,A,B,C = [sets[r] for r in ROUNDS]
        a,b,c,direct = len(I&A),len(A&B),len(B&C),len((A&C)-B)
        k1,k2,k3 = st.columns(3)
        k1.metric("I → II.1 холбоос",f"{a:,}")
        k2.metric("II.2 → III холбоос",f"{c:,}")
        k3.metric("II.1 ба III, II.2 бүртгэлгүй",f"{direct:,}")
        labels=[f"I ({len(I):,})",f"II.1 ({len(A):,})",f"II.2 ({len(B):,})",f"III ({len(C):,})","II.1-т холбогдоогүй","II.2, III-т холбогдоогүй","III-т холбогдоогүй","I-ийн ID байхгүй","II.1-ийн ID байхгүй","II.1, II.2-ын ID байхгүй"]
        src=[0,0,1,1,1,2,2,7,8,9]; dst=[1,4,2,3,5,3,6,1,2,3]
        vals=[a,len(I)-a,b,direct,len(A)-b-direct,c,len(B)-c,len(A-I),len(B-A),len(C-(A|B))]
        lc=["rgba(73,125,150,.55)","rgba(184,192,200,.25)","rgba(88,161,144,.65)","rgba(128,117,167,.85)","rgba(184,192,200,.25)","rgba(128,117,167,.85)","rgba(184,192,200,.25)","rgba(217,181,109,.65)","rgba(217,181,109,.65)","rgba(217,181,109,.65)"]
        keep=[i for i,v in enumerate(vals) if v>0]
        fig=go.Figure(go.Sankey(node=dict(label=labels,pad=25,thickness=18,color=[BLUE,TEAL,ORANGE,PURPLE]+["#B8C0C8"]*3+["#D9B56D"]*3),link=dict(source=[src[i] for i in keep],target=[dst[i] for i in keep],value=[vals[i] for i in keep],color=[lc[i] for i in keep],hovertemplate="%{source.label} → %{target.label}<br>%{value:,} бүртгэл<extra></extra>")))
        fig.update_layout(title=f"{yr} | Даваа хоорондын шилжилт")
        plot(fig,480,False)
        st.caption("Өргөн = бүртгэлийн тоо. Саарал = дараагийн бүртгэлтэй холбогдоогүй; шар = өмнөх бүртгэлтэй холбогдоогүй. ID холбоос нь шалгарсан эсэхийг батлахгүй.")
        left=cohort[cohort["round"].eq("I")][["student_id","score_pct"]]
        right=cohort[cohort["round"].eq("II.1")][["student_id","score_pct"]]
        if left.student_id.is_unique and right.student_id.is_unique:
            m=left.merge(right,on="student_id",suffixes=("_I","_II1"))
            freq=m.groupby(["score_pct_I","score_pct_II1"]).size().reset_index(name="n")
            r=m.score_pct_I.corr(m.score_pct_II1)
            fig=px.scatter(freq,x="score_pct_I",y="score_pct_II1",size="n",size_max=26,opacity=.65,color_discrete_sequence=[BLUE],title=f"I ба II.1 гүйцэтгэл | r = {r:.3f} | n = {len(m):,}",labels={"score_pct_I":"I даваа (%)","score_pct_II1":"II.1 даваа (%)","n":"Давтамж"})
            fig.update_xaxes(range=[-3,103]); fig.update_yaxes(range=[-3,103])
            plot(fig,420,False)
            st.caption("Цэгийн хэмжээ = ижил онооны хос утгын давтамж. Зөвхөн хоёр даваанд холбогдсон бүртгэл.")
        else:
            st.warning("Нэг даваанд ID давхардсан тул хос онооны дүрслэлийг гаргаагүй.")

with t5:
    st.subheader("Жил тус бүрийн регрессийн загвар")
    st.markdown("**Оролт:** I давааны гүйцэтгэл ба нэмэлт хувьсагчид. **Зорилтот утга:** II.1 давааны гүйцэтгэл (%).")
    ml_path=HERE/"dashboard_ml_results.csv"
    if not ml_path.is_file():
        st.info("Notebook-оос dashboard_ml_results.csv экспортлоод энэ файлтай нэг хавтаст хадгална. ML үр дүн автоматаар гарна.")
    else:
        try:
            ml=pd.read_csv(ml_path)
            yr=st.selectbox("ML туршилтын он",sorted(ml.Year.unique()),key="ml_year")
            ms=ml[ml.Year.eq(yr)]
            a,b=st.columns(2)
            for col,metric in [(a,"R²"),(b,"RMSE")]:
                with col:
                    fig=px.bar(ms,x="Model",y=metric,color="Setup",barmode="group",color_discrete_map={"Анхны":BLUE,"Нэмэлт":TEAL},text_auto=".3f",title=metric+" | "+("Өндөр байх нь сайн" if metric=="R²" else "Бага байх нь сайн"))
                    fig.update_xaxes(title=None); fig.update_yaxes(title="R²" if metric=="R²" else "Алдаа (хувийн пункт)",rangemode="tozero")
                    plot(fig,400)
            st.dataframe(ms.round(3),hide_index=True,use_container_width=True)
            st.caption("Жил тус бүр 80:20 хуваалт; нэг удаагийн үнэлгээ. Gradient Boosting-ийг анхны ганц хувьсагчтай нөхцөлд туршаагүй. Сургалт, шалгалтын үр дүнг хольж болохгүй.")
        except Exception as e:
            st.error(f"ML үр дүн уншихад алдаа: {e}")

with t6:
    show_forecast(df)

with t7:
    st.subheader("Олимпиадын чанарыг өгөгдөлд тулгуурлан сайжруулах")
    st.caption("2024–2026 оны I давааны нэгдсэн судалгааны олдворт суурилсан санал. Үндсэн шүүлтүүр энэ зурагт үйлчлэхгүй.")
    solution_path = HERE / "figures" / "30_solution_design.png"
    if solution_path.is_file():
        st.image(str(solution_path), use_container_width=True)
    else:
        st.info("figures/30_solution_design.png файлыг dashboard-тай хамт байрлуулна уу.")
    st.markdown("**Үнэлэх үзүүлэлт:** 0 онооны хувь, медиан, IQR, бодлогын p ба item-rest r, давааны холболт, 2026 оны таамаглалын MAE/RMSE/R².")
    st.caption("Саналын үр нөлөө хараахан баталгаажаагүй. Таамаглалыг сурагчийн шалгаруулалт, үнэлгээнд ашиглахгүй.")

st.divider()
st.caption("Эх сурвалж: Монголын математикийн олимпиадын хороо (mmo.mn). 2026 оны II.1-ийн мэдээлэл дараа нэмэгдэх боломжтой. Хувь, бүртгэлийн тоо нь сонгосон шүүлтүүрээс хамаарна.")
