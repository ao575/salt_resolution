import base64
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from PIL import ImageDraw, ImageFont

import dissolve as dv

st.set_page_config(page_title="塩の溶解セル・オートマトン", layout="wide")
K0 = dv.K0


@st.cache_resource
def _warm():
    dv.warmup()
    return True


_warm()

# ================================================================ 説明文
HELP_TEMP = "水の温度。溶解度 (どこまで溶けるか)、溶ける速さ、溶けた塩が広がる速さ (拡散) が変わる。"
HELP_STIR = ("ありにすると、液体全体が渦を巻いて回り (同心の輪の回転)、さらに近くのマス同士が"
             "ランダムに入れ替わる (乱流による混合)。結晶の周りにできた濃い液がすぐ運び去られる。")
HELP_DROP_STEPS = "全部の塩を入れ終えるまでのステップ数。小さいほど一気に、大きいほど少しずつ入れる。"
HELP_DROP_W = "塩を落とす範囲 (盤面の幅に対する割合)。1 なら全面にまく、小さいとスプーンで 1 か所に入れる感じ。"
HELP_P0 = "結晶の表面で 1 回の試行あたりに溶ける・析出する起こりやすさ (25℃ での値)。大きいほど速く飽和に近づく。"
HELP_EAD = "表面での溶解の活性化エネルギー。大きいほど、温度を上げたときに溶ける速さが速くなる。"
HELP_D0 = "溶けた塩が隣の水と入れ替わる確率 (25℃ での値)。温度が上がると水の粘度が下がり、自動的に大きくなる。"
HELP_SINK = "液体中で結晶が 1 回の試行で 1 マス沈む確率。大きいほど速く底に積もる。"
HELP_R = "結晶の周りの濃度を測る範囲 (半径、マス)。大きいほど、ゆらぎの少ないなめらかな判定になる。"

# ================================================================ サイドバー
st.sidebar.header("実験の条件")
t_c = st.sidebar.slider("水温 [℃]", 0, 100, 25, 1, help=HELP_TEMP)
_S = dv.solubility(t_c)
st.sidebar.caption(f"= {t_c + K0:.2f} K　溶解度 {_S:.1f} g / 水 100 g ({_S / (100 + _S) * 100:.1f} wt%)")
water_g = st.sidebar.number_input("水 [g]", 10.0, 1000.0, 100.0, 10.0)
salt_g = st.sidebar.number_input("塩 [g]", 1.0, 1000.0, 30.0, 1.0)
stir_speed = st.sidebar.slider("撹拌の強さ (撹拌ありの側)", 1, 5, 2, 1, help=HELP_STIR)

st.sidebar.subheader("塩の投下")
drop_steps = st.sidebar.slider("投下にかけるステップ数", 1, 2000, 100, 10, help=HELP_DROP_STEPS)
drop_width = st.sidebar.slider("投下の幅", 0.05, 1.0, 0.4, 0.05, help=HELP_DROP_W)

st.sidebar.subheader("計算と表示")
width = st.sidebar.select_slider("盤面の幅 (マス)", options=[48, 64, 96, 128], value=96)
height = int(width * 1.25)
steps = st.sidebar.slider("ステップ数 (MCS)", 100, 3000, 1000, 100)
n_frames = st.sidebar.slider("GIF のコマ数", 20, 500, 200, 10)
frame_ms = st.sidebar.slider("1コマの表示時間 [ms]", 30, 300, 80, 10)
view = st.sidebar.radio("表示", ["粒子", "濃度"], horizontal=True,
                        help="粒子: 溶けた塩を 1 マスずつ点で表示。濃度: 周りの濃さで液の色を塗る (薄い→濃い)。")
pal_name = st.sidebar.radio("配色", list(dv.PALETTES.keys()), horizontal=True)

with st.sidebar.expander("詳細設定 (モデルのパラメータ)"):
    p0 = st.slider("表面での溶けやすさ p₀", 0.005, 0.5, 0.05, 0.005, format="%.3f", help=HELP_P0)
    Ea_d = st.slider("溶解の活性化エネルギー [kJ/mol]", 0.0, 60.0, 20.0, 1.0, help=HELP_EAD)
    D0 = st.slider("拡散のしやすさ D₀", 0.05, 1.0, 0.3, 0.05, help=HELP_D0)
    sink = st.slider("結晶の沈みやすさ", 0.05, 1.0, 0.5, 0.05, help=HELP_SINK)
    r_win = st.slider("濃度を測る範囲 [マス]", 1, 5, 3, 1, help=HELP_R)
    seed = st.number_input("乱数シード", 0, 99999, 1, 1)
adv = {"p0": p0, "Ea_d": Ea_d * 1e3, "D0": D0, "sink": sink, "r": r_win}

max_salt = dv.max_salt_g(width, height, water_g)
salt_ok = salt_g <= max_salt
if not salt_ok:
    st.sidebar.error(f"この盤面に入る塩は最大 {max_salt:.0f} g です。塩を減らすか、水を増やしてください。")

PAL = dv.PALETTES[pal_name]
C_DISS = "#5a9bd4"
C_SAT = "#e0955f"
C_UNDIS = "#9aa0a6"

# ================================================================ ヘッダ
st.title("塩の溶解セル・オートマトン")
def wt(c_per100):
    """g / 水 100 g -> wt% (溶液全体に対する質量パーセント濃度)"""
    return c_per100 / (100.0 + c_per100) * 100.0


S = dv.solubility(t_c)
max_diss = min(salt_g, S * water_g / 100.0)
st.caption(f"{t_c} ℃ ({t_c + K0:.0f} K) の水 {water_g:.0f} g に塩 {salt_g:.0f} g を上から入れ、撹拌なし (左) と"
           f"撹拌あり (右) を並べて比べる。溶解度 {S:.1f} g / 水 100 g ({wt(S):.1f} wt%) なので、"
           f"溶けきる上限は {max_diss:.1f} g"
           + (f"、溶け残りは {salt_g - max_diss:.1f} g の見込み。" if salt_g > max_diss else "。すべて溶ける見込み。"))


FONT_PATHS = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",   # Streamlit Cloud (packages.txt で入れる)
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/meiryo.ttc", "C:/Windows/Fonts/msgothic.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W4.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc",
]


@st.cache_resource
def label_font(size):
    for p in FONT_PATHS:
        try:
            return ImageFont.truetype(p, size), True
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size), False
    except TypeError:
        return ImageFont.load_default(), False


def combined_gif(results):
    """撹拌なし・ありを横に並べ、上にラベルを付けた 1 枚の GIF にする"""
    scale = max(2, 420 // width)
    pw, ph = width * scale, height * scale
    gap, bar = 12, 34
    bg = tuple(int(v) for v in PAL[dv.AIR])
    fg = (235, 235, 235) if pal_name == "ダーク" else (40, 40, 40)
    font, jp = label_font(20)
    labels = ["撹拌なし", "撹拌あり"] if jp else ["No stirring", "Stirring"]
    n_fr = min(len(r["frames"]) for r in results)
    imgs = []
    for k in range(n_fr):
        canvas = Image.new("RGB", (pw * 2 + gap, ph + bar), bg)
        draw = ImageDraw.Draw(canvas)
        for n, res in enumerate(results):
            im = Image.fromarray(dv.render(res["frames"][k], width, height, pal_name, view, res["phi_sat"]))
            canvas.paste(im.resize((pw, ph), Image.NEAREST), (n * (pw + gap), bar))
            draw.text((n * (pw + gap) + 8, 6), labels[n], fill=fg, font=font)
        imgs.append(canvas)
    buf = io.BytesIO()
    imgs[0].save(buf, format="GIF", save_all=True, append_images=imgs[1:], duration=frame_ms, loop=0)
    return buf.getvalue()


def show_gif(data):
    b64 = base64.b64encode(data).decode()
    st.markdown(f'<img src="data:image/gif;base64,{b64}" style="width:100%;max-width:900px;'
                f'image-rendering:pixelated;border-radius:6px;">', unsafe_allow_html=True)


def run(stir):
    res = dv.simulate(width, height, float(t_c), water_g, salt_g, stir, stir_speed, steps, drop_steps,
                      drop_width, n_frames, int(seed), adv)
    res["stir"] = stir
    return res


def dissolved_fig(results):
    fig = go.Figure()
    dashes = {True: "solid", False: "dot"}
    for res in results:
        lab = "撹拌あり" if res["stir"] else "撹拌なし"
        suffix = f" ({lab})" if len(results) > 1 else ""
        fig.add_trace(go.Scatter(x=res["t"], y=res["dissolved_g"], name="溶けた量" + suffix,
                                 line=dict(color=C_DISS, width=2.5, dash=dashes[res["stir"]])))
    res = results[0]
    fig.add_trace(go.Scatter(x=res["t"], y=res["dropped_g"], name="入れた量",
                             line=dict(color=C_UNDIS, width=1.5)))
    fig.add_hline(y=res["max_dissolve_g"], line_dash="dash", line_color=C_SAT,
                  annotation_text=f"溶けきる上限 {res['max_dissolve_g']:.1f} g",
                  annotation_position="bottom right")
    fig.update_layout(title="溶けた塩の量", xaxis_title="時間 [MCS]", yaxis_title="質量 [g]",
                      height=360, margin=dict(t=40, b=40), legend=dict(orientation="h", y=-0.25))
    return fig


def profile_fig(results):
    fig = go.Figure()
    dashes = {True: "solid", False: "dot"}
    for res in results:
        pr = res["profile"]
        lab = "撹拌あり" if res["stir"] else "撹拌なし"
        fig.add_trace(go.Scatter(x=pr["conc"], y=pr["depth"], mode="lines", name=lab,
                                 line=dict(color=C_DISS, width=2.5, dash=dashes[res["stir"]]),
                                 customdata=wt(np.asarray(pr["conc"])),
                                 hovertemplate="深さ %{y} マス<br>%{x:.1f} g / 水 100 g (%{customdata:.1f} wt%)"
                                               "<extra></extra>"))
    S0 = results[0]["S"]
    fig.add_vline(x=S0, line_dash="dash", line_color=C_SAT,
                  annotation_text=f"飽和 {S0:.1f} g ({wt(S0):.1f} wt%)", annotation_position="top")
    # 上側に wt% の目盛り (見えないダミー系列で軸を出す)
    allc = np.concatenate([np.asarray(r["profile"]["conc"]) for r in results] + [np.array([0.0, S0])])
    xmax = float(allc.max()) * 1.05 + 1
    wts = np.arange(0, wt(xmax) + 1e-9, 5.0)
    fig.add_trace(go.Scatter(x=[0, xmax], y=[0, 0], xaxis="x2", mode="markers", marker=dict(opacity=0),
                             showlegend=False, hoverinfo="skip"))
    fig.update_layout(xaxis=dict(range=[0, xmax]),
                      xaxis2=dict(overlaying="x", side="top", matches="x",
                                  tickvals=[w_ * 100 / (100 - w_) for w_ in wts],
                                  ticktext=[f"{w_:.0f}" for w_ in wts], title=dict(text="wt%", standoff=2)))
    fig.update_layout(title="最後の状態の、深さごとの濃度", xaxis_title="濃度 [g / 水 100 g]",
                      yaxis_title="液面からの深さ [マス]", yaxis=dict(autorange="reversed"),
                      height=400, margin=dict(t=90, b=40), legend=dict(orientation="h", y=-0.25))
    return fig


def metrics(res):
    final = float(res["dissolved_g"][-1])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("溶けた量", f"{final:.1f} g")
    m2.metric("溶け残り", f"{max(0.0, salt_g - final):.1f} g")
    c100 = final / water_g * 100
    m3.metric("濃度", f"{wt(c100):.1f} wt%", help="溶液全体に対する塩の質量パーセント。g / 水 100 g は下に表示")
    m3.caption(f"= {c100:.1f} g / 水 100 g")
    m4.metric("上限に対する割合", f"{final / res['max_dissolve_g'] * 100:.0f} %")


params = (t_c, water_g, salt_g, stir_speed, drop_steps, drop_width, width, steps, n_frames,
          frame_ms, view, pal_name, tuple(sorted(adv.items())), seed)

tab_run, tab_about = st.tabs(["実験", "モデルの説明"])

with tab_run:
    if st.button("▶ 計算して再生 (撹拌なし・ありを並べて比較)", type="primary", disabled=not salt_ok):
        with st.spinner("撹拌なし・ありの 2 通りを計算中…"):
            results = [run(False), run(True)]
            gif = combined_gif(results)
        st.session_state["salt"] = {"params": params, "results": results, "gif": gif}

    if "salt" in st.session_state:
        ss = st.session_state["salt"]
        results = ss["results"]
        if ss["params"] != params:
            st.info("設定が変わっています。表示中の結果は前回の設定のものです。")

        show_gif(ss["gif"])
        legend = ("白 = 塩の結晶、水色の点 = 溶けた塩、青 = 水" if view == "粒子"
                  else "白 = 塩の結晶、液の色 = 濃さ (青: 薄い → 明るい青緑: 飽和)")
        st.caption(legend)
        st.download_button("並べた GIF をダウンロード", ss["gif"], "salt_dissolution_compare.gif", "image/gif")

        cols = st.columns(2)
        for col, res in zip(cols, results):
            with col:
                st.markdown(f"**{'撹拌あり' if res['stir'] else '撹拌なし'}**")
                metrics(res)
        c1, c2 = st.columns(2)
        c1.plotly_chart(dissolved_fig(results), width="stretch")
        c2.plotly_chart(profile_fig(results), width="stretch")

        res0 = results[0]
        st.caption(f"1 マス = {res0['m_cell'] * 1000:.1f} mg。この温度での表面の溶けやすさ p = {res0['p_surf']:.3f}、"
                   f"拡散の確率 D = {res0['D']:.2f}。時間は MCS (全マスを 1 回ずつ調べる単位) で、実際の秒とは対応しません。")

        df = pd.DataFrame({"t_MCS": res0["t"]})
        for res in results:
            tag = "stir" if res["stir"] else "still"
            df[f"dissolved_g_{tag}"] = res["dissolved_g"]
            c100 = res["dissolved_g"] / water_g * 100
            df[f"conc_g_per_100g_water_{tag}"] = c100
            df[f"conc_wt%_{tag}"] = wt(c100)
        df["dropped_g"] = res0["dropped_g"]
        st.download_button("データ (CSV)", df.to_csv(index=False).encode("utf-8-sig"), "salt_dissolution.csv",
                           "text/csv")

with tab_about:
    st.markdown("""
### 盤面
ビーカーを横から見た断面。各マスは **空気 / 水 / 溶けた塩 / 塩の結晶** のどれか。
すべてのマスは同じ質量を表し、水 100 g なら「水のマスの数 × 1 マスの質量 = 100 g」になるよう決める。
塩は盤面の上から少しずつ落とす。

### ルール (1 ステップでマスの数と同じ回数だけ、ランダムに選んだマスを更新)
- **塩の結晶**
  - 隣が水で、周りの濃度 φ が飽和より薄ければ、一定の確率で **溶ける** (結晶のマスが溶けた塩になる)
  - 隣が溶けた塩で、周りが飽和より濃ければ、その塩が結晶に **くっつく (析出)**
  - 下が空気なら落ち、液体の中では沈み、結晶の上では斜め下へ崩れて **山を作る**
- **溶けた塩**: 隣の水と入れ替わって **広がる (拡散)**
- **水**: 流れ落ちて液面をならす。毎ステップ、液面の高い所の液体を低い所へ移して平らにする (水圧の近似)
- **撹拌あり**: 液体全体を同心の輪に分けて回し (渦)、さらに近くのマス同士をランダムに入れ替える (乱流)

周りの濃度 φ は、まわり (2r+1)×(2r+1) マスの液体のうち溶けた塩の割合 (質量分率)。
溶解度を S [g / 水 100 g] とすると、飽和の質量分率は
""")
    st.latex(r"\varphi_{\mathrm{sat}} = \frac{S}{100 + S}")
    st.markdown("""
結晶の周りの濃度が飽和に達すると、溶ける量と析出する量が釣り合って、見かけ上それ以上溶けなくなる。
撹拌がないと、結晶の山のまわりだけが先に飽和し、上のほうは薄いまま残る。
それ以上は、溶けた塩が拡散でゆっくり上へ広がるのを待つしかないので、溶けるのが遅くなる。
撹拌すると濃い液がすぐ運び去られ、結晶はいつも薄い液に触れるので、速く溶ける。

### 温度の効き方
- **溶解度** (NaCl, g / 水 100 g): 一般的な溶解度表の値 (0℃ 35.7、20℃ 35.9、40℃ 36.4、60℃ 37.1、80℃ 38.0、100℃ 39.2) に合わせた式
""")
    st.latex(r"S(t) = 35.7 + 0.0058\,t + 0.000292\,t^{2}\quad (t\ [^\circ\mathrm{C}])")
    st.markdown("""
  食塩は温度を上げてもあまり溶ける量が増えない (100℃ でも 0℃ の 1.1 倍)。これは硝酸カリウムなどとの大きな違い。
- **溶ける速さ**: 表面での溶けやすさを、アレニウス型 p = p₀ exp[−Eₐ/R (1/T − 1/298.15 K)] で温度とともに大きくする
- **拡散の速さ**: ストークス・アインシュタインの関係 (D ∝ T/η) にならい、水の粘度 η の温度変化から決める。
  水は 25℃ から 80℃ にすると粘度が約 4 割になるので、拡散はおよそ 3 倍速くなる

### 簡略化していること
- 時間の単位は MCS で、実際の秒とは対応しない
- 溶けても液の体積・密度は変わらないものとし、濃い液が重くて沈む効果 (密度による対流) は入れていない
- 結晶は 1 マスずつの粒で、粒の大きさや結晶の形は表していない
- ゆらぎがあるので、十分に時間がたっても、溶けた量は上限の前後数 % で上下する
""")
