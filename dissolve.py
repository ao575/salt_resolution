"""塩 (NaCl) の水への溶解セル・オートマトン

ビーカーの縦断面を格子で表す。各マスは
  0 空気 / 1 水 / 2 溶けた塩 (溶質) / 3 塩の結晶
のどれか。1 マスは同じ質量 m_cell [g] を表す (水 100 g なら 水のマス数 × m_cell = 100 g)。

1 ステップ (MCS) でマス数と同じ回数だけランダムにマスを選び、
  ■ 結晶   … まず溶解・析出を判定し、そのあと重力で動く
             - 隣 (ランダムに 1 方向) が水で、周りの濃度 φ が飽和 φ_sat より薄ければ
               確率 p_surf (1 - φ/φ_sat) / (1 - φ_sat) で溶ける (結晶のマスが溶質になる)
             - 隣が溶質で、φ が φ_sat より濃ければ
               確率 p_surf (φ/φ_sat - 1) / φ_sat で、その溶質が結晶に付く (析出)
             - 下が空気なら落ち、下が液体なら確率 sink で沈み、下が結晶なら斜め下へ崩れる (山になる)
  ■ 溶質   … 隣が水なら確率 D で入れ替わる (拡散)。下が空気なら落ち、横が空気なら広がる
  ■ 水     … 下や斜め下が空気なら流れ落ち、横が空気なら広がる。
             さらに毎ステップ、液面のいちばん高い所の液体を低い所へ移して液面をそろえる (水圧の近似)
φ は周囲 (2r+1)×(2r+1) マスの液体のうち溶質の割合 (= 質量分率)。
飽和の質量分率 φ_sat = S / (100 + S)、S は溶解度 [g / 水 100 g]。
溶解は「隣が水」、析出は「隣が溶質」のときだけ起きるので、その起こりやすさ (1-φ と φ) の差で
釣り合いの位置がずれないよう、確率をそれぞれ 1/(1-φ_sat)、1/φ_sat 倍している。
これで結晶の周りの濃度が飽和に達したところで、溶ける量と析出する量が釣り合う。

撹拌ありのときは毎ステップ、液体部分を同心の輪に分けて回転させ (渦)、
さらに近くのマス同士をランダムに入れ替える (乱流による混合)。
"""
import math

import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

R = 8.314
AIR, WATER, SOL, CRYS = 0, 1, 2, 3
K0 = 273.15

# 配色 (空気, 水, 溶質, 結晶)
PALETTES = {
    "ダーク": np.array([[86, 89, 92], [58, 92, 130], [150, 205, 220], [242, 240, 234]], dtype=np.uint8),
    "ライト": np.array([[240, 236, 226], [160, 192, 222], [30, 86, 140], [255, 255, 255]], dtype=np.uint8),
}
# 濃度表示のときの「飽和した液」の色
SAT_COLOR = {"ダーク": np.array([160, 210, 205], dtype=float), "ライト": np.array([40, 95, 150], dtype=float)}


def solubility(t_c):
    """NaCl の溶解度 [g / 水 100 g]。一般的な溶解度表の値
    (0℃ 35.7、20℃ 35.9、40℃ 36.4、60℃ 37.1、80℃ 38.0、100℃ 39.2) に合わせた二次式"""
    return 35.7 + 0.0058 * t_c + 0.000292 * t_c ** 2


def water_viscosity(t_k):
    """水の粘度 [Pa s] (Vogel 型の経験式)"""
    return 2.414e-5 * 10 ** (247.8 / (t_k - 140.0))


@njit
def seed_rng(s):
    np.random.seed(s)


@njit
def local_phi(g, w, h, x, y, r):
    """(x, y) の周り (2r+1)×(2r+1) マスの液体のうち、溶質の割合 (質量分率)"""
    nl = 0
    ns = 0
    for dy in range(-r, r + 1):
        yy = y + dy
        if yy < 0 or yy >= h:
            continue
        for dx in range(-r, r + 1):
            xx = x + dx
            if xx < 0 or xx >= w:
                continue
            v = g[yy * w + xx]
            if v == 1:
                nl += 1
            elif v == 2:
                nl += 1
                ns += 1
    if nl == 0:
        return -1.0
    return ns / nl


@njit
def neighbor(i, w, h, d):
    x = i % w
    y = i // w
    if d == 0:
        return i + 1 if x < w - 1 else -1
    if d == 1:
        return i - 1 if x > 0 else -1
    if d == 2:
        return i + w if y < h - 1 else -1
    return i - w if y > 0 else -1


@njit
def flow(g, w, h, i, s, max_run=12):
    """液面をならす: 横が空気なら、その向きに空気が続く限り (最大 max_run マス) 流れていき、
    下が空気のところに来たら落ちる"""
    dx = 1 if np.random.random() < 0.5 else -1
    x = i % w
    y = i // w
    k = i
    moved = False
    for _ in range(max_run):
        xx = (k % w) + dx
        if xx < 0 or xx >= w or g[k + dx] != 0:
            break
        k = k + dx
        moved = True
        if y < h - 1 and g[k + w] == 0:
            break
    if moved:
        g[k] = s
        g[i] = 0


@njit
def level(g, w, h, max_moves):
    """液面の高さをそろえる (水圧で液面がすぐ平らになることの近似)。
    液面がいちばん高い列のいちばん上の液体を、液面がいちばん低い列の上へ移す。"""
    top = np.empty(w, dtype=np.int64)
    for x in range(w):
        y = 0
        while y < h and g[y * w + x] == 0:
            y += 1
        top[x] = y                         # 最初に空気でないマスの行 (大きいほど低い)
    for _ in range(max_moves):
        lo_x = -1
        hi_x = -1
        lo_y = -1
        hi_y = h + 1
        for x in range(w):
            if top[x] > lo_y:
                lo_y = top[x]
                lo_x = x
            if top[x] < h and top[x] < hi_y:
                v = g[top[x] * w + x]
                if v == 1 or v == 2:
                    hi_y = top[x]
                    hi_x = x
        if lo_x < 0 or hi_x < 0 or lo_y - hi_y <= 1 or lo_y <= 0:
            break
        v = g[hi_y * w + hi_x]
        g[hi_y * w + hi_x] = 0
        g[(lo_y - 1) * w + lo_x] = v
        top[hi_x] = hi_y + 1
        top[lo_x] = lo_y - 1


@njit
def sweep(g, w, h, p_surf, phi_sat, D, sink, r):
    """1 MCS 進める。溶けたマス数 - 析出したマス数 を返す"""
    n = w * h
    net = 0
    for _ in range(n):
        i = np.random.randint(0, n)
        s = g[i]
        if s == 0:
            continue
        x = i % w
        y = i // w
        below = i + w if y < h - 1 else -1

        if s == 1 or s == 2:
            # 液体の重力: 下が空気なら落ち、斜め下が空気なら流れ落ちる (盛り上がりを崩す)
            if below >= 0:
                if g[below] == 0:
                    g[below] = s
                    g[i] = 0
                    continue
                dx = 1 if np.random.random() < 0.5 else -1
                if 0 <= x + dx < w and g[below + dx] == 0:
                    g[below + dx] = s
                    g[i] = 0
                    continue
        if s == 1:
            flow(g, w, h, i, 1)
            continue

        if s == 3:
            # 溶解・析出: 結晶と隣の液体の境界で、周りの濃度 φ と飽和 φ_sat を比べる
            # (移動より先に判定する。移動した回だけ反応しにくくなる偏りを防ぐため)
            # 隣が水のとき溶け、隣が溶質のとき析出する。隣が水・溶質である確率 (1-φ, φ) の差で
            # 釣り合いがずれないよう、それぞれ 1/(1-φ_sat)、1/φ_sat を掛けておく
            j = neighbor(i, w, h, np.random.randint(0, 4))
            if j >= 0 and (g[j] == 1 or g[j] == 2):
                phi = local_phi(g, w, h, x, y, r)
                if g[j] == 1 and 0.0 <= phi < phi_sat:
                    if np.random.random() < p_surf * (1.0 - phi / phi_sat) / (1.0 - phi_sat):
                        g[i] = 2                      # 溶ける (結晶のマスが溶質になる)
                        net += 1
                        continue
                elif g[j] == 2 and phi > phi_sat:
                    if np.random.random() < p_surf * (phi / phi_sat - 1.0) / phi_sat:
                        g[j] = 3                      # 隣の溶質が結晶に付く (析出)
                        net -= 1
                        continue
            # 結晶の重力
            if below >= 0:
                b = g[below]
                if b == 0 or ((b == 1 or b == 2) and np.random.random() < sink):
                    g[i] = b
                    g[below] = 3
                    continue
                if b == 3:
                    dx = 1 if np.random.random() < 0.5 else -1
                    xx = x + dx
                    if 0 <= xx < w:
                        k = below + dx
                        side = g[i + dx]
                        dv = g[k]
                        if dv != 3 and side != 3:
                            if dv == 0 or np.random.random() < sink:
                                g[i] = dv
                                g[k] = 3
            continue

        # s == 2 (溶質)
        d = np.random.randint(0, 4)
        j = neighbor(i, w, h, d)
        if j < 0:
            continue
        t = g[j]
        if t == 1:
            if np.random.random() < D:
                g[j] = 2
                g[i] = 1
        elif t == 0 and d < 2:
            flow(g, w, h, i, 2)

    return net


@njit
def stir(g, w, h, y0, ring_idx, ring_ptr, ring_prob, rot, n_turb, L):
    """撹拌: 同心の輪を回転 (渦) + 近くのマス同士のランダムな入れ替え (乱流)"""
    for r in range(ring_ptr.shape[0] - 1):
        a = ring_ptr[r]
        b = ring_ptr[r + 1]
        if b - a < 2:
            continue
        for _ in range(rot):
            if np.random.random() >= ring_prob[r]:
                continue
            last = g[ring_idx[b - 1]]
            for k in range(b - 1, a, -1):
                g[ring_idx[k]] = g[ring_idx[k - 1]]
            g[ring_idx[a]] = last
    for _ in range(n_turb):
        y = y0 + np.random.randint(0, h - y0)
        x = np.random.randint(0, w)
        xx = x + np.random.randint(-L, L + 1)
        yy = y + np.random.randint(-L, L + 1)
        if xx < 0 or xx >= w or yy < y0 or yy >= h:
            continue
        i = y * w + x
        j = yy * w + xx
        if g[i] != 0 and g[j] != 0:
            tmp = g[i]
            g[i] = g[j]
            g[j] = tmp


def make_rings(w, h, y0):
    """y0 行目から下の長方形を、外側から同心の輪に分ける (時計回りの順)"""
    idx, ptr, perim = [], [0], []
    top, bot, left, right = y0, h - 1, 0, w - 1
    while top <= bot and left <= right:
        ring = []
        for x in range(left, right + 1):
            ring.append(top * w + x)
        for y in range(top + 1, bot + 1):
            ring.append(y * w + right)
        if bot > top:
            for x in range(right - 1, left - 1, -1):
                ring.append(bot * w + x)
        if right > left:
            for y in range(bot - 1, top, -1):
                ring.append(y * w + left)
        idx.extend(ring)
        ptr.append(len(idx))
        perim.append(len(ring))
        top, bot, left, right = top + 1, bot - 1, left + 1, right - 1
    perim = np.array(perim, dtype=float)
    prob = perim / perim[0]          # 角速度をそろえる (剛体回転に近い渦)
    return np.array(idx, dtype=np.int64), np.array(ptr, dtype=np.int64), prob


def layout(w, h, water_g, salt_g, water_frac=0.45):
    """水と塩をマスに割り当てる。(水の行数, 1マスの質量, 塩のマス数, 収まるか)"""
    h_w = max(4, int(round(h * water_frac)))
    m_cell = water_g / (w * h_w)
    n_salt = int(round(salt_g / m_cell))
    fits = (w * h_w + n_salt) <= w * (h - 6)
    return h_w, m_cell, n_salt, fits


def max_salt_g(w, h, water_g, water_frac=0.45):
    h_w = max(4, int(round(h * water_frac)))
    m_cell = water_g / (w * h_w)
    return (w * (h - 6) - w * h_w) * m_cell


def warmup():
    g = np.zeros(16, dtype=np.int8)
    g[8:] = 1
    g[0] = 3
    g[9] = 2
    sweep(g, 4, 4, 0.1, 0.2, 0.3, 0.5, 1)
    idx, ptr, prob = make_rings(4, 4, 2)
    stir(g, 4, 4, 2, idx, ptr, prob, 1, 2, 1)
    level(g, 4, 4, 2)


DEFAULT_ADV = {"p0": 0.05, "Ea_d": 20e3, "D0": 0.3, "sink": 0.8, "r": 3}


def simulate(w, h, t_c, water_g, salt_g, stir_on, stir_speed, steps, drop_steps, drop_width,
             n_frames, seed, adv=DEFAULT_ADV):
    """溶解のシミュレーション。結果の辞書を返す"""
    rng = np.random.default_rng(seed)
    seed_rng(seed)
    t_k = t_c + K0
    h_w, m_cell, n_salt, fits = layout(w, h, water_g, salt_g)
    if not fits:
        raise ValueError("塩が多すぎて盤面に収まりません")

    S = solubility(t_c)
    phi_sat = S / (100.0 + S)
    T25 = 298.15
    # 表面での溶解のしやすさ (アレニウス型) と拡散 (T/η に比例、ストークス・アインシュタイン)
    p_surf = min(1.0, adv["p0"] * math.exp(-adv["Ea_d"] / R * (1.0 / t_k - 1.0 / T25)))
    D = min(1.0, adv["D0"] * (t_k / water_viscosity(t_k)) / (T25 / water_viscosity(T25)))

    g = np.zeros(w * h, dtype=np.int8)
    y_s = h - h_w
    g[y_s * w:] = WATER
    y0 = min(h - 2, y_s + 3)                       # 撹拌する領域 (液面より少し下から)
    ring_idx, ring_ptr, ring_prob = make_rings(w, h, y0)
    region = w * (h - y0)
    rot = int(stir_speed)
    n_turb = int(region * 0.05 * stir_speed)

    x_lo = int(w * (1 - drop_width) / 2)
    x_hi = max(x_lo + 1, int(w * (1 + drop_width) / 2))
    per_step = int(math.ceil(n_salt / max(1, drop_steps)))

    every = max(1, steps // n_frames)
    frames = [g.copy()]
    dropped, dissolved = 0, 0
    ts = {"t": [0], "dropped": [0], "dissolved": [0]}
    for s in range(1, steps + 1):
        # 投下
        k = min(per_step, n_salt - dropped)
        for _ in range(k):
            for _try in range(5):
                x = int(rng.integers(x_lo, x_hi))
                if g[x] == AIR:
                    g[x] = CRYS
                    dropped += 1
                    break
        dissolved += sweep(g, w, h, p_surf, phi_sat, D, adv["sink"], int(adv["r"]))
        level(g, w, h, 2 * w)
        if stir_on:
            stir(g, w, h, y0, ring_idx, ring_ptr, ring_prob, rot, n_turb, 6)
        ts["t"].append(s)
        ts["dropped"].append(dropped)
        ts["dissolved"].append(dissolved)
        if s % every == 0:
            frames.append(g.copy())

    # 最終状態の高さ方向の濃度 (行ごと)
    g2 = g.reshape(h, w)
    liq = (g2 == WATER) | (g2 == SOL)
    n_liq = liq.sum(axis=1)
    n_sol = (g2 == SOL).sum(axis=1)
    rows = np.where(n_liq >= w * 0.5)[0]
    phi_row = n_sol[rows] / n_liq[rows]
    prof_c = phi_row / (1 - phi_row) * 100.0          # g / 水 100 g

    t = np.array(ts["t"])
    diss_g = np.array(ts["dissolved"]) * m_cell
    drop_g = np.array(ts["dropped"]) * m_cell
    return {
        "t": t,
        "dissolved_g": diss_g,
        "dropped_g": drop_g,
        "undissolved_g": salt_g - diss_g,
        "conc": diss_g / water_g * 100.0,               # g / 水 100 g
        "frames": frames,
        "S": S,
        "phi_sat": phi_sat,
        "max_dissolve_g": min(salt_g, S * water_g / 100.0),
        "m_cell": m_cell,
        "n_salt": n_salt,
        "p_surf": p_surf,
        "D": D,
        "profile": {"depth": (rows - rows.min()) if len(rows) else rows, "conc": prof_c},
        "w": w, "h": h,
    }


def render(frame, w, h, pal_name, mode="粒子", phi_sat=0.265, r=3):
    """1 コマを RGB に。mode='濃度' なら液体を周囲の濃度で塗る"""
    pal = PALETTES[pal_name]
    g2 = frame.reshape(h, w)
    if mode == "粒子":
        return pal[g2]
    liq = ((g2 == WATER) | (g2 == SOL)).astype(float)
    sol = (g2 == SOL).astype(float)

    def box(a):
        p = np.pad(a, r, mode="constant")
        c = p.cumsum(0).cumsum(1)
        c = np.pad(c, ((1, 0), (1, 0)))
        k = 2 * r + 1
        return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]

    nl, ns = box(liq), box(sol)
    phi = np.divide(ns, nl, out=np.zeros_like(ns), where=nl > 0)
    frac = np.clip(phi / phi_sat, 0, 1)[..., None]    # 飽和で SAT_COLOR になる
    col = pal[WATER].astype(float) * (1 - frac) + SAT_COLOR[pal_name] * frac
    out = pal[g2].astype(float)
    m = liq.astype(bool)
    out[m] = col[m]
    return out.astype(np.uint8)
