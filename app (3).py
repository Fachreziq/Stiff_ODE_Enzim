"""
Simulasi Sistem Kaku (Stiff ODE): Kinetika Enzim Cepat-Lambat
Praktikum Pemodelan dan Simulasi - Modul 11 / TA-10
"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.integrate import solve_ivp

st.set_page_config(page_title="Stiff ODE: Kinetika Enzim", page_icon="🧪", layout="wide")
plt.style.use("seaborn-v0_8-whitegrid")

NAMES = ["E", "S", "ES", "P"]
COLORS = {"RK45": "#d62728", "Radau": "#1f77b4", "BDF": "#2ca02c", "LSODA": "#9467bd"}


# ----------------------------------------------------------------- model
def system_model(t, y, k1, km1, kcat):
    E, S, C, P = y
    v_bind = k1 * E * S - km1 * C
    v_cat = kcat * C
    return [-v_bind + v_cat, -v_bind, v_bind - v_cat, v_cat]


def jacobian(t, y, k1, km1, kcat):
    E, S, C, P = y
    return np.array([[-k1 * S, -k1 * E, km1 + kcat, 0],
                     [-k1 * S, -k1 * E, km1, 0],
                     [k1 * S, k1 * E, -(km1 + kcat), 0],
                     [0, 0, kcat, 0]])


def explicit_solver(step, y0, t_end, h, args):
    n = int(round(t_end / h))
    t = np.zeros(n + 1)
    y = np.zeros((n + 1, len(y0)))
    y[0] = y0
    with np.errstate(all="ignore"):
        for i in range(n):
            y[i + 1] = step(t[i], y[i], h, args)
            t[i + 1] = t[i] + h
            if not np.all(np.isfinite(y[i + 1])) or np.abs(y[i + 1]).max() > 1e150:
                return t[: i + 2], y[: i + 2], i + 1
    return t, y, None


def euler_step(t, y, h, a):
    return y + h * np.array(system_model(t, y, *a))


def rk4_step(t, y, h, a):
    k1 = np.array(system_model(t, y, *a))
    k2 = np.array(system_model(t + h / 2, y + h / 2 * k1, *a))
    k3 = np.array(system_model(t + h / 2, y + h / 2 * k2, *a))
    k4 = np.array(system_model(t + h, y + h * k3, *a))
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


@st.cache_data(show_spinner=False)
def reference(args, y0, T):
    return solve_ivp(system_model, [0, T], y0, args=args, method="Radau",
                     jac=lambda t, y, *a: jacobian(t, y, *a),
                     rtol=1e-10, atol=1e-13, dense_output=True)


@st.cache_data(show_spinner=False)
def eig_table(args, y0, T):
    ref = reference(args, y0, T)
    rows = []
    for t in sorted({0.0, 1e-3, 1e-2, 1.0, 10.0, T / 6, T / 2, float(T)}):
        y = ref.sol(t)
        lam = np.linalg.eigvals(jacobian(t, y, *args)).real
        mx = np.abs(lam).max()
        nz = np.abs(lam[np.abs(lam) > 1e-9 * mx])
        slow = nz.min() if len(nz) else np.nan
        rows.append({"t (s)": t, "|λ| cepat": mx, "|λ| lambat": slow, "rasio": mx / slow})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def run_solver(method, args, y0, T, rtol, atol):
    t0 = time.perf_counter()
    s = solve_ivp(system_model, [0, T], y0, args=args, method=method, rtol=rtol, atol=atol)
    dt = time.perf_counter() - t0
    return {"t": s.t, "y": s.y, "nfev": int(s.nfev), "njev": int(s.njev), "time": dt,
            "success": bool(s.success), "steps": len(s.t) - 1}


# --------------------------------------------------------------- sidebar
st.sidebar.title("⚙️ Parameter")
st.sidebar.caption("E + S ⇌ ES → E + P")
preset = st.sidebar.radio("Preset", ["Kaku (cepat-lambat)", "Normal (tidak kaku)", "Kustom"])
if preset.startswith("Kaku"):
    k1d, km1d, kcd = 100.0, 1000.0, 0.5
elif preset.startswith("Normal"):
    k1d, km1d, kcd = 0.01, 1.0, 0.5
else:
    k1d, km1d, kcd = 100.0, 1000.0, 0.5
disabled = preset != "Kustom"
k1 = st.sidebar.number_input("k₁ (µM⁻¹s⁻¹)", 1e-3, 1e4, k1d, format="%.3f", disabled=disabled)
km1 = st.sidebar.number_input("k₋₁ (s⁻¹)", 1e-3, 1e5, km1d, format="%.3f", disabled=disabled)
kcat = st.sidebar.number_input("k_cat (s⁻¹)", 1e-3, 1e3, kcd, format="%.3f", disabled=disabled)
E0 = st.sidebar.number_input("E₀ (µM)", 0.01, 100.0, 1.0)
S0 = st.sidebar.number_input("S₀ (µM)", 0.1, 1000.0, 100.0)
T = st.sidebar.slider("Durasi simulasi T (detik)", 10, 600, 600, step=10)
args = (float(k1), float(km1), float(kcat))
y0 = (float(E0), float(S0), 0.0, 0.0)

st.sidebar.divider()
st.sidebar.caption("Toleransi solver")
rtol = 10 ** st.sidebar.slider("log10(rtol)", -9, -3, -6)
atol = 10 ** st.sidebar.slider("log10(atol)", -13, -6, -10)

# ------------------------------------------------------------------ main
st.title("🧪 Simulasi Sistem Kaku: Kinetika Enzim Cepat-Lambat")
st.write("Aplikasi ini membuktikan bahwa metode eksplisit (Euler/RK4/RK45) gagal atau sangat boros pada "
         "persamaan diferensial kaku, sedangkan solver implisit (Radau, BDF, LSODA) menyelesaikannya secara efisien.")

tab0, tab1, tab2, tab3, tab4 = st.tabs(
    ["📘 Teori & Model", "📈 Solusi & Kekakuan", "💥 Euler / RK4 Gagal", "⚔️ Perbandingan Solver", "📋 Tabel & Unduh"])

# ---- tab 0
with tab0:
    st.subheader("Model reaksi")
    st.latex(r"E+S \underset{k_{-1}}{\overset{k_1}{\rightleftharpoons}} ES \xrightarrow{k_{cat}} E+P")
    st.latex(r"\dot E=-k_1ES+(k_{-1}+k_{cat})C,\quad \dot S=-k_1ES+k_{-1}C")
    st.latex(r"\dot C=k_1ES-(k_{-1}+k_{cat})C,\quad \dot P=k_{cat}C")
    st.markdown("""
- **Pengikatan** enzim-substrat sangat cepat (orde milidetik), **katalisis** lambat (orde menit): perbedaan skala waktu inilah penyebab kekakuan.
- Kekakuan diukur dari nilai eigen Jacobian: rasio |λ| terbesar terhadap |λ| terkecil yang bukan nol.
- **Metode eksplisit** stabil hanya bila `h < 2/|λ|` (Euler) atau `h < 2,78/|λ|` (RK4) sehingga `h` dipaksa mengikuti proses tercepat.
- **Metode implisit** (Backward Euler, BDF, Radau) A-stable: `h` dipilih berdasarkan ketelitian saja. Biayanya per langkah lebih besar karena harus menyelesaikan
  `(I − hJ)Δ = −G` dengan Jacobian `J` dan dekomposisi LU.
- Kekekalan massa dipakai untuk uji galat: `E + ES = E₀` dan `S + ES + P = S₀`.
""")

# ---- tab 1
ref = reference(args, y0, T)
with tab1:
    st.subheader("Solusi referensi (Radau, toleransi ketat)")
    tt = np.logspace(-6, np.log10(T), 500)
    Y = ref.sol(tt)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for i, n in enumerate(NAMES):
        ax[0].semilogx(tt, Y[i], label=n)
    ax[0].set(xlabel="t (s, log)", ylabel="konsentrasi (µM)", title="Konsentrasi terhadap waktu")
    ax[0].legend()
    lm = [np.abs(np.linalg.eigvals(jacobian(t, Y[:, k], *args)).real).max() for k, t in enumerate(tt)]
    ax[1].loglog(tt, lm, "k")
    ax[1].set(xlabel="t (s)", ylabel="|λ| maks (1/s)", title="Laju proses tercepat")
    plt.tight_layout()
    st.pyplot(fig)

    df_eig = eig_table(args, y0, T)
    lam_fast = float(df_eig["|λ| cepat"].max())
    c1, c2, c3 = st.columns(3)
    c1.metric("|λ| tercepat", f"{lam_fast:,.0f} /s")
    c2.metric("Batas Euler  h <", f"{2 / lam_fast:.2e} s")
    c3.metric("Batas RK4  h <", f"{2.78 / lam_fast:.2e} s")
    st.caption("Nilai eigen Jacobian sepanjang simulasi")
    st.dataframe(df_eig.style.format({"t (s)": "{:.3g}", "|λ| cepat": "{:.4g}", "|λ| lambat": "{:.3e}", "rasio": "{:.3e}"}),
                 width="stretch", hide_index=True)
    st.info("Rasio dihitung dari |λ| tidak nol terkecil; nilai ≈ 0 dari hukum kekekalan massa diabaikan "
            "(ambang 10⁻⁹·|λ|maks). Gunakan |λ| tercepat sebagai angka utama.")

# ---- tab 2
with tab2:
    st.subheader("Eksperimen kegagalan metode eksplisit")
    c1, c2, c3 = st.columns(3)
    method_e = c1.selectbox("Metode", ["Euler eksplisit", "RK4 manual"])
    h = 10 ** c2.slider("log10(h)", -5.0, -1.0, -2.0, step=0.5)
    T_exp = c3.slider("Durasi T (s)", 0.1, 5.0, 2.0, step=0.1)
    step = euler_step if method_e.startswith("Euler") else rk4_step
    n_steps = int(round(T_exp / h))
    st.write(f"h = **{h:.0e}** s, jumlah langkah = **{n_steps:,}**")
    if n_steps > 2_000_000:
        st.warning("Terlalu banyak langkah untuk aplikasi web. Perbesar h atau perkecil T.")
    else:
        t, y, fail = explicit_solver(step, y0, T_exp, h, args)
        stable_lim = (2 if method_e.startswith("Euler") else 2.78) / lam_fast
        if fail:
            st.error(f"❌ MELEDAK pada langkah {fail} (t = {t[-1]:.4f} s). Nilai terakhir: "
                     f"{np.array2string(y[-1], precision=2)}")
        else:
            st.success("✅ Tidak meledak. y(T) = " + np.array2string(y[-1], precision=4))
        st.write(f"Batas stabilitas teoretis: h < **{stable_lim:.2e}** s → h Anda "
                 f"{'melampaui' if h > stable_lim else 'di bawah'} batas.")
        fig, axs = plt.subplots(1, 2, figsize=(12, 4))
        yy = np.where(np.isfinite(y), y, np.nan)
        for i, n in enumerate(NAMES):
            axs[0].plot(t, yy[:, i], "o-", ms=3, label=n)
        axs[0].set_yscale("symlog", linthresh=1)
        axs[0].set(xlabel="t (s)", title=f"{method_e}, h={h:.0e}")
        axs[0].legend()
        tr = np.linspace(0, T_exp, 300)
        yr = ref.sol(tr) if T_exp <= T else solve_ivp(system_model, [0, T_exp], y0, args=args, method="Radau",
                                                      dense_output=True, rtol=1e-9, atol=1e-12).sol(tr)
        for i, n in enumerate(NAMES):
            axs[1].plot(tr, yr[i], label=n)
        axs[1].set(xlabel="t (s)", title="Radau (implisit): berhasil")
        axs[1].legend()
        plt.tight_layout()
        st.pyplot(fig)
        if len(t) > 1:
            with st.expander("Lihat 10 langkah pertama"):
                st.dataframe(pd.DataFrame(y[:10], columns=NAMES).assign(t=t[:10])[["t"] + NAMES], hide_index=True)

# ---- tab 3
with tab3:
    st.subheader("RK45 vs Radau vs BDF vs LSODA")
    include_rk45 = st.checkbox("Sertakan RK45 (eksplisit adaptif)", value=False,
                               help="Pada parameter kaku dan T=600, RK45 butuh jutaan evaluasi (±20 detik di laptop, bisa lebih lama di server).")
    if include_rk45:
        st.warning("RK45 pada sistem kaku sengaja lambat: ini bagian dari pembuktian. Mohon tunggu.")
    methods = ["Radau", "BDF", "LSODA"] + (["RK45"] if include_rk45 else [])
    if st.button("▶️ Jalankan perbandingan", type="primary"):
        results = {}
        bar = st.progress(0.0)
        for i, m in enumerate(methods):
            with st.spinner(f"Menjalankan {m}..."):
                results[m] = run_solver(m, args, y0, T, rtol, atol)
            bar.progress((i + 1) / len(methods))
        st.session_state["results"] = results
        st.session_state["results_key"] = (args, y0, T, rtol, atol)
    results = st.session_state.get("results")
    if results and st.session_state.get("results_key") == (args, y0, T, rtol, atol):
        rows = []
        yT = ref.sol(T)
        for m, r in results.items():
            mass = max(np.abs(r["y"][0] + r["y"][2] - E0).max(), np.abs(r["y"][1] + r["y"][2] + r["y"][3] - S0).max())
            rows.append({"Metode": m, "Tipe": "Eksplisit" if m == "RK45" else ("Otomatis" if m == "LSODA" else "Implisit"),
                         "Waktu (s)": r["time"], "Langkah": r["steps"], "nfev": r["nfev"], "njev": r["njev"],
                         "Galat maks y(T)": float(np.abs(r["y"][:, -1] - yT).max()), "Galat massa": float(mass),
                         "Status": "Berhasil" if r["success"] else "Gagal"})
        df = pd.DataFrame(rows)
        st.session_state["df_perf"] = df
        st.dataframe(df.style.format({"Waktu (s)": "{:.4f}", "Galat maks y(T)": "{:.2e}", "Galat massa": "{:.1e}"}),
                     width="stretch", hide_index=True)
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
        for m, r in results.items():
            ax[0].semilogx(np.maximum(r["t"], 1e-6), r["y"][3], color=COLORS[m], label=m, lw=1 if m == "RK45" else 2)
        ax[0].set(xlabel="t (s)", ylabel="P (µM)", title="Produk P: semua metode setuju")
        ax[0].legend()
        for a, col, ttl in [(ax[1], "nfev", "Evaluasi fungsi (log)"), (ax[2], "Waktu (s)", "Waktu komputasi (log)")]:
            b = a.bar(df["Metode"], df[col], color=[COLORS[m] for m in df["Metode"]])
            a.set_yscale("log")
            a.set_title(ttl)
            for rect, v in zip(b, df[col]):
                a.text(rect.get_x() + rect.get_width() / 2, v * 1.15, f"{v:,.4g}", ha="center", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        fig, ax = plt.subplots(figsize=(8, 4))
        for m, r in results.items():
            if len(r["t"]) > 1:
                ax.loglog(r["t"][1:], np.diff(r["t"]), ".", ms=2, color=COLORS[m], label=m)
        ax.set(xlabel="t (s)", ylabel="ukuran langkah h (s)", title="Ukuran langkah adaptif")
        ax.legend(markerscale=5)
        st.pyplot(fig)
        if "RK45" in results:
            base = results["Radau"]["nfev"]
            st.success(f"RK45 memakai **{results['RK45']['nfev'] / base:,.0f}×** lebih banyak evaluasi fungsi daripada Radau.")
    else:
        st.info("Tekan tombol untuk menjalankan solver dengan parameter di sidebar.")

# ---- tab 4
with tab4:
    st.subheader("Data hasil simulasi")
    tgrid = np.concatenate([np.logspace(-6, 0, 100), np.linspace(1, T, 400)[1:]])
    df_sol = pd.DataFrame(ref.sol(tgrid).T, columns=NAMES)
    df_sol.insert(0, "t", tgrid)
    st.dataframe(df_sol.head(50), width="stretch", hide_index=True)
    st.download_button("⬇️ Unduh solusi referensi (CSV)", df_sol.to_csv(index=False).encode(), "solusi_enzim.csv", "text/csv")
    if "df_perf" in st.session_state:
        st.download_button("⬇️ Unduh tabel kinerja (CSV)", st.session_state["df_perf"].to_csv(index=False).encode(),
                           "tabel_kinerja.csv", "text/csv")

st.divider()
st.caption("Praktikum Pemodelan dan Simulasi · Modul 11 Stiff ODE Solvers · Dibuat dengan Streamlit + SciPy")
