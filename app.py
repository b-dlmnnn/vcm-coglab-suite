import time, random, numpy as np, pandas as pd, streamlit as st
from PIL import Image
from cog_engine import simulate_ddm, compute_sft_factorial, generate_synthetic_face, analyze_deepfake_and_sdt, simulate_eeg_erp

st.set_page_config(page_title="VCM-CogLab Suite | Cognitive Modeling Prototype", page_icon="🧠", layout="wide")
st.markdown("""<style>[data-testid="stHeader"]{background:transparent!important}.stApp{background-color:#0B101B;color:#FFFFFF}label,p,span,[data-testid="stMarkdownContainer"] p,[data-testid="stWidgetLabel"] p{color:#F8FAFC!important}.hero-box{background:linear-gradient(135deg,#111927,#162238);border:1px solid #263859;border-radius:14px;padding:16px 22px;margin-bottom:14px}.kpi-card{background:#111927;border:1px solid #22304A;border-radius:12px;padding:12px;text-align:center}.kpi-lbl{font-size:11px;color:#8B9DC3!important;text-transform:uppercase}.kpi-val{font-size:22px;font-weight:700;color:#58A6FF!important;margin:4px 0}.kpi-sub{font-size:11px;color:#7EE787!important}.disclaimer{background:#161B26;border:1px solid #30363D;border-radius:8px;padding:8px 14px;font-size:12px;color:#9FB1D1!important;margin-bottom:12px}</style>""", unsafe_allow_html=True)
st.markdown("""<div class="hero-box"><div style="font-size:11px;color:#58A6FF!important;font-weight:600">COMPUTATIONAL COGNITIVE MODELING • SIGNAL DETECTION • ERP TELEMETRY</div><div style="font-size:23px;font-weight:700;color:#F0F6FC!important;margin:4px 0">🧠 VCM-CogLab Suite (v1.0-interview): Decision, SFT, SDT & EEG Prototype</div><div style="font-size:12px;color:#9FB1D1!important">Author: <b>Bedriye Dilmen</b> • <i>Independent research prototype using simulated cognitive & physiological data (not affiliated with NCKU VCM Lab).</i></div></div>""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["1️⃣ DDM & SFT Decision Modeling", "2️⃣ Deepfake Signal Detection (SDT) & Gaze", "3️⃣ EEG / ERP Epoch Averaging", "4️⃣ Browser RT Demo Task"])

with tab1:
    c1, c2, c3, c4, c5 = st.columns(5)
    dv = c1.slider("Drift Rate (v)", 0.2, 4.0, 2.0, 0.1)
    ba = c2.slider("Boundary Width (a)", 0.6, 2.4, 1.3, 0.1)
    ns = c3.slider("Diffusion Noise (σ)", 0.4, 1.5, 0.9, 0.1)
    ter = c4.slider("Non-Decision Ter (ms)", 150, 400, 240, 10)
    bz = c5.slider("Starting Point (z/a)", 0.2, 0.8, 0.5, 0.05)
    ddm = simulate_ddm(dv, ba, ns, ter_ms=float(ter), bias_z=bz)
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Simulated Mean RT</div><div class="kpi-val">{ddm["mean_rt_ms"]} ms</div><div class="kpi-sub">SD: ±{ddm["std_rt_ms"]} ms (N=400)</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Closed-Form Analytical RT</div><div class="kpi-val" style="color:#D2A8FF!important">{ddm["analytic_rt_ms"]} ms</div><div class="kpi-sub">Theoretical Baseline (z=0.5)</div></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Simulated Accuracy</div><div class="kpi-val" style="color:#56D364!important">{ddm["accuracy_pct"]}%</div><div class="kpi-sub">Analytical: {ddm["analytic_acc_pct"]}%</div></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Decision Thresholds</div><div class="kpi-val" style="font-size:18px">±{ddm["half_a"]}</div><div class="kpi-sub">dx = v·dt + σ·dW</div></div>', unsafe_allow_html=True)
    cp1, cp2 = st.columns([1.4, 1])
    with cp1:
        st.markdown("##### 📈 Evidence Accumulation Trajectories (dt = 2 ms)")
        ml = max(len(p) for p in ddm["sample_paths"])
        pad = np.full((ml, len(ddm["sample_paths"])), np.nan)
        for i, p in enumerate(ddm["sample_paths"]): pad[:len(p), i] = p
        df_p = pd.DataFrame(pad, index=np.arange(ml) * 2.0); df_p.index.name = "Time (ms)"
        st.line_chart(df_p, height=200)
    with cp2:
        st.markdown("##### ⚖️ Speed–Accuracy Trade-Off Curve (Across Boundary a)")
        df_s = pd.DataFrame({"Mean RT (ms)": ddm["sat_rts"], "Accuracy (%)": ddm["sat_accs"]}, index=ddm["sat_boundaries"]); df_s.index.name = "Boundary Width (a)"
        st.line_chart(df_s, height=200)
    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown("##### 📊 Right-Skewed RT Distribution: Correct vs. Error")
        bins = np.linspace(ter, max(900, float(np.max(ddm["rts_correct"]))), 15)
        hc, _ = np.histogram(ddm["rts_correct"], bins=bins)
        he, _ = np.histogram(ddm["rts_error"], bins=bins) if len(ddm["rts_error"]) > 0 else (np.zeros_like(hc), None)
        df_h = pd.DataFrame({"Correct Trials": hc, "Error Trials": he}, index=np.round(bins[:-1], 0)); df_h.index.name = "RT Bin (ms)"
        st.bar_chart(df_h, height=180)
    with ch2:
        st.markdown("##### 🔬 Systems Factorial Technology (SFT) — `SIC(t)` Contrast")
        arch = st.radio("Factorial Architecture (HH, HL, LH, LL):", ["Parallel-OR (Self-Terminating)", "Parallel-AND (Exhaustive)", "Serial-AND (Exhaustive)"], horizontal=True)
        sft = compute_sft_factorial(arch)
        df_sic = pd.DataFrame({"SIC(t)": sft["sic"]}, index=np.round(sft["t_grid"], 0)); df_sic.index.name = f"Time (ms) | MIC = {sft['mic_ms']} ms"
        st.line_chart(df_sic, height=145)

with tab2:
    o1, o2, o3 = st.columns([1.2, 1.2, 1])
    mode = o1.radio("Visual Stimulus:", ["Synthetic Face (With GAN Artifacts)", "Synthetic Face (Natural)", "Upload Custom Face Photo"])
    crit = o3.slider("Decision Criterion (c — Conservative Shift)", -1.0, 1.0, 0.0, 0.1)
    if mode == "Upload Custom Face Photo":
        up = o2.file_uploader("Upload JPG/PNG", type=["jpg", "jpeg", "png"])
        rgb = np.array(Image.open(up).convert("RGB").resize((280, 280))) if up is not None else generate_synthetic_face(True)
    else:
        rgb = generate_synthetic_face("Artifacts" in mode)
    g_col1, g_col2 = st.columns([1, 2])
    play_gaze = g_col1.button("▶️ Play Gaze Scanpath (0–1000 ms)")
    gaze_step = g_col2.slider("Fixation Timeline Step (1 = 200ms ... 5 = 1000ms)", 1, 5, 5, 1)
    if play_gaze:
        ph = st.empty()
        for s_idx in range(1, 6):
            r_anim = analyze_deepfake_and_sdt(rgb, criterion_shift=crit, max_step=s_idx)
            ph.image(r_anim["gaze_overlay"], caption=f"Simulated Eye-Tracking Scanpath — Step {s_idx}/5 ({s_idx*200} ms)", width=320)
            time.sleep(1.1)
        ph.empty()
    res = analyze_deepfake_and_sdt(rgb, criterion_shift=crit, max_step=gaze_step)
    d1, d2, d3, d4 = st.columns(4)
    d1.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Sensitivity d\' = z(H)-z(FA)</div><div class="kpi-val" style="color:#56D364!important">{res["d_prime"]}</div><div class="kpi-sub">Signal Detection Sensitivity</div></div>', unsafe_allow_html=True)
    d2.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Response Bias c</div><div class="kpi-val" style="color:#D2A8FF!important">{res["c_bias"]}</div><div class="kpi-sub">-0.5·[z(H) + z(FA)]</div></div>', unsafe_allow_html=True)
    d3.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Hit (H) / False Alarm (FA)</div><div class="kpi-val" style="font-size:19px">{res["hit_pct"]}% / {res["fa_pct"]}%</div><div class="kpi-sub">2D FFT Ratio: {res["hf_ratio"]}</div></div>', unsafe_allow_html=True)
    d4.markdown(f'<div class="kpi-card"><div class="kpi-lbl">CIELAB a* Seam Drift</div><div class="kpi-val">{res["seam_score"]}</div><div class="kpi-sub">Chromatic Boundary Index</div></div>', unsafe_allow_html=True)
    i1, i2, i3 = st.columns(3)
    i1.image(rgb, caption="1. Input Visual Stimulus", use_container_width=True)
    i2.image(res["fft_rgb"], caption="2. 2D FFT Log-Magnitude Spectrum", use_container_width=True)
    i3.image(res["gaze_overlay"], caption="3. Simulated Foveal Saliency & Scanpath", use_container_width=True)
    st.markdown("##### 📊 Area-of-Interest (AOI) Fixation Dwell Time Distribution (%)")
    aoi_df = pd.DataFrame({"Dwell Time (%)": [44.2, 26.8, 21.5 if "Artifacts" in mode else 6.4, 7.5 if "Artifacts" in mode else 22.6]}, index=["Eyes (Ocular)", "Mouth / Lip Sync", "Jawline Blending Seam", "Background"])
    st.bar_chart(aoi_df, height=160)

with tab3:
    st.markdown('<div class="disclaimer">ℹ️ <b>Simulated ERP Telemetry:</b> Demonstrates baseline correction (-100 to 0 ms), epoch averaging across <i>N</i> trials (√N noise reduction), and zero-phase smoothing around N170 (130–200 ms) and P300 (260–360 ms) windows.</div>', unsafe_allow_html=True)
    ec1, ec2 = st.columns(2)
    n_ep = ec1.slider("Averaged Epoch Count (N Trials)", 1, 100, 40, 1)
    noi = ec2.slider("Single-Trial Background Noise (µV)", 2.0, 15.0, 8.5, 0.5)
    erp = simulate_eeg_erp(n_epochs=n_ep, noise_uv=noi)
    e1, e2, e3 = st.columns(3)
    e1.markdown(f'<div class="kpi-card"><div class="kpi-lbl">N170 Peak (130–200 ms)</div><div class="kpi-val" style="color:#79C0FF!important">{erp["n170_uv"]} µV</div><div class="kpi-sub">Face-Sensitive Negative Deflection</div></div>', unsafe_allow_html=True)
    e2.markdown(f'<div class="kpi-card"><div class="kpi-lbl">P300 Peak (260–360 ms)</div><div class="kpi-val" style="color:#56D364!important">+{erp["p300_uv"]} µV</div><div class="kpi-sub">Cognitive Evaluation Positive Peak</div></div>', unsafe_allow_html=True)
    e3.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Epoch-Averaging SNR Gain</div><div class="kpi-val" style="color:#D2A8FF!important">+{erp["snr_gain_db"]} dB</div><div class="kpi-sub">vs. Single-Trial Raw Epoch</div></div>', unsafe_allow_html=True)
    df_erp = pd.DataFrame({"Single-Trial Noisy Epoch (µV)": erp["single_trial"], f"Baseline-Corrected N={n_ep} Filtered ERP (µV)": erp["filtered_erp"]}, index=np.round(erp["t_ms"], 1))
    df_erp.index.name = "Latency Relative to Stimulus Onset (ms)"
    st.line_chart(df_erp, height=220)

with tab4:
    st.markdown('<div class="disclaimer">⚠️ <b>Timing Methodology Note:</b> This browser widget is an interactive conceptual demonstration only (subject to web UI/network round-trip latency). For lab-grade sub-millisecond visual presentation and response timing, local <b>PsychoPy</b> scripts are used.</div>', unsafe_allow_html=True)
    if "rt_hist" not in st.session_state: st.session_state.rt_hist = []
    if "t_start" not in st.session_state: st.session_state.t_start = None
    if "t_dir" not in st.session_state: st.session_state.t_dir = "LEFT"
    bc1, bc2 = st.columns(2)
    if bc1.button("▶️ Present Visual Stimulus"):
        st.session_state.t_dir = random.choice(["LEFT", "RIGHT"])
        st.session_state.t_start = time.perf_counter()
    if st.session_state.t_start is not None:
        arr = "⬅️ LEFT" if st.session_state.t_dir == "LEFT" else "➡️ RIGHT"
        bc2.markdown(f"<div style='text-align:center;font-size:24px;font-weight:800;color:#56D364;padding:10px;border:2px solid #3FB950;border-radius:10px'>TARGET: {arr}</div>", unsafe_allow_html=True)
        r1, r2 = st.columns(2)
        if r1.button("Key: LEFT"):
            st.session_state.rt_hist.append({"Trial": len(st.session_state.rt_hist)+1, "Target": st.session_state.t_dir, "Browser RT (ms)": round((time.perf_counter()-st.session_state.t_start)*1000, 1), "Correct": st.session_state.t_dir=="LEFT"})
            st.session_state.t_start = None; st.rerun()
        if r2.button("Key: RIGHT"):
            st.session_state.rt_hist.append({"Trial": len(st.session_state.rt_hist)+1, "Target": st.session_state.t_dir, "Browser RT (ms)": round((time.perf_counter()-st.session_state.t_start)*1000, 1), "Correct": st.session_state.t_dir=="RIGHT"})
            st.session_state.t_start = None; st.rerun()
    if st.session_state.rt_hist: st.table(st.session_state.rt_hist)
st.sidebar.markdown("---")
st.sidebar.subheader("📂 Lab Data Upload")
uploaded_file = st.sidebar.file_uploader(
    "Upload real RT or EEG data (.csv)",
    type=["csv"],
    help="Upload your experimental CSV file to inspect and clean."
)
if uploaded_file is not None:
    import pandas as pd
    df_real = pd.read_csv(uploaded_file)
    st.success(f"Loaded {len(df_real)} rows of lab data!")
    st.dataframe(df_real.head(10))
