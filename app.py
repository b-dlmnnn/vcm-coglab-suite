import time
import random
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from cog_engine import (
    simulate_ddm,
    compute_sft_factorial,
    generate_synthetic_face,
    analyze_deepfake_and_sdt,
    simulate_eeg_erp,
)

st.set_page_config(page_title="VCM-CogLab Suite | Cognitive Modeling Prototype", page_icon="🧠", layout="wide")

st.title("🧠 VCM-CogLab Suite (v1.2-interview): Decision, SFT, SDT & EEG Prototype")
st.caption("Author: Bedriye Dilmen • Independent research prototype aligned with Visual Cognition, SFT Capacity, Human-AI & Resilience paradigms (not affiliated with NCKU VCM Lab).")

tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ DDM & SFT (Architecture & Capacity)",
    "2️⃣ Deepfake SDT, Gaze & Human-AI",
    "3️⃣ EEG / ERP & Resilience States",
    "4️⃣ Browser RT Demo Task",
])

with tab1:
    p_col1, p_col2 = st.columns([1.2, 2])
    preset = p_col1.selectbox(
        "🧘 Subject Intervention / Resilience Profile:",
        [
            "Baseline Control",
            "Post-Exercise / High Mindfulness (Enhanced Control)",
            "Acute Stress / Low Psychological Resilience",
        ],
    )
    if "Post-Exercise" in preset:
        def_v, def_a, def_ter = 2.5, 1.4, 210
        p_col2.info("Intervention Note: Aerobic exercise & mindfulness increase information accumulation efficiency (Drift Rate v) and cognitive control.")
    elif "Acute Stress" in preset:
        def_v, def_a, def_ter = 1.3, 1.0, 280
        p_col2.warning("Resilience Note: Acute stress/fatigue lowers Drift Rate (v) and narrows decision boundaries (a), elevating error risk.")
    else:
        def_v, def_a, def_ter = 2.0, 1.3, 240
        p_col2.caption("Standard baseline cognitive parameters (z/a = 0.50 unbiased accumulation).")

    c1, c2, c3, c4, c5 = st.columns(5)
    dv = c1.slider("Drift Rate (v)", 0.2, 4.0, def_v, 0.1)
    ba = c2.slider("Boundary Width (a)", 0.6, 2.4, def_a, 0.1)
    ns = c3.slider("Diffusion Noise (σ)", 0.4, 1.5, 0.9, 0.1)
    ter = c4.slider("Non-Decision Ter (ms)", 150, 400, def_ter, 10)
    bz = c5.slider("Starting Point (z/a)", 0.2, 0.8, 0.5, 0.05)
    ddm = simulate_ddm(dv, ba, ns, ter_ms=float(ter), bias_z=bz)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Simulated Mean RT", f"{ddm['mean_rt_ms']} ms", f"SD: ±{ddm['std_rt_ms']} ms")
    k2.metric("Closed-Form Analytical RT", f"{ddm['analytic_rt_ms']} ms", "Theoretical z=0.5")
    k3.metric("Simulated Accuracy", f"{ddm['accuracy_pct']}%", f"Analytical: {ddm['analytic_acc_pct']}%")
    k4.metric("Decision Thresholds", f"±{ddm['half_a']}", "dx = v·dt + σ·dW")

    cp1, cp2 = st.columns([1.4, 1])
    with cp1:
        st.subheader("📈 Evidence Accumulation Trajectories (dt = 2 ms)")
        ml = max(len(p) for p in ddm["sample_paths"])
        pad = np.full((ml, len(ddm["sample_paths"])), np.nan)
        for i, p in enumerate(ddm["sample_paths"]):
            pad[:len(p), i] = p
        df_p = pd.DataFrame(pad, index=np.arange(ml) * 2.0)
        df_p.index.name = "Time (ms)"
        st.line_chart(df_p, height=190)
    with cp2:
        st.subheader("⚖️ Speed–Accuracy Trade-Off Curve")
        df_s = pd.DataFrame({"Mean RT (ms)": ddm["sat_rts"], "Accuracy (%)": ddm["sat_accs"]}, index=ddm["sat_boundaries"])
        df_s.index.name = "Boundary Width (a)"
        st.line_chart(df_s, height=190)

    st.divider()
    st.subheader("🔬 Systems Factorial Technology (SFT): Architecture & Workload Capacity C(t)")
    arch = st.radio(
        "Factorial Architecture (HH, HL, LH, LL):",
        [
            "Coactive (Holistic Face / Multimodal Fusion)",
            "Parallel-OR (Self-Terminating)",
            "Parallel-AND (Exhaustive)",
            "Serial-OR (Analytic / Sequential)",
            "Serial-AND (Exhaustive)",
        ],
        horizontal=True,
    )
    sft = compute_sft_factorial(arch)
    sc1, sc2 = st.columns(2)
    with sc1:
        df_sic = pd.DataFrame({"SIC(t) Contrast": sft["sic"]}, index=np.round(sft["t_grid"], 0))
        df_sic.index.name = f"Time (ms) | MIC = {sft['mic_ms']} ms"
        st.line_chart(df_sic, height=185)
    with sc2:
        df_ct = pd.DataFrame({"Capacity C(t)": sft["c_t"], "Unlimited Ref (1.0)": np.ones_like(sft["c_t"])}, index=np.round(sft["t_grid"], 0))
        df_ct.index.name = f"Time (ms) | {sft['cap_label']}"
        st.line_chart(df_ct, height=185)

with tab2:
    o1, o2, o3 = st.columns([1.2, 1.1, 1.2])
    mode = o1.radio("Visual Stimulus:", ["Synthetic Face (With GAN Artifacts)", "Synthetic Face (Natural)", "Upload Custom Face Photo"])
    ai_mode = o2.selectbox("🤖 Human-AI Aid Accuracy (Yang et al., 2026):", ["Off (Unaided)", "90% High-Accuracy AI", "60% Low-Accuracy AI"])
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
            r_anim = analyze_deepfake_and_sdt(rgb, criterion_shift=crit, max_step=s_idx, ai_mode=ai_mode)
            ph.image(r_anim["gaze_overlay"], caption=f"Simulated Eye-Tracking Scanpath — Step {s_idx}/5 ({s_idx*200} ms)", width=320)
            time.sleep(0.8)
        ph.empty()

    res = analyze_deepfake_and_sdt(rgb, criterion_shift=crit, max_step=gaze_step, ai_mode=ai_mode)
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Sensitivity d'", f"{res['d_prime']}", ai_mode)
    d2.metric("Response Bias c", f"{res['c_bias']}", "-0.5·[z(H)+z(FA)]")
    d3.metric("Hit / False Alarm", f"{res['hit_pct']}% / {res['fa_pct']}%", f"FFT Ratio: {res['hf_ratio']}")
    d4.metric("CIELAB a* Seam Drift", f"{res['seam_score']}", "Chromatic Index")

    i1, i2, i3 = st.columns(3)
    i1.image(rgb, caption="1. Input Visual Stimulus", use_container_width=True)
    i2.image(res["fft_rgb"], caption="2. 2D FFT Log-Magnitude Spectrum", use_container_width=True)
    i3.image(res["gaze_overlay"], caption="3. Simulated Foveal Saliency & Scanpath", use_container_width=True)

    st.subheader("📊 Area-of-Interest (AOI) Fixation Dwell Time Distribution (%)")
    aoi_df = pd.DataFrame({"Dwell Time (%)": [44.2, 26.8, 21.5 if "Artifacts" in mode else 6.4, 7.5 if "Artifacts" in mode else 22.6]}, index=["Eyes (Ocular)", "Mouth / Lip Sync", "Jawline Blending Seam", "Background"])
    st.bar_chart(aoi_df, height=150)

with tab3:
    st.info("Simulated ERP Telemetry: Models N170 (holistic face encoding ~170 ms) and P300 (attentional resource allocation & resilience modulation ~300 ms) across averaged epochs.")
    e1, e2, e3 = st.columns(3)
    n_ep = e1.slider("Averaged Epochs (Trials)", 10, 120, 40, 5)
    noise_uv = e2.slider("Background EEG Noise (µV)", 2.0, 15.0, 8.0, 0.5)
    erp_state = e3.selectbox("Modulation Condition:", ["Baseline", "Post-Exercise / Mindfulness (+P300)", "Cognitive Fatigue (-P300)"])
    p300_g = 1.35 if "Post-Exercise" in erp_state else (0.65 if "Fatigue" in erp_state else 1.0)
    erp = simulate_eeg_erp(n_epochs=n_ep, noise_uv=noise_uv, p300_gain=p300_g)

    ek1, ek2, ek3 = st.columns(3)
    ek1.metric("N170 Peak (Face Encoding)", f"{erp['n170_uv']} µV", "130–200 ms Occipitotemporal")
    ek2.metric("P300 Peak (Attention / Resilience)", f"{erp['p300_uv']} µV", "260–360 ms Parietal Pz")
    ek3.metric("Epoch Averaging SNR Gain", f"+{erp['snr_gain_db']} dB", "Noise reduction ~ 1/√N")

    st.subheader("🧠 Grand-Average ERP Waveform: Raw Single Trial vs. Multi-Epoch Filtered Signal")
    df_erp = pd.DataFrame({"Single Raw Trial (µV)": erp["single_trial"], "Averaged & Filtered ERP (µV)": erp["filtered_erp"]}, index=np.round(erp["t_ms"], 1))
    df_erp.index.name = "Latency (ms)"
    st.line_chart(df_erp, height=240)

with tab4:
    st.info("Interactive Psychophysics RT Task: Measures sub-second choice reaction times directly in the browser using high-resolution monotonic timers.")
    if "t_start" not in st.session_state: st.session_state.t_start = None
    if "t_dir" not in st.session_state: st.session_state.t_dir = "LEFT"
    if "rt_hist" not in st.session_state: st.session_state.rt_hist = []

    bc1, bc2 = st.columns([1, 2])
    if bc1.button("🎯 Present Visual Stimulus"):
        st.session_state.t_dir = random.choice(["LEFT", "RIGHT"])
        st.session_state.t_start = time.perf_counter()

    if st.session_state.t_start is not None:
        arr = "⬅️ LEFT" if st.session_state.t_dir == "LEFT" else "➡️ RIGHT"
        bc2.success(f"TARGET DIRECTION: {arr}")
        r1, r2 = st.columns(2)
        if r1.button("Key: LEFT"):
            rt_ms = round((time.perf_counter() - st.session_state.t_start) * 1000.0, 1)
            st.session_state.rt_hist.append({"Trial": len(st.session_state.rt_hist)+1, "Target": st.session_state.t_dir, "Response": "LEFT", "Correct": st.session_state.t_dir == "LEFT", "RT (ms)": rt_ms})
            st.session_state.t_start = None; st.rerun()
        if r2.button("Key: RIGHT"):
            rt_ms = round((time.perf_counter() - st.session_state.t_start) * 1000.0, 1)
            st.session_state.rt_hist.append({"Trial": len(st.session_state.rt_hist)+1, "Target": st.session_state.t_dir, "Response": "RIGHT", "Correct": st.session_state.t_dir == "RIGHT", "RT (ms)": rt_ms})
            st.session_state.t_start = None; st.rerun()

    if st.session_state.rt_hist:
        df_rt = pd.DataFrame(st.session_state.rt_hist)
        m1, m2, m3 = st.columns(3)
        m1.metric("Completed Trials", len(df_rt))
        m2.metric("Mean RT", f"{df_rt['RT (ms)'].mean():.1f} ms")
        m3.metric("Accuracy", f"{df_rt['Correct'].mean()*100:.1f}%")
        st.dataframe(df_rt, use_container_width=True)

st.sidebar.divider()
st.sidebar.subheader("📂 Lab Data Upload")
uploaded_file = st.sidebar.file_uploader("Upload real RT or EEG data (.csv)", type=["csv"], help="Upload your experimental CSV file to inspect and clean.")
if uploaded_file is not None:
    df_real = pd.read_csv(uploaded_file)
    st.success(f"Loaded {len(df_real)} rows of lab data!")
    st.dataframe(df_real.head(10))
