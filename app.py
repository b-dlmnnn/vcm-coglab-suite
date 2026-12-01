import time, random, numpy as np, streamlit as st
from PIL import Image
from cog_engine import simulate_ddm, generate_synthetic_face, analyze_deepfake_and_gaze, simulate_eeg_erp, compute_sft_sic

st.set_page_config(page_title="VCM-CogLab Suite | NCKU TEEP", page_icon="🧠", layout="wide")
st.markdown("""<style>[data-testid="stHeader"]{background:transparent !important;} canvas{background-color:#111927 !important; border-radius:12px !important; padding:8px !important;} .stApp{background-color:#0B101B;color:#FFFFFF}label,p,span,[data-testid="stMarkdownContainer"] p{color:#F0F6FC!important}.hero-box{background:linear-gradient(135deg,#111927,#162238);border:1px solid #263859;border-radius:14px;padding:18px 22px;margin-bottom:14px}.kpi-card{background:#111927;border:1px solid #22304A;border-radius:12px;padding:14px;text-align:center}.kpi-lbl{font-size:12px;color:#8B9DC3;text-transform:uppercase}.kpi-val{font-size:24px;font-weight:700;color:#58A6FF;margin:4px 0}.kpi-sub{font-size:11px;color:#7EE787}.speak-card{background:#131F18;border-left:4px solid #3FB950;border-radius:8px;padding:12px 16px;margin-bottom:12px;font-size:14px;color:#D2F4D9}</style>""", unsafe_allow_html=True)
st.markdown("""<div class="hero-box"><div style="font-size:12px;color:#58A6FF;font-weight:600">NATIONAL CHENG KUNG UNIVERSITY (NCKU) • VISUAL COGNITIVE MODELING (VCM) LAB</div><div style="font-size:24px;font-weight:700;color:#F0F6FC;margin:4px 0">🧠 VCM-CogLab Suite: Computational Decision, Deepfake & EEG/ERP Prototype</div><div style="font-size:13px;color:#9FB1D1">Prepared by <b>Bedriye Dilmen</b> for Prof. Cheng-Ta Yang & VCM Lab TEEP Research Internship</div></div>""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["1️⃣ Drift-Diffusion Model (DDM)", "2️⃣ Deepfake & Eye-Tracking", "3️⃣ EEG / ERP (N170 & P300)", "4️⃣ Live RT Experiment"])

with tab1:
    st.markdown('<div class="speak-card">🗣️ <b>Read in Interview:</b> "This is a Drift-Diffusion Model simulator for human decision-making. When drift rate increases, reaction time becomes faster and accuracy improves."</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    dv = c1.slider("Drift Rate (v)", 0.5, 4.0, 2.1, 0.1)
    ba = c2.slider("Decision Boundary (a)", 0.6, 2.2, 1.2, 0.1)
    ns = c3.slider("Diffusion Noise (σ)", 0.3, 1.5, 0.8, 0.1)
    ddm = simulate_ddm(dv, ba, ns)
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Mean Reaction Time</div><div class="kpi-val">{ddm["mean_rt_ms"]} ms</div><div class="kpi-sub">SD: ±{ddm["std_rt_ms"]} ms</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Decision Accuracy</div><div class="kpi-val" style="color:#56D364">{ddm["accuracy_pct"]}%</div><div class="kpi-sub">200 Simulated Trials</div></div>', unsafe_allow_html=True)
    k3.markdown('<div class="kpi-card"><div class="kpi-lbl">SDE Formula</div><div class="kpi-val" style="font-size:18px">dx = v·dt + σ·dW</div><div class="kpi-sub">Wiener Process</div></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Compute Time</div><div class="kpi-val" style="color:#D2A8FF">{ddm["latency_ms"]} ms</div><div class="kpi-sub">Real-time Python</div></div>', unsafe_allow_html=True)
    ml = max(len(p) for p in ddm["sample_paths"])
    pad = np.full((ml, len(ddm["sample_paths"])), np.nan)
    for i, p in enumerate(ddm["sample_paths"]): pad[:len(p), i] = p
    st.line_chart(pad, height=230)
    st.markdown("##### 🔬 Systems Factorial Technology (SFT) — Survivor Interaction Contrast `SIC(t)`")
    s_mode = st.radio("Cognitive Processing Architecture:", ["Parallel / Coactive Processing", "Serial Exhaustive Processing"], horizontal=True)
    sft = compute_sft_sic("Serial" in s_mode)
    s1, s2 = st.columns([1, 2])
    s1.markdown(f"<div class='kpi-card'><div class='kpi-lbl'>SFT Architecture</div><div class='kpi-val' style='font-size:17px;color:#56D364'>{sft['architecture']}</div><div class='kpi-sub'>Mean Interaction Contrast: {sft['mic_ms']} ms</div></div>", unsafe_allow_html=True)
    s2.line_chart(sft["sic"], height=160)
    st.markdown("##### 📊 Data Analyst View: Reaction Time Distribution Histogram (200 Trials)")
    hist_vals, _ = np.histogram(ddm["rts"], bins=16)
    st.bar_chart(hist_vals, height=170)

with tab2:
    st.markdown('<div class="speak-card">🗣️ <b>Read in Interview:</b> "This module checks deepfake artifacts using 2D frequency spectrum and CIELAB color analysis. The heatmap also simulates human eye-tracking fixation points."</div>', unsafe_allow_html=True)
    o1, o2 = st.columns(2)
    mode = o1.radio("Test Stimulus:", ["Synthetic Face (With GAN Artifacts)", "Synthetic Face (Natural)", "Upload Custom Face Photo"])
    if mode == "Upload Custom Face Photo":
        up = o2.file_uploader("Upload JPG/PNG", type=["jpg", "jpeg", "png"])
        rgb = np.array(Image.open(up).convert("RGB").resize((280, 280))) if up is not None else generate_synthetic_face(True)
    else:
        rgb = generate_synthetic_face("Artifacts" in mode)
    res = analyze_deepfake_and_gaze(rgb)
    d1, d2, d3, d4 = st.columns(4)
    d1.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Deepfake Score</div><div class="kpi-val" style="color:#FF7B72">{res["fake_prob"]}%</div><div class="kpi-sub">FFT + CIELAB Seam</div></div>', unsafe_allow_html=True)
    d2.markdown(f'<div class="kpi-card"><div class="kpi-lbl">2D FFT Ratio</div><div class="kpi-val">{res["hf_ratio"]}</div><div class="kpi-sub">Spectral Energy</div></div>', unsafe_allow_html=True)
    d3.markdown(f'<div class="kpi-card"><div class="kpi-lbl">CIELAB a* Drift</div><div class="kpi-val">{res["seam_score"]}</div><div class="kpi-sub">Chromatic Seam</div></div>', unsafe_allow_html=True)
    d4.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Latency</div><div class="kpi-val" style="color:#56D364">{res["latency_ms"]} ms</div><div class="kpi-sub">Sub-10ms Vision</div></div>', unsafe_allow_html=True)
    i1, i2, i3 = st.columns(3)
    i1.image(rgb, caption="1. Input Stimulus", use_container_width=True)
    i2.image(res["fft_rgb"], caption="2. 2D FFT Spectrum", use_container_width=True)
    i3.image(res["gaze_overlay"], caption="3. Eye-Tracking Heatmap", use_container_width=True)
    st.markdown("##### 📊 Data Analyst View: Area-of-Interest (AOI) Fixation Dwell Time (%)")
    aoi_data = {"Eyes (Ocular)": 44.2, "Mouth / Lip Sync": 26.8, "Jawline GAN Seam": 21.5 if "Artifacts" in mode else 6.4, "Background": 7.5 if "Artifacts" in mode else 22.6}
    st.bar_chart(aoi_data, height=170)

with tab3:
    st.markdown('<div class="speak-card">🗣️ <b>Read in Interview:</b> "Here I model N170 and P300 brain waves during visual tasks. My zero-phase filter cleans raw EEG noise and improves signal-to-noise ratio."</div>', unsafe_allow_html=True)
    ec1, ec2 = st.columns(2)
    att = ec1.slider("Cognitive Attention Level", 0.3, 1.2, 0.9, 0.05)
    noi = ec2.slider("Raw EEG Noise (µV)", 0.5, 6.0, 2.8, 0.2)
    erp = simulate_eeg_erp(att, noi)
    e1, e2, e3 = st.columns(3)
    e1.markdown(f'<div class="kpi-card"><div class="kpi-lbl">N170 Peak (Face)</div><div class="kpi-val" style="color:#79C0FF">{erp["n170_uv"]} µV</div><div class="kpi-sub">~170 ms Window</div></div>', unsafe_allow_html=True)
    e2.markdown(f'<div class="kpi-card"><div class="kpi-lbl">P300 Peak (Decision)</div><div class="kpi-val" style="color:#56D364">+{erp["p300_uv"]} µV</div><div class="kpi-sub">~300 ms Window</div></div>', unsafe_allow_html=True)
    e3.markdown(f'<div class="kpi-card"><div class="kpi-lbl">SNR Improvement</div><div class="kpi-val" style="color:#D2A8FF">{erp["snr_db"]} dB</div><div class="kpi-sub">Filtered Telemetry</div></div>', unsafe_allow_html=True)
    st.line_chart(np.column_stack([erp["raw_erp"], erp["filtered_erp"]]), height=210)
    resilience_idx = min(99, max(35, int((att * 65) + (15 / max(0.5, noi)))))
    state_txt = "OPTIMAL FLOW STATE (Green Biofeedback)" if resilience_idx >= 70 else "HIGH COGNITIVE LOAD (Calming Neurofeedback)"
    st.markdown(f'<div class="speak-card" style="margin-top:10px">🧘 <b>Closed-Loop Resilience & Neurofeedback Index:</b> <b>{resilience_idx}/100</b> — <i>{state_txt}</i></div>', unsafe_allow_html=True)
    st.markdown("##### 📊 Data Analyst View: EEG Spectral Band Power Distribution (µV²/Hz)")
    bands = {"Delta (1-4Hz)": round(12.0 * noi, 1), "Theta (4-8Hz)": round(18.5 * att, 1), "Alpha (8-13Hz Focus)": round(34.0 * att, 1), "Beta (13-30Hz Load)": round(15.2 * noi, 1)}
    st.bar_chart(bands, height=170)

with tab4:
    st.markdown('<div class="speak-card">🗣️ <b>Read in Interview:</b> "This is a live reaction-time task similar to PsychoPy. We can click the target button and measure human response speed in milliseconds."</div>', unsafe_allow_html=True)
    if "rt_hist" not in st.session_state: st.session_state.rt_hist = []
    if "t_start" not in st.session_state: st.session_state.t_start = None
    if "t_dir" not in st.session_state: st.session_state.t_dir = "LEFT"
    bc1, bc2 = st.columns(2)
    if bc1.button("▶️ Start New Trial"):
        st.session_state.t_dir = random.choice(["LEFT", "RIGHT"])
        st.session_state.t_start = time.perf_counter()
    if st.session_state.t_start is not None:
        arr = "⬅️ LEFT" if st.session_state.t_dir == "LEFT" else "➡️ RIGHT"
        bc2.markdown(f"<div style='text-align:center;font-size:26px;font-weight:800;color:#56D364;padding:10px;border:2px solid #3FB950;border-radius:10px'>STIMULUS: {arr}</div>", unsafe_allow_html=True)
        r1, r2 = st.columns(2)
        if r1.button("Respond LEFT"):
            st.session_state.rt_hist.append({"Trial": len(st.session_state.rt_hist)+1, "Target": st.session_state.t_dir, "RT (ms)": round((time.perf_counter()-st.session_state.t_start)*1000, 1), "Correct": st.session_state.t_dir=="LEFT"})
            st.session_state.t_start = None; st.rerun()
        if r2.button("Respond RIGHT"):
            st.session_state.rt_hist.append({"Trial": len(st.session_state.rt_hist)+1, "Target": st.session_state.t_dir, "RT (ms)": round((time.perf_counter()-st.session_state.t_start)*1000, 1), "Correct": st.session_state.t_dir=="RIGHT"})
            st.session_state.t_start = None; st.rerun()
    if st.session_state.rt_hist: st.table(st.session_state.rt_hist)
