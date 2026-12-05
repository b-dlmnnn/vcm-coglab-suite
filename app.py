import time, random, numpy as np, pandas as pd, streamlit as st
from PIL import Image
from cog_engine import simulate_ddm, compute_sft_factorial, generate_synthetic_face, analyze_deepfake_and_sdt, simulate_eeg_erp

st.set_page_config(page_title="VCM-CogLab Suite | Cognitive Modeling Prototype", page_icon="🧠", layout="wide")
st.markdown("""<style>[data-testid="stHeader"]{background:transparent!important}.stApp{background-color:#0B101B;color:#FFFFFF}label,p,span,[data-testid="stMarkdownContainer"] p,[data-testid="stWidgetLabel"] p{color:#F8FAFC!important}.hero-box{background:linear-gradient(135deg,#111927,#162238);border:1px solid #263859;border-radius:14px;padding:16px 22px;margin-bottom:14px}.kpi-card{background:#111927;border:1px solid #22304A;border-radius:12px;padding:12px;text-align:center}.kpi-lbl{font-size:11px;color:#8B9DC3!important;text-transform:uppercase}.kpi-val{font-size:22px;font-weight:700;color:#58A6FF!important;margin:4px 0}.kpi-sub{font-size:11px;color:#7EE787!important}.disclaimer{background:#161B26;border:1px solid #30363D;border-radius:8px;padding:8px 14px;font-size:12px;color:#9FB1D1!important;margin-bottom:12px}</style>""", unsafe_allow_html=True)
st.markdown("""<div class="hero-box"><div style="font-size:11px;color:#58A6FF!important;font-weight:600">COMPUTATIONAL COGNITIVE MODELING • SIGNAL DETECTION • ERP TELEMETRY</div><div style="font-size:23px;font-weight:700;color:#F0F6FC!important;margin:4px 0">🧠 VCM-CogLab Suite (v1.1-interview): Decision, SFT, SDT & EEG Prototype</div><div style="font-size:12px;color:#9FB1D1!important">Author: <b>Bedriye Dilmen</b> • <i>Independent research prototype aligned with Visual Cognition, SFT Capacity, Human-AI & Resilience paradigms (not affiliated with NCKU VCM Lab).</i></div></div>""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["1️⃣ DDM & SFT (Architecture & Capacity)", "2️⃣ Deepfake SDT, Gaze & Human-AI", "3️⃣ EEG / ERP & Resilience States", "4️⃣ Browser RT Demo Task"])

with tab1:
    p_col1, p_col2 = st.columns([1.2, 2])
    preset = p_col1.selectbox(
        "🧘 Subject Intervention / Resilience Profile:",
        ["Baseline Control", "Post-Exercise / High Mindfulness (Enhanced Control)", "Acute Stress / Low Psychological Resilience"]
    )
    if "Post-Exercise" in preset:
        def_v, def_a, def_ter = 2.5, 1.4, 210
        p_col2.info("**Intervention Note:** Aerobic exercise & mindfulness increase information accumulation efficiency (*Drift Rate v*) and cognitive control.")
    elif "Acute Stress" in preset:
        def_v, def_a, def_ter = 1.3, 1.0, 280
        p_col2.warning("**Resilience Note:** Acute stress/fatigue lowers *Drift Rate (v)* and narrows decision boundaries (*a*), elevating error risk.")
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
        st.line_chart(df_p, height=190)
    with cp2:
        st.markdown("##### ⚖️ Speed–Accuracy Trade-Off Curve (Across Boundary a)")
        df_s = pd.DataFrame({"Mean RT (ms)": ddm["sat_rts"], "Accuracy (%)": ddm["sat_accs"]}, index=ddm["sat_boundaries"]); df_s.index.name = "Boundary Width (a)"
        st.line_chart(df_s, height=190)

    st.markdown("---")
    st.markdown("##### 🔬 Systems Factorial Technology (SFT): Holistic Face/Multimodal Architecture & Capacity `C(t)`")
    arch = st.radio(
        "Factorial Architecture (HH, HL, LH, LL):",
        ["Coactive (Holistic Face / Multimodal Fusion)", "Parallel-OR (Self-Terminating)", "Parallel-AND (Exhaustive)", "Serial-OR (Analytic / Sequential)", "Serial-AND (Exhaustive)"],
        horizontal=True
    )
    sft = compute_sft_factorial(arch)
    sc1, sc2 = st.columns(2)
    with sc1:
        df_sic = pd.DataFrame({"SIC(t) Contrast": sft["sic"]}, index=np.round(sft["t_grid"], 0))
        df_sic.index.name = f"Time (ms) | MIC = {sft['mic_ms']} ms"
        st.line_chart(df_sic, height=175)
    with sc2:
        df_ct = pd.DataFrame({"Capacity C(t)": sft["c_t"], "Unlimited Ref (1.0)": np.ones_like(sft["c_t"])}, index=np.round(sft["t_grid"], 0))
        df_ct.index.name = f"Time (ms) | {sft['cap_label']}"
        st.line_chart(df_ct, height=175)

with tab2:
    o1, o2, o3 = st.columns([1.2, 1.1, 1.2])
    mode = o1.radio("Visual Stimulus:", ["Synthetic Face (With GAN Artifacts)", "Synthetic Face (Natural)", "Upload Custom Face Photo"])
    ai_aid = o2.toggle("🤖 Human-AI Decision Aid (Automation Support)", value=False)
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
            r_anim = analyze_deepfake_and_sdt(rgb, criterion_shift=crit, max_step=s_idx, ai_aid=ai_aid)
            ph.image(r_anim["gaze_overlay"], caption=f"Simulated Eye-Tracking Scanpath — Step {s_idx}/5 ({s_idx*200} ms)", width=320)
            time.sleep(0.9)
        ph.empty()

    res = analyze_deepfake_and_sdt(rgb, criterion_shift=crit, max_step=gaze_step, ai_aid=ai_aid)
    d1, d2, d3, d4 = st.columns(4)
    d1.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Sensitivity d\' = z(H)-z(FA)</div><div class="kpi-val" style="color:#56D364!important">{res["d_prime"]}</div><div class="kpi-sub">{"AI-Assisted Sensitivity" if ai_aid else "Unaided Human SDT"}</div></div>', unsafe_allow_html=True)
    d2.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Response Bias c</div><div class="kpi-val" style="color:#D2A8FF!important">{res["c_bias"]}</div><div class="kpi-sub">-0.5·[z(H) + z(FA)]</div></div>', unsafe_allow_html=True)
    d3.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Hit (H) / False Alarm (FA)</div><div class="kpi-val" style="font-size:19px">{res["hit_pct"]}% / {res["fa_pct"]}%</div><div class="kpi-sub">2D FFT Ratio: {res["hf_ratio"]}</div></div>', unsafe_allow_html=True)
    d4.markdown(f'<div class="kpi-card"><div class="kpi-lbl">CIELAB a* Seam Drift</div><div class="kpi-val">{res["seam_score"]}</div><div class="kpi-sub">Chromatic Boundary Index</div></div>', unsafe_allow_html=True)

    i1, i2, i3 = st.columns(3)
    i1.image(rgb, caption="1. Input Visual Stimulus", use_container_width=True)
    i2.image(res["fft_rgb"], caption="2. 2D FFT Log-Magnitude Spectrum", use_container_width=True)
    i3.image(res["gaze_overlay"], caption="3. Simulated Foveal Saliency & Scanpath", use_container_width=True)

    st.markdown("##### 📊 Area-of-Interest (AOI) Fixation Dwell Time Distribution (%)")
    aoi_df = pd.DataFrame({"Dwell Time (%)": [44.2, 26.8, 21.5 if "Artifacts" in mode else 6.4, 7.5 if "Artifacts" in mode else 22.6]}, index=["Eyes (Ocular)", "Mouth / Lip Sync", "Jawline Blending Seam", "Background"])
    st.bar_chart(aoi_df, height=150)

with tab3:
    st.markdown('<div class="disclaimer">ℹ️ <b>Simulated ERP Telemetry:</b> Models N170 (holistic face encoding ~170 ms) and P300 (attentional resource allocation & resilience modulation ~300 ms) across averaged epochs.</div>', unsafe_allow_html=True)
    e1, e2, e3 = st.columns(3)
    n_ep = e1.slider("Averaged Epochs (Trials)", 10, 120, 40, 5)
    noise_uv = e2.slider("Background EEG Noise (µV)", 2.0, 15.0, 8.0, 0.5)
    erp_state = e3.selectbox("Modulation Condition:", ["Baseline", "Post-Exercise / Mindfulness (+P300)", "Cognitive Fatigue (-P300)"])
    p300_g = 1.35 if "Post-Exercise" in erp_state else (0.65 if "Fatigue" in erp_state else 1.0)
    erp = simulate_eeg_erp(n_epochs=n_ep, noise_uv=noise_uv, p300_gain=p300_g)

    ek1, ek2, ek3 = st.columns(3)
