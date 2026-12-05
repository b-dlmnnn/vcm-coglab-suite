import math
import numpy as np
import cv2
from statistics import NormalDist

def _norm_ppf(p: float) -> float:
    return NormalDist().inv_cdf(min(0.999, max(0.001, p)))

def simulate_ddm(drift_v: float, boundary_a: float, noise_sigma: float, ter_ms: float = 240.0, bias_z: float = 0.5, n_trials: int = 400, seed: int = 42):
    rng = np.random.default_rng(seed)
    dt, max_steps = 0.002, 1200
    half_a = boundary_a / 2.0
    start_x = (bias_z - 0.5) * boundary_a
    rts_correct, rts_error, sample_paths = [], [], []
    for i in range(n_trials):
        x, path, decided = start_x, [start_x], False
        for step in range(1, max_steps + 1):
            x += drift_v * dt + noise_sigma * math.sqrt(dt) * float(rng.standard_normal())
            if i < 6:
                path.append(x)
            if x >= half_a:
                rts_correct.append(ter_ms + step * dt * 1000.0)
                decided = True
                break
            elif x <= -half_a:
                rts_error.append(ter_ms + step * dt * 1000.0)
                decided = True
                break
        if not decided:
            rts_correct.append(ter_ms + max_steps * dt * 1000.0)
        if i < 6:
            sample_paths.append(path)
    all_rts = np.array(rts_correct + rts_error)
    acc = (len(rts_correct) / max(1, n_trials)) * 100.0
    s2 = max(1e-4, noise_sigma ** 2)
    if abs(drift_v) > 1e-3:
        exp_term = math.exp(-drift_v * boundary_a / s2)
        analytic_acc = (1.0 / (1.0 + exp_term)) * 100.0
        analytic_rt = ter_ms + ((boundary_a / (2.0 * drift_v)) * math.tanh((drift_v * boundary_a) / (2.0 * s2))) * 1000.0
    else:
        analytic_acc = 50.0
        analytic_rt = ter_ms + ((boundary_a ** 2) / (4.0 * s2)) * 1000.0
    sat_boundaries = [0.6, 0.9, 1.2, 1.5, 1.8, 2.1]
    sat_rts, sat_accs = [], []
    for b_val in sat_boundaries:
        et = math.exp(-drift_v * b_val / s2)
        sat_accs.append(round((1.0 / (1.0 + et)) * 100.0, 1))
        sat_rts.append(round(ter_ms + ((b_val / (2.0 * max(0.1, drift_v))) * math.tanh((drift_v * b_val) / (2.0 * s2))) * 1000.0, 1))
    return {
        "mean_rt_ms": round(float(np.mean(all_rts)), 1),
        "std_rt_ms": round(float(np.std(all_rts)), 1),
        "accuracy_pct": round(acc, 1),
        "analytic_rt_ms": round(analytic_rt, 1),
        "analytic_acc_pct": round(analytic_acc, 1),
        "sample_paths": sample_paths,
        "rts_correct": np.array(rts_correct) if rts_correct else np.array([ter_ms]),
        "rts_error": np.array(rts_error) if rts_error else np.array([]),
        "sat_boundaries": sat_boundaries,
        "sat_rts": sat_rts,
        "sat_accs": sat_accs,
        "half_a": round(half_a, 2)
    }

def compute_sft_factorial(architecture: str = "Parallel-OR (Self-Terminating)", n_sim: int = 2000, seed: int = 11):
    rng = np.random.default_rng(seed)
    t1_H = rng.gamma(4.0, 42.0, n_sim) + 120.0
    t1_L = rng.gamma(4.0, 65.0, n_sim) + 165.0
    t2_H = rng.gamma(4.0, 44.0, n_sim) + 125.0
    t2_L = rng.gamma(4.0, 68.0, n_sim) + 170.0

    if "Coactive" in architecture:
        # Bütüncül/Coactive işlemleme (örn. yüz algısı veya AI destekli karar birleştirme)
        rt_HH = rng.gamma(5.5, 26.0, n_sim) + 115.0
        rt_HL = rng.gamma(5.0, 38.0, n_sim) + 145.0
        rt_LH = rng.gamma(5.0, 39.0, n_sim) + 148.0
        rt_LL = rng.gamma(4.5, 58.0, n_sim) + 185.0
    elif "Parallel-OR" in architecture:
        rt_HH, rt_HL, rt_LH, rt_LL = np.minimum(t1_H, t2_H), np.minimum(t1_H, t2_L), np.minimum(t1_L, t2_H), np.minimum(t1_L, t2_L)
    elif "Parallel-AND" in architecture:
        rt_HH, rt_HL, rt_LH, rt_LL = np.maximum(t1_H, t2_H), np.maximum(t1_H, t2_L), np.maximum(t1_L, t2_H), np.maximum(t1_L, t2_L)
    elif "Serial-OR" in architecture:
        choice = rng.random(n_sim) < 0.5
        rt_HH = np.where(choice, t1_H, t2_H) + 35.0
        rt_HL = np.where(choice, t1_H, t2_L) + 35.0
        rt_LH = np.where(choice, t1_L, t2_H) + 35.0
        rt_LL = np.where(choice, t1_L, t2_L) + 35.0
    else:  # Serial-AND
        rt_HH, rt_HL, rt_LH, rt_LL = t1_H + t2_H - 110.0, t1_H + t2_L - 110.0, t1_L + t2_H - 110.0, t1_L + t2_L - 110.0

    t_grid = np.linspace(150, 850, 140)
    S_HH = np.clip(np.array([np.mean(rt_HH > t) for t in t_grid]), 1e-3, 0.999)
    S_HL = np.clip(np.array([np.mean(rt_HL > t) for t in t_grid]), 1e-3, 0.999)
    S_LH = np.clip(np.array([np.mean(rt_LH > t) for t in t_grid]), 1e-3, 0.999)
    S_LL = np.clip(np.array([np.mean(rt_LL > t) for t in t_grid]), 1e-3, 0.999)

    sic = (S_LL - S_LH) - (S_HL - S_HH)
    mic = float((np.mean(rt_LL) - np.mean(rt_LH)) - (np.mean(rt_HL) - np.mean(rt_HH)))

    # Houpt & Townsend Workload Capacity Coefficient C(t) = log(S_AB(t)) / [log(S_A(t)) + log(S_B(t))]
    S_A = np.clip(np.array([np.mean(t1_H > t) for t in t_grid]), 1e-3, 0.999)
    S_B = np.clip(np.array([np.mean(t2_H > t) for t in t_grid]), 1e-3, 0.999)
    denom = np.log(S_A) + np.log(S_B)
    c_t = np.where(np.abs(denom) > 1e-3, np.log(S_HH) / denom, 1.0)
    c_t = np.clip(c_t, 0.2, 2.2)

    if np.mean(c_t[20:80]) > 1.12:
        cap_label = "Super-Capacity (C(t) > 1)"
    elif np.mean(c_t[20:80]) < 0.88:
        cap_label = "Limited Capacity (C(t) < 1)"
    else:
        cap_label = "Unlimited Capacity (C(t) ≈ 1)"

    return {
        "t_grid": t_grid,
        "sic": sic,
        "c_t": c_t,
        "mic_ms": round(mic, 1),
        "cap_label": cap_label
    }

def generate_synthetic_face(deepfake_artifacts: bool = True) -> np.ndarray:
    h, w = 280, 280
    img = np.full((h, w, 3), (28, 34, 42), dtype=np.uint8)
    for y in range(h):
        img[y, :, 0] = np.clip(28 + y // 12, 0, 255)
    cv2.ellipse(img, (140, 142), (72, 94), 0, 0, 360, (186, 152, 132), -1)
    cv2.ellipse(img, (112, 122), (14, 7), 0, 0, 360, (245, 245, 245), -1)
    cv2.ellipse(img, (168, 122), (14, 7), 0, 0, 360, (245, 245, 245), -1)
    cv2.circle(img, (112, 122), 5, (38, 32, 28), -1)
    cv2.circle(img, (168, 122), 5, (38, 32, 28), -1)
    cv2.line(img, (96, 108), (126, 110), (55, 42, 35), 3)
    cv2.line(img, (154, 110), (184, 108), (55, 42, 35), 3)
    cv2.line(img, (140, 126), (136, 156), (150, 116, 98), 2)
    cv2.ellipse(img, (140, 182), (24, 8), 0, 0, 180, (148, 86, 86), 3)
    if deepfake_artifacts:
        cv2.ellipse(img, (140, 146), (68, 89), 0, 20, 160, (162, 174, 124), 2)
        for y in range(60, 220, 8):
            img[y, 80:200, 1] = np.clip(img[y, 80:200, 1].astype(int) + 9, 0, 255)
    return img

def analyze_deepfake_and_sdt(rgb: np.ndarray, criterion_shift: float = 0.0, max_step: int = 5, ai_mode: str = "Off"):
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))
    fft_rgb = cv2.cvtColor(cv2.applyColorMap(cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    hf_ratio = float(np.mean(mag[np.sqrt((X - cx)**2 + (Y - cy)**2) > (min(h, w) * 0.25)]) / max(1e-5, np.mean(mag)))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lap_a = np.abs(cv2.Laplacian(lab[:, :, 1], cv2.CV_32F))
    seam_score = float(np.mean(lap_a))
    saliency = cv2.GaussianBlur(np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 1, ksize=3)) + lap_a * 2.0, (31, 31), 0)
    heat_rgb = cv2.cvtColor(cv2.applyColorMap(cv2.normalize(saliency, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    ov = cv2.addWeighted(rgb, 0.55, heat_rgb, 0.45, 0)
    all_pts = [(112, 122), (168, 122), (140, 152), (140, 184), (178, 196)]
    pts = all_pts[:max(1, min(5, max_step))]
    for idx in range(len(pts)-1):
        cv2.line(ov, pts[idx], pts[idx+1], (255, 255, 255), 2)
    for idx, pt in enumerate(pts, 1):
        cv2.circle(ov, pt, 9, (255, 255, 255), -1)
        cv2.putText(ov, str(idx), (pt[0]-4, pt[1]+4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2)
    ai_boost = 0.11 if "90%" in ai_mode else (0.02 if "60%" in ai_mode else 0.0)
    ai_fa_shift = 0.02 if "90%" in ai_mode else (0.09 if "60%" in ai_mode else 0.0)
    sig = min(0.97, max(0.55, (hf_ratio * 0.65) + (seam_score * 0.12) + ai_boost))
    hit = min(0.98, max(0.50, sig - 0.08 * criterion_shift))
    fa = min(0.45, max(0.02, 0.18 - 0.07 * criterion_shift + ai_fa_shift))
    z_h, z_fa = _norm_ppf(hit), _norm_ppf(fa)
    return {
        "fft_rgb": fft_rgb,
        "gaze_overlay": ov,
        "hf_ratio": round(hf_ratio, 3),
        "seam_score": round(seam_score, 2),
        "hit_pct": round(hit * 100.0, 1),
        "fa_pct": round(fa * 100.0, 1),
        "d_prime": round(z_h - z_fa, 2),
        "c_bias": round(-0.5 * (z_h + z_fa), 2)
    }

def simulate_eeg_erp(n_epochs: int = 40, noise_uv: float = 8.0, p300_gain: float = 1.0, seed: int = 7):
    rng = np.random.default_rng(seed)
    t_ms = np.linspace(-100, 600, 350)
    clean_erp = (-6.2 * np.exp(-0.5 * ((t_ms - 170.0) / 18.0)**2)) + ((8.8 * p300_gain) * np.exp(-0.5 * ((t_ms - 300.0) / 30.0)**2))
    epochs = clean_erp[None, :] + rng.normal(0, noise_uv, size=(n_epochs, len(t_ms)))
    epochs = epochs - np.mean(epochs[:, t_ms < 0], axis=1, keepdims=True)
    avg_erp = np.mean(epochs, axis=0)
    single_trial = epochs.ravel()[:350]
    filtered_erp = np.convolve(avg_erp, np.ones(7) / 7.0, mode="same")
    snr_gain = 10.0 * math.log10(max(1e-6, float(np.mean((single_trial - clean_erp)**2)) / max(1e-6, float(np.mean((filtered_erp - clean_erp)**2)))))
    return {
        "t_ms": t_ms,
        "single_trial": single_trial,
        "filtered_erp": filtered_erp,
        "n170_uv": round(float(np.min(filtered_erp[(t_ms >= 130) & (t_ms <= 200)])), 2),
        "p300_uv": round(float(np.max(filtered_erp[(t_ms >= 260) & (t_ms <= 360)])), 2),
        "snr_gain_db": round(snr_gain, 1)
    }
