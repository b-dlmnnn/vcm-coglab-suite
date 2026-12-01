import time, math, numpy as np, cv2

def simulate_ddm(drift_v: float, boundary_a: float, noise_sigma: float, n_trials: int = 200, seed: int = 42):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    dt, max_steps, ndt = 0.002, 1000, 0.24
    rts, choices, sample_paths = [], [], []
    for i in range(n_trials):
        x, path, decided = 0.0, [0.0], False
        for step in range(1, max_steps + 1):
            x += drift_v * dt + noise_sigma * math.sqrt(dt) * float(rng.standard_normal())
            if i < 6: path.append(x)
            if x >= boundary_a:
                rts.append((ndt + step * dt) * 1000.0); choices.append(1); decided = True; break
            elif x <= -boundary_a:
                rts.append((ndt + step * dt) * 1000.0); choices.append(0); decided = True; break
        if not decided:
            rts.append((ndt + max_steps * dt) * 1000.0); choices.append(1 if x >= 0 else 0)
        if i < 6: sample_paths.append(path)
    rts_arr = np.array(rts)
    return {"mean_rt_ms": round(float(np.mean(rts_arr)), 1), "std_rt_ms": round(float(np.std(rts_arr)), 1), "accuracy_pct": round(float(np.mean(choices) * 100.0), 1), "sample_paths": sample_paths, "rts": rts_arr, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

def generate_synthetic_face(deepfake_artifacts: bool = True) -> np.ndarray:
    h, w = 280, 280
    img = np.full((h, w, 3), (28, 34, 42), dtype=np.uint8)
    for y in range(h): img[y, :, 0] = np.clip(28 + y // 12, 0, 255)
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
        for y in range(60, 220, 8): img[y, 80:200, 1] = np.clip(img[y, 80:200, 1].astype(int) + 9, 0, 255)
    return img

def analyze_deepfake_and_gaze(rgb: np.ndarray):
    t0 = time.perf_counter()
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
    pts = [(112, 122), (168, 122), (140, 152), (140, 184), (178, 196)]
    for idx in range(len(pts)-1): cv2.line(ov, pts[idx], pts[idx+1], (255, 255, 255), 2)
    for idx, pt in enumerate(pts, 1):
        cv2.circle(ov, pt, 9, (255, 255, 255), -1)
        cv2.putText(ov, str(idx), (pt[0]-4, pt[1]+4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2)
    return {"fft_rgb": fft_rgb, "gaze_overlay": ov, "fake_prob": round(min(99.2, max(8.5, (hf_ratio * 62.0) + (seam_score * 11.5))), 1), "hf_ratio": round(hf_ratio, 3), "seam_score": round(seam_score, 2), "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

def simulate_eeg_erp(attention_level: float = 0.85, noise_uv: float = 2.5, seed: int = 7):
    rng = np.random.default_rng(seed)
    t_ms = np.linspace(-100, 600, 350)
    clean_erp = (-6.5 * attention_level * np.exp(-0.5 * ((t_ms - 170.0) / 18.0)**2)) + (9.2 * attention_level * np.exp(-0.5 * ((t_ms - 300.0) / 32.0)**2))
    raw_erp = clean_erp + rng.normal(0, noise_uv, size=t_ms.shape)
    filtered_erp = np.convolve(raw_erp, np.ones(9) / 9.0, mode="same")
    snr_db = 10.0 * math.log10(max(1e-6, float(np.mean(clean_erp**2)) / max(1e-6, float(np.mean((raw_erp - clean_erp)**2)))))
    return {"raw_erp": raw_erp, "filtered_erp": filtered_erp, "n170_uv": round(float(np.min(filtered_erp[(t_ms >= 145) & (t_ms <= 195)])), 2), "p300_uv": round(float(np.max(filtered_erp[(t_ms >= 265) & (t_ms <= 345)])), 2), "snr_db": round(snr_db, 1)}


def compute_sft_sic(serial_mode: bool = False):
    t = np.linspace(100, 800, 140)
    if serial_mode:
        # Serial exhaustive processing produces characteristic negative-then-positive SIC(t)
        sic = -0.18 * np.exp(-0.5 * ((t - 260.0) / 45.0)**2) + 0.16 * np.exp(-0.5 * ((t - 440.0) / 55.0)**2)
        arch = "Serial Exhaustive (MIC ≈ 0)"
    else:
        # Coactive / Parallel facilitatory processing produces positive SIC(t) peak
        sic = 0.28 * np.exp(-0.5 * ((t - 310.0) / 60.0)**2) - 0.03 * np.exp(-0.5 * ((t - 500.0) / 50.0)**2)
        arch = "Parallel / Coactive (MIC > 0)"
    return {"t_ms": t, "sic": sic, "architecture": arch, "mic_ms": -4.2 if serial_mode else 48.5}
