"""Platform-agnostic probe signals + measurement (system identification) for any audio device.

Every probe is defined at an absolute digital reference level (dBFS) so cards from different
platforms (LV2 / VST3 / hardware re-amp) share one calibrated scale. Hardware re-amp must map
0 dBFS to a documented analog level (see PIPELINE.md, "reference conditions").
"""
from typing import Any, Dict, Tuple

import numpy as np
from scipy.signal import fftconvolve, hilbert, butter, sosfiltfilt

from common import SR, DI_DIR, eng

OCT_BANDS = [63, 125, 250, 500, 1000, 2000, 4000, 8000]
STEP_LEVELS = [-60, -48, -36, -30, -24, -18, -12, -6]
F_STEP = 220.0
F_SUS = 440.0


def _db(x, eps=1e-12):
    return 20.0 * np.log10(np.maximum(np.abs(x), eps))


def _lr(x: np.ndarray, tail_sec: float = 0.0) -> np.ndarray:
    if tail_sec > 0:
        x = np.concatenate([x, np.zeros(int(tail_sec * SR), dtype=np.float32)])
    x = x.astype(np.float32)
    return np.vstack([x, x])


def _ramp(x: np.ndarray, ms: float = 10.0) -> np.ndarray:
    n = min(int(ms * 1e-3 * SR), len(x) // 2)
    if n > 0:
        w = np.linspace(0, 1, n, dtype=np.float32)
        x[:n] *= w
        x[-n:] *= w[::-1]
    return x


class ProbeSet:
    """Builds the probe signals once; `measure(device, params)` renders all probes and extracts features."""

    def __init__(self, instrument: str = "guitar"):
        # 1) exponential sine sweep at -30 dBFS (quasi-linear response; harmonics fall at negative time)
        T, f1, f2 = 2.0, 20.0, 20000.0
        t = np.arange(int(T * SR)) / SR
        w1, w2 = 2 * np.pi * f1, 2 * np.pi * f2
        L = T / np.log(w2 / w1)
        sweep = np.sin(w1 * L * (np.exp(t / L) - 1.0)).astype(np.float32)
        sweep = _ramp(sweep, 20.0) * (10 ** (-30 / 20))
        inv = (sweep[::-1] * np.exp(-t / L)).astype(np.float32)
        self.ess = _lr(sweep, 0.6)
        self.ess_inv = inv
        ref_ir = fftconvolve(self.ess[0], inv)
        self._ess_ref_spec = self._ir_spectrum(ref_ir)
        # 2) stepped sine 220 Hz, levels -60..-6 dBFS
        segs = []
        seg_n, gap_n = int(0.35 * SR), int(0.05 * SR)
        ts = np.arange(seg_n) / SR
        for lv in STEP_LEVELS:
            s = (np.sin(2 * np.pi * F_STEP * ts) * 10 ** (lv / 20)).astype(np.float32)
            segs += [_ramp(s, 10.0), np.zeros(gap_n, np.float32)]
        self.step = _lr(np.concatenate(segs), 0.2)
        self.step_seg = (seg_n, gap_n)
        # 3) noise burst (60 ms, -18 dBFS) + 3 s silence -> tail / reverb / echo
        rng = np.random.default_rng(1234)
        b = rng.standard_normal(int(0.06 * SR)).astype(np.float32)
        b = _ramp(b / (np.sqrt(np.mean(b ** 2)) + 1e-9) * 10 ** (-18 / 20), 3.0)
        self.burst = _lr(b, 3.0)
        # 4) sustained 440 Hz sine at -20 dBFS -> modulation (AM/FM) + stereo width
        ts = np.arange(int(2.5 * SR)) / SR
        self.sus = _lr(_ramp((np.sin(2 * np.pi * F_SUS * ts) * 10 ** (-20 / 20)).astype(np.float32), 20.0), 0.3)
        # 5) instrument DI (descriptor layer, perceptual grounding)
        di_file = "Composite_probe_bass.wav" if instrument == "bass" else "Composite_probe_strat.wav"
        self.di, _, self.di_act = eng.load_di_wav(str(DI_DIR / di_file), max_sec=3.0, tail_sec=1.0)

    # ---------- analysis helpers
    def _ir_spectrum(self, ir: np.ndarray) -> np.ndarray:
        pk = int(np.argmax(np.abs(ir)))
        a, b = max(0, pk - int(0.005 * SR)), min(len(ir), pk + int(0.25 * SR))
        seg = ir[a:b] * np.hanning(2 * (b - a))[b - a:] if b > a else ir[a:a + 1]
        return np.abs(np.fft.rfft(seg, n=32768))

    def _band_db(self, spec: np.ndarray) -> list:
        f = np.fft.rfftfreq(32768, 1.0 / SR)
        rel = _db(spec) - _db(self._ess_ref_spec)
        out = []
        for fc in OCT_BANDS:
            m = (f >= fc / np.sqrt(2)) & (f < fc * np.sqrt(2))
            out.append(float(np.mean(rel[m])))
        return out

    @staticmethod
    def _tone_stats(seg: np.ndarray, f0: float) -> Tuple[float, float, float]:
        n = len(seg)
        w = np.hanning(n)
        sp = np.abs(np.fft.rfft(seg * w))
        f = np.fft.rfftfreq(n, 1.0 / SR)
        def amp(fr):
            i = int(round(fr / (f[1] - f[0])))
            return float(np.max(sp[max(0, i - 2):i + 3])) if i < len(sp) - 3 else 0.0
        h = [amp(f0 * k) for k in range(1, 11)]
        h1 = h[0] + 1e-12
        thd = float(np.sqrt(sum(x * x for x in h[1:])) / h1)
        even = sum(h[k] ** 2 for k in (1, 3, 5, 7, 9))
        odd = sum(h[k] ** 2 for k in (2, 4, 6, 8)) + 1e-18
        return h1 * 2.0 / np.sum(w), thd, float(even / odd)

    # ---------- main measurement
    def measure(self, device, vparams: Dict[str, float]) -> Dict[str, Any]:
        f: Dict[str, Any] = {}
        # 1) linear response
        y = device.render(self.ess, vparams)
        ym = 0.5 * (y[0] + y[1])
        bands = self._band_db(self._ir_spectrum(fftconvolve(ym, self.ess_inv)))
        f["resp_db"] = [round(v, 2) for v in bands]
        # 2) stepped sine: gain curve, THD, even/odd, compression, gate
        y = device.render(self.step, vparams)
        ym = 0.5 * (y[0] + y[1])
        seg_n, gap_n = self.step_seg
        gains, thds, eo = [], [], []
        for i, lv in enumerate(STEP_LEVELS):
            a = i * (seg_n + gap_n) + int(0.1 * SR)
            seg = ym[a:a + int(0.2 * SR)]
            a1, thd, e = self._tone_stats(seg, F_STEP)
            gains.append(float(_db(a1)) - lv)
            thds.append(thd)
            eo.append(e)
        f["gain_db"] = {str(lv): round(g, 2) for lv, g in zip(STEP_LEVELS, gains)}
        f["thd_pct"] = {str(lv): round(100 * t, 2) for lv, t in zip(STEP_LEVELS, thds)}
        f["even_odd"] = round(eo[STEP_LEVELS.index(-24)], 3) if thds[STEP_LEVELS.index(-24)] > 0.005 else None
        out_36, out_12 = gains[STEP_LEVELS.index(-36)] - 36, gains[STEP_LEVELS.index(-12)] - 12
        f["comp_slope"] = round((out_12 - out_36) / 24.0, 3)
        f["gated"] = bool(gains[0] < gains[2] - 20.0)
        # 3) burst: tail level, RT60, echo
        y = device.render(self.burst, vparams)
        ym = (0.5 * (y[0] + y[1])).astype(np.float64)
        e = ym ** 2
        body = float(np.sum(e[: int(0.08 * SR)])) + 1e-18
        tail = float(np.sum(e[int(0.15 * SR):])) + 1e-18
        f["tail_db"] = round(10 * np.log10(tail / body), 2)
        et = e[int(0.07 * SR):]  # tail only: exclude the direct burst from the decay fit
        edc = np.cumsum(et[::-1])[::-1]
        edc_db = 10 * np.log10(edc / (edc[0] + 1e-18) + 1e-18)
        i5 = int(np.argmax(edc_db <= -5))
        i25 = int(np.argmax(edc_db <= -25))
        f["rt60_s"] = round(float(3.0 * (i25 - i5) / SR), 3) if (f["tail_db"] > -45 and i25 > i5 > 0) else None
        fr = int(0.005 * SR)
        env = np.sqrt(np.convolve(e, np.ones(fr) / fr, mode="valid")[::fr] + 1e-18)
        st = int(0.1 / 0.005)
        le = np.log(env[st:] + 1e-9)
        le = le - le.mean()
        echo_ms, echo_str = None, 0.0
        if len(le) > 400 and np.std(le) > 1e-6:
            from scipy.signal import find_peaks
            ac = np.correlate(le, le, mode="full")[len(le) - 1:]
            ac = ac / (ac[0] + 1e-12)
            lo, hi = int(0.08 / 0.005), int(1.5 / 0.005)
            seg_ac = ac[lo:hi]
            peaks, props = find_peaks(seg_ac, height=0.35, prominence=0.12)
            if len(peaks) > 0 and f["tail_db"] > -45:
                best = int(peaks[int(np.argmax(props["peak_heights"]))])
                echo_str = float(seg_ac[best])
                echo_ms = round((lo + best) * 5.0, 1)
        f["echo_ms"], f["echo_strength"] = echo_ms, round(echo_str, 3)
        # 4) sustained sine: AM / FM / width
        y = device.render(self.sus, vparams)
        sos = butter(4, [300, 600], btype="band", fs=SR, output="sos")
        a0, a1 = int(0.4 * SR), int(2.4 * SR)
        ym = sosfiltfilt(sos, 0.5 * (y[0] + y[1]))[a0:a1]
        an = hilbert(ym)
        envl = np.abs(an)
        dec = 240
        envd = envl[::dec]
        if np.max(envd) > 1e-6:
            f["am_depth_db"] = round(float(_db(np.percentile(envd, 95)) - _db(np.percentile(envd, 5) + 1e-9)), 2)
            spec = np.abs(np.fft.rfft(envd - envd.mean()))
            ff = np.fft.rfftfreq(len(envd), dec / SR)
            m = (ff > 0.1) & (ff < 20)
            f["am_rate_hz"] = round(float(ff[m][np.argmax(spec[m])]), 2)
            # periodicity: a real LFO gives a sharp envelope-spectrum peak; reverb/noise fluctuation does not
            f["am_periodicity"] = round(float(np.max(spec[m]) / (np.median(spec[m]) + 1e-12)), 2)
            if f["am_periodicity"] < 6.0:
                f["am_depth_raw_db"], f["am_depth_db"] = f["am_depth_db"], 0.0
            inst = np.diff(np.unwrap(np.angle(an))) * SR / (2 * np.pi)
            inst = inst[::dec]
            inst = inst[(inst > 200) & (inst < 900)]
            f["fm_cents"] = round(float(1200 * np.log2(np.percentile(inst, 95) / np.percentile(inst, 5)) / 2), 2) if len(inst) > 20 else 0.0
        else:
            f["am_depth_db"], f["am_rate_hz"], f["fm_cents"] = 0.0, 0.0, 0.0
        l, r = y[0][a0:a1], y[1][a0:a1]
        c = float(np.corrcoef(l, r)[0, 1]) if (np.std(l) > 1e-9 and np.std(r) > 1e-9) else 1.0
        f["width"] = round(1.0 - c, 3)
        # 5) DI descriptors
        y = device.render(self.di, vparams)
        d = eng.compute_guitar_psychoacoustics(y, SR, self.di_act)
        f["di"] = {k: d[k] for k in ("rms_db", "crest_db", "centroid_hz", "flatness", "tail_vs_body_db", "stereo_width", "bands_6")}
        f["di"]["tail_vs_body_db"] = float(np.clip(f["di"]["tail_vs_body_db"], -80, 20))
        f["valid"] = bool(d["valid"])
        return f
