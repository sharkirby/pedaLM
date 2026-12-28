"""Platform-agnostic probe signals + system identification (arc-probe-v2.0) for any audio device.

Every probe is defined at an absolute digital reference level (dBFS) so cards from different
platforms (LV2 / VST3 / NDSP / hardware re-amp) share one calibrated scale:
  1) ESS (-30 dBFS)               -> quasi-linear 8-octave frequency response
  2) Stepped sine (-60..-6 dBFS)  -> gain curve, THD, even/odd, steady comp_slope, gate
  3) Dynamic step envelope        -> transient attack overshoot (dB), release recovery (ms), steady GR (dB)
  4) Noise burst (-18 dBFS + 3s)  -> tail energy, RT60, echo ms/strength, tail brightness (damping), tail stereo width
  5) Sustained sine (-20 dBFS)    -> periodic AM depth/rate, FM vibrato cents, sustained stereo width
  6) Active-RMS calibrated DI     -> -26.0 dBFS Active-RMS (exact match to training/eval/Studio gain staging)
"""
from typing import Any, Dict, Tuple

import numpy as np
from scipy.signal import fftconvolve, hilbert, butter, sosfiltfilt

from common import SR, DI_DIR, eng
import audio_level_calib as calib

OCT_BANDS = [63, 125, 250, 500, 1000, 2000, 4000, 8000]
STEP_LEVELS = [-60, -48, -36, -30, -24, -18, -12, -6]
F_STEP = 220.0
F_SUS = 440.0
DI_TARGET_ACTIVE_RMS_DB = -26.0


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
    """Builds calibrated probe signals once; `measure(device, params)` renders all 6 probes and extracts features."""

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

        # 3) dynamic step-envelope probe (1.55s @ 220 Hz: 0.35s -36 -> 0.35s -10 -> 0.85s -32 dBFS)
        #    0.35s pre-roll lets plugin startup ramps (e.g. Guitarix) settle to 0.00 dB before measuring pre_rms;
        #    0.85s post-drop captures compressor release & noise-gate hold/decay accurately.
        n_pre, n_hi, n_post = int(0.35 * SR), int(0.35 * SR), int(0.85 * SR)
        n_tot = n_pre + n_hi + n_post
        td = np.arange(n_tot) / SR
        env = np.empty(n_tot, dtype=np.float32)
        a_pre, a_hi, a_post = 10 ** (-36 / 20), 10 ** (-10 / 20), 10 ** (-32 / 20)
        env[:n_pre] = a_pre
        env[n_pre : n_pre + n_hi] = a_hi
        env[n_pre + n_hi :] = a_post
        tr = int(0.001 * SR)
        env[n_pre : n_pre + tr] = np.linspace(a_pre, a_hi, tr, dtype=np.float32)
        env[n_pre + n_hi : n_pre + n_hi + tr] = np.linspace(a_hi, a_post, tr, dtype=np.float32)
        dyn_sig = _ramp((np.sin(2 * np.pi * F_STEP * td) * env).astype(np.float32), 5.0)
        self.dyn_step = _lr(dyn_sig, 0.05)
        self._dyn_bounds = (n_pre, n_pre + n_hi, n_tot)

        # 4) noise burst (60 ms, -18 dBFS) + 3 s silence -> tail / reverb / echo / tail damping / tail stereo width
        rng = np.random.default_rng(1234)
        b = rng.standard_normal(int(0.06 * SR)).astype(np.float32)
        b = _ramp(b / (np.sqrt(np.mean(b ** 2)) + 1e-9) * 10 ** (-18 / 20), 3.0)
        self.burst = _lr(b, 3.0)

        # 5) sustained 440 Hz sine at -20 dBFS -> modulation (AM/FM) + stereo width
        ts = np.arange(int(2.5 * SR)) / SR
        self.sus = _lr(_ramp((np.sin(2 * np.pi * F_SUS * ts) * 10 ** (-20 / 20)).astype(np.float32), 20.0), 0.3)

        # 6) instrument DI calibrated to Active-RMS -26.0 dBFS (exact match to training/eval/Studio!)
        di_file = "Composite_probe_bass.wav" if instrument == "bass" else "Composite_probe_strat.wav"
        raw_di, sr, self.di_act = eng.load_di_wav(str(DI_DIR / di_file), target_peak_db=-8.0, max_sec=3.0, tail_sec=1.0)
        self.di = calib.calibrate_di_active_rms(raw_di, sr=sr, act_sec=self.di_act, target_act_rms_db=DI_TARGET_ACTIVE_RMS_DB)

        # Precompute SOS filters once for speed
        self._sos_sus = butter(4, [300, 600], btype="band", fs=SR, output="sos")
        self._sos_tail_lo = butter(4, [150, 1500], btype="band", fs=SR, output="sos")
        self._sos_tail_hi = butter(4, [2000, 10000], btype="band", fs=SR, output="sos")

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

    @staticmethod
    def _rms_db(x: np.ndarray) -> float:
        return float(10.0 * np.log10(float(np.mean(x.astype(np.float64) ** 2)) + 1e-18))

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
        # Gate detection: either -60 dBFS heavily attenuated vs -36 dBFS OR -36 dBFS heavily attenuated vs -12 dBFS
        f["gated"] = bool(gains[0] < gains[2] - 18.0 or gains[2] < gains[6] - 18.0)

        # 3) dynamic step-envelope probe: attack transient overshoot, release recovery time, steady gain reduction
        yd = device.render(self.dyn_step, vparams)
        ydm = 0.5 * (yd[0] + yd[1])
        n_pre, n_drop, n_tot = self._dyn_bounds
        pre_rms = self._rms_db(ydm[int(0.18 * SR) : n_pre - int(0.02 * SR)])
        atk_rms = self._rms_db(ydm[n_pre + int(0.001 * SR) : n_pre + int(0.015 * SR)])
        hi_steady = self._rms_db(ydm[n_pre + int(0.20 * SR) : n_drop - int(0.02 * SR)])
        post_steady = self._rms_db(ydm[n_tot - int(0.09 * SR) : n_tot - int(0.01 * SR)])
        # Steady gain reduction from -36 dBFS to -10 dBFS (expected +26 dB for linear device; negative => compression!)
        dyn_gr = (hi_steady - pre_rms) - 26.0
        # Attack transient overshoot (positive => slow attack lets transient punch through above compressed steady state)
        atk_over = atk_rms - hi_steady
        # Release / gate decay time after drop (-10 -> -32 dBFS)
        win_5ms = int(0.005 * SR)
        post_seg = ydm[n_drop + win_5ms : n_tot]
        n_fr = len(post_seg) // win_5ms
        rel_ms = 0.0
        if n_fr >= 6 and hi_steady > -65.0:
            frm = np.sqrt(np.mean(post_seg[: n_fr * win_5ms].reshape(n_fr, win_5ms).astype(np.float64) ** 2, axis=1) + 1e-18)
            frm_db = 20.0 * np.log10(frm)
            # Detect either compressor release (dips below post_steady then recovers up) or gate decay (falls from hi down to gated floor)
            dip = post_steady - float(np.min(frm_db[: min(10, n_fr)]))
            if dip > 1.0:
                rec = np.where(frm_db >= post_steady - 1.5)[0]
                rel_ms = float(rec[0] * 5.0) if len(rec) > 0 else float(n_fr * 5.0)
            elif hi_steady - post_steady > 28.0:
                tgt = max(post_steady + 3.0, hi_steady - 25.0)
                rec = np.where(frm_db <= tgt)[0]
                rel_ms = float(rec[0] * 5.0) if len(rec) > 0 else float(n_fr * 5.0)
            elif hi_steady - pre_rms > 32.0:
                # Gate still holding/closing slowly across the 0.85s post window: measure 6 dB drop from hi_steady
                rec = np.where(frm_db <= hi_steady - 10.0)[0]
                rel_ms = float(rec[0] * 5.0) if len(rec) > 0 else float(n_fr * 5.0)
        f["dyn_gr_db"] = round(float(np.clip(dyn_gr, -40.0, 40.0)), 2)
        f["dyn_attack_overshoot_db"] = round(float(np.clip(atk_over, -20.0, 30.0)), 2)
        f["dyn_release_ms"] = round(float(rel_ms), 1)

        # 4) burst: tail level, RT60, echo, tail brightness (damping), tail stereo width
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
        # Tail brightness (HF/LF balance of the wet tail -> catches reverb/delay damping!) & tail stereo width
        if f["tail_db"] > -45.0:
            t_seg = ym[int(0.12 * SR) : int(1.60 * SR)]
            tl = sosfiltfilt(self._sos_tail_lo, t_seg)
            th = sosfiltfilt(self._sos_tail_hi, t_seg)
            f["tail_bright_db"] = round(float(self._rms_db(th) - self._rms_db(tl)), 2)
            bl, br = y[0][int(0.10 * SR) : int(1.60 * SR)], y[1][int(0.10 * SR) : int(1.60 * SR)]
            if np.std(bl) > 1e-7 and np.std(br) > 1e-7:
                bc = float(np.corrcoef(bl, br)[0, 1])
                f["tail_width"] = round(float(np.clip(1.0 - bc, 0.0, 2.0)), 3)
            else:
                f["tail_width"] = 0.0
        else:
            f["tail_bright_db"] = None
            f["tail_width"] = 0.0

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
        # Never confuse reverb/delay acoustic tail decay with compressor/gate release recovery!
        if f["tail_db"] > -35.0:
            f["dyn_release_ms"] = 0.0

        # 5) sustained sine: AM / FM / width
        y = device.render(self.sus, vparams)
        a0, a1 = int(0.4 * SR), int(2.4 * SR)
        ym = sosfiltfilt(self._sos_sus, 0.5 * (y[0] + y[1]))[a0:a1]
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
            f["am_periodicity"] = round(float(np.max(spec[m]) / (np.median(spec[m]) + 1e-12)), 2)
            if f["am_periodicity"] < 6.0:
                f["am_depth_raw_db"], f["am_depth_db"] = f["am_depth_db"], 0.0
            inst = np.diff(np.unwrap(np.angle(an))) * SR / (2 * np.pi)
            inst = inst[::dec]
            inst_valid = inst[(inst > 200) & (inst < 900)]
            if len(inst_valid) > 20:
                f["fm_cents"] = round(float(1200 * np.log2(np.percentile(inst_valid, 95) / np.percentile(inst_valid, 5)) / 2), 2)
                # Periodic FM/chorus/phaser rate (Hz)
                if len(inst) > 40:
                    fspec = np.abs(np.fft.rfft(inst - np.median(inst)))
                    fff = np.fft.rfftfreq(len(inst), dec / SR)
                    fm_m = (fff > 0.1) & (fff < 20)
                    fper = float(np.max(fspec[fm_m]) / (np.median(fspec[fm_m]) + 1e-12)) if np.any(fm_m) else 0.0
                    f["fm_periodicity"] = round(fper, 2)
                    f["fm_rate_hz"] = round(float(fff[fm_m][np.argmax(fspec[fm_m])]), 2) if (np.any(fm_m) and fper >= 5.0 and f["fm_cents"] >= 2.0) else 0.0
                else:
                    f["fm_periodicity"], f["fm_rate_hz"] = 0.0, 0.0
            else:
                f["fm_cents"], f["fm_periodicity"], f["fm_rate_hz"] = 0.0, 0.0, 0.0
        else:
            f["am_depth_db"], f["am_rate_hz"], f["fm_cents"], f["fm_rate_hz"] = 0.0, 0.0, 0.0, 0.0
        l, r = y[0][a0:a1], y[1][a0:a1]
        c = float(np.corrcoef(l, r)[0, 1]) if (np.std(l) > 1e-9 and np.std(r) > 1e-9) else 1.0
        f["width"] = round(float(np.clip(1.0 - c, 0.0, 2.0)), 3)

        # 6) calibrated DI descriptors (-26.0 dBFS Active-RMS)
        y = device.render(self.di, vparams)
        d = eng.compute_guitar_psychoacoustics(y, SR, self.di_act)
        f["di"] = {k: d[k] for k in ("rms_db", "crest_db", "centroid_hz", "flatness", "tail_vs_body_db", "stereo_width", "bands_6")}
        f["di"]["tail_vs_body_db"] = float(np.clip(f["di"]["tail_vs_body_db"], -80, 20))
        f["valid"] = bool(d["valid"])
        return f
