"""Numba translation of Cardia's MIT-licensed streaming Pan-Tompkins detector.

Copyright (c) 2026 Abid Azad (upstream); see LICENSE in this directory.
Source: https://github.com/abid3a/cardia, commit 12e80cadbf4135dfdc75c02cbd831220d626a299.
The equations and thresholds mirror Cardia's firmware/src/dsp/pan_tompkins.c and
firmware/src/dsp/filter_coeffs.c. Used by V2 and by V3 candidate detection.
"""

from __future__ import annotations

import numpy as np
from numba import njit

COND_SOS = np.asarray(
    [
        [7.876235329e-02, 1.575247066e-01, 7.876235329e-02, -1.067092429, 3.842342474e-01],
        [1.0, -2.0, 1.0, -1.987664221, 9.877417210e-01],
    ],
    dtype=np.float32,
)
DETECT_SOS = np.asarray(
    [
        [6.765413257e-03, 1.353082651e-02, 6.765413257e-03, -1.791933833, 8.412220576e-01],
        [1.0, -2.0, 1.0, -1.919372617, 9.287446452e-01],
    ],
    dtype=np.float32,
)


@njit(cache=True)
def _biquad_cascade_step(x, sos, state):
    for section in range(2):
        c = sos[section]
        s = state[section]
        y = np.float32(
            c[0] * x + c[1] * s[0] + c[2] * s[1]
            - c[3] * s[2] - c[4] * s[3]
        )
        s[1] = s[0]
        s[0] = x
        s[3] = s[2]
        s[2] = y
        x = y
    return x


@njit(cache=True)
def _refine_peak(cond_hist, bp_hist, mwi_index):
    width = 56
    stop = mwi_index - 2 if mwi_index >= 2 else 0
    start = stop - width if stop >= width else 0
    best_i = start
    best_abs = -1.0
    for i in range(start, stop + 1):
        a = abs(float(cond_hist[i & 127]))
        if a > best_abs:
            best_abs = a
            best_i = i

    lo = best_i - 10 if best_i > start + 10 else start
    hi = best_i + 10 if best_i + 10 < stop else stop
    best_bp = 0.0
    max_slope = 0.0
    for i in range(lo, hi + 1):
        b = abs(float(bp_hist[i & 127]))
        if b > best_bp:
            best_bp = b
        if i > lo:
            d = abs(float(bp_hist[i & 127]) - float(bp_hist[(i - 1) & 127]))
            if d > max_slope:
                max_slope = d
    return best_i, best_bp, max_slope


@njit(cache=True)
def _rr_update(rr1, rr2, rr1_count, rr2_count, rr1_pos, rr2_pos,
               rr_mean1, rr_mean2, interval):
    rr1[rr1_pos] = interval
    rr1_pos = (rr1_pos + 1) % 8
    if rr1_count < 8:
        rr1_count += 1
    total = 0.0
    for i in range(rr1_count):
        total += rr1[i]
    rr_mean1 = total / rr1_count

    low = 0.92 * rr_mean2
    high = 1.16 * rr_mean2
    if rr2_count == 0 or (interval >= low and interval <= high):
        rr2[rr2_pos] = interval
        rr2_pos = (rr2_pos + 1) % 8
        if rr2_count < 8:
            rr2_count += 1
        total = 0.0
        for i in range(rr2_count):
            total += rr2[i]
        rr_mean2 = total / rr2_count
    return rr1_count, rr2_count, rr1_pos, rr2_pos, rr_mean1, rr_mean2


@njit(cache=True)
def _detect_cardia_impl(raw):
    n_samples = raw.size
    peaks = np.empty(n_samples, dtype=np.int64)
    n_peaks = 0

    cond_state = np.zeros((2, 4), dtype=np.float32)
    detect_state = np.zeros((2, 4), dtype=np.float32)
    deriv = np.zeros(4, dtype=np.float32)
    mwi_ring = np.zeros(54, dtype=np.float32)
    mwi_pos = 0
    mwi_sum = np.float32(0.0)
    mwi_prev2 = np.float32(0.0)
    mwi_prev1 = np.float32(0.0)
    bp_hist = np.zeros(128, dtype=np.float32)
    cond_hist = np.zeros(128, dtype=np.float32)

    spki = np.float32(0.0)
    npki = np.float32(0.0)
    spkf = np.float32(0.0)
    npkf = np.float32(0.0)
    rr1 = np.zeros(8, dtype=np.float32)
    rr2 = np.zeros(8, dtype=np.float32)
    rr1_count = 0
    rr2_count = 0
    rr1_pos = 0
    rr2_pos = 0
    rr_mean1 = np.float32(360.0)
    rr_mean2 = np.float32(360.0)
    last_qrs = 0
    have_qrs = False
    last_qrs_slope = np.float32(0.0)
    candidate_idx = np.zeros(24, dtype=np.int64)
    candidate_mwi = np.zeros(24, dtype=np.float32)
    candidate_bp = np.zeros(24, dtype=np.float32)
    candidate_slope = np.zeros(24, dtype=np.float32)
    n_candidates = 0

    learning = True
    learn_mwi_max = np.float32(0.0)
    learn_mwi_sum = np.float32(0.0)
    learn_bp_max = np.float32(0.0)
    learn_bp_sum = np.float32(0.0)

    for n in range(n_samples):
        raw_sample = np.float32(raw[n])
        bp = _biquad_cascade_step(raw_sample, DETECT_SOS, detect_state)
        cond = _biquad_cascade_step(raw_sample, COND_SOS, cond_state)
        hist_index = n & 127
        bp_hist[hist_index] = bp
        cond_hist[hist_index] = cond

        d = np.float32(0.125) * np.float32(
            bp + np.float32(2.0) * deriv[0]
            - np.float32(2.0) * deriv[2] - deriv[3]
        )
        deriv[3] = deriv[2]
        deriv[2] = deriv[1]
        deriv[1] = deriv[0]
        deriv[0] = bp
        sq = np.float32(d * d)
        mwi_sum = np.float32(mwi_sum - mwi_ring[mwi_pos])
        mwi_ring[mwi_pos] = sq
        mwi_sum = np.float32(mwi_sum + sq)
        mwi_pos = (mwi_pos + 1) % 54
        mwi = np.float32(mwi_sum / np.float32(54.0))

        if learning:
            if mwi > learn_mwi_max:
                learn_mwi_max = mwi
            learn_mwi_sum = np.float32(learn_mwi_sum + mwi)
            abp = abs(float(bp))
            if abp > learn_bp_max:
                learn_bp_max = np.float32(abp)
            learn_bp_sum = np.float32(learn_bp_sum + abp)
            if n + 1 >= 720:
                spki = np.float32(learn_mwi_max / np.float32(3.0))
                npki = np.float32((learn_mwi_sum / np.float32(720.0)) / np.float32(2.0))
                spkf = np.float32(learn_bp_max / np.float32(3.0))
                npkf = np.float32((learn_bp_sum / np.float32(720.0)) / np.float32(2.0))
                learning = False
            mwi_prev2 = mwi_prev1
            mwi_prev1 = mwi
            continue

        is_local_max = mwi_prev1 > mwi_prev2 and mwi_prev1 >= mwi
        peak_index = n - 1 if n >= 1 else 0
        peak_mwi = mwi_prev1
        thr_i1 = np.float32(npki + np.float32(0.25) * np.float32(spki - npki))
        thr_f1 = np.float32(npkf + np.float32(0.25) * np.float32(spkf - npkf))
        if rr2_count > 0:
            low = np.float32(0.92) * rr_mean2
            high = np.float32(1.16) * rr_mean2
            if rr_mean1 < low or rr_mean1 > high:
                thr_i1 = np.float32(thr_i1 * np.float32(0.5))
                thr_f1 = np.float32(thr_f1 * np.float32(0.5))

        if is_local_max and peak_index > 58:
            cand_index, cand_bp, cand_slope = _refine_peak(cond_hist, bp_hist, peak_index)
            since = cand_index - last_qrs if have_qrs and cand_index > last_qrs else 0
            reject_refractory = have_qrs and since < 72
            reject_twave = False
            if (not reject_refractory and have_qrs and since < 130
                    and cand_slope < 0.5 * last_qrs_slope):
                reject_twave = True

            if not reject_refractory and peak_mwi > thr_i1 and cand_bp > thr_f1 and not reject_twave:
                spki = np.float32(np.float32(0.125) * peak_mwi + np.float32(0.875) * spki)
                spkf = np.float32(np.float32(0.125) * cand_bp + np.float32(0.875) * spkf)
                if have_qrs and cand_index > last_qrs:
                    values = _rr_update(
                        rr1, rr2, rr1_count, rr2_count, rr1_pos, rr2_pos,
                        rr_mean1, rr_mean2, np.float32(cand_index - last_qrs),
                    )
                    rr1_count, rr2_count, rr1_pos, rr2_pos, rr_mean1, rr_mean2 = values
                last_qrs = cand_index
                last_qrs_slope = np.float32(cand_slope)
                have_qrs = True
                n_candidates = 0
                peaks[n_peaks] = cand_index
                n_peaks += 1
            elif not reject_refractory:
                npki = np.float32(np.float32(0.125) * peak_mwi + np.float32(0.875) * npki)
                npkf = np.float32(np.float32(0.125) * cand_bp + np.float32(0.875) * npkf)
                if n_candidates < 24:
                    candidate_idx[n_candidates] = cand_index
                    candidate_mwi[n_candidates] = peak_mwi
                    candidate_bp[n_candidates] = cand_bp
                    candidate_slope[n_candidates] = cand_slope
                    n_candidates += 1

        if have_qrs and n_candidates > 0:
            missed_limit = np.int64(1.66 * rr_mean2)
            if missed_limit > 0 and n - last_qrs > missed_limit:
                thr_i2 = np.float32(0.5) * thr_i1
                thr_f2 = np.float32(0.5) * thr_f1
                best = -1
                best_mwi = np.float32(0.0)
                for k in range(n_candidates):
                    cidx = candidate_idx[k]
                    if cidx <= last_qrs or cidx - last_qrs < 72:
                        continue
                    if candidate_mwi[k] <= thr_i2 or candidate_bp[k] <= thr_f2:
                        continue
                    if candidate_mwi[k] > best_mwi:
                        best_mwi = candidate_mwi[k]
                        best = k
                if best >= 0:
                    cand_index = candidate_idx[best]
                    cand_mwi = candidate_mwi[best]
                    cand_bp = candidate_bp[best]
                    cand_slope = candidate_slope[best]
                    spki = np.float32(np.float32(0.25) * cand_mwi + np.float32(0.75) * spki)
                    spkf = np.float32(np.float32(0.25) * cand_bp + np.float32(0.75) * spkf)
                    if have_qrs and cand_index > last_qrs:
                        values = _rr_update(
                            rr1, rr2, rr1_count, rr2_count, rr1_pos, rr2_pos,
                            rr_mean1, rr_mean2, np.float32(cand_index - last_qrs),
                        )
                        rr1_count, rr2_count, rr1_pos, rr2_pos, rr_mean1, rr_mean2 = values
                    last_qrs = cand_index
                    last_qrs_slope = np.float32(cand_slope)
                    have_qrs = True
                    n_candidates = 0
                    peaks[n_peaks] = cand_index
                    n_peaks += 1

        mwi_prev2 = mwi_prev1
        mwi_prev1 = mwi

    return peaks[:n_peaks]


def detect_cardia(signal: np.ndarray) -> np.ndarray:
    """Return Cardia Pan-Tompkins R-peak positions for one 360-Hz ECG lead."""
    x = np.asarray(signal, dtype=np.float32).reshape(-1)
    return _detect_cardia_impl(x)
