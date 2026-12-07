"""Continuous host-side wristband monitoring (research prototype).

Packets are time-stamped on a common, monotonically increasing device sample
clock. ECG inference uses overlapping windows and *delayed* finalization, not
future data that has not yet arrived. BP and SpO2 have independent schedules.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from queue import Empty, Queue
import sys
from threading import Thread
import time

import numpy as np

from wristband_unified import WristbandResearch
from rapid_ecg_runtime import RapidECG, MODEL_PATH as RAPID_MODEL_PATH, MIN_SECONDS as RAPID_MIN_SECONDS


class WristbandStream:
    """Feed synchronized chunks; consume only newly finalized beat events."""

    def __init__(self, *, fs=125, window_seconds=60, ecg_interval=4,
                 bp_interval=4, stream_timeout=5, spo2_timeout=10,
                 bp_calibration=None, engine=None, enable_rapid=True):
        if type(fs) is not int or fs <= 0:
            raise ValueError("fs must be a positive integer")
        settings = (window_seconds, ecg_interval, bp_interval, stream_timeout, spo2_timeout)
        if not all(math.isfinite(x) and x > 0 for x in settings):
            raise ValueError("Window, intervals and timeouts must be positive and finite")
        if window_seconds < 30 or ecg_interval > window_seconds / 4 or bp_interval > window_seconds:
            raise ValueError("Use a window of at least 30 seconds and shorter update intervals")
        self.fs = fs
        self.window_samples = round(window_seconds * fs)
        self.ecg_step = max(1, round(ecg_interval * fs))
        self.bp_step = max(1, round(bp_interval * fs))
        self.stream_timeout, self.spo2_timeout = stream_timeout, spo2_timeout
        self.engine = engine if engine is not None else WristbandResearch()
        self.context_beats = 9 if self.engine.model_name == "candidate" else 0
        self.bp_calibration = bp_calibration
        self.rapid = None
        self.rapid_reason = "Disabled by configuration"
        if enable_rapid and self.engine.model_name == "candidate":
            # The training script freezes the weights before scoring. Do not
            # expose that optional artifact until the scoring report exists.
            if RAPID_MODEL_PATH.is_file() and RAPID_MODEL_PATH.with_name("rapid_evaluation.json").is_file():
                try:
                    self.rapid = RapidECG()
                    self.rapid_reason = None
                except Exception as exc:
                    # An optional provisional path must never block confirmation.
                    self.rapid_reason = f"Unable to load provisional model: {exc}"
            else:
                self.rapid_reason = "Provisional model or evaluation report not installed"
        self.session = 0
        self.reset()

    def reset(self):
        """Start a new device-clock session; do not carry patient measurements."""
        self.session += 1
        self._clear_samples()
        self.last_sample_arrival = None
        self.stream_stale = False
        self.last_spo2_arrival = None
        self.last_spo2_index = None
        self.spo2_stale = False

    def _clear_samples(self):
        self.buffer = np.empty((0, 3), dtype=np.float32)
        self.buffer_start = self.expected_sample = None
        self.next_ecg = self.next_bp = None
        self.next_rapid = None
        self.last_final_time = -math.inf
        if self.rapid is not None:
            self.rapid.reset()

    def _event(self, kind, **payload):
        return dict(type=kind, mode="RESEARCH_ONLY", session=self.session, **payload)

    @staticmethod
    def _index(value):
        if type(value) is not int or value < 0:
            raise ValueError("Sample index must be a nonnegative integer")
        return value

    @staticmethod
    def _channel(values, name):
        arr = np.asarray(values, dtype=np.float32)
        if arr.ndim != 1 or not len(arr):
            raise ValueError(f"{name} must be a nonempty sample array")
        return arr

    def feed_samples(self, start_sample, ecg_1, ecg_2, ppg=None, *, now=None):
        """Append time-aligned samples. Null/nonfinite values mark unavailable signal."""
        now = time.monotonic() if now is None else now
        start = self._index(start_sample)
        a, b = self._channel(ecg_1, "ECG 1"), self._channel(ecg_2, "ECG 2")
        if len(a) != len(b):
            raise ValueError("ECG channels must have equal lengths")
        if len(a) > self.window_samples:
            raise ValueError("Packet exceeds the rolling buffer; send shorter packets")
        events = []
        if ppg is None:
            p = np.full(len(a), np.nan, dtype=np.float32)
        else:
            try:
                p = self._channel(ppg, "PPG")
                if len(p) != len(a):
                    raise ValueError("PPG must have the same length as ECG")
            except (ValueError, TypeError) as exc:
                p = np.full(len(a), np.nan, dtype=np.float32)
                events.append(self._event("blood_pressure", status="UNAVAILABLE", reason=str(exc),
                                          alerts_enabled=False))
        if self.expected_sample is not None and start < self.expected_sample:
            raise ValueError("Duplicate, overlapping or out-of-order sample packet")
        if self.expected_sample is not None and start > self.expected_sample:
            events.append(self._event("stream_status", status="SAMPLE_GAP",
                                      missing_samples=start-self.expected_sample, at_sample=start))
            events.extend(self._unavailable("Sample gap; collecting fresh signal", start))
            self._clear_samples()
        if self.stream_stale:
            events.append(self._event("stream_status", status="STREAM_RESUMED", at_sample=start))
            # A paused sensor clock is not proof that signal remained continuous.
            self._clear_samples()
            self.stream_stale = False
        if self.buffer_start is None:
            self.buffer_start = start
            self.next_ecg = start + 8 * self.fs
            self.next_bp = start + 8 * self.fs
            self.next_rapid = start + RAPID_MIN_SECONDS * self.fs
        self.buffer = np.concatenate((self.buffer, np.column_stack((a, b, p))), axis=0)
        self.expected_sample = start + len(a)
        if len(self.buffer) > self.window_samples:
            excess = len(self.buffer) - self.window_samples
            self.buffer = self.buffer[excess:].copy()
            self.buffer_start += excess
        self.last_sample_arrival = now
        if self.expected_sample >= self.next_ecg:
            self.next_ecg += ((self.expected_sample-self.next_ecg)//self.ecg_step+1)*self.ecg_step
            events.append(self._ecg())
        if self.expected_sample >= self.next_bp:
            self.next_bp += ((self.expected_sample-self.next_bp)//self.bp_step+1)*self.bp_step
            events.append(self._pressure())
        # Never feed the preliminary decision into the original classifier or
        # modify its threshold, windows, decision history or output events.
        if self.rapid is not None and self.expected_sample >= self.next_rapid:
            self.next_rapid += ((self.expected_sample-self.next_rapid)//self.fs+1)*self.fs
            events.append(self._rapid_ecg())
        events.extend(self.tick(now=now))
        return events

    def _rapid_ecg(self):
        end=self.expected_sample
        base=dict(through_sample=end,through_seconds=end/self.fs,provisional=True,
                  alerts_enabled=False,model="rapid_lightgbm",beats=[])
        try:
            times,prob,flags=self.rapid.predict(self.buffer[:,:2],self.fs,self.buffer_start)
            for t,p,f in zip(times,prob,flags):
                base["beats"].append(dict(time_seconds=round(float(t),4),
                                          abnormal_probability=float(p),preliminary_abnormal=bool(f),
                                          decision_delay_seconds=round(end/self.fs-float(t),4),provisional=True))
            status="PROVISIONAL_CLASSIFICATION" if len(times) else "WAITING_FOR_NEW_BEAT"
            return self._event("ecg_preliminary",status=status,**base)
        except Exception as exc:
            # The original confirmation and other sensor outputs still return.
            return self._event("ecg_preliminary",status="UNAVAILABLE",reason=str(exc),**base)

    def _ecg(self):
        end = self.expected_sample
        base = dict(through_sample=end, through_seconds=end/self.fs,
                    model=self.engine.model_name, beats=[], heart_rate_bpm=None,
                    new_finalized_beat_count=0)
        # Use only the contiguous valid ECG suffix after the latest invalid row.
        ecg = self.buffer[:, :2]
        invalid = np.flatnonzero(~np.isfinite(ecg).all(axis=1))
        offset = int(invalid[-1]+1) if len(invalid) else 0
        ecg = ecg[offset:]
        if len(ecg) < 8*self.fs:
            return self._event("ecg", status="WARMING_UP", reason="Collecting contiguous ECG", **base)
        try:
            times, prob, flags = self.engine.ecg.predict(ecg, self.fs)
        except ValueError as exc:
            return self._event("ecg", status="UNAVAILABLE", reason=str(exc), **base)
        absolute = times + (self.buffer_start+offset)/self.fs
        recent = absolute[absolute >= end/self.fs-12]
        if len(recent) >= 3:
            base["heart_rate_bpm"] = round(60 / float(np.median(np.diff(recent))), 1)
        n = self.context_beats
        for i in range(n, len(times)-n):
            t = float(absolute[i])
            # A neighboring analysis window may shift a peak slightly. Do not
            # emit it a second time, nor backdate a decision below the watermark.
            if t <= self.last_final_time + .1:
                continue
            base["beats"].append(dict(time_seconds=round(t, 4),
                                      abnormal_probability=float(prob[i]), abnormal=bool(flags[i]),
                                      decision_delay_seconds=round(end/self.fs-t, 4), provisional=False))
            self.last_final_time = t
        base["new_finalized_beat_count"] = len(base["beats"])
        base["detected_beat_count"] = len(times)
        base["context_beats_each_side"] = n
        status = ("RESEARCH_BEAT_CLASSIFICATION" if len(times) > 2*n else
                  "WARMING_UP" if len(times) else "NO_BEATS_DETECTED")
        return self._event("ecg", status=status, **base)

    def _pressure(self):
        end = self.expected_sample
        w = self.buffer[-8*self.fs:]
        base = dict(through_sample=end, through_seconds=end/self.fs)
        if len(w) < 8*self.fs or not np.isfinite(w[:, 2]).all():
            return self._event("blood_pressure", status="UNAVAILABLE", reason="No contiguous 8-second PPG window",
                               alerts_enabled=False, **base)
        # Do not allow the batch BP helper to interpolate missing live ECG.
        lead1 = w[:, 0] if np.isfinite(w[:, 0]).all() else None
        lead2 = w[:, 1] if np.isfinite(w[:, 1]).all() else None
        try:
            result = self.engine.bp.estimate(lead1, w[:, 2], lead2, fs=self.fs,
                                             bp_calibration=self.bp_calibration)
        except (ValueError, KeyError) as exc:
            result = dict(status="UNAVAILABLE", reason=str(exc), alerts_enabled=False)
        return self._event("blood_pressure", **base, **result)

    def feed_oxygen(self, sample_index, percent, signal_valid=None, *, now=None):
        """Process a fresh sensor-produced SpO2 reading independently of ECG."""
        now = time.monotonic() if now is None else now
        index = self._index(sample_index)
        if self.last_spo2_index is not None and index <= self.last_spo2_index:
            raise ValueError("Duplicate or out-of-order oxygen reading")
        if self.expected_sample is not None and self.expected_sample-index > self.spo2_timeout*self.fs:
            raise ValueError("Oxygen reading is older than the freshness limit")
        self.last_spo2_index, self.last_spo2_arrival = index, now
        self.spo2_stale = False
        result = WristbandResearch.oxygen_reading(percent, signal_valid=signal_valid)
        result["advisory_mode"] = result.pop("mode")
        return [self._event("oxygen_saturation", at_sample=index, time_seconds=index/self.fs, **result)]

    def _unavailable(self, reason, at_sample):
        events = [self._event("ecg", status="UNAVAILABLE", reason=reason, through_sample=at_sample,
                            beats=[], heart_rate_bpm=None, new_finalized_beat_count=0),
                self._event("blood_pressure", status="UNAVAILABLE", reason=reason,
                            through_sample=at_sample, alerts_enabled=False)]
        if self.rapid is not None:
            events.append(self._event("ecg_preliminary",status="UNAVAILABLE",reason=reason,
                                      through_sample=at_sample,provisional=True,alerts_enabled=False,beats=[]))
        return events

    def tick(self, *, now=None):
        """Expire readings on source-clock or wall-clock inactivity."""
        now = time.monotonic() if now is None else now
        events = []
        if (self.last_sample_arrival is not None and not self.stream_stale
                and now-self.last_sample_arrival >= self.stream_timeout):
            self.stream_stale = True
            events.append(self._event("stream_status", status="STREAM_STALE", at_sample=self.expected_sample))
            events.extend(self._unavailable("No new synchronized samples", self.expected_sample))
        if (self.last_spo2_arrival is not None and not self.spo2_stale and
                (now-self.last_spo2_arrival >= self.spo2_timeout or
                 (self.expected_sample is not None and
                  self.expected_sample-self.last_spo2_index > self.spo2_timeout*self.fs))):
            self.spo2_stale = True
            events.append(self._event("oxygen_saturation", status="STALE_READING", spo2_percent=None,
                                      at_sample=self.last_spo2_index, notification_level="SENSOR_CHECK",
                                      message="No fresh oxygen reading. Check the sensor; stale data cannot confirm oxygen status."))
        return events

    def feed_packet(self, packet, *, now=None):
        if not isinstance(packet, dict):
            raise ValueError("Expected a JSON object")
        if type(packet.get("fs", self.fs)) is not int or packet.get("fs", self.fs) != self.fs:
            raise ValueError("Sampling rate changed; start a new stream with the correct rate")
        kind = packet.get("type")
        if kind == "samples":
            return self.feed_samples(packet["start_sample"], packet["ecg_1"], packet["ecg_2"], packet.get("ppg"), now=now)
        if kind == "spo2":
            return self.feed_oxygen(packet["sample_index"], packet.get("percent"), packet.get("signal_valid"), now=now)
        if kind == "reset":
            self.reset()
            return [self._event("stream_status", status="SESSION_RESET")]
        raise ValueError("Unknown packet type; expected samples, spo2 or reset")


def _read_lines(source, queue, serial_mode):
    """Reader thread keeps timeout checks active even when input goes silent."""
    try:
        pending = b""
        while True:
            line = source.readline()
            if serial_mode:
                if not line:
                    continue
                pending += line  # serial timeouts can split a JSON line
                if len(pending) > 8_000_000:
                    raise ValueError("Input line exceeds size limit")
                if not pending.endswith(b"\n"):
                    continue
                line, pending = pending, b""
            elif not line:
                break
            queue.put(("line", line, time.monotonic()))
    except Exception as exc:
        queue.put(("error", str(exc), time.monotonic()))
    finally:
        queue.put(("end", None, time.monotonic()))


def main():
    parser = argparse.ArgumentParser(description="Continuous research wristband; JSON Lines input and output")
    parser.add_argument("--fs", type=int, default=125)
    parser.add_argument("--port", help="Optional USB serial port, e.g. COM3; defaults to stdin")
    parser.add_argument("--baud", type=int, default=460800)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--confirm-only", action="store_true", help="Disable optional preliminary classification")
    args = parser.parse_args()
    calibration = json.loads(args.calibration.read_text(encoding="utf-8")) if args.calibration else None
    stream = WristbandStream(fs=args.fs, bp_calibration=calibration, enable_rapid=not args.confirm_only)
    if args.port:
        try:
            import serial
        except ImportError:
            parser.error("Serial mode needs pyserial: python -m pip install pyserial")
        source = serial.Serial(args.port, args.baud, timeout=.25)
    else:
        source = sys.stdin

    def publish(events):
        for event in events:
            print(json.dumps(event, allow_nan=False), flush=True)

    q = Queue(maxsize=64)
    Thread(target=_read_lines, args=(source, q, bool(args.port)), daemon=True).start()
    publish([stream._event("stream_status", status="WAITING_FOR_DEVICE", sampling_rate_hz=stream.fs,
                           rapid_enabled=stream.rapid is not None, rapid_reason=stream.rapid_reason)])
    try:
        while True:
            try:
                kind, data, received = q.get(timeout=.25)
            except Empty:
                publish(stream.tick())
                continue
            if kind == "end":
                publish([stream._event("stream_status", status="INPUT_CLOSED")])
                publish(stream._unavailable("Input closed", stream.expected_sample))
                publish([stream._event("oxygen_saturation", status="UNAVAILABLE", spo2_percent=None)])
                break
            if kind == "error":
                publish([stream._event("error", reason=data)])
                continue
            try:
                if data.strip():
                    publish(stream.feed_packet(json.loads(data), now=received))
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                publish([stream._event("error", reason=str(exc))])
    except KeyboardInterrupt:
        pass
    finally:
        if args.port:
            source.close()


if __name__ == "__main__":
    main()
