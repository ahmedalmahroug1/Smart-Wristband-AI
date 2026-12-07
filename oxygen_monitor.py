"""Independent, research-only SpO2 advisory for a wearable host application.

Supply a current saturation reading from a pulse oximeter and, when available,
its stable/valid-signal flag. A single-channel PPG waveform is not an SpO2
measurement. The thresholds are conservative adult prototype advisory levels,
not a validated emergency classifier or a substitute for clinical assessment.

Sources:
https://medlineplus.gov/lab-tests/pulse-oximetry/
https://www.fda.gov/consumers/consumer-updates/pulse-oximeter-basics
https://www.england.nhs.uk/coronavirus/documents/covid-19-standard-operating-procedure-covid-oximetry-home/
https://www.afro.who.int/sites/default/files/Covid-19/Techinical%20documents/GUIDELINES%20FOR%20THE%20USE%20OF%20PULSE%20OXIMETRY%20IN%20MONITORING%20COVID-19%20PATIENTS%20IN%20HBIC.pdf
"""
from __future__ import annotations

import math

NORMAL_LOWER_PERCENT = 95.0
URGENT_UPPER_PERCENT = 92.0
CRITICAL_UPPER_PERCENT = 90.0
TYPICAL_VALIDATION_LOWER_PERCENT = 70.0


def parse_signal_valid(value):
    """Parse an optional sensor-quality flag without treating 'false' as true."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"", "nan", "none", "<na>"}:
        return None
    if text in {"true", "1", "1.0"}:
        return True
    if text in {"false", "0", "0.0"}:
        return False
    raise ValueError("SpO2 signal quality must be true, false, or unknown")


def assess_spo2(spo2_percent=None, *, signal_valid=None):
    """Return a display/advisory status. A normal reading never rules out illness."""
    out = {
        "mode": "RESEARCH_ADVISORY",
        "spo2_percent": None,
        "received_percent": None,
        "status": "UNAVAILABLE",
        "signal_quality": "UNKNOWN",
        "notification_level": "NONE",
        "critical_threshold_percent": CRITICAL_UPPER_PERCENT,
        "urgent_threshold_percent": URGENT_UPPER_PERCENT,
        "typical_lower_percent": NORMAL_LOWER_PERCENT,
        "automatic_emergency_dispatch": False,
        "clinically_validated_on_this_device": False,
        "message": "No current oxygen reading was supplied.",
    }
    symptom_note = (" Do not wait for a reading if there is severe breathing difficulty, "
                    "blue lips, chest pain, or other serious symptoms; seek immediate medical help.")
    try:
        if spo2_percent is None:
            return out
        if isinstance(spo2_percent, bool) or type(spo2_percent).__name__ == "bool_":
            raise ValueError("Boolean value is not an oxygen saturation reading")
        value = float(spo2_percent)
    except (ValueError, TypeError, OverflowError):
        out.update(status="INVALID_READING", notification_level="SENSOR_CHECK",
                   message="Invalid oxygen reading; check the sensor." + symptom_note)
        return out
    if math.isnan(value):
        return out
    if not math.isfinite(value) or not 0 < value <= 100:
        out.update(status="INVALID_READING", notification_level="SENSOR_CHECK",
                   message="Oxygen reading is outside the numeric range or the sensor is disconnected; check the sensor." + symptom_note)
        return out

    out["received_percent"] = value
    try:
        valid = parse_signal_valid(signal_valid)
    except ValueError as exc:
        out.update(status="INVALID_QUALITY_FLAG", notification_level="SENSOR_CHECK",
                   message=str(exc) + ". Verify the reading with a validated oximeter." + symptom_note)
        if value <= URGENT_UPPER_PERCENT:
            out["notification_level"] = "CRITICAL_REVIEW" if value <= CRITICAL_UPPER_PERCENT else "URGENT_REVIEW"
            out["message"] += " The reported low value warrants immediate checking."
        return out

    quality = "SENSOR_REPORTED_VALID" if valid is True else ("INVALID_SIGNAL" if valid is False else "UNCONFIRMED")
    out["signal_quality"] = quality

    if value <= CRITICAL_UPPER_PERCENT:
        level = "CRITICAL_REVIEW"
        status = "CRITICAL_LOW_READING"
        message = ("Very low oxygen reading. Seek immediate medical assessment and verify with a "
                   "validated pulse oximeter as soon as possible; do not delay help if symptomatic.")
    elif value <= URGENT_UPPER_PERCENT:
        level = "URGENT_REVIEW"
        status = "URGENT_LOW_READING"
        message = ("Low oxygen reading. Recheck promptly with a validated pulse oximeter and seek "
                   "urgent medical advice; do not delay help if symptomatic.")
    elif value < NORMAL_LOWER_PERCENT:
        level = "WARNING_RECHECK"
        status = "LOW_READING"
        message = ("Below the typical range. Recheck while resting and contact a healthcare "
                   "professional if the reading remains low or symptoms are present.")
    else:
        level = "NONE"
        status = "TYPICAL_READING_RANGE"
        message = "The supplied reading is within the usual adult reference range, but it does not rule out illness."

    # The FDA's traditional performance range for pulse oximeters starts at
    # 70%. Do not silently discard a very low reported number: verify urgently.
    if value < TYPICAL_VALIDATION_LOWER_PERCENT:
        out.update(status="VERY_LOW_OR_OUT_OF_RANGE", signal_quality="OUTSIDE_TYPICAL_VALIDATION_RANGE",
                   notification_level="CRITICAL_REVIEW",
                   message="Extremely low reported number, outside the typical validated measurement range. "
                   "Verify immediately with a validated oximeter and seek urgent medical assessment." + symptom_note)
        return out

    if valid is False:
        out.update(status="UNRELIABLE_SIGNAL", notification_level=level if level != "NONE" else "SENSOR_CHECK",
                   message="The sensor reports an unreliable signal. No oxygen result can be confirmed. " +
                   (message if level != "NONE" else "Reposition the sensor and obtain a stable reading.") + symptom_note)
        return out

    # Preserve the supplied numeric reading, clearly marked as unconfirmed
    # when the sensor has not provided a quality flag.
    out.update(spo2_percent=value, status=status, notification_level=level,
               message=("Sensor quality is unconfirmed. " if valid is None else "") + message + symptom_note)
    return out
