# Contributing

Contributions to code, documentation, signal processing and research
reproducibility are welcome. Keep third-party notices intact and cite
original algorithms and datasets. Do not commit raw physiological data,
private calibration files, proprietary hardware files or credentials.

For model changes, use a subject-disjoint train/validation/test design,
freeze test data until model selection is complete, compare the same
windows and beat metrics, preserve existing model artifacts, and report
negative results as well as improvements. Update the documentation and
artifact version/manifest; do not silently change the default release.
Run python verify_release.py and report its outcome.

This project is not a medical device. Do not add or claim clinical
diagnoses or emergency dispatch without appropriate validation.
