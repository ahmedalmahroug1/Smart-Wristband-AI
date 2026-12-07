# Reproducibility / إعادة التجارب

The shipped trained artifacts and aggregate reports let collaborators run
inference without downloading any physiological dataset or retraining.
MODEL_MANIFEST.json records original SHA-256 hashes; verify_release.py
checks the hashes and performs software-only replay. The original
development workspace is separate and unchanged.

## Installation

Use Python 3.12 and the root requirements.txt. The evaluated environment
was Python 3.12.10. pyserial is needed only for the direct serial option;
the Windows bridge and stdin work without it. Keep the exact library
versions for artifact compatibility. Only load trusted joblib and
PyTorch model files.

## Data acquisition (optional, several GB)

Respect the source's individual terms; see DATA_AND_MODEL_LICENSES.md.
From the repository root, obtain the public ECG sets:

~~~powershell
python -c "import wfdb; wfdb.dl_database('mitdb', dl_dir='datasets/mitdb')"
python -c "import wfdb; wfdb.dl_database('svdb', dl_dir='datasets/svdb_external')"
python -c "import wfdb; wfdb.dl_database('incartdb', dl_dir='datasets/incartdb')"
python -c "import wfdb; wfdb.dl_database('nstdb', dl_dir='datasets/nstdb')"
~~~

Dataset pages and versions: MIT-BIH 1.0.0, SVDB 1.0.0, INCART 1.0.0,
NSTDB 1.0.0, linked in REFERENCES.md. Use the public WFDB records and
annotation files in the expected directory. To exercise an actual
recording (with simulated PPG and SpO₂), run:

~~~powershell
python verify_release.py --record datasets/mitdb/103
python verify_wristband_stream.py
~~~

For the BP work, acquire the three official VitalDB supplementary
subsets from [PulseDB / Supplementary_Subset_Files](https://github.com/pulselabteam/PulseDB)
or the authors' [Kaggle mirror](https://www.kaggle.com/datasets/weinanwangrutgers/pulsedb-balanced-training-and-testing).
Place these exact MAT files under datasets/pulsedb_v3/:

- VitalDB_CalBased_Test_Subset.mat
- VitalDB_AAMI_Test_Subset.mat
- VitalDB_CalFree_Test_Subset.mat

Keep their published contents and filenames. For the supplemental
PTT-PPG transfer diagnostic, download the fixed clips with
python -m experiments_bp_v4.download_wearable (internet required).

## Model evaluation and training

**Run training in a disposable clone**, not the supplied frozen
handoff, as scripts write new model/report files. If evaluating on test
data repeatedly, do not treat those results as a new independent
holdout. Preserve the original MODEL_MANIFEST.json and reports to
compare provenance.

V2 ECG:

~~~powershell
python train_ecg_improvement.py
python train_ecg_improvement.py --external
python train_rapid_ecg.py
python evaluate_streaming_ecg.py
python evaluate_dual_ecg.py
~~~

V3 ECG: start from the supplied V2 weights, or reproduce them in a
separate clone. Select detection on development data before fitting.

~~~powershell
python -m experiments_v3.select_detector
python -m experiments_v3.train_v3_ecg
python -m experiments_v3.evaluate_v3_ecg --include-noise
python -m experiments_v3.evaluate_v3_stream
python -m experiments_v3.evaluate_incart_stream_sample
python -m experiments_v3.decide
~~~

Pressure model V3, then V4. The V3 training script regenerates the
development-feature cache (not distributed), required for V4. Dataset
processing and model training can take considerable time and memory.

~~~powershell
python -m experiments_v3.train_bp_v3
python -m experiments_bp_v4.train_bp_v4
python -m experiments_bp_v4.bp_wave_model
python -m experiments_bp_v4.train_delta_v4
python -m experiments_bp_v4.evaluate_bp_v4
python -m experiments_bp_v4.evaluate_wearable
~~~

The V4 evaluation checks the frozen V2 BP weight hash against the
manifest rather than requiring the original private backup archive.
V3's selection script checks the three frozen V2 model weights.
The supplied evaluation reports retain their historical backup checks.
Re-training legitimately changes hashes; use a separately versioned
artifact manifest for the new experiment.

## Historical baselines (optional)

The Mazder1 project was evaluated but its code and weights are not
required by the present model, nor are its upstream archives shipped.
To reproduce the frozen historical comparison, fetch the pinned code
and checkpoints separately into the ignored path:

~~~powershell
git clone https://github.com/mazder1/ECG.git mazder1_upstream_sparse
git -C mazder1_upstream_sparse checkout 5c6f995c0a180b83c92c10a3f3e63eef3ad69594
python evaluate_legacy_ecg_corrected.py
~~~

Follow upstream instructions for checkpoints if not included in the
clone. These files are not used by the default or V3 classifiers.
See the historical reports and source notices. The actual V3
classification pipeline depends on WFDB, SciPy, LightGBM and model
weights, and on the retained Cardia translation for candidate detection.

The earlier V2 window-level path can be retrained separately with
smart_wristband_v2.py and the original UCI dataset files:

~~~powershell
python smart_wristband_v2.py --bp-samples PATH_TO_UCI_SAMPLES --mitdb datasets/mitdb --output models_v2
~~~

Do not interpret its historical metrics as the accuracy of the newer
real-time beat-level ECG. The original parts-based BP split cannot
prove person-level separation.
