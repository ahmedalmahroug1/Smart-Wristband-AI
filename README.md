# Smart Wristband AI

Research prototype for synchronized two-lead ECG, PPG-based blood-pressure
estimation and independent SpO₂ advisory processing in real time on a host
computer. **Not a clinically validated medical device.**

مشروع تخرج بحثي لمراقبة الإشارات الحيوية من قناتين ECG، وإشارة PPG وقراءة
SpO₂ من الحساس. يتضمن التصنيف الآلي للنبضات وإخراجًا آنيًا، ونماذج تقدير
ضغط الدم، وتقارير الاختبار والتوثيق العلمي.

## Start here

| المطلوب | الملف |
|---|---|
| فهم المشروع كاملاً وكتابة فصول البحث | [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md) |
| المعمارية وتدفق البيانات | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| ربط الهاردوير وتسميات الحقول | [docs/HARDWARE_INTEGRATION.md](docs/HARDWARE_INTEGRATION.md) |
| منهجية البيانات والتدريب والتقييم | [docs/METHODOLOGY.md](docs/METHODOLOGY.md) |
| النتائج الفعلية وحدودها | [docs/RESULTS.md](docs/RESULTS.md) |
| الدراسات السابقة والفجوات | [docs/RELATED_WORK.md](docs/RELATED_WORK.md) |
| إعادة التجارب | [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) |
| تحقق حزمة التسليم | [docs/RELEASE_VERIFICATION.md](docs/RELEASE_VERIFICATION.md) |
| الاقتباس والتراخيص | [docs/REFERENCES.md](docs/REFERENCES.md), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [docs/DATA_AND_MODEL_LICENSES.md](docs/DATA_AND_MODEL_LICENSES.md) |

## Install and verify

Use Python 3.12 (evaluated with 3.12.10). From the repository root:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verify_release.py
~~~

On Linux/macOS, use .venv/bin/python. The verification uses synthetic signals
and checks shipped file integrity and dataflow. It is not a clinical test.
Use only trusted model artifacts; joblib files can execute code when loaded.

## Run

The default is the preserved V2 ECG and V2 pressure research pipeline.

~~~powershell
python wristband_stream.py --port COM3 --baud 460800 --fs 125
~~~

For the V2 ECG with the recommended experimental V4 pressure model:

~~~powershell
python -m experiments_v3.wristband_v3 --ecg v2 --bp v4_selected --port COM3 --baud 460800 --fs 125
~~~

For evaluating the newer, **not default** ECG V3 with the BP V4 candidate:

~~~powershell
python -m experiments_v3.wristband_v3 --ecg v3 --bp v4_selected --port COM3 --baud 460800 --fs 125
~~~

Replace COM3 with the device's actual serial port. Omit --port to read JSON
lines from standard input. Use the Windows bridge if pyserial cannot be
installed: .\run_wristband_serial.ps1 -Port COM3 -Ecg v3 -Bp v4_selected.

## Research results (not clinical accuracy)

| Evaluation | V2 | New candidate |
|---|---:|---:|
| Historical five MIT-BIH records, strict offline binary ECG | 97.95% | V3: 97.96% |
| Historical five, streaming confirmation | 96.67% | V3: 96.90% |
| Independent INCART, 75 records, strict offline binary ECG | 81.08% | V3: 96.03% |
| Independent VitalDB CalFree sampled BP, SBP/DBP MAE | 17.12 / 9.33 mmHg | V4: 13.12 / 8.47 mmHg |
| Same BP test with five simulated reference readings (645 scoring windows) | — | V4: 9.43 / 5.31 mmHg |

V3 remains opt-in because the predefined external abnormal-beat sensitivity
constraint narrowly failed. V4 remains opt-in due to mixed transfer results
and missing real-device validation. The 97.95% result is a historical binary
beat-level benchmark, not a disease or myocardial-infarction diagnosis.
All important external and unfavorable results are included in docs/RESULTS.md.

## Repository layout

Root Python files provide the host and preserved V2 path.
experiments_v3/ contains the alternative ECG and BP implementation;
experiments_bp_v4/ contains the pressure-only improvements. Model and
evaluation artifacts are stored next to their corresponding version.
third_party/ contains the credited Cardia translation and license notices;
historical baseline reports remain separate. Raw datasets, development
feature caches, virtual environments, backups and unrelated files are not
distributed. Hardware firmware and physical-device verification belong to
the hardware team's separate implementation.

## License and safety

Contributor-authored software is MIT; vendored code, datasets and models have
separate terms. See [LICENSE](LICENSE) and the notices above. The software is
for engineering research and education. Pressure outputs are research
estimates; pressure alarms and automatic emergency dispatch are disabled.
Do not use this prototype to make decisions about an individual's treatment.
