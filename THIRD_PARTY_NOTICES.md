# Third-party software and research provenance

This is an independent research project that developed its own monitoring,
training and evaluation pipeline using established algorithms and open-source
libraries. It is not a fork of either historical baseline and does not claim
authorship of third-party algorithms.

| Component | Credit and source | Use in this release |
|---|---|---|
| Cardia | Abid Azad, [abid3a/cardia](https://github.com/abid3a/cardia), commit 12e80cadbf4135dfdc75c02cbd831220d626a299, MIT | The translated Numba Pan-Tompkins detector is in [third_party/cardia](third_party/cardia/); its original [license](third_party/cardia/LICENSE) is included. V2 uses its detections; V3 evaluates it alongside XQRS candidates. No Cardia STM32 firmware or pretrained CNN is shipped. |
| Mazder1 ECG | Miłosz Figura, [mazder1/ECG](https://github.com/mazder1/ECG), commit 5c6f995c0a180b83c92c10a3f3e63eef3ad69594, MIT | Fusion and TCN classifiers were historical comparison baselines. Their source and checkpoints are **not required or distributed** here. The optional legacy evaluation can fetch the pinned upstream repository. Its [license](third_party/mazder1/LICENSE) is retained for provenance. |
| WFDB for Python | [MIT-LCP/wfdb-python](https://github.com/MIT-LCP/wfdb-python), MIT | XQRS, waveform and annotation I/O; a pip dependency, not vendored source. |
| LightGBM | [Microsoft/LightGBM](https://github.com/microsoft/LightGBM), MIT | Model library; classifiers/regressors trained by the project using verified data splits. |
| scikit-learn, NumPy, SciPy, PyTorch, Numba and other packages | See each upstream package's license; versions in requirements.txt | Standard external dependencies; their installed environments are not distributed. |

The V2 BP adapter now lives at the root as bp_adapter_v2.py. It was developed
for the project's prior BP model and initially placed in a local Cardia clone.
It does not use Cardia's CNN weights or implement Cardia's firmware.

Dataset and model-artifact terms are separately recorded in
[docs/DATA_AND_MODEL_LICENSES.md](docs/DATA_AND_MODEL_LICENSES.md).
Scientific references are in [docs/REFERENCES.md](docs/REFERENCES.md).
