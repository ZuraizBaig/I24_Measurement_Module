# I24 Measurement Module

[![PyPI version](https://img.shields.io/pypi/v/i24-measurement-module)](https://pypi.org/project/i24-measurement-module/)
[![Python versions](https://img.shields.io/pypi/pyversions/i24-measurement-module)](https://pypi.org/project/i24-measurement-module/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A Python package for acquisition, streaming, processing, feature extraction, and analysis of EMG and respiratory signals using the HASOMED I24 measurement system.

**Current PyPI release:** `0.1.0`

## Overview

The distribution provides two importable Python packages:

1. **`i24_emg`** — EMG acquisition, preprocessing, feature extraction, and analysis.
2. **`i24_breathing_sensor`** — respiratory signal acquisition, event detection, cycle segmentation, and feature extraction.

The modules separate device acquisition from downstream signal processing and analysis. Hardware-dependent acquisition requires compatible I24 equipment and the ScienceMode4 communication library.

## Installation

Install the published release from PyPI:

```bash
python -m pip install i24-measurement-module
```

Or install a specific version:

```bash
python -m pip install i24-measurement-module==0.1.0
```

## Quick start

Import the packages:

```python
import i24_emg
import i24_breathing_sensor
```

For acquisition examples, configuration details, and API guidance, see the module documentation in this repository:

- [I24 EMG documentation](src/i24_emg/readme_for_i24_emg.txt)
- [I24 breathing sensor documentation](src/i24_breathing_sensor/readmefori24_breathing_sensor.txt)

The repository's `examples/` directory also contains example workflows.

## Package contents

The PyPI distribution includes these packages:

```text
src/
├── i24_emg/
│   ├── acquisition/
│   ├── analysis/
│   ├── emg_tools/
│   └── preprocessing/
└── i24_breathing_sensor/
    ├── acquisition/
    ├── event_detection/
    └── feature_extraction/
```

Development tests, example scripts, measurement data, generated output, and repository-only utilities are not included in the published wheel.

## Requirements

- Python 3.10 or newer.
- NumPy, SciPy, Matplotlib, and pandas.
- ScienceMode4 Python library (`science-mode-4>=0.0.23`) for I24 communication.

Dependencies are installed automatically by pip. Physical I24 hardware is required for hardware-dependent acquisition; importing the packages alone does not require starting a measurement.

## Development

Clone the repository:

```bash
git clone https://github.com/ZuraizBaig/I24_Measurement_Module.git
cd I24_Measurement_Module
```

Create and activate a virtual environment, then install the development dependencies:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Run the test suite:

```bash
python -m pytest
```

## License

This project is distributed under the MIT License. See [LICENSE](LICENSE).

## Links

- [PyPI project page](https://pypi.org/project/i24-measurement-module/)
- [GitHub repository](https://github.com/ZuraizBaig/I24_Measurement_Module)

---

**I24 Measurement Module**  
Biomedical signal acquisition, processing, feature extraction, and analysis with Python.  
Developed by **Zuraiz Baig** for the HASOMED I24 measurement platform.
