# Speech Processing Pipeline - Cepstral Feature Extraction & Phoneme Detection

## Project Structure
```
.
├── mfcc_manual.py # Manual MFCC feature extraction
├── leakage_snr.py # Spectral leakage & SNR analysis
├── voiced_unvoiced.py # Voiced/Unvoiced boundary detection
├── phonetic_mapping.py # Wav2Vec2 model validation
├── mini_dataset/ # Dataset with 300 WAV files (organized by command words)
└── q1_report.pdf # Technical report\
└── requirements.txt
```
## Quick Start

### 1. Install Dependencies
Make sure uv package manager is installed
```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### 2. MFCC Feature Extraction:
```bash
python mfcc_manual.py
```

### 3. Spectral Leakage Analysis:
```bash
python leakage_snr.py
```

### 4. Voiced/Unvoiced Detection:
```bash
python voiced_unvoiced.py
```

### 5. Validation with Wav2Vec2:
```bash
python phonetic_mapping.py
```