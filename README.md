# Audio Noise Filtering Project

An audio signal processing project developed for the Signals and Systems course at Sakarya University of Applied Sciences (Spring 2025).

The project aims to reduce unwanted frequency components in noisy audio recordings using classical digital signal processing techniques, without machine learning or deep learning approaches.

## Features

- Frequency-domain analysis using the Fast Fourier Transform (FFT)
- Butterworth IIR filter design (low-pass, high-pass, band-pass, and band-stop)
- Zero-phase filtering
- Batch processing of paired original and noisy audio recordings
- Signal quality evaluation using MSE, SNR, and correlation coefficient
- Waveform, frequency spectrum, and spectrogram visualization

## Technologies

- Python
- NumPy
- SciPy
- Matplotlib
- Pandas
- SoundFile

## Project Structure

```text
SoundFilteringProject/
├── data/
│   ├── original/
│   └── noisy/
├── src/
│   ├── analysis/
│   ├── filters/
│   ├── utils/
│   └── main.py
└── README.md
```

## Getting Started

Run the following commands in PowerShell:

```powershell
git clone https://github.com/silakscu27/SoundFilteringProject.git
cd SoundFilteringProject
python -m pip install numpy scipy matplotlib pandas soundfile
New-Item -ItemType Directory -Force -Path results/plots, results/reports
python -m src.main
```

## Processing Pipeline

1. Analyze the frequency content of noisy recordings.
2. Apply fourth-order Butterworth high-pass (80 Hz) and low-pass (6000 Hz) filters with zero-phase filtering.
3. Compare filtered recordings against their original counterparts.
4. Calculate evaluation metrics and save the resulting audio, plots, and reports in the `results/` directory.
