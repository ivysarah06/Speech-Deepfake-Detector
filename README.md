# Speech Deepfake Detection Using Spectral and Prosodic Features

A speech anti-spoofing system that distinguishes genuine human speech from spoofed (replayed) speech using Constant-Q Cepstral Coefficients (CQCC), Teager-Kaiser Energy Operator (TKEO), and Gaussian Mixture Models (GMM).

## Project Overview

Automatic Speaker Verification (ASV) systems can be vulnerable to replay attacks, where recorded speech is played back to impersonate a genuine speaker.

This project implements a speech deepfake detection system using spectral and energy-based features to identify replayed speech.

The system combines CQCC features with the mean absolute TKEO descriptor and uses two Gaussian Mixture Models to classify audio recordings as genuine or spoofed.

## Objectives

- Extract discriminative speech features using CQCC.
- Incorporate TKEO to capture energy-related characteristics of speech signals.
- Train separate GMM classifiers for genuine and spoofed speech.
- Compare the proposed feature combination against the baseline CQCC-based system.

## Dataset

**ASVspoof 2017 – Replay-Attack Database**

The dataset contains genuine and spoofed speech recordings and is divided into training and development sets.

| Dataset | Genuine | Spoof | Total |
|---|---:|---:|---:|
| Training | 1,507 | 1,507 | 3,014 |
| Development | 760 | 950 | 1,710 |

The training set is used to train the GMM classifiers, while the development set is used for evaluation.

## Methodology

### 1. Constant-Q Cepstral Coefficients (CQCC)

CQCC features are extracted using the Constant-Q Transform (CQT), which provides a logarithmically spaced frequency representation of the audio signal.

The magnitude spectrum is converted into a log-power spectrum, followed by resampling and Discrete Cosine Transform (DCT) to obtain cepstral coefficients.

The CQCC extraction uses the following configuration:

- Number of frequency bins per octave: 96
- Frequency range: Defined relative to the sampling frequency
- Cepstral configuration: ZsdD

The resulting feature representation contains 90 CQCC coefficients per frame.

### 2. Teager-Kaiser Energy Operator (TKEO)

TKEO is incorporated to capture energy-related characteristics of the speech signal.

The mean absolute TKEO value is calculated for each corresponding frame and used as an additional feature alongside CQCC.

### 3. Feature Combination

The two feature representations are combined to form a single feature matrix.

- 90 CQCC coefficients
- 1 mean absolute TKEO descriptor
- Total: 91 features per frame

### 4. Gaussian Mixture Model (GMM)

Two separate GMM classifiers are trained:

- Genuine GMM: Models genuine speech recordings.
- Spoof GMM: Models spoofed speech recordings.

Each GMM uses 512 mixture components with a maximum of 100 iterations.

### 5. Classification

For an input audio recording, the system extracts the combined features and calculates the mean log-likelihood under both trained GMMs.

The classification score is:

**Score = Mean LLK (Genuine) − Mean LLK (Spoof)**

- Positive score: Genuine speech
- Negative score: Spoofed speech

The score represents a difference in model likelihoods and is not a probability.

## Experimental Results

The proposed feature combination was evaluated against the baseline CQCC-based GMM system using the Equal Error Rate (EER) metric.

| Experiment | Development EER |
|---|---:|
| Baseline CQCC + GMM | 11.28% |
| CQCC + Mean Absolute TKEO + GMM (Proposed) | **11.06%** |

The proposed system achieved a lower EER than the baseline, indicating an improvement in distinguishing genuine and spoofed speech on the development set.

## System Architecture

```text
              ASVspoof 2017 Replay-Attack Dataset
                              |
                 +------------+------------+
                 |                         |
            Training Set              Development Set
                 |                         |
                 v                         v
          Feature Extraction        Feature Extraction
                 |                         |
          +------+-------+                 |
          |              |                 |
          v              v                 |
         CQCC      Mean Absolute TKEO      |
          |              |                 |
          +------+-------+                 |
                 |                         |
                 v                         v
        Combined Feature Set       Combined Feature Set
                 |                         |
                 v                         |
           GMM Training                    |
                 |                         |
          +------+-------+                 |
          |              |                 |
          v              v                 |
      Genuine GMM      Spoof GMM           |
          |              |                 |
          +------+-------+                 |
                 |                         |
                 v                         v
           Trained GMM Models <-------------+
                 |
                 v
       Mean Log-Likelihood Scoring
                 |
                 v
       Log-Likelihood Ratio (LLR)
                 |
                 v
       Equal Error Rate (EER) Evaluation
                 |
                 v
          Development EER: 11.06%
```

The architecture illustrates the proposed CQCC and Mean Absolute TKEO feature combination with GMM-based classification, evaluated on the ASVspoof 2017 development set.

## Technologies Used

- **MATLAB R2026a** – Audio feature extraction and GMM processing
- **Python** – Application development and integration
- **Streamlit** – User interface
- **ASVspoof 2017** – Speech replay-attack dataset

## Application

The project includes a Streamlit-based interface that allows users to upload WAV audio recordings and obtain a genuine or spoof classification.

The application uses the trained GMM models and MATLAB-based feature extraction pipeline to generate predictions.

## Installation and Execution

### Prerequisites

- Python 3.12.0
- MATLAB R2026a
- Required MATLAB toolboxes and project dependencies
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/ivysarah06/Speech-Deepfake-Detector.git
cd Speech-Deepfake-Detector
```

### 2. Create a Virtual Environment

```bash
python -m venv speech.venv
```

Activate it on Windows:

```powershell
.\speech.venv\Scripts\Activate.ps1
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure MATLAB

Ensure MATLAB is installed and update the MATLAB executable path in `app_demo.py` if necessary.

Ensure the required CQCC and utility dependencies are available at the paths expected by the application.

### 5. Check the Setup

Run the following batch file from the project directory:

```bash
run_setup_check.bat
```

This checks whether MATLAB and the required dependencies are available.

### 6. Launch the Application

Once the setup checks are complete, run:

```bash
launch_app.bat
```

This launches the Streamlit application using the configured environment.

If the application does not open automatically, visit:

http://localhost:8501

**Note:** The repository includes the pre-trained GMM models (`trained_gmm_models.mat`), so retraining is not required to use the application. Users can directly upload WAV audio recordings for classification.

### 7. Retraining the Models (Optional)

To train the GMM models again or reproduce the experiments, run:

```bash
train_models.bat
```

This requires the appropriate training dataset and MATLAB dependencies.

## Project Structure

```text
Speech_Deepfake_Detector/
│
├── app_demo.py
├── launch_app.bat
├── run_setup_check.bat
├── train_models.bat
├── train_models.m
├── check_setup.m
├── ml_speech.ipynb
├── requirements.txt
├── .gitignore
│
├── matlab/
│   ├── predict_audio.m
│   └── tkeo.m
│
└── models/
    └── trained_gmm_models.mat
```

## Team Members

- Bhavya Emmadi – [GitHub Profile](https://github.com/bhavya8140)
- Ivy Sarah Minj – [GitHub Profile](https://github.com/ivysarah06)
- Jyothika.R – [GitHub Profile](https://github.com/jyothikar2006)

## Acknowledgements

This project uses the ASVspoof 2017 Replay-Attack dataset for research and experimentation in speech anti-spoofing.

