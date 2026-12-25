# 🧠 Automated AI Stress Detection Model
### Multimodal Stress Estimation Using Facial Emotion Recognition & Voice Analysis

---

## 📌 Project Overview

The **Automated AI Stress Detection Model** is a multimodal artificial intelligence project designed to estimate stress-related emotional patterns using facial expressions and voice signals.

Traditional emotion recognition systems generally analyse only one type of input, such as facial images or audio recordings. This project combines both modalities to generate a unified stress estimate.

The system uses two independent deep learning branches:

- **Facial Emotion Recognition:** EfficientNet-B2 with a Convolutional Block Attention Module (CBAM).
- **Voice Emotion Recognition:** A frozen Wav2Vec2 backbone connected to a downstream classifier.

The predicted emotion probabilities are mapped to stress-related weights. A weighted fusion mechanism combines facial and voice information to calculate an overall stress score.

The project also provides a user-facing interface with personalized relaxation suggestions based on the estimated stress category.

**Core Concept:**

Face Analysis + Voice Analysis → Emotion Recognition → Weighted Fusion → Stress Estimation → Relaxation Suggestions

## 🎯 Project Objectives

- Develop an AI-based multimodal emotion recognition system.
- Analyse facial expressions using deep learning.
- Extract emotion-related information from voice recordings.
- Combine visual and acoustic predictions using weighted fusion.
- Generate an interpretable stress estimation score.
- Build an interactive interface for model inference.
- Provide stress-management suggestions based on estimated stress levels.

## 🏗️ System Architecture

The project follows a multimodal deep learning architecture consisting of parallel visual and audio processing pipelines.

### 1. Facial Emotion Recognition

The visual processing branch uses:

- EfficientNet-B2 as the backbone architecture.
- CBAM (Convolutional Block Attention Module) for attention-based feature refinement.
- Facial image preprocessing and face cropping.
- Softmax probability distribution across seven emotion classes.

### 2. Voice Emotion Recognition

The audio processing branch uses:

- Pre-trained Wav2Vec2 transformer backbone.
- Frozen feature extraction layers.
- A downstream classification head.
- Audio waveform processing without requiring speech transcription.
- Emotion probability prediction.

### 3. Multimodal Fusion

Both branches generate independent emotion probability distributions.

The predicted emotions are converted into stress-related numerical values using predefined emotion weights.

The final score combines the two modalities:

**Face Weight = 0.60**

**Voice Weight = 0.40**

### Architecture Workflow

```mermaid
flowchart TD
    A[User Input] --> B[Facial Image / Webcam]
    A --> C[Voice Recording / Microphone]

    B --> D[Face Preprocessing]
    C --> E[Audio Preprocessing]

    D --> F[EfficientNet-B2 + CBAM]
    E --> G[Wav2Vec2 + Classifier]

    F --> H[Facial Emotion Probabilities]
    G --> I[Voice Emotion Probabilities]

    H --> J[Face Stress Mapping]
    I --> K[Voice Stress Mapping]

    J --> L[Weighted Fusion]
    K --> L

    L --> M[Overall Stress Score]

    M --> N[Stress Category]
    N --> O[Personalized Relaxation Suggestions]

    O --> P[Dashboard Results]
```

## 🧠 Deep Learning Models

### 1. Facial Emotion Recognition Model

**Architecture:** EfficientNet-B2 + CBAM

EfficientNet-B2 is used as the primary feature extraction backbone. CBAM enhances the network by applying attention mechanisms to emphasize relevant feature information.

The facial model predicts probabilities across seven emotion categories.

| Emotion Class | Description |
|---|---|
| Angry | Anger-related facial expression |
| Disgust | Disgust-related facial expression |
| Fear | Fear-related facial expression |
| Happy | Happiness-related facial expression |
| Neutral | Neutral facial expression |
| Sad | Sadness-related facial expression |
| Surprise | Surprise-related facial expression |

**Model Weight in Fusion:** 60%

### 2. Voice Emotion Recognition Model

**Architecture:** Wav2Vec2 + Classifier

Wav2Vec2 is used as a pre-trained speech representation model.

The audio processing pipeline extracts useful acoustic representations from voice recordings and passes them to a downstream classifier for emotion prediction.

Key characteristics:

- Pre-trained Wav2Vec2 backbone.
- Frozen feature extraction.
- Downstream classification head loaded from a checkpoint.
- Audio-based emotion recognition.
- No speech transcription required by the described pipeline.

**Model Weight in Fusion:** 40%

## ⚖️ Multimodal Stress Fusion

The project combines facial and voice predictions through a weighted fusion mechanism.

Each predicted emotion is mapped to a predefined stress weight.

For example:

| Emotion | Example Stress Weight |
|---|---:|
| Angry | 0.90 |
| Happy | 0.10 |
| Neutral | Depends on configured mapping |
| Sad | Depends on configured mapping |
| Fear | Depends on configured mapping |

The complete mapping is defined by the project's stress-weight configuration.

### Stress Calculation Formula

Let:

- \(F\) = Facial stress score
- \(V\) = Voice stress score

The final stress score is calculated as:

\[
S = (0.60 \times F) + (0.40 \times V)
\]

Where:

- Facial analysis contributes 60%.
- Voice analysis contributes 40%.

The resulting score is converted into a percentage-style output for presentation.

**Important:** These are predefined heuristic fusion weights, not statistically validated measures of psychological stress.

## ✨ Key Features

### 1. Facial Emotion Recognition
Analyses facial images using EfficientNet-B2 and CBAM.

### 2. Voice Emotion Recognition
Uses Wav2Vec2-based audio feature extraction and classification.

### 3. Multimodal AI Fusion
Combines facial and voice predictions into one overall stress estimate.

### 4. Weighted Stress Scoring
Uses a 60:40 face-to-voice weighting mechanism.

### 5. Multiple Input Methods
Supports facial image/webcam and voice recording/file inputs.

### 6. Interactive AI Interface
Provides an interface for submitting inputs and viewing inference results.

### 7. Personalized Relaxation Suggestions
Provides suggested techniques based on the estimated stress category, including:

- Box Breathing.
- 4-7-8 Breathing.
- Physiological Sigh.
- Relaxation and pacing techniques.

## 💻 Technology Stack

| Technology | Application |
|---|---|
| Python | Core programming |
| PyTorch | Deep learning |
| EfficientNet-B2 | Facial feature extraction |
| CBAM | Attention mechanism |
| Wav2Vec2 | Voice feature extraction |
| Hugging Face | Model ecosystem and deployment |
| Gradio | Interactive model interface |
| NumPy | Numerical operations |
| OpenCV | Computer vision processing |
| Netlify | Dashboard hosting |
| Git & GitHub | Version control |

## 📂 Repository Structure

```text
Automated-AI-Stress-Detection-Model/
│
├── app.py
│
├── requirements.txt
│
├── README.md
│
└── .gitignore
```

The model checkpoints and other supporting resources may be loaded separately depending on the deployment configuration.

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.10 or later.
- Git.
- pip.
- Internet connection for downloading required model dependencies and checkpoints.

### Step 1: Clone the Repository

```bash
git clone https://github.com/AtulCoder09/Automated-AI-Stress-Detection-Model.git

cd Automated-AI-Stress-Detection-Model
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate on Windows:

```bash
venv\Scripts\activate
```

Activate on macOS/Linux:

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
python app.py
```

The application will provide a local or hosted Gradio interface, depending on its configuration.

Open the local URL displayed in your terminal.

## 🔄 Working Process

**Step 1 – Input Collection**

The user provides a facial image or webcam input and/or a voice recording.

**Step 2 – Facial Analysis**

The facial processing branch extracts visual features and generates seven-class emotion probabilities.

**Step 3 – Voice Analysis**

The audio branch extracts speech representations through Wav2Vec2 and generates emotion predictions.

**Step 4 – Emotion-to-Stress Mapping**

The predicted emotion distributions are converted into numerical stress-related values.

**Step 5 – Weighted Fusion**

The system combines facial and audio stress estimates using the predefined 60:40 weighting.

**Step 6 – Result Generation**

An overall stress estimate is generated and displayed through the application.

**Step 7 – Suggested Interventions**

The interface presents relaxation suggestions corresponding to the estimated stress category.

## 🌍 Potential Applications

- Human-computer interaction research.
- Emotion-aware user interfaces.
- Experimental wellness applications.
- Multimodal AI research.
- Educational deep learning projects.
- Human emotion analysis research.

## 🚀 Future Improvements

- Train and validate the model on diverse, representative datasets.
- Evaluate facial and voice models independently.
- Compare weighted fusion against alternative fusion techniques.
- Implement dynamic modality weighting based on input quality.
- Add model explainability using Grad-CAM.
- Improve performance across different lighting and acoustic environments.
- Add historical prediction analysis.
- Improve privacy through local processing and secure input handling.
- Evaluate the model for demographic and environmental biases.

## ⚠️ Limitations & Disclaimer

- Facial expressions and vocal emotions do not directly establish a person's psychological stress level.
- The stress score is an experimental estimate based on predefined emotion mappings.
- The 60:40 fusion weights are heuristic configuration values.
- Predictions can be affected by lighting, recording quality, background noise, and individual differences.
- This project is intended for educational and experimental purposes.
- It is not a clinical diagnostic tool and must not be used as a substitute for professional mental health assessment.

## 🔗 Live Demo

Explore the project:

- **GitHub Repository:** https://github.com/AtulCoder09/Automated-AI-Stress-Detection-Model
- **Dashboard:** https://smart-stress-detection-system.netlify.app/
- **Model Interface:** See the project's Hugging Face deployment link in the repository.

## 👨‍💻 Author

**Atul Kankal**

Mechanical Engineering Graduate | Aspiring Data Analyst | AI & Machine Learning Enthusiast

- GitHub: https://github.com/AtulCoder09
- Project: https://github.com/AtulCoder09/Automated-AI-Stress-Detection-Model
- Website Dashboard: https://smart-stress-detection-system.netlify.app/

## ⭐ Support

If you find this project interesting:

- Give the repository a ⭐ Star.
- Fork the repository.
- Share your suggestions and feedback.
- Contribute to future improvements.

---
