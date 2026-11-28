# AI-Powered Customer Feedback Analyzer

A beginner-to-intermediate capstone project using Machine Learning, NLP, and an Artificial Neural Network (ANN).

## Live Demo
- [Customer Feedback Analyzer · Streamlit](https://customer-feedback-analyzer-hfoaxqj6gusin3gczga6y4.streamlit.app/)

## What it predicts
For a customer feedback message, the app predicts:
1. **Sentiment:** Positive, Neutral, or Negative
2. **Complaint type:** one of the categories in the dataset
3. **Priority:** Low, Medium, or High

## Dataset
- File: `data/customer_feedback.csv`
- Shape: 30,000 rows × 9 columns
- Text input: `feedback_text`
- Targets: `sentiment`, `complaint_type`, `priority`
- Other columns include feedback ID, channel, customer type, order value, and days as customer.

## Folder structure
```text
customer-feedback-analyzer/
├── data/
│   └── customer_feedback.csv
├── notebooks/
│   └── customer_feedback_analysis.ipynb
├── models/                       # generated after training
├── reports/                      # metrics and charts generated after training
├── screenshots/                  # add screenshots of your running app here
├── app.py
├── train_models.py
├── requirements.txt
└── README.md
```

## Setup on Windows / VS Code

Open this folder in VS Code. Open **Terminal → New Terminal** and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, open a Command Prompt terminal and run:
```bat
.venv\Scripts\activate.bat
```

## Train models
Make sure the virtual environment is active, then run:

```powershell
python train_models.py
```

The script:
- checks the dataset and performs basic cleaning,
- creates distribution charts,
- trains TF-IDF + Logistic Regression pipelines for all three targets,
- evaluates models using accuracy, precision, recall, F1-score, and confusion matrices,
- runs a small GridSearchCV for the sentiment model,
- trains a Keras ANN for priority prediction,
- saves trained models under `models/` and reports under `reports/`.

Training (especially GridSearchCV and TensorFlow) may take several minutes. Keep the terminal open until it finishes.

## Run the web app
After training completes:

```powershell
python -m streamlit run app.py
```

Streamlit will show a local URL, usually `http://localhost:8501`. Open it in your browser.

## Evaluation and limitations
- The train/test split is stratified and uses a fixed random seed for reproducibility.
- TF-IDF is fit inside each training pipeline to avoid fitting the traditional model's vocabulary on test text.
- The ANN uses a separate TF-IDF vectorizer fitted only on its training text.
- Model outputs are predictions, not guaranteed facts. Review important complaints manually.
- Do not claim a particular accuracy before running the code. Use the generated files in `reports/` to report actual results.

## Troubleshooting
- **`python` not recognized:** install Python 3.11 or 3.12 and enable “Add Python to PATH”.
- **Activation error:** use the Command Prompt activation command above.
- **ModuleNotFoundError:** activate `.venv`, then run `python -m pip install -r requirements.txt`.
- **Model files missing:** run `python train_models.py` before starting the app.
- **TensorFlow installation fails:** check Python version and architecture; use a supported 64-bit Python version.

## Deliverables
- Dataset, training script, app, notebook, dependencies, and README are included.
- Run training to generate model files, metrics, and confusion-matrix charts.
- Add your own screenshots to `screenshots/` after running the application.
