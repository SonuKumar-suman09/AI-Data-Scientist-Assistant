# AI Data Scientist Assistant

Signal Studio is an interactive Streamlit data workbench for turning CSV and Excel files into understandable visual analyses, machine-learning experiments, and shareable reports. Its editorial midnight interface uses an original, responsive data-signal illustration and a guided five-step workflow.

## What it helps you do

- Upload CSV and Excel datasets (Excel readers are included in the app dependencies).
- Inspect and clean data before modelling.
- Explore distributions, relationships, and patterns with five interactive Plotly chart types.
- Prepare features through preprocessing, encoding, and scaling.
- Train supported machine-learning models using Scikit-learn and XGBoost.
- Explore model explanations and feature importance with SHAP.
- Export analysis and model results as PDF reports.

> Model quality depends on the dataset, target definition, preprocessing choices, and evaluation method. Review the results before using them to make decisions.

## Technology

| Area | Tools |
|---|---|
| App interface | Streamlit |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn, XGBoost |
| Visualization | Plotly |
| Explainability | SHAP |
| PDF reports | FPDF2 |

The home-screen demo dataset is generated locally, so trying the workflow does not depend on a third-party data host. Uploading a new file clears model results from the previous dataset.

## Run locally

**Requirements:** Python 3.10+ recommended.

```bash
git clone https://github.com/SonuKumar-suman09/AI-Data-Scientist-Assistant.git
cd AI-Data-Scientist-Assistant

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local URL (normally `http://localhost:8501`) when the app starts.

## Live demo

[Open the deployed Streamlit app](https://ai-data-scientist-assistant.streamlit.app/)

## Repository

```text
AI-Data-Scientist-Assistant/
├── app.py
├── requirements.txt
└── README.md
```

## Notes

- Use datasets you are authorized to process; avoid uploading sensitive personal information.
- Treat generated explanations as analytical support, not proof of causation.
- Large datasets and complex models may require additional memory and processing time.

## Author

**Sonu Kumar Suman** · [GitHub](https://github.com/SonuKumar-suman09) · [Portfolio](https://sonu123.vercel.app/)
