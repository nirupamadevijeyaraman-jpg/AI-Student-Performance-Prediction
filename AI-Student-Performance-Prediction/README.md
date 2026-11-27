# AI-Based Student Performance & Placement Prediction

A beginner-friendly machine-learning web app built with Python, Pandas, Scikit-learn and Streamlit.

## Features
- Enter CGPA, attendance, aptitude and technical-skill scores.
- Predict a placement label with a Random Forest classifier.
- View an estimated model probability.
- Get simple improvement suggestions.
- Explore the sample dataset and summary charts.

## Project structure
```text
AI-Student-Performance-Prediction/
├── app.py
├── train_model.py
├── students.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Run locally (Windows)
1. Install Python 3.10 or newer.
2. Extract this project folder.
3. Open the folder in VS Code.
4. Open Terminal → New Terminal.
5. Run:
   ```bash
   python -m pip install -r requirements.txt
   ```
6. Start the app:
   ```bash
   python -m streamlit run app.py
   ```
7. Open the local URL shown in the terminal (usually http://localhost:8501).

The app trains `model.pkl` automatically the first time it starts. You can also train manually:
```bash
python train_model.py
```

## Dataset note
`students.csv` is a small illustrative dataset created only to demonstrate the machine-learning workflow. It is not a validated placement dataset. Model accuracy and predictions are not evidence of real-world hiring outcomes. For a meaningful academic study, replace it with a larger, ethically collected and properly documented dataset.

## Suggested GitHub topics
`machine-learning` `python` `streamlit` `student-analytics` `placement-prediction`
