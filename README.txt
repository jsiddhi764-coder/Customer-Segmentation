# Customer Segmentation & Association Mining Dashboard

## Requirements
- Python 3.10 or newer
- VS Code

## Setup
1. Extract this ZIP file.
2. Open the extracted folder in VS Code.
3. Open Terminal > New Terminal.
4. (Recommended) Create a virtual environment:
   - Windows: `py -m venv .venv`
   - PowerShell: `.venv\Scripts\Activate.ps1`
5. Install packages:
   `py -m pip install -r requirements.txt`
6. Run:
   `py -m streamlit run app.py`
7. A browser tab will open with the dashboard. If it does not, copy the Local URL shown in the terminal into your browser.

## Dashboard features
- K-Means clustering with 3 or more segments
- PCA cluster scatter plot
- Segment profile table and charts
- Apriori association rules (default support 0.01, confidence 0.50)
- Business recommendations
- CSV download of association rules

## Dataset note
The app generates a reproducible synthetic retail dataset so it runs immediately without downloading a dataset. For a real project, replace `create_sample_data()` with your own anonymised customer and transaction data.
