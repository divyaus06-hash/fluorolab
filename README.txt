FLUOROLAB - FLUORIDE ADSORPTION ML WEB APP

FILES
- app.py: Streamlit website application
- data/coconut_GTMAC_CCD_30runs.csv: the 30-run training dataset
- requirements.txt: Python packages needed

RUN ON WINDOWS
1. Install Python (3.10-3.12 recommended).
2. Extract this ZIP file.
3. Open Command Prompt in the extracted Fluoride_Interface_App folder.
4. Create a virtual environment (recommended):
   py -m venv .venv
   .venv\Scripts\activate
5. Install packages:
   pip install -r requirements.txt
6. Start the website:
   streamlit run app.py
7. A browser tab should open automatically. If not, open the Local URL shown in Command Prompt (usually http://localhost:8501).

IMPORTANT SCIENTIFIC SCOPE
The included ML model is trained only on 30 CCD observations for GTMAC-modified coconut fibre. It uses four process inputs: pH, adsorbent dosage, initial fluoride concentration and contact time. Material descriptors (cellulose, hemicellulose, lignin, pectin, ash, BET area, pHpzc, zeta potential and modification loading) are collected as research metadata only; they do not currently affect the prediction. Predictions for other adsorbents are deliberately withheld.

The Material library saves entries locally to material_library_entries.csv in the app folder. Back up this file if you add records.
