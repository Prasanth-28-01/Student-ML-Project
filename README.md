# Student ML Project

Predicts a student's math score from gender, ethnicity, parental education,
lunch type, test preparation course, and reading and writing scores.

**Live app:** https://student-ml-project-5kanunckredpltlcfcvd7v.streamlit.app/

## Project structure
- `notebook/` - EDA notebook and dataset
- `src/components/` - data ingestion, transformation and model training
- `src/pipeline/` - prediction pipeline
- `app.py` - Flask app
- `streamlit_app.py` - Streamlit app

## Run locally
    pip install -r requirements.txt
    streamlit run streamlit_app.py

## Note
The dataset is synthetic and was generated for practice.
