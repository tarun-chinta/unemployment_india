# 📊 Unemployment Analysis with Python

Exploratory data analysis of unemployment in India, focused on regional and temporal trends and the COVID-19 period.

## Dataset

The notebook downloads the public Kaggle **Unemployment in India** dataset automatically using `kagglehub`.

Kaggle dataset:
https://www.kaggle.com/datasets/gokulrajkmv/unemployment-in-india

## Notebook

`Unemployment_Analysis_India.ipynb` performs:

- Dataset download from inside the notebook
- Shape/dtype/null checks
- Data cleaning and datetime conversion
- Region/state-wise average unemployment
- Month-wise trends
- Three-state time series
- Top 10 states
- Correlation heatmap
- Pre-COVID vs COVID/post-COVID comparison
- Written observations and conclusions

## Streamlit deployment

Run locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Deploy `app.py` using Streamlit Community Cloud.

## Project structure

```text
Unemployment_Analysis_India.ipynb
app.py
requirements.txt
README.md
.gitignore
```

## Data source note

The original Kaggle dataset describes monthly unemployment data for Indian states and notes the COVID-lockdown context. The analysis is descriptive and does not claim that COVID alone caused the observed changes.
