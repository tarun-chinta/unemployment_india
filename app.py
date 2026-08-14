import os
import glob
import shutil
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="India Unemployment Analysis",
    page_icon="📊",
    layout="wide"
)

sns.set_theme(style="whitegrid")

@st.cache_data
def load_data():
    # Prefer a local CSV included in the repository.
    candidates = [
        "unemployment_india.csv",
        *glob.glob("*.csv")
    ]

    source = next((f for f in candidates if os.path.exists(f)), None)

    # If the CSV is not present, download it automatically from Kaggle.
    if source is None:
        import kagglehub
        folder = kagglehub.dataset_download("gokulrajkmv/unemployment-in-india")
        files = glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True)
        if not files:
            raise FileNotFoundError("Could not find a CSV in the Kaggle dataset.")
        source = files[0]
        shutil.copy2(source, "unemployment_india.csv")

    df = pd.read_csv(source)
    df.columns = df.columns.str.strip()

    rename_map = {}
    for col in df.columns:
        normalized = col.lower().replace(" ", "").replace("_", "")
        if normalized == "region":
            rename_map[col] = "State"
        elif normalized == "date":
            rename_map[col] = "Date"
        elif "estimatedunemploymentrate" in normalized:
            rename_map[col] = "Unemployment Rate"
        elif "estimatedemployed" in normalized:
            rename_map[col] = "Estimated Employed"
        elif "estimatedlabourparticipationrate" in normalized:
            rename_map[col] = "Labour Participation Rate"
        elif normalized == "region.1" or normalized == "region1":
            rename_map[col] = "Region"

    df = df.rename(columns=rename_map)
    if "Region" not in df.columns:
        df["Region"] = "Unknown"

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)

    for col in ["Unemployment Rate", "Estimated Employed", "Labour Participation Rate"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.drop_duplicates()
    df = df.dropna(subset=["State", "Date", "Unemployment Rate", "Labour Participation Rate"])

    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Month Name"] = df["Date"].dt.month_name()

    return df

df = load_data()

st.title("📊 Unemployment Analysis — India")
st.caption("Exploratory analysis of regional and temporal unemployment patterns.")

st.sidebar.header("Filters")

states = sorted(df["State"].unique())
selected_states = st.sidebar.multiselect(
    "Select states for the time series",
    states,
    default=states[:3] if len(states) >= 3 else states
)

min_date = df["Date"].min().date()
max_date = df["Date"].max().date()

date_range = st.sidebar.date_input(
    "Date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if isinstance(date_range, tuple) and len(date_range) == 2:
    filtered = df[
        (df["Date"].dt.date >= date_range[0]) &
        (df["Date"].dt.date <= date_range[1])
    ].copy()
else:
    filtered = df.copy()

col1, col2, col3 = st.columns(3)
col1.metric("Records", f"{len(filtered):,}")
col2.metric("States", f"{filtered['State'].nunique():,}")
col3.metric(
    "Average unemployment",
    f"{filtered['Unemployment Rate'].mean():.2f}%"
)

st.subheader("State-wise average unemployment")

state_avg = (
    filtered.groupby("State")["Unemployment Rate"]
    .mean()
    .sort_values(ascending=False)
)

st.dataframe(
    state_avg.rename("Average Unemployment Rate (%)").round(2),
    use_container_width=True
)

fig, ax = plt.subplots(figsize=(10, 6))
top10 = state_avg.head(10).sort_values()
ax.barh(top10.index, top10.values)
ax.set_xlabel("Average Unemployment Rate (%)")
ax.set_title("Top 10 States by Average Unemployment Rate")
st.pyplot(fig)
plt.close(fig)

st.subheader("Monthly unemployment trend")

month_avg = (
    filtered.groupby("Month")["Unemployment Rate"]
    .mean()
    .reindex(range(1, 13))
)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(month_avg.index, month_avg.values, marker="o")
ax.set_xticks(range(1, 13))
ax.set_xlabel("Month")
ax.set_ylabel("Average Unemployment Rate (%)")
ax.set_title("Average Unemployment Rate by Month")
st.pyplot(fig)
plt.close(fig)

st.subheader("Time series — selected states")

if selected_states:
    ts = (
        filtered[filtered["State"].isin(selected_states)]
        .groupby(["Date", "State"])["Unemployment Rate"]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(13, 6))
    for state in selected_states:
        temp = ts[ts["State"] == state]
        ax.plot(temp["Date"], temp["Unemployment Rate"], marker="o", label=state)

    ax.axvline(pd.Timestamp("2020-03-01"), linestyle="--", label="COVID period begins")
    ax.set_xlabel("Date")
    ax.set_ylabel("Unemployment Rate (%)")
    ax.set_title("Unemployment Rate Over Time")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)
else:
    st.warning("Select at least one state.")

st.subheader("Correlation heatmap")

corr = filtered[
    ["Unemployment Rate", "Estimated Employed", "Labour Participation Rate"]
].corr()

fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
ax.set_title("Correlation Between Key Indicators")
st.pyplot(fig)
plt.close(fig)

st.subheader("Pre-COVID vs COVID/Post-COVID")

pre = filtered[filtered["Date"] < "2020-03-01"]
post = filtered[filtered["Date"] >= "2020-03-01"]

comparison = pd.DataFrame({
    "Period": ["Pre-COVID", "COVID/Post-COVID"],
    "Average Unemployment Rate (%)": [
        pre["Unemployment Rate"].mean(),
        post["Unemployment Rate"].mean()
    ],
    "Average Labour Participation Rate (%)": [
        pre["Labour Participation Rate"].mean(),
        post["Labour Participation Rate"].mean()
    ]
})

st.dataframe(comparison.round(2), use_container_width=True)

fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(
    data=comparison,
    x="Period",
    y="Average Unemployment Rate (%)",
    ax=ax
)
ax.set_title("Pre-COVID vs COVID/Post-COVID Unemployment")
st.pyplot(fig)
plt.close(fig)
