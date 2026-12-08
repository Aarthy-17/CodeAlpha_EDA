
# ============================================================
# CODEALPHA TASK 2
# NETFLIX DATASET - EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

from pathlib import Path
import re
import warnings

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import binomtest

warnings.filterwarnings("ignore", category=FutureWarning)

# ------------------------------------------------------------
# 1. FILE PATHS AND FOLDER SETUP
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "netflix_titles.csv"

OUTPUT_DIR = BASE_DIR / "outputs"
CHART_DIR = OUTPUT_DIR / "visualizations"

OUTPUT_DIR.mkdir(exist_ok=True)
CHART_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 60)
print("NETFLIX DATASET - EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# ------------------------------------------------------------
# 2. LOAD DATASET
# ------------------------------------------------------------

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}\n"
        "Please place netflix_titles.csv inside the dataset folder."
    )

df = pd.read_csv(DATASET_PATH)

print("\n1. DATASET LOADED SUCCESSFULLY")
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

print("\nFirst 5 records:")
print(df.head())

# ------------------------------------------------------------
# 3. DATASET STRUCTURE
# ------------------------------------------------------------

print("\n2. DATASET STRUCTURE")

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nDataset information:")
df.info()

print("\nStatistical summary:")
print(df.describe(include="all").to_string())

# ------------------------------------------------------------
# 4. MEANINGFUL QUESTIONS
# ------------------------------------------------------------

questions = [
    "Are there more Movies or TV Shows on Netflix?",
    "Which countries produce the most Netflix content?",
    "Which years had the highest number of content releases?",
    "What are the most common genres?",
    "What is the average movie duration?",
    "Which content ratings are most common?",
    "Are there missing values or duplicate records?",
    "How has Netflix content addition changed over time?"
]

print("\n3. QUESTIONS FOR EXPLORATORY ANALYSIS")

for number, question in enumerate(questions, start=1):
    print(f"{number}. {question}")

# ------------------------------------------------------------
# 5. MISSING VALUE ANALYSIS
# ------------------------------------------------------------

print("\n4. MISSING VALUE ANALYSIS")

missing_report = pd.DataFrame({
    "Missing Values": df.isnull().sum(),
    "Missing Percentage": (
        df.isnull().sum() / len(df) * 100
    ).round(2)
})

print(missing_report)

missing_report.to_csv(
    OUTPUT_DIR / "missing_values_report.csv"
)

plt.figure(figsize=(12, 6))
missing_report["Missing Values"].sort_values(
    ascending=False
).plot(kind="bar")

plt.title("Missing Values in Netflix Dataset")
plt.xlabel("Columns")
plt.ylabel("Number of Missing Values")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(CHART_DIR / "missing_values.png")
plt.close()

# ------------------------------------------------------------
# 6. DUPLICATE RECORD ANALYSIS
# ------------------------------------------------------------

print("\n5. DUPLICATE RECORD ANALYSIS")

duplicate_count = df.duplicated().sum()

print("Duplicate records:", duplicate_count)

rows_before = len(df)

df = df.drop_duplicates().copy()

rows_after = len(df)

print("Rows before cleaning:", rows_before)
print("Rows after removing duplicates:", rows_after)

# ------------------------------------------------------------
# 7. DATA CLEANING
# ------------------------------------------------------------

print("\n6. DATA CLEANING")

# Remove unnecessary spaces from text columns
for column in df.columns:
    if df[column].dtype == "object" or str(df[column].dtype) in (
        "str", "string"
    ):
        df[column] = df[column].apply(
            lambda value: value.strip()
            if isinstance(value, str)
            else value
        )

print("Text cleaning completed.")

# Convert date_added into datetime format
df["date_added"] = pd.to_datetime(
    df["date_added"],
    errors="coerce"
)

print("Date conversion completed.")

# Convert release_year into numeric format
df["release_year"] = pd.to_numeric(
    df["release_year"],
    errors="coerce"
)

print("Release year conversion completed.")

# Extract numeric duration
df["duration_numeric"] = pd.to_numeric(
    df["duration"].astype("string").str.extract(
        r"(\d+)"
    )[0],
    errors="coerce"
)

print("Duration extraction completed.")

# Extract year in which Netflix added the title
df["year_added"] = df["date_added"].dt.year

# ------------------------------------------------------------
# 8. MOVIES VS TV SHOWS
# ------------------------------------------------------------

print("\n7. MOVIES VS TV SHOWS")

content_counts = df["type"].value_counts()

print(content_counts)

content_percentages = (
    df["type"].value_counts(normalize=True) * 100
).round(2)

print("\nContent percentages:")
print(content_percentages)

plt.figure(figsize=(7, 7))

plt.pie(
    content_counts,
    labels=content_counts.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Movies vs TV Shows on Netflix")
plt.tight_layout()
plt.savefig(CHART_DIR / "content_type_distribution.png")
plt.close()

# ------------------------------------------------------------
# 9. TOP CONTENT-PRODUCING COUNTRIES
# ------------------------------------------------------------

print("\n8. TOP CONTENT-PRODUCING COUNTRIES")

country_counts = (
    df["country"]
    .dropna()
    .str.split(",")
    .explode()
    .str.strip()
)

top_countries = country_counts.value_counts().head(10)

print(top_countries)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=top_countries.values,
    y=top_countries.index
)

plt.title("Top 10 Content-Producing Countries")
plt.xlabel("Number of Titles")
plt.ylabel("Country")
plt.tight_layout()
plt.savefig(CHART_DIR / "top_countries.png")
plt.close()

# ------------------------------------------------------------
# 10. CONTENT RELEASE YEAR ANALYSIS
# ------------------------------------------------------------

print("\n9. CONTENT RELEASE YEAR ANALYSIS")

release_year_counts = (
    df["release_year"]
    .dropna()
    .astype(int)
    .value_counts()
    .sort_values(ascending=False)
)

print("Top 10 release years:")
print(release_year_counts.head(10))

yearly_releases = (
    df["release_year"]
    .dropna()
    .value_counts()
    .sort_index()
)

plt.figure(figsize=(12, 6))

plt.plot(
    yearly_releases.index,
    yearly_releases.values,
    marker="o"
)

plt.title("Netflix Titles by Release Year")
plt.xlabel("Release Year")
plt.ylabel("Number of Titles")
plt.tight_layout()
plt.savefig(CHART_DIR / "release_year_trend.png")
plt.close()

# ------------------------------------------------------------
# 11. NETFLIX CONTENT ADDITION TREND
# ------------------------------------------------------------

print("\n10. NETFLIX CONTENT ADDITION TREND")

content_added = (
    df["year_added"]
    .dropna()
    .astype(int)
    .value_counts()
    .sort_index()
)

print("Content added by year:")
print(content_added)

plt.figure(figsize=(12, 6))

plt.plot(
    content_added.index,
    content_added.values,
    marker="o"
)

plt.title("Netflix Content Addition Trend")
plt.xlabel("Year Added to Netflix")
plt.ylabel("Number of Titles Added")
plt.tight_layout()
plt.savefig(CHART_DIR / "content_addition_trend.png")
plt.close()

# ------------------------------------------------------------
# 12. MOST COMMON GENRES
# ------------------------------------------------------------

print("\n11. MOST COMMON GENRES")

genre_counts = (
    df["listed_in"]
    .dropna()
    .str.split(",")
    .explode()
    .str.strip()
)

top_genres = genre_counts.value_counts().head(10)

print(top_genres)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=top_genres.values,
    y=top_genres.index
)

plt.title("Top 10 Netflix Genres")
plt.xlabel("Number of Titles")
plt.ylabel("Genre")
plt.tight_layout()
plt.savefig(CHART_DIR / "top_genres.png")
plt.close()

# ------------------------------------------------------------
# 13. MOVIE DURATION ANALYSIS
# ------------------------------------------------------------

print("\n12. MOVIE DURATION ANALYSIS")

movies = df[df["type"] == "Movie"].copy()

movie_durations = movies["duration_numeric"].dropna()

print("\nMovie duration statistics:")
print(movie_durations.describe())

average_duration = movie_durations.mean()

plt.figure(figsize=(10, 6))

sns.histplot(
    movie_durations,
    bins=30,
    kde=True
)

plt.title("Distribution of Movie Durations")
plt.xlabel("Duration in Minutes")
plt.ylabel("Number of Movies")
plt.tight_layout()
plt.savefig(CHART_DIR / "movie_duration_distribution.png")
plt.close()

# ------------------------------------------------------------
# 14. CONTENT RATINGS
# ------------------------------------------------------------

print("\n13. CONTENT RATINGS")

rating_counts = df["rating"].value_counts().head(10)

print(rating_counts)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=rating_counts.values,
    y=rating_counts.index
)

plt.title("Top 10 Netflix Content Ratings")
plt.xlabel("Number of Titles")
plt.ylabel("Rating")
plt.tight_layout()
plt.savefig(CHART_DIR / "content_ratings.png")
plt.close()

# ------------------------------------------------------------
# 15. HYPOTHESIS TESTING
# ------------------------------------------------------------

print("\n14. HYPOTHESIS TESTING")

movie_count = (df["type"] == "Movie").sum()
tv_count = (df["type"] == "TV Show").sum()
total_count = movie_count + tv_count

print("Movies:", movie_count)
print("TV Shows:", tv_count)

print("\nNull Hypothesis (H0):")
print("Movie proportion is 50%.")

print("\nAlternative Hypothesis (H1):")
print("Movie proportion is greater than 50%.")

test_result = binomtest(
    movie_count,
    n=total_count,
    p=0.5,
    alternative="greater"
)

p_value = test_result.pvalue

print("\nP-value:", p_value)

if p_value < 0.05:
    hypothesis_decision = "Reject the null hypothesis."
    hypothesis_conclusion = (
        "There is statistical evidence that Movies "
        "make up more than 50% of titles."
    )
else:
    hypothesis_decision = "Fail to reject the null hypothesis."
    hypothesis_conclusion = (
        "There is not enough statistical evidence "
        "that Movies make up more than 50% of titles."
    )

print("Decision:", hypothesis_decision)
print(hypothesis_conclusion)

# ------------------------------------------------------------
# 16. OUTLIER DETECTION
# ------------------------------------------------------------

print("\n15. OUTLIER DETECTION")

q1 = movie_durations.quantile(0.25)
q3 = movie_durations.quantile(0.75)

iqr = q3 - q1

lower_limit = q1 - 1.5 * iqr
upper_limit = q3 + 1.5 * iqr

outliers = movie_durations[
    (movie_durations < lower_limit) |
    (movie_durations > upper_limit)
]

print("Q1:", q1)
print("Q3:", q3)
print("IQR:", iqr)
print("Lower limit:", lower_limit)
print("Upper limit:", upper_limit)
print("Number of outliers:", len(outliers))

plt.figure(figsize=(10, 5))

sns.boxplot(x=movie_durations)

plt.title("Movie Duration Outlier Detection")
plt.xlabel("Duration in Minutes")
plt.tight_layout()
plt.savefig(CHART_DIR / "movie_duration_outliers.png")
plt.close()

# ------------------------------------------------------------
# 17. DATA QUALITY REPORT
# ------------------------------------------------------------

print("\n16. DATA QUALITY REPORT")

quality_report = pd.DataFrame({
    "Missing Values": df.isnull().sum(),
    "Missing Percentage": (
        df.isnull().sum() / len(df) * 100
    ).round(2)
})

print(quality_report)

total_missing = int(df.isnull().sum().sum())
remaining_duplicates = int(df.duplicated().sum())
missing_release_years = int(df["release_year"].isnull().sum())
missing_movie_durations = int(
    movies["duration_numeric"].isnull().sum()
)
missing_dates = int(df["date_added"].isnull().sum())

print("\nTotal missing cells:", total_missing)
print("Duplicate rows remaining:", remaining_duplicates)
print("Missing release years:", missing_release_years)
print("Missing movie durations:", missing_movie_durations)
print("Missing date_added values:", missing_dates)

quality_report.to_csv(
    OUTPUT_DIR / "data_quality_report.csv"
)

# ------------------------------------------------------------
# 18. SAVE CLEANED DATASET
# ------------------------------------------------------------

cleaned_file = OUTPUT_DIR / "netflix_cleaned.csv"

df.to_csv(cleaned_file, index=False)

print("\nCleaned dataset saved successfully!")

# ------------------------------------------------------------
# 19. SAVE EDA SUMMARY REPORT
# ------------------------------------------------------------

most_common_type = df["type"].mode().iloc[0]

most_common_country = (
    country_counts.mode().iloc[0]
    if not country_counts.empty else "Not available"
)

most_common_release_year = (
    int(df["release_year"].mode().iloc[0])
    if df["release_year"].notna().any()
    else "Not available"
)

most_common_genre = (
    genre_counts.mode().iloc[0]
    if not genre_counts.empty else "Not available"
)

summary = f"""
NETFLIX DATASET - EDA SUMMARY REPORT
====================================

1. DATASET OVERVIEW

Total titles: {len(df)}
Total columns: {len(df.columns)}

2. CONTENT TYPE ANALYSIS

Movies: {movie_count}
TV Shows: {tv_count}

Movie percentage: {movie_count / total_count * 100:.2f}%
TV Show percentage: {tv_count / total_count * 100:.2f}%

3. COUNTRY ANALYSIS

Top content-producing country: {most_common_country}

Top 10 countries:
{top_countries.to_string()}

4. RELEASE YEAR ANALYSIS

Most common release year: {most_common_release_year}

Top 10 release years:
{release_year_counts.head(10).to_string()}

5. CONTENT ADDITION TREND

Titles added by year:
{content_added.to_string()}

6. GENRE ANALYSIS

Most common genre: {most_common_genre}

Top 10 genres:
{top_genres.to_string()}

7. MOVIE DURATION ANALYSIS

Average movie duration: {average_duration:.2f} minutes

Median movie duration: {movie_durations.median():.2f} minutes

Minimum movie duration: {movie_durations.min():.0f} minutes

Maximum movie duration: {movie_durations.max():.0f} minutes

8. CONTENT RATINGS

Top content ratings:
{rating_counts.to_string()}

9. HYPOTHESIS TESTING

P-value: {p_value}

Decision: {hypothesis_decision}

Conclusion: {hypothesis_conclusion}

10. OUTLIER DETECTION

Number of movie duration outliers: {len(outliers)}

11. DATA QUALITY

Total missing cells: {total_missing}
Duplicate rows remaining: {remaining_duplicates}
Missing release years: {missing_release_years}
Missing movie durations: {missing_movie_durations}
Missing date_added values: {missing_dates}

Note:
Statistical outliers are not necessarily incorrect data.
They should be investigated before being removed.

====================================
END OF REPORT
====================================
"""

with open(
    OUTPUT_DIR / "eda_summary_report.txt",
    "w",
    encoding="utf-8"
) as report_file:
    report_file.write(summary)

# ------------------------------------------------------------
# 20. FINAL RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("EDA PROJECT COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nKEY FINDINGS")

print("Total titles:", len(df))
print("Most common content type:", most_common_type)
print("Top content-producing country:", most_common_country)
print("Most common release year:", most_common_release_year)
print("Most common genre:", most_common_genre)
print(
    "Average movie duration:",
    f"{average_duration:.2f} minutes"
)

print("\nGenerated files:")
print("- Missing values report")
print("- Data quality report")
print("- EDA summary report")
print("- Cleaned Netflix dataset")
print("- Visualization charts")

print("\nAll outputs saved successfully!")
print("Output folder:", OUTPUT_DIR)
print("Visualization folder:", CHART_DIR)

print("\nThank you for exploring the Netflix dataset!")
