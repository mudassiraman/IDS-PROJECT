import pandas as pd
import os

#LOAD THE DATASET
csv = "E0.csv"

# Check if file exists
if not os.path.exists(csv):
    print(f"❌ File '{csv}' not found. Make sure it's in the same folder as this script.")
    exit()

df = pd.read_csv(csv)

print("=" * 60)
print("       PREMIER LEAGUE — DATA COLLECTION REPORT")
print("=" * 60)


#FIRST 5 ROWS
print("\n📋 FIRST 5 ROWS OF THE DATASET:")
print("-" * 60)
print(df.head())


#SHAPE (ROWS AND COLUMNS)
print("\n📐 DATASET DIMENSIONS:")
print("-" * 60)
print(f"   Total Rows    : {df.shape[0]}")
print(f"   Total Columns : {df.shape[1]}")


#INFO
print("\n🔍 DATASET INFO (.info()):")
print("-" * 60)
df.info()


#SUMMARY STATISTICS
print("\n📊 SUMMARY STATISTICS (.describe()):")
print("-" * 60)
print(df.describe())


#MISSING VALUES

print("\n❓ MISSING VALUES PER COLUMN:")
print("-" * 60)
missing = df.isnull().sum()
missing_percent = (df.isnull().sum() / len(df)) * 100
missing_report = pd.DataFrame({
    "Missing Count": missing,
    "Missing %": missing_percent.round(2)
})
# Show only columns that have at least 1 missing value
missing_report = missing_report[missing_report["Missing Count"] > 0]

if missing_report.empty:
    print("   ✅ No missing values found in the dataset!")
else:
    print(missing_report)

print(f"\n   Total columns with missing values: {len(missing_report)}")


#STRUCTURED vs UNSTRUCTURED

print("\n🗂️  DATASET TYPE IDENTIFICATION:")
print("-" * 60)
print("   Type     : STRUCTURED")
print("   Reason   : The dataset is organised in rows and columns")
print("              (tabular format) where each row represents a")
print("              single Premier League match and each column")
print("              represents a specific attribute such as teams,")
print("              goals, shots, cards and match result (FTR).")
print("              It has a fixed schema and is stored as a CSV")
print("              file — a classic structured data format.")


#TARGET VARIABLE PREVIEW
print("\n🎯 TARGET VARIABLE — FTR (Full Time Result):")
print("-" * 60)
if "FTR" in df.columns:
    print(df["FTR"].value_counts())
    print("\n   H = Home Win | D = Draw | A = Away Win")
else:
    print("   ⚠️ FTR column not found — check your column names above")


#COLUMN LIST

print("\n📌 ALL COLUMN NAMES:")
print("-" * 60)
for i, col in enumerate(df.columns, 1):
    print(f"   {i:2}. {col}")

