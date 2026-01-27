import pandas as pd
from pathlib import Path

# -----------------------------
# Load CSV
# -----------------------------
df = pd.read_csv("data/UdupiCrimeData.csv")

# -----------------------------
# Replace missing values
# -----------------------------
df = df.fillna("ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ")

# -----------------------------
# Convert Day of Week (numeric → Kannada)
# -----------------------------
day_map = {
    0: "ಭಾನುವಾರ",
    1: "ಸೋಮವಾರ",
    2: "ಮಂಗಳವಾರ",
    3: "ಬುಧವಾರ",
    4: "ಗುರುವಾರ",
    5: "ಶುಕ್ರವಾರ",
    6: "ಶನಿವಾರ"
}

df["Day of Week"] = df["Day of Week"].map(day_map)

# -----------------------------
# Convert Time of Day (numeric → Kannada)
# -----------------------------
time_map = {
    0.0: "ಬೆಳಿಗ್ಗೆ",
    1.0: "ಮಧ್ಯಾಹ್ನ",
    2.0: "ರಾತ್ರಿ",
    "ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ": "ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ"
}

df["Time of Day"] = df["Time of Day"].map(time_map)

# -----------------------------
# Combine Date
# -----------------------------
df["Date"] = (
    df["Day"].astype(str) + "-" +
    df["Month"].astype(str) + "-" +
    df["Year"].astype(str)
)

# -----------------------------
# Create clean text records
# -----------------------------
clean_records = []

for idx, row in df.iterrows():
    record = f"""
ಅಪರಾಧ ದಾಖಲೆ {idx + 1}

ಅಪರಾಧದ ವಿಧ: {row['Crime Type']}
ಸ್ಥಳ: {row['Location']}
ದಿನಾಂಕ: {row['Date']}
ವಾರದ ದಿನ: {row['Day of Week']}
ಸಮಯ: {row['Time of Day']}

ಅಪರಾಧದ ವಿವರ:
{row['Crime Description']}
""".strip()

    clean_records.append(record)

# -----------------------------
# Save cleaned text
# -----------------------------
output_dir = Path("processed")
output_dir.mkdir(exist_ok=True)

output_file = output_dir / "clean_kannada_crime_records.txt"

with open(output_file, "w", encoding="utf-8") as f:
    for rec in clean_records:
        f.write(rec + "\n\n" + "-" * 60 + "\n\n")

print("✅ Kannada crime data cleaned successfully")
print(f"📄 Output saved at: {output_file}")
