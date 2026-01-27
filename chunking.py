from pathlib import Path
import json
import re

# -----------------------------
# Settings
# -----------------------------
CHUNK_SIZE = 500   # characters per chunk (safe for Kannada)
CHUNK_OVERLAP = 50 # overlap to preserve context

# -----------------------------
# Read cleaned Kannada data
# -----------------------------
input_file = Path("processed/clean_kannada_crime_records.txt")
text = input_file.read_text(encoding="utf-8")

# -----------------------------
# Split records (using separator)
# -----------------------------
records = text.split("-" * 60)

chunks = []
chunk_id = 1

# -----------------------------
# Process each crime record
# -----------------------------
for record in records:
    record = record.strip()
    if not record:
        continue

    # Separate header and description
    parts = record.split("ಅಪರಾಧದ ವಿವರ:")
    header = parts[0].strip()
    description = parts[1].strip() if len(parts) > 1 else ""

    # Split description into chunks
    start = 0
    part_number = 1

    while start < len(description):
        end = start + CHUNK_SIZE
        chunk_text = description[start:end]

        chunk = {
            "chunk_id": chunk_id,
            "content": f"{header}\n\nಅಪರಾಧದ ವಿವರ (ಭಾಗ {part_number}):\n{chunk_text}"
        }

        chunks.append(chunk)

        chunk_id += 1
        part_number += 1
        start += CHUNK_SIZE - CHUNK_OVERLAP

# -----------------------------
# Save chunks to JSON
# -----------------------------
output_dir = Path("chunks")
output_dir.mkdir(exist_ok=True)

output_file = output_dir / "kannada_crime_chunks.json"

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)

print("✅ Kannada text chunking completed")
print(f"📦 Total chunks created: {len(chunks)}")
print(f"📄 Saved to: {output_file}")
