"""Create required data directories."""

from pathlib import Path

for d in ["data", "data/uploads", "data/faiss_index", "outputs", "logs"]:
    Path(d).mkdir(parents=True, exist_ok=True)

print("Directories ready.")
