"""Remove two confirmed toy images before freezing the warehouse experiment splits."""
import json
from pathlib import Path
from shutil import copytree

SOURCE = Path("data/forklift-hf")
DESTINATION = Path("data/forklift-curated")
EXCLUDED = {
    "train": "COW60W8PPCQW_jpg.rf.6a9413ebcb209789c7137a9ae4725e04",
    "valid": "I1QKIYWFZQ3D_jpg.rf.ee6f80d70e7bf76af653f28c7bbf7636",
}


def main():
    paths = [
        SOURCE / split / directory / f"{stem}.{extension}"
        for split, stem in EXCLUDED.items()
        for directory, extension in (("images", "jpg"), ("labels", "txt"))
    ]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("Expected source images and labels are missing")
    copytree(SOURCE, DESTINATION)
    for path in paths:
        (DESTINATION / path.relative_to(SOURCE)).unlink()
    provenance = DESTINATION / "source.json"
    metadata = json.loads(provenance.read_text())
    metadata["curation"] = {
        "removed": EXCLUDED,
        "reason": "Same toy forklift and figurine photographed from opposite sides; outside target classes",
        "test_split": "Unchanged from publisher",
    }
    provenance.write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
