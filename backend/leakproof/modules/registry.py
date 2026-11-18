"""Tiny JSON-backed registry for images and signed issuance records (atomic writes)."""
import json
import os
import tempfile
from pathlib import Path

from leakproof.config import PATHS


class Registry:
    def __init__(self, path=None):
        self.path = Path(path or PATHS.issuance)

    def load(self) -> dict:
        if not self.path.exists():
            return {"version": 1, "images": {}, "issuances": []}
        return json.loads(self.path.read_text())

    def save(self, data: dict):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, indent=2, sort_keys=True)
            os.replace(tmp, self.path)       # atomic on POSIX and Windows
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    # ---- images ----
    def add_image(self, image_id: str, meta: dict):
        data = self.load()
        if image_id in data["images"]:
            raise ValueError(f"image_id '{image_id}' is already registered")
        data["images"][image_id] = meta
        self.save(data)

    def get_image(self, image_id: str):
        return self.load()["images"].get(image_id)

    def images(self) -> dict:
        return self.load()["images"]

    # ---- issuance records ----
    def add_issuance(self, record: dict):
        data = self.load()
        for r in data["issuances"]:
            if r["image_id"] == record["image_id"] and r["recipient_id"] == record["recipient_id"]:
                raise ValueError(
                    f"recipient '{record['recipient_id']}' already has a copy of '{record['image_id']}'")
        data["issuances"].append(record)
        self.save(data)

    def issuances(self, image_id: str = None) -> list:
        recs = self.load()["issuances"]
        return [r for r in recs if image_id is None or r["image_id"] == image_id]
