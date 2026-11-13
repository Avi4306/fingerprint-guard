import re
from abc import ABC, abstractmethod
from functools import lru_cache
from pathlib import Path

from app.core.config import settings

_KEY_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-./]{0,254}$")


class StorageBackend(ABC):
    """
    Storage interface. Implement S3/GCS later by subclassing this,
    without touching any caller.
    """

    @abstractmethod
    def put(self, key: str, data: bytes) -> None: ...

    @abstractmethod
    def get(self, key: str) -> bytes: ...

    @abstractmethod
    def delete(self, key: str) -> None: ...


class LocalStorage(StorageBackend):
    def __init__(self, root: Path) -> None:
        self._root = root.resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        if not _KEY_PATTERN.match(key) or ".." in key:
            raise ValueError(f"Invalid storage key: {key!r}")
        path = (self._root / key).resolve()
        if self._root not in path.parents:
            raise ValueError("Storage key escapes the storage root")
        return path

    def put(self, key: str, data: bytes) -> None:
        path = self._resolve(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def get(self, key: str) -> bytes:
        return self._resolve(key).read_bytes()

    def delete(self, key: str) -> None:
        self._resolve(key).unlink(missing_ok=True)


@lru_cache
def get_storage() -> StorageBackend:
    return LocalStorage(settings.storage_root)
