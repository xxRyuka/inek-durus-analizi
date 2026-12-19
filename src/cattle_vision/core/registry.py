"""Yeni dedektör, duruş sınıflandırıcı, davranış analizörü ve dışa aktarıcılar için eklenti kayıt defteri."""

from __future__ import annotations

from typing import Callable, Generic, TypeVar

T = TypeVar("T")


class ComponentRegistry(Generic[T]):
    """İsim tabanlı fabrika kayıt defteri (Open/Closed Principle)."""

    def __init__(self, category: str) -> None:
        self._category = category
        self._factories: dict[str, Callable[..., T]] = {}

    def register(self, name: str, factory: Callable[..., T]) -> None:
        key = name.strip().lower()
        if not key:
            raise ValueError(f"{self._category} kayıt adı boş olamaz.")
        self._factories[key] = factory

    def create(self, name: str, *args, **kwargs) -> T:
        key = name.strip().lower()
        if key not in self._factories:
            available = ", ".join(sorted(self._factories)) or "(boş)"
            raise KeyError(f"Bilinmeyen {self._category}: '{name}'. Mevcutlar: {available}")
        return self._factories[key](*args, **kwargs)

    def names(self) -> list[str]:
        return sorted(self._factories.keys())

    def __contains__(self, name: str) -> bool:
        return name.strip().lower() in self._factories
