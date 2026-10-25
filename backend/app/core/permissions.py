from __future__ import annotations

from enum import StrEnum


class UserPermission(StrEnum):
    ADMIN = "admin"
    USER = "user"


def is_admin(permission: str) -> bool:
    return permission == UserPermission.ADMIN
