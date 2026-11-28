"""Normalize raw manifest licence labels to SPDX identifiers (versioned map in configs/)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Unversioned CC-BY / CC-BY-NC / CC-BY-SA from iNaturalist with no usable URL → 4.0.
INATURALIST_CC40_FAMILIES = frozenset({"CC-BY", "CC-BY-NC", "CC-BY-SA"})
INATURALIST_CC_DEFAULT_VERSION = "4.0"

_CC_URL = re.compile(
    r"creativecommons\.org/(?P<kind>licenses/[a-z-]+|publicdomain/zero)"
    r"/(?P<version>\d+\.\d+)(?:/(?P<jur>[a-z]{2}))?/?",
    re.IGNORECASE,
)


class LicenseError(ValueError):
    """Unknown licence label or a conflict between label and licence URL."""


@dataclass(frozen=True)
class LicenseInfo:
    raw: str
    family: str
    version: str | None
    jurisdiction: str | None
    spdx: str
    version_unknown: bool
    ui_license_ok: bool
    train_ok: bool
    version_assumed: bool = False


@dataclass(frozen=True)
class LicenseMap:
    version: str
    families: dict[str, dict[str, Any]]
    labels: dict[str, dict[str, Any]]
    spdx_listed_ports: frozenset[str]

    @classmethod
    def load(cls, path: str | Path) -> LicenseMap:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(doc)

    @classmethod
    def from_dict(cls, doc: dict[str, Any]) -> LicenseMap:
        families = dict(doc["families"])
        labels = dict(doc["labels"])
        for label, entry in labels.items():
            if entry.get("family") not in families:
                raise LicenseError(
                    f"label {label!r} uses unknown family {entry.get('family')!r}"
                )
        return cls(
            version=str(doc["version"]),
            families=families,
            labels=labels,
            spdx_listed_ports=frozenset(doc.get("spdx_listed_ports", [])),
        )

    def normalize(
        self, raw: str, url: str | None, source: str | None = None
    ) -> LicenseInfo:
        label = (raw or "").strip()
        entry = self.labels.get(label)
        if entry is None:
            raise LicenseError(f"unknown licence label {label!r}")
        family = entry["family"]
        fam = self.families[family]
        version = entry.get("version")
        jur = entry.get("jurisdiction")

        kind = fam.get("cc_url_kind")
        match = _CC_URL.search(url or "") if kind else None
        if match:
            url_kind = match.group("kind").lower()
            if url_kind != kind:
                raise LicenseError(
                    f"label {label!r} ({kind}) conflicts with licence URL {url!r}"
                )
            url_version = match.group("version")
            url_jur = match.group("jur").upper() if match.group("jur") else None
            if version is not None and version != url_version:
                raise LicenseError(
                    f"label {label!r} version conflicts with licence URL {url!r}"
                )
            if jur is not None and url_jur is not None and jur != url_jur:
                raise LicenseError(
                    f"label {label!r} jurisdiction conflicts with licence URL {url!r}"
                )
            version = url_version
            jur = jur or url_jur

        version_assumed = False
        if "spdx" in fam:
            spdx = str(fam["spdx"])
            version_unknown = False
        else:
            if version is None and fam.get("default_version"):
                version = str(fam["default_version"])
            # Data-agent answer (28.11): unversioned CC labels from iNaturalist
            # without a usable license_url are treated as version 4.0.
            if (
                version is None
                and (source or "").strip() == "inaturalist"
                and family in INATURALIST_CC40_FAMILIES
            ):
                version = INATURALIST_CC_DEFAULT_VERSION
                version_assumed = True
            if version is None:
                spdx = f"LicenseRef-{family}-unversioned"
                version_unknown = True
            else:
                spdx = f"{family}-{version}"
                version_unknown = False
                if jur:
                    spdx = f"{spdx}-{jur}"
                    if spdx not in self.spdx_listed_ports:
                        spdx = f"LicenseRef-{spdx}"

        return LicenseInfo(
            raw=label,
            family=family,
            version=version,
            jurisdiction=jur,
            spdx=spdx,
            version_unknown=version_unknown,
            ui_license_ok=bool(fam.get("ui")),
            train_ok=bool(fam.get("train")),
            version_assumed=version_assumed,
        )
