from pathlib import Path

import pytest

from grzybobranie_ml.licenses import LicenseError, LicenseMap

MAP = LicenseMap.load(
    Path(__file__).resolve().parents[1] / "configs" / "license_map_v1.json"
)


@pytest.mark.parametrize(
    ("label", "url", "spdx", "ui"),
    [
        ("CC0", "https://creativecommons.org/publicdomain/zero/1.0/", "CC0-1.0", True),
        ("CC0", "", "CC0-1.0", True),
        ("CC0 1.0", "", "CC0-1.0", True),
        ("CC BY", "http://creativecommons.org/licenses/by/4.0/", "CC-BY-4.0", True),
        (
            "CC BY",
            "https://creativecommons.org/licenses/by/2.5/ch/",
            "LicenseRef-CC-BY-2.5-CH",
            True,
        ),
        ("CC BY 2.0 DE", "", "LicenseRef-CC-BY-2.0-DE", True),
        (
            "CC BY-NC",
            "https://creativecommons.org/licenses/by-nc/4.0/",
            "CC-BY-NC-4.0",
            False,
        ),
        (
            "CC BY-SA 3.0 DE",
            "https://creativecommons.org/licenses/by-sa/3.0/de/",
            "CC-BY-SA-3.0-DE",
            False,
        ),
        ("CC BY-SA 3.0 PL", "", "LicenseRef-CC-BY-SA-3.0-PL", False),
        ("Public domain", "", "LicenseRef-Public-Domain", False),
        (
            "pd-self",
            "https://commons.wikimedia.org/wiki/File:X.jpg",
            "LicenseRef-PD-self",
            False,
        ),
    ],
)
def test_mapping(label: str, url: str, spdx: str, ui: bool) -> None:
    info = MAP.normalize(label, url)
    assert info.spdx == spdx
    assert info.ui_license_ok is ui
    assert info.train_ok


def test_map_covers_all_28_labels_from_pinned_revision() -> None:
    assert len(MAP.labels) == 28
    assert MAP.version == "license_map_v1"


def test_unversioned_without_url_is_flagged() -> None:
    info = MAP.normalize("CC BY-NC", "")
    assert info.spdx == "LicenseRef-CC-BY-NC-unversioned"
    assert info.version_unknown


def test_unknown_label_fails() -> None:
    with pytest.raises(LicenseError, match="unknown"):
        MAP.normalize("All rights reserved", "")


@pytest.mark.parametrize(
    ("label", "url"),
    [
        ("CC BY", "https://creativecommons.org/licenses/by-nc/4.0/"),
        ("CC BY 4.0", "https://creativecommons.org/licenses/by/3.0/"),
        ("CC BY-SA 3.0 DE", "https://creativecommons.org/licenses/by-sa/3.0/at/"),
        ("CC0", "https://creativecommons.org/licenses/by/4.0/"),
    ],
)
def test_label_url_conflict_fails(label: str, url: str) -> None:
    with pytest.raises(LicenseError, match="conflicts"):
        MAP.normalize(label, url)
