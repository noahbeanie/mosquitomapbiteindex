"""Package version must match the citation metadata."""
import re
import unittest
from pathlib import Path

import mosquitomap

ROOT = Path(__file__).resolve().parents[1]
CITATION = ROOT / "CITATION.cff"


def citation_version() -> str:
    text = CITATION.read_text(encoding="utf-8")
    match = re.search(r'^version:\s*["\']?([^"\'\n#]+)', text, re.MULTILINE)
    if not match:
        raise AssertionError("CITATION.cff is missing a version field")
    return match.group(1).strip()


class TestPackageVersion(unittest.TestCase):
    def test_version_matches_citation(self):
        self.assertEqual(mosquitomap.__version__, citation_version())
