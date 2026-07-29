from __future__ import annotations

import sys
from types import SimpleNamespace

from packages.ingestion.decisioning import detect_document_features


class _FakePdfPage:
    def __init__(self, text: str, image_count: int = 0) -> None:
        self._text = text
        self.images = [object() for _ in range(image_count)]

    def extract_text(self) -> str:
        return self._text


def test_detect_document_features_extracts_pdf_signals(monkeypatch, tmp_path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n")

    class _FakePdfReader:
        def __init__(self, path: str) -> None:
            assert path == str(pdf_path.resolve())
            self.pages = [
                _FakePdfPage("Abstract\nThis is a text-heavy PDF page with a citation [1].", image_count=1),
                _FakePdfPage("References\nMore extractable text appears on page two."),
            ]

    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=_FakePdfReader))

    features = detect_document_features(str(pdf_path), max_chars=200)

    assert features.extension == "pdf"
    assert features.page_count_hint == 2
    assert features.char_density_hint > 20
    assert features.image_ratio_hint == 0.5
    assert features.ocr_confidence_hint > 0.0
    assert "Abstract" in features.text_sample
    assert features.citation_density > 0.0
    assert features.metadata["pdf_feature_status"] == "ok"
    assert features.metadata["pdf_text_extractable"] is True
    assert features.metadata["pdf_pages_with_images"] == 1


def test_detect_document_features_pdf_without_pypdf_marks_metadata(monkeypatch, tmp_path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n")

    monkeypatch.delitem(sys.modules, "pypdf", raising=False)
    original_import = __import__

    def _fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "pypdf":
            raise ImportError("pypdf unavailable")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", _fake_import)

    features = detect_document_features(str(pdf_path))

    assert features.extension == "pdf"
    assert features.text_sample == ""
    assert features.page_count_hint == 0
    assert features.char_density_hint == 0.0
    assert features.image_ratio_hint == 0.0
    assert features.ocr_confidence_hint == 0.0
    assert features.metadata["pdf_feature_status"] == "pypdf_unavailable"
