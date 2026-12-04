"""Uji angka dokumen & potongan di halaman depan (tidak lagi diketik di HTML)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app as aplikasi  # noqa: E402
from rag_core import statistik  # noqa: E402


def test_simpan_lalu_baca(monkeypatch, tmp_path):
    monkeypatch.setattr(statistik, "BERKAS", tmp_path / "statistik.json")
    statistik.baca.cache_clear()
    assert statistik.baca() is None
    statistik.simpan(160, 9123, "qdrant")
    assert statistik.baca()["dokumen"] == 160
    assert statistik.baca()["potongan"] == 9123
    statistik.baca.cache_clear()


def test_landing_memakai_angka_dari_json(monkeypatch, tmp_path):
    monkeypatch.setattr(statistik, "BERKAS", tmp_path / "statistik.json")
    statistik.simpan(160, 9123, "qdrant")
    html = aplikasi.app.test_client().get("/").get_data(as_text=True)
    assert "di 160 dokumen pertanian" in html
    assert 'data-hitung="160">160<' in html
    assert 'data-hitung="9123">9.123<' in html
    assert "dengan 9.123 potongan dokumen di Qdrant" in html
    assert "153" not in html and "8.576" not in html
    statistik.baca.cache_clear()


def test_landing_tetap_tampil_tanpa_json(monkeypatch, tmp_path):
    monkeypatch.setattr(statistik, "BERKAS", tmp_path / "tidak_ada.json")
    statistik.baca.cache_clear()
    r = aplikasi.app.test_client().get("/")
    assert r.status_code == 200
    assert "mencari jawabannya di dokumen pertanian" in r.get_data(as_text=True)
    statistik.baca.cache_clear()


def test_json_di_repo_sesuai_format():
    statistik.baca.cache_clear()
    data = statistik.baca()
    assert data and data["dokumen"] > 0 and data["potongan"] > data["dokumen"]
