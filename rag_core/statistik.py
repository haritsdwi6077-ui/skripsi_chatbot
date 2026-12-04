"""Jumlah dokumen dan potongan teks yang ditampilkan di halaman depan.

Angka disimpan di rag_core/data/statistik_dokumen.json, ditulis otomatis oleh
scripts/ingest.py dan scripts/hitung_dokumen.py, jadi tidak perlu diketik
ulang di landing.html setiap kali dokumen rujukan ditambah.
"""

import json
from datetime import date
from functools import lru_cache
from pathlib import Path

BERKAS = Path(__file__).resolve().parent / "data" / "statistik_dokumen.json"


@lru_cache(maxsize=1)
def baca() -> dict | None:
    """{"dokumen": 159, "potongan": 9008, ...} atau None bila berkas belum ada."""
    try:
        data = json.loads(BERKAS.read_text(encoding="utf-8"))
        return {**data, "dokumen": int(data["dokumen"]), "potongan": int(data["potongan"])}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def simpan(dokumen: int, potongan: int, asal: str) -> Path:
    data = {"dokumen": int(dokumen), "potongan": int(potongan), "asal": asal,
            "diperbarui": date.today().isoformat()}
    BERKAS.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    baca.cache_clear()
    return BERKAS
