"""Hitung jumlah dokumen dan potongan teks yang ada di Qdrant, lalu simpan ke
rag_core/data/statistik_dokumen.json (angka di halaman depan).

    python scripts/hitung_dokumen.py
"""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from database import vector_db  # noqa: E402
from rag_core import config, statistik  # noqa: E402


def main() -> None:
    per_dokumen, offset = Counter(), None
    while True:
        points, offset = vector_db.get_client().scroll(
            collection_name=config.QDRANT_COLLECTION, limit=1000, offset=offset,
            with_payload=["source"], with_vectors=False,
        )
        for p in points:
            per_dokumen[(p.payload or {}).get("source", "-")] += 1
        if offset is None:
            break

    dokumen, potongan = len(per_dokumen), sum(per_dokumen.values())
    berkas = statistik.simpan(dokumen, potongan, "qdrant")
    print(f"Qdrant: {dokumen} dokumen, {potongan} potongan -> disimpan ke {berkas.name}")


if __name__ == "__main__":
    main()
