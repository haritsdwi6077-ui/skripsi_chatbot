"""Aplikasi web tanya jawab hama dan penyakit padi (Flask, di-deploy di Vercel).

Menggantikan app.py versi Streamlit. Aplikasi ini bersifat stateless: tidak ada
dokumen yang diproses saat runtime, hanya pencarian ke Qdrant Cloud dan
pemanggilan LLM.

Mode jawaban dipilih per pertanyaan lewat field "mode":
    "rag" (bawaan) : LLM + RAG, jawaban dari dokumen rujukan
    "llm"          : LLM saja tanpa retrieval (pembanding penelitian)
Pilihan mode di halaman web bisa disembunyikan dengan TAMPILKAN_MODE=0,
misalnya saat aplikasi dipakai petani dan bukan untuk demo penelitian.
"""

import os


from flask import Flask, jsonify, redirect, render_template, request, url_for

from rag_core import config, engine, llm, saran, statistik

app = Flask(__name__)


@app.template_filter("angka")
def angka_id(n: int) -> str:
    """9008 -> "9.008" (pemisah ribuan pakai titik)."""
    return f"{int(n):,}".replace(",", ".")


TAMPILKAN_MODE = os.environ.get("TAMPILKAN_MODE", "1").strip() != "0"
ASET_VERSI = "2026-11-24b"   # ubah bila CSS/JS di static/ diganti, agar browser memuat versi baru
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 60 * 60 * 24 * 7


@app.get("/")
def landing():
    # Alamat lama seperti /?mode=llm tetap diarahkan ke halaman tanya jawab
    if request.args.get("mode") or request.args.get("q"):
        return redirect(url_for("tanya", **request.args))
    return render_template("landing.html", versi=ASET_VERSI, jumlah=statistik.baca())


@app.get("/tanya")
def tanya():
    return render_template("index.html", tampilkan_mode=TAMPILKAN_MODE, versi=ASET_VERSI)


@app.get("/api/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "llm": config.LLM_MODEL,
            "modes": ["rag", "llm"] if TAMPILKAN_MODE else ["rag"],
            "embedding": config.EMBEDDING_MODEL,
            "collection": config.QDRANT_COLLECTION,
            "gaya_jawaban": config.GAYA_JAWABAN,
        }
    )


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Pertanyaan tidak boleh kosong."}), 400

    riwayat = []
    for g in (data.get("history") or [])[-engine.MAKS_RIWAYAT:]:
        if isinstance(g, dict):
            riwayat.append({"question": str(g.get("question") or "")[:500],
                            "answer": str(g.get("answer") or "")})

    mode = "llm" if (data.get("mode") == "llm" and TAMPILKAN_MODE) else "rag"

    try:
        if mode == "llm":
            hasil = engine.answer_tanpa_rag(question, riwayat=riwayat)
        else:
            hasil = engine.answer(question, riwayat=riwayat,
                                  percakapan=config.PAHAMI_PERTANYAAN)
    except llm.BatasPemakaianLLM:
        # Batas token per menit layanan LLM (Groq) tercapai dan jedanya terlalu lama
        app.logger.exception("Batas pemakaian LLM tercapai")
        return jsonify({"error": "Tanya Padi sedang menerima banyak pertanyaan. "
                                 "Tunggu sekitar satu menit, lalu kirim ulang pertanyaan Anda."}), 429
    except Exception:  # noqa: BLE001
        # Rincian galat hanya dicatat di log server, tidak ditampilkan ke pengguna
        app.logger.exception("Gagal memproses pertanyaan")
        return jsonify({"error": "Maaf, terjadi gangguan saat memproses pertanyaan. "
                                 "Silakan kirim ulang beberapa saat lagi."}), 500

    pertanyaan_mandiri = hasil.get("pertanyaan_mandiri", question)
    # Tafsiran hanya ditampilkan untuk pertanyaan lanjutan (ada riwayat), agar
    # pertanyaan pertama terasa seperti mengobrol biasa tanpa catatan tambahan.
    tafsiran = pertanyaan_mandiri if (riwayat and hasil.get("jenis") != "sapaan") else question
    usulan = []
    if config.TAMPILKAN_SARAN and hasil.get("jenis") not in ("sapaan", "di_luar_cakupan"):
        # Saran pertanyaan lanjutan (aturan, tanpa LLM); lihat rag_core/saran.py
        usulan = saran.saran_lanjutan(pertanyaan_mandiri, hasil["answer"])
    # Nomor rujukan diurutkan ulang 1, 2, 3, ... agar jumlah dan nomor sumber
    # yang tampil cocok (hanya untuk tampilan; hasil evaluasi tidak berubah)
    jawaban, dikutip = engine.nomori_ulang_sitasi(hasil["answer"], hasil["contexts"])
    hasil = {**hasil, "answer": jawaban, "contexts": dikutip}
    return jsonify(
        {
            "answer": hasil["answer"],
            "mode": mode,
            "sources": engine.sumber_dikutip(hasil["answer"], hasil["contexts"]),
            # Judul, halaman, dan tautan yang bisa diklik; lihat rag_core/sumber.py
            "sources_detail": engine.sumber_dikutip_rinci(hasil["answer"], hasil["contexts"]),
            "standalone_question": tafsiran,
            "timing": hasil.get("timing", {}),
            "suggestions": usulan,
        }
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)

