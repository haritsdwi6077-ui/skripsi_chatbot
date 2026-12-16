"""Pemanggilan LLM melalui API pihak ketiga.

Endpoint Groq (dan DeepSeek, OpenAI, dll.) kompatibel dengan format OpenAI Chat
Completions, sehingga fungsi di bawah dapat dipakai untuk penyedia lain yang
memakai format yang sama hanya dengan mengganti base_url, api_key, dan model.

generate_detail() juga mencatat waktu respons dan jumlah token, untuk
melaporkan kecepatan sistem pada bab pengujian.
"""

import re
import time

import requests

from rag_core import config


class BatasPemakaianLLM(RuntimeError):
    """Penyedia LLM menolak karena batas pemakaian (HTTP 429) dan jedanya terlalu lama."""


def _jeda_dari_429(response) -> float:
    """Lama tunggu (detik) yang diminta penyedia: header Retry-After atau teks
    "try again in 5.685s" / "1m2.5s" / "250ms" dari Groq. Bawaan 3 detik."""
    try:
        return float(response.headers.get("retry-after"))
    except (TypeError, ValueError):
        pass
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)(ms|s)", response.text or "")
    if m:
        detik = float(m.group(2)) / (1000 if m.group(3) == "ms" else 1)
        return detik + 60 * int(m.group(1) or 0)
    return 3.0


def generate_detail(
    prompt: str,
    system_prompt: str = "",
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    riwayat: list[dict] | None = None,
    seed: int | None = None,
) -> dict:
    """Kirim prompt ke LLM; kembalikan jawaban beserta waktu dan pemakaian token.

    Hasil: {"text", "model", "latency_s", "prompt_tokens", "completion_tokens",
            "reasoning_tokens", "total_tokens"}
    Nilai token bernilai None bila penyedia tidak melaporkannya.
    """
    model = model or config.LLM_MODEL
    base_url = (base_url or config.LLM_BASE_URL).rstrip("/")
    api_key = api_key or config.LLM_API_KEY
    if reasoning_effort is None:
        reasoning_effort = config.LLM_REASONING_EFFORT
    if not api_key:
        raise RuntimeError("LLM_API_KEY belum diatur.")

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    # Giliran percakapan sebelumnya (opsional): [{"question": ..., "answer": ...}]
    for giliran in riwayat or []:
        messages.append({"role": "user", "content": giliran["question"]})
        messages.append({"role": "assistant", "content": giliran["answer"]})
    messages.append({"role": "user", "content": prompt})

    body = {
        "model": model,
        "messages": messages,
        "temperature": config.LLM_TEMPERATURE if temperature is None else temperature,
        "stream": False,
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    # seed hanya dikirim bila diminta (aplikasi web); evaluasi tidak memakainya
    if seed is not None:
        body["seed"] = seed
    if config.LLM_MAX_TOKENS > 0:
        body["max_tokens"] = config.LLM_MAX_TOKENS

    # Gangguan jaringan sesaat diulang maksimal 3 kali. Penolakan karena batas
    # token per menit (HTTP 429) ditunggu sesuai jeda yang diminta penyedia, lalu
    # dicoba lagi selama total tunggu <= LLM_MAKS_TUNGGU_LIMIT. Waktu respons yang
    # dilaporkan hanya dari percobaan yang berhasil, agar pengukuran kecepatan
    # tidak ikut menghitung waktu tunggu.
    gagal_koneksi, ditunggu = 0, 0.0
    while True:
        mulai = time.perf_counter()
        try:
            response = requests.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=body,
                timeout=config.REQUEST_TIMEOUT,
            )
        except (requests.ConnectionError, requests.Timeout) as exc:
            gagal_koneksi += 1
            if gagal_koneksi == 3:
                raise RuntimeError(
                    f"Tidak bisa terhubung ke LLM ({base_url}). "
                    f"Periksa koneksi internet. Detail: {exc}"
                ) from exc
            time.sleep(2 * gagal_koneksi)
            continue
        if response.status_code == 429:
            jeda = _jeda_dari_429(response) + 0.5
            if ditunggu + jeda <= config.LLM_MAKS_TUNGGU_LIMIT:
                time.sleep(jeda)
                ditunggu += jeda
                continue
            raise BatasPemakaianLLM(f"LLM 429 (model={model}): {response.text[:500]}")
        break
    latency = time.perf_counter() - mulai
    if not response.ok:
        raise RuntimeError(f"LLM {response.status_code} (model={model}): {response.text[:500]}")

    data = response.json()
    usage = data.get("usage") or {}
    detail = usage.get("completion_tokens_details") or {}
    return {
        "text": data["choices"][0]["message"].get("content") or "",
        "model": model,
        "latency_s": round(latency, 3),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": detail.get("reasoning_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }


def generate(prompt: str, system_prompt: str = "", **kwargs) -> str:
    """Versi ringkas: hanya mengembalikan teks jawaban."""
    return generate_detail(prompt, system_prompt=system_prompt, **kwargs)["text"]
