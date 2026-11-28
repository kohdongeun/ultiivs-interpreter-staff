"""Domain glossaries for the interpreter (Korean / Indonesian / English).

The glossary is rendered into the system prompt in a fixed order so the
prompt is byte-identical across requests, which keeps the prompt cache warm.
"""

from typing import Literal

Domain = Literal["it", "ai", "trade", "concert"]

DOMAIN_NAMES: dict[str, str] = {
    "it": "IT / Software",
    "ai": "Artificial Intelligence",
    "trade": "International Trade",
    "concert": "Concerts / Live Events",
}

# Each entry: (Korean, Indonesian, English, note)
GLOSSARY: dict[str, list[tuple[str, str, str, str]]] = {
    "it": [
        ("클라우드", "komputasi awan / cloud", "cloud", ""),
        ("서버", "server", "server", ""),
        ("데이터베이스", "basis data", "database", ""),
        ("배포", "penerapan / deployment", "deployment", "releasing software to production"),
        ("유지보수", "pemeliharaan", "maintenance", ""),
        ("보안 취약점", "kerentanan keamanan", "security vulnerability", ""),
        ("방화벽", "firewall", "firewall", ""),
        ("인증", "autentikasi", "authentication", ""),
        ("권한 부여", "otorisasi", "authorization", ""),
        ("API", "API", "API", "keep as API in all languages"),
        ("오픈소스", "sumber terbuka / open source", "open source", ""),
        ("버그", "bug / galat", "bug", ""),
        ("패치", "patch / tambalan", "patch", ""),
        ("가동 시간", "waktu aktif / uptime", "uptime", ""),
        ("장애", "gangguan / insiden", "outage / incident", ""),
        ("백업", "cadangan / backup", "backup", ""),
        ("마이그레이션", "migrasi", "migration", ""),
        ("구독형 서비스", "layanan berlangganan", "subscription service (SaaS)", ""),
        ("사용자 인터페이스", "antarmuka pengguna", "user interface (UI)", ""),
        ("요구사항 정의서", "dokumen spesifikasi kebutuhan", "requirements specification", ""),
    ],
    "ai": [
        ("인공지능", "kecerdasan buatan", "artificial intelligence (AI)", ""),
        ("머신러닝", "pembelajaran mesin", "machine learning", ""),
        ("딥러닝", "pembelajaran mendalam", "deep learning", ""),
        ("대규모 언어 모델", "model bahasa besar", "large language model (LLM)", ""),
        ("생성형 AI", "AI generatif", "generative AI", ""),
        ("학습 데이터", "data pelatihan", "training data", ""),
        ("미세 조정", "penyetelan halus / fine-tuning", "fine-tuning", ""),
        ("추론", "inferensi", "inference", "model serving, not logical reasoning"),
        ("프롬프트", "prompt", "prompt", ""),
        ("토큰", "token", "token", ""),
        ("환각", "halusinasi", "hallucination", "AI producing false information"),
        ("파라미터", "parameter", "parameter", ""),
        ("신경망", "jaringan saraf", "neural network", ""),
        ("임베딩", "embedding", "embedding", ""),
        ("검색 증강 생성", "generasi berbasis pengambilan (RAG)", "retrieval-augmented generation (RAG)", ""),
        ("에이전트", "agen", "agent", ""),
        ("컴퓨터 비전", "visi komputer", "computer vision", ""),
        ("자연어 처리", "pemrosesan bahasa alami", "natural language processing (NLP)", ""),
        ("GPU", "GPU", "GPU", ""),
        ("AI 윤리", "etika AI", "AI ethics", ""),
    ],
    "trade": [
        ("수출", "ekspor", "export", ""),
        ("수입", "impor", "import", ""),
        ("신용장", "letter of credit (L/C)", "letter of credit (L/C)", ""),
        ("선하증권", "konosemen / bill of lading", "bill of lading (B/L)", ""),
        ("원산지 증명서", "surat keterangan asal (SKA)", "certificate of origin (C/O)", ""),
        ("관세", "bea masuk / tarif", "tariff / customs duty", ""),
        ("통관", "kepabeanan / customs clearance", "customs clearance", ""),
        ("본선인도조건", "FOB (Free On Board)", "FOB (Free On Board)", "Incoterms"),
        ("운임보험료포함조건", "CIF (Cost, Insurance and Freight)", "CIF (Cost, Insurance and Freight)", "Incoterms"),
        ("견적서", "penawaran harga / quotation", "quotation", ""),
        ("발주서", "pesanan pembelian (PO)", "purchase order (PO)", ""),
        ("상업송장", "faktur komersial", "commercial invoice", ""),
        ("포장명세서", "daftar kemasan", "packing list", ""),
        ("최소 주문 수량", "jumlah pesanan minimum (MOQ)", "minimum order quantity (MOQ)", ""),
        ("납기", "tenggat pengiriman", "delivery date / lead time", ""),
        ("선적", "pengapalan", "shipment", ""),
        ("자유무역협정", "perjanjian perdagangan bebas", "free trade agreement (FTA)", "Korea-Indonesia CEPA also relevant"),
        ("포괄적 경제동반자협정", "IK-CEPA", "Comprehensive Economic Partnership Agreement (CEPA)", ""),
        ("독점 대리점", "distributor eksklusif", "exclusive distributor", ""),
        ("계약서", "kontrak / perjanjian", "contract / agreement", ""),
    ],
    "concert": [
        ("공연", "pertunjukan / konser", "performance / concert", ""),
        ("리허설", "gladi resik", "rehearsal", ""),
        ("사운드 체크", "cek suara", "sound check", ""),
        ("무대 감독", "manajer panggung", "stage manager", ""),
        ("세트리스트", "daftar lagu", "setlist", ""),
        ("앙코르", "encore", "encore", ""),
        ("팬미팅", "fan meeting", "fan meeting", ""),
        ("응원봉", "lightstick", "lightstick", ""),
        ("떼창", "nyanyi bersama penonton", "fan sing-along", ""),
        ("매진", "tiket habis terjual", "sold out", ""),
        ("스탠딩석", "area berdiri", "standing area", ""),
        ("지정석", "kursi bernomor", "reserved seating", ""),
        ("입장 대기열", "antrean masuk", "entry queue", ""),
        ("굿즈", "merchandise / merch", "merchandise (merch)", ""),
        ("인이어 모니터", "in-ear monitor", "in-ear monitor (IEM)", ""),
        ("음향 엔지니어", "teknisi suara", "sound engineer", ""),
        ("조명 감독", "penata cahaya", "lighting director", ""),
        ("백스테이지", "belakang panggung", "backstage", ""),
        ("하이터치회", "acara hi-touch", "hi-touch event", "K-pop fan event"),
        ("안전 요원", "petugas keamanan", "security staff", ""),
    ],
}


def render_glossary() -> str:
    """Render all domains as a stable Markdown table block."""
    parts: list[str] = []
    for domain in ("it", "ai", "trade", "concert"):
        parts.append(f"### {DOMAIN_NAMES[domain]} [{domain}]")
        parts.append("| Korean | Indonesian | English | Note |")
        parts.append("|---|---|---|---|")
        for ko, id_, en, note in GLOSSARY[domain]:
            parts.append(f"| {ko} | {id_} | {en} | {note} |")
        parts.append("")
    return "\n".join(parts).rstrip() + "\n"
