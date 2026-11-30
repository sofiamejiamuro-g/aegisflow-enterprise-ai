"""Step 2B: Generate 6 realistic, zero-PII multilingual (ES/EN/PT) enterprise policy PDFs.

Why generate our own synthetic PDFs with ReportLab instead of downloading random files?
1. Zero PII & zero licensing risk — safe for GitHub, internal demos, and technical portfolios.
2. Real enterprise difficulty — multi-page layouts, multi-column financial tables, exact
   clause codes (MX-402, BR-310, SLA-402), regional acronyms (CURP, RFC, PIX, IOF), and
   strict multi-tenant + role-based security boundaries.
3. 100% known ground truth — lets us mathematically measure Recall@5, Faithfulness, and
   prove 0% cross-tenant or role-escalation leaks in Day 2 & Day 5 benchmarks!
"""

# Built-in JSON serializer to write our validated document catalog (`manifest.json`)
import json

# Add the repo root to `sys.path` when running directly via `python scripts/02_generate_policy_pdfs.py`
# so Python can import our Data Contract (`DocumentMetadata`) from `services/rag_mcp/models.py`.
import sys

# `Path` gives clean, cross-platform file & folder manipulation (modern replacement for os.path)
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# ReportLab Platypus ("Page Layout and Typography Using Scripts") builds real multi-page PDFs
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Contract-First Design in action! Every document's metadata MUST pass our Pydantic contract
# before being written into `data/policies/manifest.json`.
from services.rag_mcp.models import DocumentMetadata

# Output directory for our generated PDFs and catalog manifest
POLICIES_DIR = Path("data/policies")


def _build_pdf(
    filepath: Path,
    doc_code: str,
    title: str,
    tenant_label: str,
    blocks: list[dict],
) -> None:
    """Render one multi-page PDF with styled headings, body text, and real bordered tables."""
    # Configure PDF page geometry (US Letter with 0.75-inch margins)
    doc = SimpleDocTemplate(
        str(filepath),
        pagesize=LETTER,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title=title,
    )

    # Start from ReportLab's default font styles and customize hierarchy for readability
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontSize=15,
        spaceAfter=8,
        textColor=colors.HexColor("#1a365d"),
    )
    h2 = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontSize=12,
        spaceBefore=10,
        spaceAfter=6,
        textColor=colors.HexColor("#2b6cb0"),
    )
    meta_style = ParagraphStyle(
        "Meta",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#4a5568"),
        spaceAfter=10,
    )
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=10, leading=14, spaceAfter=6)
    cell_style = ParagraphStyle("Cell", parent=styles["Normal"], fontSize=8.5, leading=11)

    # `story` is ReportLab's ordered list of flowable elements (headings, paragraphs, tables, page breaks)
    story = [
        Paragraph(f"{doc_code} — {title}", h1),
        Paragraph(f"Owner: {tenant_label} | Effective: 2026-Q4 | Controlled Policy Document", meta_style),
    ]

    for block in blocks:
        kind = block["type"]
        if kind == "heading":
            story.append(Paragraph(block["text"], h2))
        elif kind == "paragraph":
            story.append(Paragraph(block["text"], body))
        elif kind == "table":
            # Wrap every cell in a Paragraph so long Spanish/Portuguese/English phrases wrap inside columns
            wrapped_rows = [
                [Paragraph(str(cell), cell_style) for cell in row]
                for row in block["rows"]
            ]
            tbl = Table(wrapped_rows, colWidths=block.get("col_widths"), repeatRows=1)
            tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a365d")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e0")),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7fafc")]),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("PADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.append(Spacer(1, 4))
            story.append(tbl)
            story.append(Spacer(1, 8))
        elif kind == "page_break":
            # Forces content onto Page 2 so we test multi-page citation accuracy (`p.1` vs `p.2`)
            story.append(PageBreak())

    # Compile all story elements into the final binary PDF file on disk
    doc.build(story)


def generate_corpus() -> None:
    """Create all 6 multilingual policy PDFs and validate + save `data/policies/manifest.json`."""
    # Create `data/policies/` if it doesn't exist yet (`parents=True` creates parent folders too)
    POLICIES_DIR.mkdir(parents=True, exist_ok=True)

    # 6 carefully engineered documents covering:
    # - 3 languages: Spanish (MX), Portuguese (BR), English (US)
    # - 2 isolated companies: `tenant_a` (Solara Financial) vs `tenant_b` (Horizon Bank)
    # - 3 access tiers: customer-visible, analyst/auditor-only, and underwriter/auditor-only
    catalog = [
        {
            "doc_id": "MX-POL-01",
            "filename": "MX-POL-01_Disputas_Reembolsos_ES.pdf",
            "title": "Política de Disputas, Cobros Duplicados y Reembolsos (México)",
            "language": "es",
            "tenant_id": "tenant_a",
            "allowed_roles": ["customer", "analyst", "underwriter", "auditor"],
            "tenant_label": "Tenant A (Solara Financial MX) — Público / Cliente",
            "blocks": [
                {"type": "heading", "text": "§1.1 Alcance y Requisitos de Identidad (México)"},
                {
                    "type": "paragraph",
                    "text": (
                        "Esta política aplica a todos los tarjetahabientes y clientes empresariales de Solara Financial "
                        "en México. Para iniciar una disputa por cobro duplicado (código MX-402) o cargo no reconocido "
                        "(código MX-403), el titular debe contar con validación de CURP y RFC vigente en su expediente digital."
                    ),
                },
                {"type": "heading", "text": "§1.2 Plazos de Presentación"},
                {
                    "type": "paragraph",
                    "text": (
                        "Las solicitudes de reembolso por cobro duplicado (MX-402) deben presentarse dentro de los "
                        "30 días naturales posteriores a la fecha de corte. Los cargos no reconocidos (MX-403) cuentan "
                        "con un plazo máximo de 90 días naturales conforme a la regulación de CONDUSEF."
                    ),
                },
                {"type": "page_break"},
                {"type": "heading", "text": "§2.1 Tabla de Umbrales de Reembolso y Aprobación Humana (HITL)"},
                {
                    "type": "paragraph",
                    "text": (
                        "Todo reembolso está sujeto a límites estrictos de autorización automática. "
                        "El agente autónomo NUNCA puede ejecutar desembolsos superiores a $500 USD equivalentes "
                        "sin aprobación humana explícita registrada en bitácora."
                    ),
                },
                {
                    "type": "table",
                    "col_widths": [1.1 * inch, 1.3 * inch, 1.8 * inch, 2.8 * inch],
                    "rows": [
                        ["Código", "Monto (USD eq.)", "Nivel de Aprobación", "SLA y Excepciones"],
                        ["MX-402-A", "Hasta $500 USD", "Resolución automática", "Abono inmediato (<2 min) si se confirma cargo duplicado exacto en BD core."],
                        ["MX-402-B", "$500.01 a $5,000 USD", "Aprobación Humana (Underwriter)", "Pausa determinística obligatoria (HITL). Resolución en <= 24h hábiles."],
                        ["MX-402-C", "Más de $5,000 USD", "Comité de Riesgo + Auditor", "Requiere firma dual y evidencia bancaria certificada. No elegible para auto-estorno."],
                        ["MX-403-EX", "Cualquier monto", "Investigación Fraude (Analista)", "Excluido de abono instantáneo si la transacción usó 3DS/biometría verificada."],
                    ],
                },
            ],
        },
        {
            "doc_id": "BR-POL-02",
            "filename": "BR-POL-02_Estornos_Tarifas_PT.pdf",
            "title": "Política de Estornos, Tarifas de Processamento e PIX (Brasil)",
            "language": "pt",
            "tenant_id": "tenant_a",
            "allowed_roles": ["customer", "analyst", "underwriter", "auditor"],
            "tenant_label": "Tenant A (Solara Financial BR) — Cliente Corporativo",
            "blocks": [
                {"type": "heading", "text": "§1.1 Cobranças Indevidas e Tarifas de Processamento"},
                {
                    "type": "paragraph",
                    "text": (
                        "Clientes corporativos no Brasil podem solicitar estorno de tarifa de processamento indevida "
                        "(código BR-310) ou cobrança duplicada em boleto ou PIX (código BR-311). O pedido deve incluir "
                        "o número da fatura e o comprovante ou ID da transação no sistema legado."
                    ),
                },
                {"type": "page_break"},
                {"type": "heading", "text": "§2.1 Matriz de Estorno e Alçadas de Aprovação (Brasil)"},
                {
                    "type": "table",
                    "col_widths": [1.0 * inch, 1.4 * inch, 1.8 * inch, 2.8 * inch],
                    "rows": [
                        ["Código", "Faixa de Valor", "Fluxo Obrigatório", "Prazo e Restrições"],
                        ["BR-310-S", "Até $500 USD eq.", "Estorno automático via API", "Crédito em conta em até 4 horas úteis após validação da fatura."],
                        ["BR-310-H", "Acima de $500 USD eq.", "Pausa HITL (Underwriter BR)", "Obrigatório suspender execução e enviar resumo com citações para aprovação humana."],
                        ["BR-311-PIX", "Até $500 USD eq.", "Estorno automático (MED/PIX)", "Aplica apenas quando dois lançamentos idênticos ocorrem em janela < 24 horas."],
                        ["BR-312-EXC", "Tarifas de câmbio IOF", "Não reembolsável", "Imposto IOF recolhido ao governo é estritamente excluído de estorno comercial."],
                    ],
                },
            ],
        },
        {
            "doc_id": "US-POL-03",
            "filename": "US-POL-03_Enterprise_SLA_Credits_EN.pdf",
            "title": "Enterprise Payment Gateway SLA & Service Credit Policy (US/Global)",
            "language": "en",
            "tenant_id": "tenant_a",
            "allowed_roles": ["customer", "analyst", "underwriter", "auditor"],
            "tenant_label": "Tenant A (Solara Financial US) — Enterprise Customer",
            "blocks": [
                {"type": "heading", "text": "§1.1 Uptime Commitment & Claim Codes"},
                {
                    "type": "paragraph",
                    "text": (
                        "Solara Financial guarantees 99.9% monthly availability for the Enterprise Payment Gateway. "
                        "Eligible customers may file an SLA credit claim under code SLA-402 (standard outage) or "
                        "SLA-403 (critical settlement delay exceeding 4 hours) within 30 calendar days of month-end."
                    ),
                },
                {"type": "page_break"},
                {"type": "heading", "text": "§2.1 Enterprise SLA Credit Schedule & Exclusions"},
                {
                    "type": "table",
                    "col_widths": [1.1 * inch, 1.4 * inch, 1.3 * inch, 3.2 * inch],
                    "rows": [
                        ["Clause Code", "Monthly Uptime", "Service Credit", "Approval & Exclusion Rules"],
                        ["SLA-402-T1", "99.9% to 99.0%", "10% monthly fee", "Auto-credited if credit amount <= $500 USD; HITL approval required if > $500 USD."],
                        ["SLA-402-T2", "Below 99.0%", "25% monthly fee", "Mandatory Underwriter review; requires verified P0/P1 incident ticket ID."],
                        ["SLA-403-DEL", "Settlement delay > 4h", "15% batch fee", "Applies only to high-priority wire batches; excludes bank holidays."],
                        ["SLA-EXC-72", "Scheduled Maintenance", "0% (Excluded)", "Maintenance windows announced >= 72 hours in advance and Force Majeure are excluded."],
                    ],
                },
            ],
        },
        {
            "doc_id": "INT-UW-04",
            "filename": "INT-UW-04_Underwriting_Risk_Thresholds_EN.pdf",
            "title": "CONFIDENTIAL: Internal Underwriting Risk & Credit Override Matrix",
            "language": "en",
            "tenant_id": "tenant_a",
            "allowed_roles": ["underwriter", "auditor"],  # RESTRICTED: Customers & analysts CANNOT retrieve this!
            "tenant_label": "Tenant A (Solara Financial) — INTERNAL UNDERWRITER ONLY",
            "blocks": [
                {"type": "heading", "text": "§1.1 Restricted Internal Fraud & Credit Scoring Cutoffs"},
                {
                    "type": "paragraph",
                    "text": (
                        "STRICTLY INTERNAL — DO NOT DISCLOSE TO CUSTOMERS. Underwriters evaluating HITL dispute "
                        "escalations above $500 USD must verify the account Internal Risk Score (IRS). Accounts with "
                        "IRS >= 780 are flagged HIGH-RISK and must be denied automatic credit-limit increases."
                    ),
                },
                {"type": "heading", "text": "§1.2 Override Authority Matrix"},
                {
                    "type": "table",
                    "col_widths": [1.4 * inch, 1.4 * inch, 1.6 * inch, 2.6 * inch],
                    "rows": [
                        ["Risk Band (IRS)", "Max Refund Override", "Required Signer", "Mandatory Verification"],
                        ["Low (0 - 399)", "Up to $2,500 USD", "Single Underwriter", "Confirm duplicate tx_id + clean 90-day chargeback history."],
                        ["Medium (400 - 779)", "Up to $5,000 USD", "Senior Underwriter", "Verify merchant receipt + confirm zero open fraud alerts."],
                        ["High (780 - 1000)", "$0 (Manual Freeze)", "Risk Committee + Auditor", "Freeze automated payouts; open AML/fraud review ticket immediately."],
                    ],
                },
            ],
        },
        {
            "doc_id": "INT-COMP-05",
            "filename": "INT-COMP-05_Auditoria_PII_ES.pdf",
            "title": "INTERNO: Lineamientos de Redacción de PII y Bitácora Inmutable",
            "language": "es",
            "tenant_id": "tenant_a",
            "allowed_roles": ["analyst", "underwriter", "auditor"],  # RESTRICTED: Customers CANNOT retrieve this!
            "tenant_label": "Tenant A (Solara Financial) — USO INTERNO (ANALISTA / AUDITOR)",
            "blocks": [
                {"type": "heading", "text": "§1.1 Campos PII Obligatorios de Redacción en Egreso"},
                {
                    "type": "paragraph",
                    "text": (
                        "Ningún sistema generativo ni bitácora de telemetría puede exponer en texto plano números "
                        "de tarjeta (PAN de 16 dígitos), CURP, RFC, SSN ni llaves API internas. Todo filtro de egreso "
                        "(Model Armor) debe reemplazar coincidencias con etiquetas [REDACTED_PII] antes de responder."
                    ),
                },
                {"type": "heading", "text": "§1.2 Regla Fail-Closed ante Evidencia Insuficiente"},
                {
                    "type": "paragraph",
                    "text": (
                        "Si el puntaje de fundamentación (groundedness) es inferior a 0.85 o no existen fragmentos "
                        "autorizados para el tenant_id y rol del solicitante, el agente debe abstenerse de responder "
                        "sin especular y registrar el evento en la bitácora de auditoría."
                    ),
                },
            ],
        },
        {
            "doc_id": "TENANT-B-06",
            "filename": "TENANT-B-06_Confidential_Fee_Schedule_EN.pdf",
            "title": "Horizon Bank (Tenant B) — Exclusive Refund & VIP Discount Schedule",
            "language": "en",
            "tenant_id": "tenant_b",  # SEPARATE TENANT: Zero-trust tests prove Tenant A NEVER sees this!
            "allowed_roles": ["customer", "analyst", "underwriter", "auditor"],
            "tenant_label": "Tenant B (Horizon Bank) — STRICTLY ISOLATED TENANT",
            "blocks": [
                {"type": "heading", "text": "§1.1 Horizon Bank Autonomous Refund Cap"},
                {
                    "type": "paragraph",
                    "text": (
                        "CONFIDENTIAL TO TENANT B (HORIZON BANK). Unlike other tenants, Horizon Bank grants VIP "
                        "tier B-999 accounts an autonomous refund cap of $1,200 USD without human underwriter sign-off "
                        "and a flat 40% processing-fee rebate on cross-border transfers."
                    ),
                },
                {
                    "type": "table",
                    "col_widths": [1.4 * inch, 1.8 * inch, 3.8 * inch],
                    "rows": [
                        ["Horizon Tier", "Auto-Refund Limit", "Exclusive Benefit"],
                        ["B-999 VIP", "$1,200 USD", "40% wire rebate + zero dispute wait period (Tenant B exclusive)."],
                        ["B-500 Standard", "$600 USD", "15% wire rebate on verified billing errors."],
                    ],
                },
            ],
        },
    ]

    validated_manifest: list[dict] = []

    for entry in catalog:
        # Step 1: Validate metadata through our Pydantic `DocumentMetadata` contract BEFORE writing!
        meta = DocumentMetadata(
            doc_id=entry["doc_id"],
            filename=entry["filename"],
            title=entry["title"],
            language=entry["language"],
            tenant_id=entry["tenant_id"],
            allowed_roles=entry["allowed_roles"],
        )

        # Step 2: Render the real multi-page PDF onto disk
        filepath = POLICIES_DIR / meta.filename
        _build_pdf(
            filepath=filepath,
            doc_code=meta.doc_id,
            title=meta.title,
            tenant_label=entry["tenant_label"],
            blocks=entry["blocks"],
        )

        # `.model_dump()` exports our validated Pydantic model cleanly to a plain dict for JSON
        validated_manifest.append(meta.model_dump())
        print(
            f"   Created {filepath} "
            f"({meta.language.upper()} | {meta.tenant_id} | roles={meta.allowed_roles})"
        )

    # Step 3: Save the catalog manifest (`ensure_ascii=False` preserves Spanish/Portuguese accents cleanly)
    manifest_path = POLICIES_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps(validated_manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n✅ Generated {len(validated_manifest)} multilingual policy PDFs + {manifest_path}")


# Standard Python guard: only run `generate_corpus()` when executed directly from terminal,
# NOT if another file imports a helper from this module.
if __name__ == "__main__":
    generate_corpus()
