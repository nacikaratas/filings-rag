"""Generate the demo corpus: fictional annual reports and KAP-style disclosures as real PDFs.

Every company and figure here is synthetic. The PDFs are committed to data/filings/ so the API image and CI
never need this script (or reportlab, or a Turkish-capable font); it is kept to show exactly how they were made.

Usage:  python tools/make_corpus.py [--out ../data/filings] [--font C:/Windows/Fonts/arial.ttf]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

DISCLAIMER = {
    "turkish": "Bu belge filings-rag demosu için üretilmiş kurgusal bir belgedir. Tüm şirketler ve rakamlar sentetiktir.",
    "english": "Fictional document generated for the filings-rag demo. All companies and figures are synthetic.",
}


SECTION_PAGE_BREAKS = {2, 4, 6}


@dataclass
class Section:
    heading: str
    paragraphs: list[str] = field(default_factory=list)
    table: list[list[str]] | None = None
    after_table: list[str] = field(default_factory=list)


@dataclass
class Filing:
    slug: str
    company: str
    title: str
    fiscal_year: int
    doc_type: str  # annual_report | material_event
    language: str  # turkish | english
    running_header: str
    sections: list[Section]


def ledgerline(year: int, f: dict[str, str]) -> Filing:
    return Filing(
        slug=f"ledgerline-{year}-faaliyet-raporu",
        company="Ledgerline Holding A.Ş.",
        title=f"{year} Yılı Faaliyet Raporu",
        fiscal_year=year,
        doc_type="annual_report",
        language="turkish",
        running_header=f"Ledgerline Holding A.Ş. · {year} Faaliyet Raporu",
        sections=[
            Section(
                "1. Genel Bakış",
                [
                    f"Ledgerline Holding A.Ş., kurumsal müşterilere muhasebe, ödeme ve stok yönetimi yazılımları sunan bir teknoloji grubudur. Şirketin merkezi İstanbul'dadır; {year} yılı sonunda grup genelinde {f['employees']} çalışan istihdam edilmiştir.",
                    f"Grup üç faaliyet bölümünde örgütlenmiştir: Bulut Muhasebe, Ödeme Hizmetleri ve ERP Danışmanlığı. {year} yılında aktif kurumsal müşteri sayısı {f['customers']} seviyesine ulaşmıştır.",
                ],
            ),
            Section(
                "2. Yönetim Kurulu Başkanının Mesajı",
                [
                    f"Değerli paydaşlarımız, {year} yılı Ledgerline için disiplinli büyüme yılı oldu. Hasılatımız bir önceki yıla göre %{f['rev_growth']} artarak {f['revenue']} milyon TL'ye yükseldi. Bu büyümenin en önemli kaynağı abonelik gelirlerimizdeki artış oldu.",
                    f"Yıl boyunca maliyet tarafında verimlilik programımızı sürdürdük. FAVÖK marjımız {f['ebitda_margin_text']} Yönetim kurulu olarak sermaye dağıtımında temkinli politikamızı koruyoruz.",
                    f"{f['chair_extra']}",
                ],
            ),
            Section(
                "3. Finansal Özet",
                [
                    "Aşağıdaki tablo, grubun konsolide finansal göstergelerini milyon TL cinsinden özetlemektedir.",
                ],
                table=[
                    ["Gösterge (milyon TL)", str(year), str(year - 1), "Değişim"],
                    ["Hasılat", f["revenue"], f["revenue_prev"], f"%{f['rev_growth']}"],
                    ["Brüt kâr", f["gross"], f["gross_prev"], f"%{f['gross_growth']}"],
                    ["FAVÖK", f["ebitda"], f["ebitda_prev"], f"%{f['ebitda_growth']}"],
                    ["Net dönem kârı", f["net"], f["net_prev"], f"%{f['net_growth']}"],
                    ["Net borç", f["net_debt"], f["net_debt_prev"], f"%{f['debt_change']}"],
                ],
                after_table=[
                    f"Net dönem kârındaki değişim ağırlıklı olarak {f['net_driver']} kaynaklanmaktadır. Faaliyetlerden elde edilen nakit akışı {f['ocf']} milyon TL olarak gerçekleşmiştir.",
                ],
            ),
            Section(
                "4. Faaliyet Bölümleri",
                [
                    f"Bulut Muhasebe bölümü, grup hasılatının %{f['cloud_share']}'sini oluşturmuştur. Yıllık yinelenen gelir (ARR) {f['arr']} milyon TL'ye ulaşmış, müşteri kaybı oranı (churn) %{f['churn']} olarak ölçülmüştür.",
                    f"Ödeme Hizmetleri bölümünde işlenen toplam ödeme hacmi {f['tpv']} milyar TL olmuştur. Bölüm, {f['payments_note']}",
                    f"ERP Danışmanlığı bölümü {f['erp_projects']} yeni proje tamamlamıştır. Proje teslim süresinin ortalaması {f['erp_weeks']} hafta olmuştur.",
                ],
            ),
            Section(
                "5. Risk Yönetimi",
                [
                    f"Grubun karşılaştığı başlıca riskler kur riski, faiz riski, siber güvenlik riski ve müşteri yoğunlaşması riskidir. {f['fx_text']}",
                    f"Siber güvenlik alanında {f['cyber_text']} Bilgi güvenliği yönetim sistemimiz ISO 27001 standardına göre belgelendirilmiştir.",
                    f"En büyük on müşterinin toplam hasılat içindeki payı %{f['top10']} olarak gerçekleşmiştir. Tek bir müşterinin payı %{f['top1']} seviyesini aşmamaktadır.",
                ],
            ),
            Section(
                "6. Sürdürülebilirlik",
                [
                    f"Grubun kapsam 1 ve kapsam 2 sera gazı emisyonları {year} yılında toplam {f['emissions']} ton CO2e olarak hesaplanmıştır. Veri merkezlerimizde kullanılan elektriğin %{f['renewable']}'i yenilenebilir kaynaklardan sağlanmıştır.",
                    f"Kadın çalışanların toplam çalışanlar içindeki oranı %{f['women']}, yönetim kademesindeki oranı ise %{f['women_mgmt']} seviyesindedir. Çalışan başına yıllık eğitim süresi {f['training']} saattir.",
                ],
            ),
            Section(
                f"7. {year + 1} Yılı Beklentileri",
                [
                    f"{year + 1} yılı için yönetimin beklentisi, hasılatın %{f['guide_rev']} aralığında artmasıdır. FAVÖK marjının %{f['guide_margin']} bandında gerçekleşmesi öngörülmektedir.",
                    f"Planlanan yatırım harcaması (CAPEX) {f['capex']} milyon TL'dir. {f['outlook_extra']}",
                ],
            ),
            Section(
                "8. Bağlı Ortaklıklar",
                ["Grubun konsolidasyona dahil edilen bağlı ortaklıkları ve sahiplik oranları aşağıdadır."],
                table=[
                    ["Bağlı ortaklık", "Faaliyet alanı", "Sahiplik oranı"],
                    ["Ledgerline Bulut Yazılım A.Ş.", "Bulut muhasebe", "%100"],
                    ["Ledgerline Ödeme Hizmetleri A.Ş.", "Ödeme kuruluşu", f"%{f['pay_owner']}"],
                    ["Defterhane Danışmanlık Ltd. Şti.", "ERP danışmanlığı", f"%{f['erp_owner']}"],
                    *f["extra_subs"],
                ],
            ),
        ],
    )


LEDGERLINE_2025: dict[str, Any] = {
    "employees": "1.240",
    "customers": "8.950",
    "rev_growth": "18,4",
    "revenue": "4.820,5",
    "revenue_prev": "4.071,4",
    "ebitda_margin_text": "%21,3 olarak gerçekleşti ve hedeflediğimiz %20 seviyesinin üzerinde kaldı.",
    "chair_extra": "Yılın en önemli stratejik adımı, Defterhane Danışmanlık'taki payımızı %51'den %80'e çıkarmamız oldu. Bu işlem, ERP danışmanlığı kabiliyetimizi grubun merkezine taşıyor.",
    "gross": "2.651,3",
    "gross_prev": "2.198,6",
    "gross_growth": "20,6",
    "ebitda": "1.026,8",
    "ebitda_prev": "838,7",
    "ebitda_growth": "22,4",
    "net": "512,9",
    "net_prev": "433,0",
    "net_growth": "18,5",
    "net_debt": "740,2",
    "net_debt_prev": "905,6",
    "debt_change": "-18,3",
    "net_driver": "abonelik gelirlerindeki artıştan ve finansman giderlerinin azalmasından",
    "ocf": "868,4",
    "cloud_share": "57",
    "arr": "2.910,0",
    "churn": "4,1",
    "tpv": "38,6",
    "payments_note": "yıl içinde 2.300 yeni üye işyeri kazanmış ve işlem başına ortalama komisyon oranını %0,92 seviyesinde korumuştur.",
    "erp_projects": "64",
    "erp_weeks": "11",
    "fx_text": "Döviz cinsinden yükümlülüklerin %70'i vadeli işlem sözleşmeleriyle korunmaktadır; bu oran bir önceki yıl %55 idi.",
    "cyber_text": "yıl içinde müşteri verisini etkileyen hiçbir ihlal yaşanmamıştır; bağımsız sızma testleri üç kez tekrarlanmıştır.",
    "top10": "23,5",
    "top1": "4",
    "emissions": "3.420",
    "renewable": "78",
    "women": "44",
    "women_mgmt": "36",
    "training": "38",
    "guide_rev": "15-20",
    "guide_margin": "21-23",
    "capex": "310",
    "outlook_extra": "Yatırımların büyük bölümü yapay zeka destekli mutabakat ve tahminleme ürünlerine ayrılacaktır.",
    "pay_owner": "100",
    "erp_owner": "80",
    "extra_subs": [["Ledgerline Teknoloji GmbH", "Yazılım geliştirme (Berlin)", "%100"]],
}

LEDGERLINE_2024: dict[str, Any] = {
    "employees": "1.105",
    "customers": "7.610",
    "rev_growth": "24,7",
    "revenue": "4.071,4",
    "revenue_prev": "3.264,9",
    "ebitda_margin_text": "%20,6 oldu; ancak enerji ve personel maliyetlerindeki artış marj üzerinde baskı yarattı.",
    "chair_extra": "Yılın en önemli stratejik adımı Berlin'de Ledgerline Teknoloji GmbH'yi kurarak Avrupa'daki ilk yazılım geliştirme merkezimizi açmamız oldu.",
    "gross": "2.198,6",
    "gross_prev": "1.711,8",
    "gross_growth": "28,4",
    "ebitda": "838,7",
    "ebitda_prev": "689,2",
    "ebitda_growth": "21,7",
    "net": "433,0",
    "net_prev": "301,5",
    "net_growth": "43,6",
    "net_debt": "905,6",
    "net_debt_prev": "1.012,3",
    "debt_change": "-10,5",
    "net_driver": "faaliyet kârındaki artıştan ve kur farkı giderlerinin azalmasından",
    "ocf": "701,9",
    "cloud_share": "52",
    "arr": "2.240,0",
    "churn": "5,3",
    "tpv": "27,1",
    "payments_note": "yıl içinde ödeme kuruluşu lisansını yenilemiş ve 1.750 yeni üye işyeri kazanmıştır.",
    "erp_projects": "51",
    "erp_weeks": "13",
    "fx_text": "Döviz cinsinden yükümlülüklerin %55'i vadeli işlem sözleşmeleriyle korunmaktadır.",
    "cyber_text": "yıl içinde iki düşük etkili olay tespit edilmiş ve 24 saat içinde kapatılmıştır.",
    "top10": "26,8",
    "top1": "5",
    "emissions": "3.910",
    "renewable": "61",
    "women": "42",
    "women_mgmt": "31",
    "training": "32",
    "guide_rev": "16-20",
    "guide_margin": "20-22",
    "capex": "265",
    "outlook_extra": "Defterhane Danışmanlık'taki payın artırılması için görüşmeler sürmektedir.",
    "pay_owner": "100",
    "erp_owner": "51",
    "extra_subs": [["Ledgerline Teknoloji GmbH", "Yazılım geliştirme (Berlin)", "%100"]],
}


def harborlight() -> Filing:
    return Filing(
        slug="harborlight-payments-2025-annual-report",
        company="Harborlight Payments Ltd",
        title="Annual Report 2025",
        fiscal_year=2025,
        doc_type="annual_report",
        language="english",
        running_header="Harborlight Payments Ltd · Annual Report 2025",
        sections=[
            Section(
                "1. Company Overview",
                [
                    "Harborlight Payments Ltd is a London-based payment institution that provides card acquiring, open-banking payments and payout services to online merchants in the United Kingdom and the European Economic Area.",
                    "At the end of 2025 the company served 41,200 active merchants and employed 612 people across offices in London, Dublin and Lisbon.",
                ],
            ),
            Section(
                "2. Chief Executive's Review",
                [
                    "2025 was the year in which open banking became a meaningful part of our business. Total payment volume grew by 31.2% to £58.7 billion, and open-banking payments now represent 14% of that volume, up from 6% a year ago.",
                    "Net revenue rose to £612.4 million. We took a deliberate decision to reprice our smallest merchant tier, which reduced merchant numbers slightly in the second half but improved unit economics.",
                    "We also completed the migration of our authorisation platform to a new event-driven architecture. Median authorisation latency fell from 210 milliseconds to 140 milliseconds.",
                ],
            ),
            Section(
                "3. Financial Highlights",
                ["The table below summarises the key financial figures in millions of pounds sterling."],
                table=[
                    ["Metric (£m)", "2025", "2024", "Change"],
                    ["Total payment volume (£bn)", "58.7", "44.7", "31.2%"],
                    ["Net revenue", "612.4", "498.1", "22.9%"],
                    ["Adjusted EBITDA", "171.5", "129.5", "32.4%"],
                    ["Profit before tax", "96.3", "61.8", "55.8%"],
                    ["Free cash flow", "88.0", "52.4", "67.9%"],
                ],
                after_table=[
                    "The take rate, defined as net revenue divided by total payment volume, declined to 1.04% from 1.11%, reflecting the larger share of lower-priced open-banking transactions.",
                ],
            ),
            Section(
                "4. Risk Management",
                [
                    "Our principal risks are fraud and financial crime, operational resilience, regulatory change and safeguarding of client funds.",
                    "The fraud loss rate was 2.1 basis points of total payment volume, compared with 2.8 basis points in 2024. The improvement came mainly from the machine-learning transaction monitoring model deployed in March.",
                    "Client funds are safeguarded in segregated accounts at two UK clearing banks. A full safeguarding audit was completed in September with no material findings.",
                    "Platform availability for card authorisations was 99.991% over the year, above our internal target of 99.98%.",
                ],
            ),
            Section(
                "5. Sustainability and People",
                [
                    "Scope 1 and scope 2 emissions were 1,180 tonnes of CO2e. All of our office electricity is purchased under renewable energy contracts.",
                    "Women make up 39% of our workforce and 33% of senior leadership. Voluntary employee turnover was 11.5%.",
                ],
            ),
            Section(
                "6. Outlook for 2026",
                [
                    "For 2026 we expect net revenue growth of between 18% and 22%, with adjusted EBITDA margin improving towards 30%.",
                    "We plan to launch account-to-account recurring payments in the Netherlands and Ireland in the first half of 2026, and to apply for an electronic money institution licence in Lithuania.",
                    "We do not intend to pay a dividend for 2025; cash will be retained to fund growth.",
                ],
            ),
        ],
    )


def corvane() -> Filing:
    return Filing(
        slug="corvane-logistics-2025-annual-report",
        company="Corvane Logistics plc",
        title="Annual Report 2025",
        fiscal_year=2025,
        doc_type="annual_report",
        language="english",
        running_header="Corvane Logistics plc · Annual Report 2025",
        sections=[
            Section(
                "1. Business Overview",
                [
                    "Corvane Logistics plc operates contract logistics, road freight and cross-dock warehousing in the United Kingdom, Poland and Turkey. The group runs 47 warehouses with a combined floor area of 1.62 million square metres.",
                    "The fleet consisted of 2,350 trucks at year end, of which 180 are battery-electric or hydrogen vehicles.",
                ],
            ),
            Section(
                "2. Chair's Statement",
                [
                    "Group revenue increased by 7.8% to £1,284.6 million despite softer demand in UK retail. Growth was driven by new e-commerce fulfilment contracts in Poland.",
                    "Underlying operating profit was £92.1 million, giving an operating margin of 7.2%. The board proposes a final dividend of 6.4 pence per share, bringing the total dividend for the year to 9.6 pence.",
                    "In June the group acquired Vistula Cold Chain Sp. z o.o. for £38 million, adding four temperature-controlled warehouses near Warsaw.",
                ],
            ),
            Section(
                "3. Segment Performance",
                ["Revenue and operating profit by geographic segment are shown below."],
                table=[
                    ["Segment", "Revenue 2025 (£m)", "Revenue 2024 (£m)", "Operating profit 2025 (£m)"],
                    ["United Kingdom", "702.3", "690.8", "41.0"],
                    ["Poland", "389.5", "318.2", "36.7"],
                    ["Turkey", "192.8", "182.6", "14.4"],
                    ["Group", "1,284.6", "1,191.6", "92.1"],
                ],
                after_table=[
                    "The Turkey segment was affected by high wage inflation; management responded by automating sortation at the Gebze hub, which handled 1.9 million parcels per month by December.",
                ],
            ),
            Section(
                "4. Principal Risks",
                [
                    "The principal risks of the group are fuel price volatility, driver shortages, customer concentration and the cost of decarbonising the fleet.",
                    "Fuel costs are hedged for 60% of expected consumption over the next twelve months. The largest customer accounted for 12% of group revenue.",
                    "Driver vacancy rate fell to 4.3% from 7.9% after the group launched its own driver academy in Manchester.",
                ],
            ),
            Section(
                "5. Environment",
                [
                    "Scope 1 and scope 2 emissions fell by 9% to 186,400 tonnes of CO2e. The group has committed to a 42% reduction in absolute scope 1 and 2 emissions by 2030 against a 2022 baseline.",
                    "Solar panels installed on warehouse roofs generated 14.2 gigawatt hours of electricity during the year.",
                ],
            ),
            Section(
                "6. Outlook",
                [
                    "The board expects revenue growth in the mid single digits in 2026, with margin improvement from the full-year contribution of Vistula Cold Chain.",
                    "Capital expenditure for 2026 is planned at £74 million, including 120 additional electric trucks.",
                ],
            ),
        ],
    )


def lodos() -> Filing:
    return Filing(
        slug="lodos-perakende-2025-ozel-durum-aciklamalari",
        company="Lodos Perakende A.Ş.",
        title="2025 Özel Durum Açıklamaları",
        fiscal_year=2025,
        doc_type="material_event",
        language="turkish",
        running_header="Lodos Perakende A.Ş. · Özel Durum Açıklamaları (2025)",
        sections=[
            Section(
                "Özel Durum Açıklaması: Kâr Payı Dağıtımı (14.03.2025)",
                [
                    "Şirketimiz Yönetim Kurulu, 2024 yılı net dönem kârından brüt 2,40 TL/pay nakit kâr payı dağıtılmasının Genel Kurul'a önerilmesine karar vermiştir. Toplam dağıtılacak kâr payı tutarı 288 milyon TL olup kâr payı ödemesinin 26 Mayıs 2025 tarihinde yapılması planlanmaktadır.",
                    "Kâr payı dağıtım oranı, dağıtılabilir net dönem kârının %45'ine karşılık gelmektedir.",
                ],
            ),
            Section(
                "Özel Durum Açıklaması: Borçlanma Aracı İhracı (02.06.2025)",
                [
                    "Şirketimizin 1.500 milyon TL nominal tutarlı, 2 yıl vadeli, 3 ayda bir kupon ödemeli tahvil ihracı Sermaye Piyasası Kurulu tarafından onaylanmıştır.",
                    "İhraç 18 Haziran 2025 tarihinde nitelikli yatırımcılara satış yöntemiyle tamamlanmış; yıllık basit faiz oranı %46,5 olarak belirlenmiştir. Elde edilen fonun yeni mağaza yatırımları ve işletme sermayesi ihtiyacında kullanılması planlanmaktadır.",
                ],
            ),
            Section(
                "Özel Durum Açıklaması: Yeni Mağaza Açılışları (09.09.2025)",
                [
                    "Şirketimiz 2025 yılının ilk sekiz ayında 37 yeni mağaza açmış ve toplam mağaza sayısı 612'ye ulaşmıştır. Yeni mağazaların 21'i İç Anadolu, 16'sı Ege bölgesinde yer almaktadır.",
                    "Yıl sonuna kadar 25 mağaza daha açılması ve toplam satış alanının 410 bin metrekareye ulaşması hedeflenmektedir.",
                ],
            ),
            Section(
                "Özel Durum Açıklaması: Kredi Derecelendirme Notu (21.11.2025)",
                [
                    "Uluslararası bir derecelendirme kuruluşu, şirketimizin uzun vadeli ulusal kredi derecelendirme notunu 'A(tr)' seviyesinden 'A+(tr)' seviyesine yükseltmiş, not görünümünü 'Durağan' olarak belirlemiştir.",
                    "Derecelendirme kuruluşu kararında, şirketin net borç/FAVÖK oranının 1,1 katta kalmasını ve güçlü nakit yaratma kapasitesini gerekçe olarak göstermiştir.",
                ],
                table=[
                    ["Not türü", "Önceki not", "Yeni not", "Görünüm"],
                    ["Uzun vadeli ulusal not", "A(tr)", "A+(tr)", "Durağan"],
                    ["Kısa vadeli ulusal not", "F1(tr)", "F1+(tr)", "-"],
                ],
            ),
        ],
    )


def build_pdf(filing: Filing, out: Path, font: str, bold: str) -> None:
    body = ParagraphStyle("body", fontName=font, fontSize=11, leading=16, alignment=TA_JUSTIFY, spaceAfter=7)
    heading = ParagraphStyle("h", fontName=bold, fontSize=14, leading=18, spaceBefore=12, spaceAfter=8)
    title = ParagraphStyle("t", fontName=bold, fontSize=20, leading=26, spaceAfter=4)
    subtitle = ParagraphStyle(
        "s", fontName=font, fontSize=12, leading=16, spaceAfter=4, textColor=colors.HexColor("#444444")
    )
    note = ParagraphStyle(
        "n", fontName=font, fontSize=8.5, leading=11, textColor=colors.HexColor("#666666"), spaceAfter=10
    )
    page_word = "Sayfa" if filing.language == "turkish" else "Page"

    def decorate(canvas: Any, doc: Any) -> None:
        canvas.saveState()
        canvas.setFont(font, 8)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(20 * mm, A4[1] - 12 * mm, filing.running_header)
        canvas.drawRightString(A4[0] - 20 * mm, 10 * mm, f"{page_word} {doc.page}")
        canvas.restoreState()

    story: list[Any] = [
        Paragraph(filing.company, title),
        Paragraph(filing.title, subtitle),
        Paragraph(DISCLAIMER[filing.language], note),
    ]
    for index, section in enumerate(filing.sections):
        if filing.doc_type == "annual_report" and index in SECTION_PAGE_BREAKS:
            story.append(PageBreak())  # like printed reports, major parts start on a new page
        story.append(Paragraph(section.heading, heading))
        story.extend(Paragraph(p, body) for p in section.paragraphs)
        if section.table:
            table = Table(section.table, hAlign="LEFT")
            table.setStyle(
                TableStyle(
                    [
                        ("FONT", (0, 0), (-1, -1), font, 9.5),
                        ("FONT", (0, 0), (-1, 0), bold, 9.5),
                        ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#555555")),
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF7")),
                        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                        ("TOPPADDING", (0, 0), (-1, -1), 3),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ]
                )
            )
            story.extend([Spacer(1, 4), table, Spacer(1, 8)])
        story.extend(Paragraph(p, body) for p in section.after_table)
    doc = SimpleDocTemplate(
        str(out),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=18 * mm,
        title=f"{filing.company} - {filing.title}",
        author="filings-rag demo corpus",
        invariant=1,  # deterministic output: no timestamps or random IDs, so the committed PDFs are reproducible
    )
    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "data" / "filings"))
    parser.add_argument("--font", default="C:/Windows/Fonts/arial.ttf")
    parser.add_argument("--bold", default="C:/Windows/Fonts/arialbd.ttf")
    args = parser.parse_args()
    pdfmetrics.registerFont(TTFont("Body", args.font))
    pdfmetrics.registerFont(TTFont("Bold", args.bold))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    filings = [
        ledgerline(2025, LEDGERLINE_2025),
        ledgerline(2024, LEDGERLINE_2024),
        harborlight(),
        corvane(),
        lodos(),
    ]
    manifest = []
    for filing in filings:
        build_pdf(filing, out / f"{filing.slug}.pdf", "Body", "Bold")
        manifest.append(
            {
                "file": f"{filing.slug}.pdf",
                "slug": filing.slug,
                "company": filing.company,
                "title": filing.title,
                "fiscal_year": filing.fiscal_year,
                "doc_type": filing.doc_type,
                "language": filing.language,
            }
        )
        print("wrote", filing.slug)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
