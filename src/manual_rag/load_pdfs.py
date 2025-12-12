import os
import json
from pathlib import Path
from collections import Counter
import pdfplumber


BASE_DIR = Path(__file__).resolve().parents[2]
PDF_DIR = BASE_DIR / "data" / "pdfs"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PAGE_DOCS_PATH = PROCESSED_DIR / "page_docs.json"


def detect_headers_footers(page_texts: list[str], top_k=2, bottom_k=2):
    header_counter = Counter()
    footer_counter = Counter()
    num_pages = len(page_texts)

    for text in page_texts:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            continue

        
        for ln in lines[:top_k]:
            header_counter[ln] += 1

       
        for ln in lines[-bottom_k:]:
            footer_counter[ln] += 1

  
    threshold = max(3, num_pages // 3)

    header_lines = {ln for ln, c in header_counter.items() if c >= threshold}
    footer_lines = {ln for ln, c in footer_counter.items() if c >= threshold}

    return header_lines, footer_lines


def clean_page_text(raw_text: str, header_lines: set[str], footer_lines: set[str]) -> str:
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    cleaned_lines = []

    for ln in lines:
        if ln in header_lines:
            continue
        if ln in footer_lines:
            continue
        cleaned_lines.append(ln)

   
    cleaned_text = " ".join(" ".join(cleaned_lines).split()).strip()
    return cleaned_text


def load_pdfs_as_page_docs(pdf_dir: Path) -> list[dict]:
    page_docs = []

    for file_name in os.listdir(pdf_dir):
        if not file_name.lower().endswith(".pdf"):
            continue

        print(f"[*] Loading {file_name} ...")

        full_path = pdf_dir / file_name

        with pdfplumber.open(full_path) as pdf:

            
            raw_pages = []
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                raw_pages.append(page_text)

            
            header_lines, footer_lines = detect_headers_footers(raw_pages)

            if header_lines:
                print(f"    Headers detected:")
                for ln in list(header_lines)[:3]:
                    print("      [HEADER]", ln[:120])

            if footer_lines:
                print(f"    Footers detected:")
                for ln in list(footer_lines)[:3]:
                    print("      [FOOTER]", ln[:120])

          
            for i, raw_text in enumerate(raw_pages):
                cleaned = clean_page_text(raw_text, header_lines, footer_lines)
                if not cleaned:
                    continue

                page_docs.append({
                    "id": f"{Path(file_name).stem}_page_{i+1}",
                    "source": file_name,
                    "page": i + 1,
                    "text": cleaned,
                    "metadata": {"doc_type": "unknown"}
                })

    return page_docs



def main():
    if not PDF_DIR.exists():
        raise FileNotFoundError(f"PDF folder missing: {PDF_DIR}")

    docs = load_pdfs_as_page_docs(PDF_DIR)

    print("\n===== SUMMARY =====")
    print(f"Total cleaned page documents: {len(docs)}")

    
    for doc in docs[:3]:
        print("\nID:", doc["id"])
        print("Source:", doc["source"])
        print("Page:", doc["page"])
        print("Preview:", doc["text"][:300], "...")

    
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    PAGE_DOCS_PATH.write_text(
        json.dumps(docs, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"\n[+] Saved page docs to: {PAGE_DOCS_PATH}")

    
    if docs:
        example = docs[0]
        print("\n===== FULL CLEANED PAGE =====")
        print("ID:", example["id"])
        print("Text:\n")
        print(example["text"])


if __name__ == "__main__":
    main()
