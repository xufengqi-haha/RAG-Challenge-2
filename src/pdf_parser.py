"""PDF 解析模块 — 基于 PyMuPDF(fitz)，CPU 友好，无需 GPU"""
import json
import re
import hashlib
from pathlib import Path
from typing import List, Optional, Dict
import fitz  # PyMuPDF


def _compute_sha1_name(filepath: Path) -> str:
    """用文件的 SHA1 前 20 位生成短标识"""
    sha1 = hashlib.sha1()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            sha1.update(chunk)
    return sha1.hexdigest()[:20]


def extract_tables_as_markdown(page: fitz.Page) -> List[str]:
    """从页面提取表格，返回 markdown 格式的字符串列表"""
    tables = []
    try:
        tabs = page.find_tables()
        for tab in tabs:
            data = tab.extract()
            if not data:
                continue
            # 转 markdown 表格
            lines = []
            for i, row in enumerate(data):
                row_str = "| " + " | ".join(str(c) if c else "" for c in row) + " |"
                lines.append(row_str)
                if i == 0:
                    lines.append("| " + " | ".join("---" for _ in row) + " |")
            tables.append("\n".join(lines))
    except Exception:
        pass
    return tables


def _find_company_name(text: str, csv_company_names: List[str] = None) -> Optional[str]:
    """在文本中匹配公司名"""
    if csv_company_names:
        for name in sorted(csv_company_names, key=len, reverse=True):
            if name in text:
                return name
    return None


def parse_pdf(
    pdf_path: Path,
    output_dir: Optional[Path] = None,
    company_name: Optional[str] = None,
) -> dict:
    """解析单个 PDF，返回结构化 JSON。

    返回格式兼容原有 pipeline:
    {
        "metainfo": {sha1_name, company_name, pages_amount, ...},
        "content": {"pages": [{"page": int, "text": str}, ...]},
        "tables": [{"page": int, "markdown": str, "table_id": int}, ...]
    }
    如果指定 output_dir，同时保存为 <sha1_name>.json。
    """
    doc = fitz.open(str(pdf_path))
    sha1 = _compute_sha1_name(pdf_path)
    pages_data = []
    tables_data = []
    table_id = 0
    full_text = ""

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        page_text = page.get_text("text")
        full_text += page_text + "\n"

        # 提取表格
        md_tables = extract_tables_as_markdown(page)
        for md in md_tables:
            tables_data.append({
                "table_id": table_id,
                "page": page_idx + 1,  # 1-based
                "markdown": md,
            })
            table_id += 1

        pages_data.append({
            "page": page_idx + 1,
            "text": page_text.strip(),
        })

    doc.close()

    # 尝试匹配公司名
    if not company_name:
        company_name = _find_company_name(full_text[:2000]) or pdf_path.stem

    result = {
        "metainfo": {
            "sha1_name": sha1,
            "company_name": company_name,
            "pages_amount": len(pages_data),
        },
        "content": {"pages": pages_data},
        "tables": tables_data,
    }

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{sha1}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

    return result


def parse_pdfs_batch(
    pdf_dir: Path,
    output_dir: Path,
    company_names: Dict[str, str] = None,
    max_workers: int = 4,
) -> List[dict]:
    """批量解析 PDF 目录，可选指定公司名映射 {filename_stem: company_name}"""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    pdf_paths = list(pdf_dir.glob("*.pdf"))
    results = []

    def _work(pdf_path):
        name = (company_names or {}).get(pdf_path.stem)
        return parse_pdf(pdf_path, output_dir=output_dir, company_name=name)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_work, p): p for p in pdf_paths}
        for f in as_completed(futures):
            try:
                results.append(f.result())
            except Exception as e:
                print(f"解析失败: {futures[f].name} — {e}")

    print(f"解析完成: {len(results)}/{len(pdf_paths)} 个 PDF")
    return results


# ── 兼容旧 pipeline ──

class PDFParser:
    """兼容旧代码的 PDFParser 包装——用 PyMuPDF 替代 Docling"""

    def __init__(self, output_dir: Path = None, csv_metadata_path: Path = None):
        self.output_dir = output_dir or Path("./parsed_reports")
        self.debug_data_path = None
        self.company_names = {}
        if csv_metadata_path and csv_metadata_path.exists():
            import csv
            with open(csv_metadata_path, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    sha1 = row.get("sha1", "")
                    name = row.get("company_name", row.get("name", ""))
                    if sha1 and name:
                        self.company_names[sha1] = name

    def parse_and_export(self, input_doc_paths: List[Path] = None, doc_dir: Path = None):
        if doc_dir:
            input_doc_paths = list(doc_dir.glob("*.pdf"))
        for pdf_path in input_doc_paths:
            parse_pdf(pdf_path, output_dir=self.output_dir)

    def parse_and_export_parallel(self, input_doc_paths: List[Path], optimal_workers: int = 4, chunk_size: int = 2):
        parse_pdfs_batch(
            pdf_dir=input_doc_paths[0].parent if input_doc_paths else Path("."),
            output_dir=self.output_dir,
            company_names=None,
            max_workers=optimal_workers,
        )
