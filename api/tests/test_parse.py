from pathlib import Path

import pytest

from app.ingest.parse import IngestError, parse_file

POLICIES = Path(__file__).parents[2] / "data" / "policies"

META = "title: T\ndoc_type: policy\ndepartment: hr\n"


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_front_matter_is_read_and_removed(tmp_path):
    path = write(tmp_path, "a.md", f"---\n{META}allowed_roles: [hr]\n---\n## S\n\nBody\n")
    document = parse_file(path, "x/a.md")
    assert document.metadata.allowed_roles == ["hr"]
    assert "doc_type" not in document.pages[0].text


@pytest.mark.parametrize(
    "roles",
    ["", "allowed_roles: []\n", "allowed_roles: [procurment]\n", "allowed_role: [hr]\n"],
    ids=["missing", "empty", "misspelled role", "misspelled key"],
)
def test_bad_roles_are_rejected(tmp_path, roles):
    path = write(tmp_path, "a.md", f"---\n{META}{roles}---\nBody\n")
    with pytest.raises(IngestError):
        parse_file(path, "x/a.md")


def test_file_without_metadata_is_rejected(tmp_path):
    with pytest.raises(IngestError):
        parse_file(write(tmp_path, "a.txt", "Just text"), "x/a.txt")


def test_text_file_can_use_a_sidecar(tmp_path):
    write(tmp_path, "a.txt.yaml", f"{META}allowed_roles: [legal]\n")
    document = parse_file(write(tmp_path, "a.txt", "Just text"), "x/a.txt")
    assert document.metadata.allowed_roles == ["legal"]


def test_pdf_keeps_page_numbers(tmp_path):
    write(tmp_path, "a.pdf.yaml", f"{META}allowed_roles: [legal]\n")
    (tmp_path / "a.pdf").write_bytes(make_pdf(["First page", "Second page"]))
    pages = parse_file(tmp_path / "a.pdf", "x/a.pdf").pages
    assert [(page.number, page.text.strip()) for page in pages] == [
        (1, "First page"),
        (2, "Second page"),
    ]


def test_corrupt_pdf_is_rejected(tmp_path):
    write(tmp_path, "a.pdf.yaml", f"{META}allowed_roles: [legal]\n")
    (tmp_path / "a.pdf").write_bytes(b"not a pdf")
    with pytest.raises(IngestError):
        parse_file(tmp_path / "a.pdf", "x/a.pdf")


def test_shipped_policies_have_the_intended_access():
    everyone = ["procurement", "hr", "legal"]
    roles = {
        path.stem: parse_file(path, path.name).metadata.allowed_roles
        for path in POLICIES.glob("*.md")
    }
    assert roles == {
        "purchasing-approval-policy": everyone,
        "vendor-contract-standards": everyone,
        "data-protection-standard": everyone,
        "leave-policy": everyone,
        "travel-and-expense-policy": everyone,
        "corporate-card-policy": everyone,
        "contractor-engagement-policy": everyone,
        "records-retention-schedule": everyone,
        "compensation-guidelines": ["hr"],
        "negotiation-playbook": ["legal"],
    }


def make_pdf(texts):
    """The smallest PDF with one line of text per page."""
    pages = len(texts)
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Count {pages} /Kids ["
        + " ".join(f"{4 + 2 * i} 0 R" for i in range(pages))
        + "] >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(texts):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]"
            f" /Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")

    out, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return out.encode("ascii")
