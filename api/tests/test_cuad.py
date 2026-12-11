import json

from app.ingest.cuad import Span, load_contracts


def test_loads_text_labels_and_access(tmp_path):
    text = "This Agreement is governed by the laws of Ontario."
    entry = {
        "title": "SAMPLE",
        "paragraphs": [
            {
                "context": text,
                "qas": [
                    {
                        "id": "SAMPLE__Governing Law",
                        "answers": [{"text": text, "answer_start": 0}],
                    },
                    {"id": "SAMPLE__Insurance", "answers": []},
                ],
            }
        ],
    }
    path = tmp_path / "cuad.json"
    path.write_text(json.dumps({"data": [entry, {**entry, "title": "SECOND"}]}))

    (contract,) = load_contracts(path, limit=1)
    assert contract.document.source_path == "cuad/SAMPLE"
    assert contract.document.metadata.allowed_roles == ["legal", "procurement"]
    assert contract.clauses == {"Governing Law": [Span(0, text)], "Insurance": []}
