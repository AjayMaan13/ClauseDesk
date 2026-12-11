from app.ingest.chunk import MAX_CHARS, chunk
from app.ingest.parse import Page


def one_page(text, **kwargs):
    return chunk([Page(None, text)], **kwargs)


def test_markdown_headings_become_sections():
    chunks = one_page("## One\n\nAlpha\n\n## Two\n\nBeta", markdown=True)
    assert [(c.section, c.content) for c in chunks] == [("One", "Alpha"), ("Two", "Beta")]


def test_table_stays_in_one_chunk():
    table = "| A | B |\n|---|---|\n| 1 | 2 |"
    assert one_page(f"## T\n\n{table}", markdown=True)[0].content == table


def test_long_text_is_split_without_losing_words():
    words = [f"word{i}." for i in range(900)]
    text = "## Long\n\n" + " ".join(words[:600]) + "\n\n" + " ".join(words[600:])
    chunks = one_page(text, markdown=True)
    assert len(chunks) > 1
    assert all(len(c.content) <= MAX_CHARS and c.section == "Long" for c in chunks)
    assert " ".join(c.content for c in chunks).split() == words


def test_text_with_no_spaces_is_still_split():
    assert [len(c.content) for c in one_page("x" * (MAX_CHARS + 10))] == [MAX_CHARS, 10]


def test_contract_headings_become_sections():
    text = "Preamble.\n\n12. TERMINATION\nEither party may end it.\n3.2 Payment Terms\nNet 45."
    assert [c.section for c in one_page(text)] == [None, "12. TERMINATION", "3.2 Payment Terms"]
    assert "TERMINATION" in one_page(text)[1].content


def test_pages_are_kept_apart_and_section_carries_over():
    chunks = chunk([Page(1, "1. TERM\nOne year."), Page(2, "It renews.")])
    assert [(c.page, c.section) for c in chunks] == [(1, "1. TERM"), (2, "1. TERM")]


def test_a_heading_alone_joins_the_section_below():
    (only,) = one_page("ARTICLE 6  FINANCIAL PROVISIONS\n\n6.1 Fees\nNet 45.")
    assert only.section == "6.1 Fees"
    assert only.content.startswith("ARTICLE 6") and only.content.endswith("Net 45.")
