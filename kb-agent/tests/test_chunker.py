"""Розбиття на фрагменти за заголовками."""
from kb.chunker import _pack, chunk_note, split_sections
from kb.vault import Note, parse_note

BODY = ("# X\n\nВступ.\n\n## A\n\n```yaml\n# коментар, а не заголовок\nkey: 1\n```\n\n"
        "## B\n\nТекст із посиланням [[Y|підпис]].\n")


def test_sections_follow_headings_and_skip_code():
    headings = [h for h, _ in split_sections(BODY)]
    assert headings == ["X", "X > A", "X > B"]


def test_chunk_ids_and_embed_text():
    note = Note(path="Папка/X.md", title="X", body=BODY, tags=["t1"])
    chunks = chunk_note(note)
    assert [c.id for c in chunks] == ["Папка/X.md::0", "Папка/X.md::1", "Папка/X.md::2"]
    last = chunks[-1].embed_text
    assert last.startswith("Нотатка: X\nРозділ: X > B\nТеги: t1\n")
    assert "підпис" in last and "[[" not in last


def test_pack_respects_max_chars(vault):
    long_para = " ".join(["слово"] * 600)          # ~3600 символів
    parts = _pack([long_para, "короткий абзац"], max_chars=1200)
    assert len(parts) >= 3 and all(len(p) <= 1200 for p in parts)
    note = parse_note(vault, vault / "Коди стану" / "Формат помилок Problem Details.md")
    assert all(len(c.text) <= 1200 for c in chunk_note(note))
