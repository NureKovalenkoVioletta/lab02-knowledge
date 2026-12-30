"""Читання сховища: властивості, теги, посилання, безпечні шляхи."""
import pytest

from kb.vault import iter_notes, parse_note, resolve_note_path


def test_parse_note_properties_and_links(vault):
    note = parse_note(vault, vault / "Версіонування" / "Застарівання API.md")
    assert note.tags == ["versioning", "deprecation", "http-headers"]
    assert "Sunset" in note.aliases
    assert note.links == ["Зворотна сумісність", "Політика версіонування нашого API"]
    assert len(note.content_hash) == 64


def test_tags_inside_code_are_ignored(vault):
    # відхилення від лістингу 1.5: `#/components/...` у коді не є тегом
    (vault / "Код.md").write_text(
        "---\ntags: [openapi]\n---\n# Код\n\nТег у тексті #api-design.\n\n"
        "```yaml\n$ref: '#/components/schemas/Problem'\n```\n", encoding="utf-8")
    note = parse_note(vault, vault / "Код.md")
    assert note.tags == ["openapi", "api-design"]


def test_iter_notes_skips_service_folders(vault):
    (vault / "_templates").mkdir()
    (vault / "_templates" / "Нотатка.md").write_text("# шаблон", encoding="utf-8")
    (vault / ".obsidian").mkdir()
    (vault / ".obsidian" / "x.md").write_text("# службовий", encoding="utf-8")
    paths = [n.path for n in iter_notes(vault)]
    assert len(paths) == 6
    assert not any(p.startswith(("_", ".")) for p in paths)


def test_resolve_note_path_is_safe(vault):
    assert resolve_note_path(vault, "Семантичне версіонування").name == "Семантичне версіонування.md"
    assert resolve_note_path(vault, "[[GET і POST#GET]]").name == "GET і POST.md"
    with pytest.raises(ValueError):
        resolve_note_path(vault, "../../etc/passwd")
    with pytest.raises(FileNotFoundError):
        resolve_note_path(vault, "Неіснуюча нотатка")
