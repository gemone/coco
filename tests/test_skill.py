"""The skill plugin: discovery, parsing, the catalogue, the tool and commands.

The three hooks are driven through the real machinery -- a RealContext and the
pluggy relay -- the way the loop and the drive call them: ``system_context``
once per turn, ``tools`` and ``commands`` per session. Project roots resolve
against the turn's root, so a test that writes them passes the tree as the root
or chdirs into it; ``coco_home`` keeps the global root hermetic. A parse is
cached by file stat, so a test that changes a file writes different-length
content, guaranteeing a new stat.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from coco.api.config import AppConfig
from coco.api.errors import ConfigError
from coco.api.models import Event, EventKind, Session
from coco.api.provider import ModelSpec
from coco.api.resources import ResourceIntent
from coco.core.bus import EventBus
from coco.core.context import RealContext
from coco.skill import Skills, _warnings

import coco.skill as skill_module

from conftest import assembly, plan_of, real_ctx

pytestmark = pytest.mark.anyio

SESSION = Session(id="session")
SPEC = ModelSpec(id="scripted")


@pytest.fixture(autouse=True)
def _hermetic_home(coco_home):
    """Every test reads its global root from the relocated configuration home."""
    return coco_home


def write(path: Path, text: str) -> Path:
    """Write a file, creating its directory; the path is handed back for the test."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def skill_md(
    description: str | None = "USEFUL",
    body: str = "BODY",
    *,
    name: str | None = None,
    extra: str = "",
) -> str:
    """A ``SKILL.md``: the frontmatter block between ``---`` fences, then the body."""
    fields: list[str] = []
    if name is not None:
        fields.append(f"name: {name}")
    if description is not None:
        fields.append(f"description: {description}")
    if extra:
        fields.append(extra.rstrip("\n"))
    return "\n".join(["---", *fields, "---"]) + "\n" + body


def skill(root: Path, name: str, text: str) -> Path:
    """One skill directory under ``root``; the ``SKILL.md`` path is handed back."""
    return write(root / name / "SKILL.md", text)


def project_skills(tmp_path: Path) -> Path:
    """The project's default skill root under the test's working directory."""
    return tmp_path / ".agents" / "skills"


def global_skills(coco_home: Path) -> Path:
    """The operator's default skill root under the configuration home."""
    return coco_home / "skills"


@asynccontextmanager
async def plugin(
    *, bus: EventBus | None = None, root: Path | None = None, **section: object
) -> AsyncIterator[RealContext]:
    """The real plugin set up over one ``skill`` section; its hooks are on the context."""
    app = AppConfig(plugin_config={"Skills": dict(section)})
    plan = plan_of(Skills, config=app)
    if root is not None:
        plan = replace(plan, root=root)
    async with assembly(plan, config=app, bus=bus) as (ctx, asm):
        await asm.setup_all()
        yield ctx


def fragment(
    ctx: RealContext, root: Path, session: Session = SESSION
) -> str | None:
    """One turn's system fragment, asked for as the loop asks."""
    results = ctx.hook.system_context(root=root, session=session, spec=SPEC)
    return results[0] if results else None


async def call(ctx: RealContext, arguments: dict) -> str:
    """The ``skill`` tool's result for one argument object."""
    tools = {
        tool.name: tool
        for batch in ctx.hook.tools(session=SESSION, spec=SPEC)
        for tool in batch
    }
    return await tools["skill"].run(arguments)


async def command(ctx: RealContext, name: str, arguments: str = "") -> str | None:
    """One contributed command's result."""
    commands = {entry.name: entry for batch in ctx.hook.commands() for entry in batch}
    return await commands[name].run(ctx, arguments)


# --- discovery ---------------------------------------------------------------


async def test_global_and_project_skills_are_catalogued(tmp_path, monkeypatch, coco_home):
    """The operator's root and the project's root both contribute, and the
    catalogue names each skill with its description."""
    skill(global_skills(coco_home), "operator", skill_md("FROM OPERATOR"))
    monkeypatch.chdir(tmp_path)
    skill(project_skills(tmp_path), "project", skill_md("FROM PROJECT"))

    async with plugin() as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert "- operator: FROM OPERATOR" in found
    assert "- project: FROM PROJECT" in found


async def test_a_project_skill_replaces_the_operator_namesake(tmp_path, monkeypatch, coco_home):
    """Global roots are scanned first; a project skill of the same name wins,
    and the operator's line does not also appear."""
    skill(global_skills(coco_home), "shared", skill_md("GLOBAL"))
    monkeypatch.chdir(tmp_path)
    skill(project_skills(tmp_path), "shared", skill_md("PROJECT"))

    async with plugin() as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert "- shared: PROJECT" in found
    assert "GLOBAL" not in found


async def test_a_later_root_replaces_an_earlier_roots_namesake(tmp_path, monkeypatch, coco_home):
    """Within one list the roots are scanned in order, and a later root's
    namesake wins; a skill only the earlier root holds still appears."""
    monkeypatch.chdir(tmp_path)
    skill(tmp_path / "first", "shared", skill_md("FIRST"))
    skill(tmp_path / "first", "only-first", skill_md("ONLY"))
    skill(tmp_path / "second", "shared", skill_md("SECOND"))

    async with plugin(project_dirs=["first", "second"]) as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert "- shared: SECOND" in found
    assert "- only-first: ONLY" in found


async def test_include_whitelists_and_ignore_subtracts_directory_names(tmp_path, monkeypatch):
    """``include`` keeps only the directory names it matches; ``ignore`` then
    subtracts from what is left, both fnmatch and both on the directory name."""
    monkeypatch.chdir(tmp_path)
    root = project_skills(tmp_path)
    skill(root, "keep-one", skill_md("KEEP"))
    skill(root, "keep-skip", skill_md("SKIPPED"))
    skill(root, "other", skill_md("OTHER"))

    async with plugin(include=["keep*"], ignore=["*-skip"]) as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert "- keep-one: KEEP" in found
    assert "SKIPPED" not in found
    assert "OTHER" not in found


@pytest.mark.parametrize(
    ("section", "gone"),
    [
        ({"global_dirs": ()}, "operator"),
        ({"project_dirs": ()}, "project"),
    ],
    ids=["global", "project"],
)
async def test_an_empty_directory_list_closes_that_source(
    tmp_path, monkeypatch, coco_home, section: dict, gone: str
):
    """An empty tuple closes its source and only its source: the other root
    still contributes."""
    skill(global_skills(coco_home), "operator", skill_md("OPERATOR"))
    monkeypatch.chdir(tmp_path)
    skill(project_skills(tmp_path), "project", skill_md("PROJECT"))

    async with plugin(**section) as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert gone not in found
    assert ("project" if gone == "operator" else "operator") in found


async def test_a_directory_without_a_skill_file_is_ignored(tmp_path, monkeypatch):
    """A directory with no ``SKILL.md`` is not a skill and is not an error."""
    monkeypatch.chdir(tmp_path)
    (project_skills(tmp_path) / "empty").mkdir(parents=True)

    async with plugin() as ctx:
        assert fragment(ctx, tmp_path) is None


async def test_an_absolute_root_stands_as_written(tmp_path, monkeypatch):
    """An absolute project root is used even when the working directory is
    somewhere else entirely."""
    root = tmp_path / "elsewhere" / "records"
    skill(root, "absolute", skill_md("ABS"))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)

    async with plugin(project_dirs=[str(root)]) as ctx:
        found = fragment(ctx, work)

    assert found is not None
    assert "- absolute: ABS" in found


async def test_a_project_root_resolves_against_the_turn_root(tmp_path, monkeypatch):
    """The project root is the turn's stated root, not the process's working
    directory: a turn rooted elsewhere reads that tree's skills."""
    work = tmp_path / "work"
    project = tmp_path / "project"
    work.mkdir()
    skill(project_skills(project), "rooted", skill_md("FROM ROOT"))
    monkeypatch.chdir(work)

    async with plugin() as ctx:
        here = fragment(ctx, work)
        elsewhere = fragment(ctx, project)

    assert here is None
    assert elsewhere is not None
    assert "- rooted: FROM ROOT" in elsewhere


async def test_a_symlinked_skill_keeps_the_link_name(tmp_path, monkeypatch):
    """A skill reached through a symlink is catalogued under the link's
    directory name, the name discovery and the filters read."""
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "shared" / "real-skill"
    skill(target.parent, target.name, skill_md("SHARED"))
    root = project_skills(tmp_path)
    root.mkdir(parents=True)
    (root / "linked").symlink_to(target, target_is_directory=True)

    async with plugin() as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert "- linked: SHARED" in found
    assert "real-skill" not in found


# --- parsing -----------------------------------------------------------------


async def test_name_defaults_to_the_directory_name(tmp_path, monkeypatch):
    """Without a ``name`` key the directory name is the skill's name."""
    monkeypatch.chdir(tmp_path)
    skill(project_skills(tmp_path), "pdf", skill_md("PDF THINGS"))

    async with plugin() as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert "- pdf: PDF THINGS" in found


async def test_unknown_frontmatter_keys_are_ignored(tmp_path, monkeypatch):
    """The keys Claude Code adds -- ``license``, ``allowed-tools``,
    ``metadata`` -- pass through untouched."""
    monkeypatch.chdir(tmp_path)
    text = (
        "---\n"
        "name: pdf\n"
        "description: PDF THINGS\n"
        "license: MIT\n"
        "allowed-tools: Read\n"
        "metadata:\n  owner: me\n"
        "---\nBODY\n"
    )
    skill(project_skills(tmp_path), "pdf", text)

    async with plugin() as ctx:
        found = fragment(ctx, tmp_path)
        result = await call(ctx, {"name": "pdf"})

    assert found is not None
    assert "- pdf: PDF THINGS" in found
    assert result.endswith("\n\nBODY")


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("---\nname: x\n---\nBODY\n", "description is required"),
        ("---\nname: ''\ndescription: d\n---\nBODY\n", "name must be a non-empty string without whitespace, ':' or '/'"),
        ("---\nname: a/b\ndescription: d\n---\nBODY\n", "name must be a non-empty string without whitespace, ':' or '/'"),
        ('---\nname: "x\\n- evil: y"\ndescription: d\n---\nBODY\n', "name must be a non-empty string without whitespace, ':' or '/'"),
        ("BODY\n", "frontmatter is missing"),
        ("---\nname: x\ndescription: d\nBODY\n", "frontmatter is not closed"),
        ("---\n- a\n- b\n---\nBODY\n", "frontmatter must be a mapping"),
    ],
    ids=[
        "missing-description",
        "empty-name",
        "slashed-name",
        "newline-name",
        "no-frontmatter",
        "unclosed-frontmatter",
        "block-not-a-mapping",
    ],
)
async def test_a_refused_file_is_reported_and_skipped(
    tmp_path, monkeypatch, coco_home, text: str, reason: str
):
    """The file is skipped -- the fragment declines when it is the only skill --
    and one ``ERROR`` event names the file and the reason."""
    monkeypatch.chdir(tmp_path)
    path = skill(project_skills(tmp_path), "bad", text)
    bus = EventBus()
    seen: list[Event] = []

    async def collect(event: Event) -> None:
        seen.append(event)

    async with plugin(bus=bus) as ctx:
        bus.subscribe(collect, name="collector")
        found = fragment(ctx, tmp_path)
        await bus.drain()

    assert found is None
    assert len(seen) == 1
    assert seen[0].kind == EventKind.ERROR
    assert dict(seen[0].detail or {}) == {
        "category": "skill",
        "path": str(path.resolve()),
        "problem": reason,
    }


async def test_a_yaml_syntax_error_is_reported(tmp_path, monkeypatch):
    """A block that does not parse is refused with the YAML reader's reason."""
    monkeypatch.chdir(tmp_path)
    skill(project_skills(tmp_path), "bad", "---\ndescription: [unclosed\n---\nBODY\n")
    bus = EventBus()
    seen: list[Event] = []

    async def collect(event: Event) -> None:
        seen.append(event)

    async with plugin(bus=bus) as ctx:
        bus.subscribe(collect, name="collector")
        assert fragment(ctx, tmp_path) is None
        await bus.drain()

    assert len(seen) == 1
    assert dict(seen[0].detail or {})["problem"].startswith("frontmatter is not YAML")


async def test_a_refused_file_is_reported_once_per_content(tmp_path, monkeypatch):
    """Unchanged content is not reported again on a later turn; changed
    content is, and a fixed file is back in the catalogue."""
    monkeypatch.chdir(tmp_path)
    path = skill(project_skills(tmp_path), "bad", "---\nname: x\n---\nBODY\n")
    bus = EventBus()
    seen: list[Event] = []

    async def collect(event: Event) -> None:
        seen.append(event)

    async with plugin(bus=bus) as ctx:
        bus.subscribe(collect, name="collector")
        assert fragment(ctx, tmp_path) is None
        await bus.drain()
        assert fragment(ctx, tmp_path) is None
        await bus.drain()
        assert len(seen) == 1, "one report per content"

        write(path, "---\nname: ''\ndescription: d\n---\nBODY\n")
        assert fragment(ctx, tmp_path) is None
        await bus.drain()
        assert len(seen) == 2, "changed content is reported again"

        write(path, skill_md("RECOVERED", body="FIXED"))
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert "- bad: RECOVERED" in found


async def test_a_skill_with_an_empty_body_is_still_catalogued(tmp_path, monkeypatch):
    """Frontmatter alone is a skill: it lists, and the tool returns an empty body."""
    monkeypatch.chdir(tmp_path)
    path = skill(project_skills(tmp_path), "hollow", skill_md("NOTHING", body=""))

    async with plugin() as ctx:
        found = fragment(ctx, tmp_path)
        result = await call(ctx, {"name": "hollow"})

    assert found is not None
    assert "- hollow: NOTHING" in found
    assert result == f"# skill: hollow\nbase: {path.parent.resolve()}\n\n"


# --- the catalogue -----------------------------------------------------------


async def test_the_catalogue_sorts_by_name(tmp_path, monkeypatch):
    """Entries are sorted by skill name, whatever order the directories are found in."""
    monkeypatch.chdir(tmp_path)
    root = project_skills(tmp_path)
    skill(root, "zebra", skill_md("Z"))
    skill(root, "alpha", skill_md("A"))

    async with plugin() as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert found.index("- alpha:") < found.index("- zebra:")


async def test_the_budget_clips_a_line_and_drops_the_rest(tmp_path, monkeypatch):
    """The budget bounds the entry lines, the heading and preamble aside: the
    line that crosses it is cut with a note, and the lines after it are dropped."""
    from coco.skill import _HEADING, _PREAMBLE

    monkeypatch.chdir(tmp_path)
    root = project_skills(tmp_path)
    skill(root, "a", skill_md("A"))
    skill(root, "b", skill_md("x" * 100))
    skill(root, "c", skill_md("C"))

    async with plugin(max_chars=50) as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    body = found[len(_HEADING) + 2 + len(_PREAMBLE) + 2 :]
    assert len(body) == 50
    assert body.endswith("…(clipped)")
    assert "- c:" not in body


async def test_a_budget_too_small_declines(tmp_path, monkeypatch):
    """A budget smaller than the clip note leaves no line to contribute, so the
    plugin declines instead of contributing a preamble alone -- while the skill
    itself is still discovered and loadable."""
    monkeypatch.chdir(tmp_path)
    skill(project_skills(tmp_path), "a", skill_md("A"))

    async with plugin(max_chars=5) as ctx:
        assert fragment(ctx, tmp_path) is None
        assert (await call(ctx, {"name": "a"})).endswith("\n\nBODY")


async def test_description_chars_clips_each_description(tmp_path, monkeypatch):
    """One entry's description is cut to the configured width, marker included."""
    monkeypatch.chdir(tmp_path)
    skill(project_skills(tmp_path), "long", skill_md("abcdefghijklmnop"))

    async with plugin(description_chars=10) as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert "- long: abcdefghi…" in found


async def test_zero_skills_declines(tmp_path, monkeypatch):
    """Nothing found means ``None``: the plugin does not contribute a heading alone."""
    monkeypatch.chdir(tmp_path)

    async with plugin() as ctx:
        assert fragment(ctx, tmp_path) is None


# --- the skill tool ----------------------------------------------------------


async def test_the_tool_returns_the_body_under_its_base_directory(tmp_path, monkeypatch):
    """The result names the skill and its base directory, then the body itself."""
    monkeypatch.chdir(tmp_path)
    path = skill(project_skills(tmp_path), "pdf", skill_md("PDF", body="DO THE THING"))

    async with plugin() as ctx:
        result = await call(ctx, {"name": "pdf"})

    assert result == f"# skill: pdf\nbase: {path.parent.resolve()}\n\nDO THE THING"


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ("--fast", "run --fast now"),
        ("", "run $ARGUMENTS now"),
        (None, "run $ARGUMENTS now"),
    ],
    ids=["filled", "empty", "absent"],
)
async def test_arguments_fill_the_placeholder_only_when_non_empty(
    tmp_path, monkeypatch, arguments: str | None, expected: str
):
    """A non-empty argument string replaces ``$ARGUMENTS``; an empty or absent
    one leaves the placeholder, telling the model the skill takes arguments."""
    monkeypatch.chdir(tmp_path)
    skill(project_skills(tmp_path), "run", skill_md("RUN", body="run $ARGUMENTS now"))
    payload: dict = {"name": "run"}
    if arguments is not None:
        payload["arguments"] = arguments

    async with plugin() as ctx:
        result = await call(ctx, payload)

    assert result.endswith("\n\n" + expected)


async def test_the_body_is_clipped(tmp_path, monkeypatch):
    """The body cap cuts the text and marks it, the marker inside the width."""
    monkeypatch.chdir(tmp_path)
    path = skill(project_skills(tmp_path), "long", skill_md("LONG", body="x" * 100))
    marker = "\n…(clipped)"

    async with plugin(max_body_chars=20) as ctx:
        result = await call(ctx, {"name": "long"})

    expected = "x" * (20 - len(marker)) + marker
    assert result == f"# skill: long\nbase: {path.parent.resolve()}\n\n{expected}"


async def test_an_unknown_name_raises_with_the_available_names(tmp_path, monkeypatch):
    """The loop turns the exception into the call's result; the message names
    what was asked and what exists."""
    monkeypatch.chdir(tmp_path)
    skill(project_skills(tmp_path), "pdf", skill_md("PDF"))

    async with plugin() as ctx:
        with pytest.raises(ValueError) as exc:
            await call(ctx, {"name": "nope"})

    assert "nope" in str(exc.value)
    assert "pdf" in str(exc.value)


async def test_a_changed_file_is_read_again(tmp_path, monkeypatch):
    """The tool rescans and re-reads, so an edit between calls lands at once."""
    monkeypatch.chdir(tmp_path)
    path = skill(project_skills(tmp_path), "edit", skill_md("FIRST", body="FIRST BODY"))

    async with plugin() as ctx:
        first = await call(ctx, {"name": "edit"})
        write(path, skill_md("SECOND", body="SECOND BODY"))
        second = await call(ctx, {"name": "edit"})

    assert first.endswith("FIRST BODY")
    assert second.endswith("SECOND BODY")


# --- the quality rubric ------------------------------------------------------

#: A body over the rubric's minimum length with every dimension present.
_COMPLETE = (
    "When the record does not match, stop and compare the two lists by hand. "
    "The index error always shows up as a stale row. "
    "Never force push the archive branch; use instead a fresh branch. "
    "`git status` shows what moved, and `git diff` shows the change. "
    "Read both sheets twice and note every mismatch in the margin. "
    "1. Compare the first sheet with the second.\n"
    "2. Record every difference in the margin.\n"
    "The review is calm and ordered from start to finish."
)

#: No failure cue: the body describes a process that never goes wrong.
_NO_FAILURE = (
    "Use the record checklist before you archive anything. "
    "`git status` shows the moved files. "
    "```\nls\n```\n"
    "The archive is safe once the index matches. "
    "Never force push the archive branch; use instead a fresh branch. "
    "Re-read the record sheet after the copy. "
    "Keep the checklist beside the archive for the next pass. "
    "The process is calm and ordered from start to finish."
)

#: No executable remedy: prose only, with no command, code or numbered step.
_NO_REMEDY = (
    "When the record does not match, stop and compare the two lists by hand. "
    "The index error always shows up as a stale row. "
    "Never force push the archive branch; use instead a fresh branch. "
    "Read both sheets twice and note every mismatch in the margin. "
    "Compare the first sheet with the second before the archive closes. "
    "The review is calm and ordered from start to finish."
)

#: No high-risk action named, so no alternative either.
_NO_RISK = (
    "When the record does not match, stop and compare the two lists by hand. "
    "The index error always shows up as a stale row. "
    "`git status` shows what moved, and `git diff` shows the change. "
    "Read both sheets twice and note every mismatch in the margin. "
    "Compare the first sheet with the second before the archive closes. "
    "The review is calm and ordered from start to finish."
)


def test_a_complete_skill_has_no_warnings():
    """A body naming the failure, the remedy and the risky action with its
    alternative passes every dimension."""
    assert _warnings(_COMPLETE) == ()


@pytest.mark.parametrize(
    ("body", "missing"),
    [
        (_NO_FAILURE, "does not say where the task fails"),
        (_NO_REMEDY, "gives no executable remedy"),
        (_NO_RISK, "names no high-risk action"),
    ],
    ids=["failure", "remedy", "risk"],
)
def test_each_missing_dimension_is_reported(body: str, missing: str):
    """Each check reports its own dimension and only its own: the other two
    are present in every body."""
    warnings = _warnings(body)

    assert len(warnings) == 1
    assert missing in warnings[0]


def test_a_short_body_is_not_judged():
    """A body under the rubric's minimum is skipped: a short skill cannot
    carry every dimension, and the absences would be noise."""
    assert _warnings("A short skill with nothing else.") == ()


def test_ordinary_instruction_words_are_not_rubric_cues():
    """``when``, ``if`` and ``make sure`` are ordinary prose: they name no
    failure mechanism and no executable remedy."""
    body = (
        "When prompted, make sure the record is saved before the archive. "
        "Keep the checklist beside the archive and re-read it after the copy. "
        "The process stays calm and ordered from start to finish. " * 3
    )

    warnings = _warnings(body)

    assert any(warning.startswith("does not say where the task fails") for warning in warnings)
    assert any(warning.startswith("gives no executable remedy") for warning in warnings)


async def test_the_check_command_names_a_short_body_as_unjudged(tmp_path, monkeypatch):
    """A body under the floor is reported as not judged, not as ``ok``."""
    monkeypatch.chdir(tmp_path)
    skill(
        project_skills(tmp_path),
        "tiny",
        skill_md("TINY", body="A tiny skill with no room for detail."),
    )

    async with plugin() as ctx:
        out = await command(ctx, "skills", "check")

    assert out == "- tiny: not judged (under 200 characters)"


async def test_check_refuses_extra_arguments(tmp_path, monkeypatch):
    """``/skills check`` takes no second token: an extra one is a usage error
    rather than a silent catalogue listing."""
    monkeypatch.chdir(tmp_path)
    skill(project_skills(tmp_path), "clean", skill_md("CLEAN", body=_COMPLETE))

    async with plugin() as ctx:
        out = await command(ctx, "skills", "check now")

    assert out == "usage: /skills [check]"


async def test_the_check_command_lists_missing_dimensions(tmp_path, monkeypatch):
    """``/skills check`` names each skill once; a clean skill is ``ok`` and
    the others list their missing dimensions beneath the name."""
    monkeypatch.chdir(tmp_path)
    skill(project_skills(tmp_path), "clean", skill_md("CLEAN", body=_COMPLETE))
    skill(
        project_skills(tmp_path),
        "thin",
        skill_md("THIN", body="A calm process with words and nothing else. " * 8),
    )

    async with plugin() as ctx:
        out = await command(ctx, "skills", "check")

    assert out == (
        "- clean: ok\n"
        "- thin:\n"
        "  - does not say where the task fails; name the step that breaks and what it looks like\n"
        "  - gives no executable remedy; add the command, code block or numbered step that fixes it\n"
        "  - names no high-risk action; name the dangerous action and the safe alternative"
    )


async def test_the_check_command_leaves_the_catalogue_unchanged(tmp_path, monkeypatch):
    """The rubric advises; it never refuses a file or alters what ``/skills``
    lists."""
    monkeypatch.chdir(tmp_path)
    path = skill(
        project_skills(tmp_path),
        "thin",
        skill_md("THIN", body="A calm process with words and nothing else. " * 8),
    )

    async with plugin() as ctx:
        listing = await command(ctx, "skills")
        checked = await command(ctx, "skills", "check")

    assert listing == f"- thin: THIN ({path})"
    assert checked is not None and "does not say where the task fails" in checked


async def test_the_rubric_is_computed_once_per_unchanged_file(tmp_path, monkeypatch):
    """The parse cache keyed by file stat carries the warnings with it: two
    listings of an unchanged tree compute the rubric once."""
    monkeypatch.chdir(tmp_path)
    skill(project_skills(tmp_path), "clean", skill_md("CLEAN", body=_COMPLETE))
    calls: list[str] = []
    original = skill_module._warnings

    def counted(body: str) -> tuple[str, ...]:
        calls.append(body)
        return original(body)

    monkeypatch.setattr(skill_module, "_warnings", counted)

    async with plugin() as ctx:
        await command(ctx, "skills", "check")
        await command(ctx, "skills", "check")

    assert len(calls) == 1


# --- load attribution --------------------------------------------------------


async def test_the_tool_announces_the_skill_with_its_session(tmp_path, monkeypatch):
    """A successful tool load emits one ``skill.loaded`` naming the skill, its
    file and the conversation the call belongs to."""
    monkeypatch.chdir(tmp_path)
    path = skill(project_skills(tmp_path), "pdf", skill_md("PDF"))
    bus = EventBus()
    seen: list[Event] = []

    async def record(event: Event) -> None:
        seen.append(event)

    bus.subscribe(record, kinds=["skill.loaded"])

    async with plugin(bus=bus) as ctx:
        await call(ctx, {"name": "pdf"})
        await bus.drain()

    [event] = seen
    assert event.kind == "skill.loaded"
    assert event.detail == {
        "name": "pdf",
        "path": str(path),
        "session": SESSION.id,
    }


async def test_an_unknown_skill_announces_nothing(tmp_path, monkeypatch):
    """A refused name raises before any body leaves its file, so no event
    claims a load that did not happen."""
    monkeypatch.chdir(tmp_path)
    skill(project_skills(tmp_path), "pdf", skill_md("PDF"))
    bus = EventBus()
    seen: list[Event] = []

    async def record(event: Event) -> None:
        seen.append(event)

    bus.subscribe(record, kinds=["skill.loaded"])

    async with plugin(bus=bus) as ctx:
        with pytest.raises(ValueError):
            await call(ctx, {"name": "nope"})
        await bus.drain()

    assert seen == []


async def test_the_skill_command_announces_without_a_session(tmp_path, monkeypatch):
    """``/skill`` is the operator's door, not a turn's: the same event rides
    without a session key."""
    monkeypatch.chdir(tmp_path)
    path = skill(project_skills(tmp_path), "pdf", skill_md("PDF"))
    bus = EventBus()
    seen: list[Event] = []

    async def record(event: Event) -> None:
        seen.append(event)

    bus.subscribe(record, kinds=["skill.loaded"])

    async with plugin(bus=bus) as ctx:
        await command(ctx, "skill", "pdf")
        await bus.drain()

    [event] = seen
    assert event.detail == {"name": "pdf", "path": str(path)}


# --- the commands ------------------------------------------------------------


async def test_the_skills_command_lists_each_skill_with_its_path(tmp_path, monkeypatch):
    """``/skills`` prints one sorted line per skill: name, description, path."""
    monkeypatch.chdir(tmp_path)
    pdf = skill(project_skills(tmp_path), "pdf", skill_md("PDF THINGS"))
    tdd = skill(project_skills(tmp_path), "tdd", skill_md("TESTS FIRST"))

    async with plugin() as ctx:
        out = await command(ctx, "skills")

    assert out == (
        f"- pdf: PDF THINGS ({pdf.resolve()})\n"
        f"- tdd: TESTS FIRST ({tdd.resolve()})"
    )


async def test_the_skills_command_with_no_skills_says_so(tmp_path, monkeypatch):
    """An empty catalogue answers in one sentence rather than an empty string."""
    monkeypatch.chdir(tmp_path)

    async with plugin() as ctx:
        assert await command(ctx, "skills") == "no skills found"


async def test_the_skill_command_loads_the_body_for_the_next_turn(tmp_path, monkeypatch):
    """``/skill <name> [arguments]`` renders the body at command time; the next
    ``system_context`` carries it once, with the arguments filled, and a later
    turn gets the catalogue alone."""
    monkeypatch.chdir(tmp_path)
    path = skill(project_skills(tmp_path), "pdf", skill_md("PDF", body="RUN $ARGUMENTS"))

    async with plugin() as ctx:
        await ctx.set_resource_session(SESSION.id)
        queued = await command(ctx, "skill", "pdf --fast")
        assert queued == "skill pdf queued; it loads with your next message"

        note = f"[skill pdf]\nbase: {path.parent.resolve()}\n\nRUN --fast"
        first = fragment(ctx, tmp_path)
        assert first is not None
        assert note in first
        second = fragment(ctx, tmp_path)
        assert second is not None
        assert note not in second


async def test_a_queued_body_stays_with_its_own_session(tmp_path, monkeypatch):
    """A body queued by ``/skill`` in one session appears in that session's
    next fragment and never in another session's."""
    monkeypatch.chdir(tmp_path)
    path = skill(project_skills(tmp_path), "pdf", skill_md("PDF", body="RUN $ARGUMENTS"))
    other = Session(id="other-session")

    async with plugin() as ctx:
        await ctx.set_resource_session(SESSION.id)
        await command(ctx, "skill", "pdf --fast")

        note = f"[skill pdf]\nbase: {path.parent.resolve()}\n\nRUN --fast"
        foreign = fragment(ctx, tmp_path, session=other)
        assert foreign is not None
        assert note not in foreign
        own = fragment(ctx, tmp_path, session=SESSION)
        assert own is not None and note in own
        assert note not in (fragment(ctx, tmp_path, session=other) or "")
        assert note not in (fragment(ctx, tmp_path, session=SESSION) or "")


async def test_a_queued_body_survives_a_session_switch_to_its_own_session(
    tmp_path, monkeypatch
):
    """Switching the active session before the turn does not move a queued
    body to the new session; switching back delivers it to the original one."""
    monkeypatch.chdir(tmp_path)
    path = skill(project_skills(tmp_path), "pdf", skill_md("PDF", body="BODY"))
    first = Session(id="session-a")
    second = Session(id="session-b")

    async with plugin() as ctx:
        await ctx.set_resource_session(first.id)
        await command(ctx, "skill", "pdf")
        await ctx.set_resource_session(second.id)

        note = f"[skill pdf]\nbase: {path.parent.resolve()}\n\nBODY"
        assert note not in (fragment(ctx, tmp_path, session=second) or "")
        await ctx.set_resource_session(first.id)
        assert note in (fragment(ctx, tmp_path, session=first) or "")


async def test_a_queued_body_without_an_active_session_never_reaches_a_session(
    tmp_path, monkeypatch
):
    """With no active session the body stays under the empty namespace and a
    named session's fragment does not pick it up."""
    monkeypatch.chdir(tmp_path)
    skill(project_skills(tmp_path), "pdf", skill_md("PDF", body="HIDDEN"))

    async with plugin() as ctx:
        await command(ctx, "skill", "pdf")
        found = fragment(ctx, tmp_path)
        assert found is not None
        assert "HIDDEN" not in found


async def test_the_load_action_queues_for_the_active_session(tmp_path, monkeypatch):
    """The ``Skill`` resource ``load`` action keys its body by the active
    session, so only that session consumes it."""
    monkeypatch.chdir(tmp_path)
    path = skill(project_skills(tmp_path), "pdf", skill_md("PDF", body="USE $ARGUMENTS"))
    first = Session(id="session-a")
    second = Session(id="session-b")

    async with plugin() as ctx:
        await ctx.set_resource_session(first.id)
        loaded = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="Skills/Skill",
                action="load",
                name="pdf",
                args={"arguments": "fast"},
            )
        )
        assert loaded.ok is True

        note = f"[skill pdf]\nbase: {path.parent.resolve()}\n\nUSE fast"
        assert note not in (fragment(ctx, tmp_path, session=second) or "")
        assert note in (fragment(ctx, tmp_path, session=first) or "")


async def test_a_queued_body_is_read_before_the_hook_runs(tmp_path, monkeypatch):
    """The command materialises the body, so the system fragment never touches
    the disk: deleting the file after ``/skill`` does not empty the note."""
    monkeypatch.chdir(tmp_path)
    path = skill(project_skills(tmp_path), "pdf", skill_md("PDF", body="KEEP ME"))

    async with plugin() as ctx:
        await ctx.set_resource_session(SESSION.id)
        await command(ctx, "skill", "pdf")
        path.unlink()
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert "KEEP ME" in found


async def test_an_unknown_skill_command_points_at_the_listing(tmp_path, monkeypatch):
    """An unknown name answers with an error naming ``/skills`` and queues nothing."""
    monkeypatch.chdir(tmp_path)
    skill(project_skills(tmp_path), "pdf", skill_md("PDF"))

    async with plugin() as ctx:
        out = await command(ctx, "skill", "nope")

        assert out is not None
        assert "nope" in out
        assert "/skills" in out
        found = fragment(ctx, tmp_path)
        assert found is not None
        assert "[skill" not in found


# --- setup and configuration -------------------------------------------------


async def test_setup_registers_all_three_extension_points(tmp_path, monkeypatch):
    """All three specs were declared before the implementation, or
    registration would have been refused; each hook is on the relay and
    answers."""
    monkeypatch.chdir(tmp_path)
    skill(project_skills(tmp_path), "pdf", skill_md("PDF"))

    async with plugin() as ctx:
        assert getattr(ctx.hook, "system_context", None) is not None
        assert getattr(ctx.hook, "tools", None) is not None
        assert getattr(ctx.hook, "commands", None) is not None

        found = fragment(ctx, tmp_path)
        assert found is not None and "- pdf: PDF" in found


async def test_setup_reads_the_section(tmp_path, monkeypatch):
    """The hooks serve the configured values, not the defaults."""
    monkeypatch.chdir(tmp_path)
    skill(project_skills(tmp_path), "long", skill_md("abcdefghijklmnop"))

    async with plugin(description_chars=10) as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert "abcdefghi…" in found


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ({"colour": "red"}, "colour"),
        ({"max_chars": -1}, "$.max_chars"),
        ({"description_chars": -1}, "$.description_chars"),
        ({"max_body_chars": -1}, "$.max_body_chars"),
        ({"project_dirs": "skills"}, "$.project_dirs"),
        ({"include": "pdf"}, "$.include"),
    ],
    ids=["unknown-key", "budget-negative", "description-negative", "body-negative", "dirs-as-string", "include-as-string"],
)
def test_a_value_the_spec_refuses_is_a_configuration_error(section: dict, field: str):
    """The section converts through ``SkillConfig`` before any setup: an
    unknown key, a bound below zero or a value of the wrong kind names the
    plugin and the field."""
    with pytest.raises(ConfigError) as exc:
        real_ctx(Skills, config=AppConfig(plugin_config={"Skills": section}))

    assert "plugin 'Skills' configuration failed validation" in str(exc.value)
    assert field in str(exc.value)


async def test_an_assembly_without_the_plugin_has_none_of_the_hooks():
    """With no skill plugin installed, none of the three hook names exists."""
    async with assembly(plan_of()) as (ctx, asm):
        await asm.setup_all()

        assert getattr(ctx.hook, "system_context", None) is None
        assert getattr(ctx.hook, "tools", None) is None
        assert getattr(ctx.hook, "commands", None) is None


# --- the assembly root -------------------------------------------------------


async def test_tool_commands_and_resource_actions_use_the_assembly_root(
    tmp_path, monkeypatch, coco_home
):
    """An assembly rooted away from the process cwd agrees across the catalogue,
    the tool, both commands and the Skill resource action, and a tool call
    leaves the action root on the assembly root."""
    work = tmp_path / "work"
    project = tmp_path / "project"
    work.mkdir()
    skill(project_skills(work), "decoy", skill_md("DECOY"))
    path = skill(
        project_skills(project), "rooted", skill_md("ROOTED", body="RUN $ARGUMENTS")
    )
    monkeypatch.chdir(work)

    async with plugin(root=project) as ctx:
        await ctx.set_resource_session(SESSION.id)
        result = await call(ctx, {"name": "rooted"})
        assert result == (
            f"# skill: rooted\nbase: {path.parent.resolve()}\n\nRUN $ARGUMENTS"
        )

        loaded = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="Skills/Skill",
                action="load",
                name="rooted",
                args={"arguments": "from-action"},
            )
        )
        assert loaded.ok is True
        assert "rooted" in loaded.result.text

        catalogue = fragment(ctx, project)
        assert catalogue is not None
        assert "- rooted: ROOTED" in catalogue
        assert "decoy" not in catalogue

        listing = await command(ctx, "skills")
        assert listing == f"- rooted: ROOTED ({path.resolve()})"

        queued = await command(ctx, "skill", "rooted --fast")
        assert queued == "skill rooted queued; it loads with your next message"

        turn = fragment(ctx, project)
        assert turn is not None
        note = f"[skill rooted]\nbase: {path.parent.resolve()}\n\nRUN --fast"
        assert note in turn
