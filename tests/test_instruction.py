"""The instruction plugin: discovery, filtering, frontmatter, triggers, notes.

The two hooks are driven through the real machinery -- a RealContext and the
pluggy relay -- in the order the loop calls them: ``system_context`` once per
turn, then ``turn_notes`` before each model call. Tests that assert counts or
absence configure a unique file name, so an AGENTS.md that happens to sit
above the temporary directory cannot change the outcome; the default names
are checked by containment and relative order only. ``coco_home`` keeps the
global sources hermetic: every test reads them from a relocated configuration
home, never the developer's.
"""

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from coco.api.config import AppConfig
from coco.api.errors import ConfigError
from coco.api.hooks import RoundCall
from coco.api.models import Event, EventKind, Session, ToolCall
from coco.api.provider import ModelSpec
from coco.core.bus import EventBus
from coco.core.context import RealContext
from coco.instruction import InstructionConfig, Instructions

from conftest import assembly, plan_of, real_ctx, set_up

pytestmark = pytest.mark.anyio

SESSION = Session(id="session")
SPEC = ModelSpec(id="scripted")


@pytest.fixture(autouse=True)
def _hermetic_home(coco_home):
    """Every test reads its global sources from the relocated configuration home."""
    return coco_home


def write(path: Path, text: str) -> Path:
    """Write a file, creating its directory; the path is handed back for the test."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def frontmatter(block: str, body: str = "BODY") -> str:
    """An instruction file: the frontmatter block between ``---`` fences, then the body."""
    return f"---\n{block}\n---\n{body}\n"


def call(name: str, arguments: str = "{}", result: str = "ok") -> RoundCall:
    """One executed call as the loop hands it to the notes hook."""
    return RoundCall(call=ToolCall(id=f"{name}-1", name=name, arguments=arguments), result=result)


@asynccontextmanager
async def plugin(*, bus: EventBus | None = None, **section: object) -> AsyncIterator[RealContext]:
    """The real plugin set up over one ``instruction`` section; its hooks are on the context."""
    app = AppConfig(plugin_config={"Instructions": dict(section)})
    async with assembly(plan_of(Instructions, config=app), config=app, bus=bus) as (ctx, asm):
        await asm.setup_all()
        yield ctx


def fragment(
    ctx: RealContext, root: Path, session: Session = SESSION, spec: ModelSpec = SPEC
) -> str | None:
    """One turn's system fragment, asked for as the loop asks."""
    results = ctx.hook.system_context(root=root, session=session, spec=spec)
    return results[0] if results else None


def notes(
    ctx: RealContext,
    calls: Sequence[RoundCall] = (),
    *,
    session: Session = SESSION,
    spec: ModelSpec = SPEC,
) -> str | None:
    """One call's one-shot guidance, asked for as the loop asks."""
    results = ctx.hook.turn_notes(session=session, spec=spec, calls=tuple(calls))
    return results[0] if results else None


def directory(tmp_path: Path) -> Path:
    """The project's default instruction directory under the test's root."""
    return tmp_path / ".agents" / "instruction"


# --- discovery ---------------------------------------------------------------


async def test_the_shipped_project_files_are_read_in_their_listed_order(tmp_path):
    """AGENTS.md and CLAUDE.md are both read when both exist, in the order the
    default list names them."""
    write(tmp_path / "AGENTS.md", "AGENTS MARKER")
    write(tmp_path / "CLAUDE.md", "CLAUDE MARKER")

    async with plugin() as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert found.index("AGENTS MARKER") < found.index("CLAUDE MARKER")


async def test_outer_directories_come_first(tmp_path):
    """The walk goes up: a file above the working directory is read, and its
    text lands before the file nearer the conversation."""
    write(tmp_path / "PROJECT_NOTES.md", "OUTER RULE")
    child = tmp_path / "child"
    write(child / "PROJECT_NOTES.md", "NEAR RULE")

    async with plugin(project_files=["PROJECT_NOTES.md"]) as ctx:
        found = fragment(ctx, child)

    assert found is not None
    assert found.index("OUTER RULE") < found.index("NEAR RULE")


async def test_a_path_reached_twice_is_read_once(tmp_path):
    """Two directories on the walk that resolve to one file read it once."""
    write(tmp_path / "a" / "PROJECT_NOTES.md", "READ ONCE")
    root = tmp_path / "a" / ".." / "a"

    async with plugin(project_files=["PROJECT_NOTES.md"]) as ctx:
        found = fragment(ctx, root)

    assert found is not None
    assert found.count("READ ONCE") == 1


async def test_the_instruction_directory_reads_md_files_in_name_order(tmp_path):
    """The default project directory is ``.agents/instruction``: its ``*.md``
    files are read, sorted by name; other suffixes are not instruction files."""
    write(directory(tmp_path) / "b.md", "SECOND")
    write(directory(tmp_path) / "a.md", "FIRST")
    write(directory(tmp_path) / "c.txt", "NOT MARKDOWN")

    async with plugin() as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert found.index("FIRST") < found.index("SECOND")
    assert "NOT MARKDOWN" not in found


async def test_the_global_sources_read_from_the_configuration_home(tmp_path, coco_home):
    """The operator's AGENTS.md and ``instruction/*.md`` sit under the
    configuration home, not under the project."""
    write(coco_home / "AGENTS.md", "GLOBAL FILE")
    write(coco_home / "instruction" / "g.md", "GLOBAL DIRECTORY")

    async with plugin() as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert "GLOBAL FILE" in found
    assert "GLOBAL DIRECTORY" in found


async def test_the_fragment_reads_global_then_project_then_instructions(tmp_path, coco_home):
    """Global files, then project files, then the instruction directories
    (global first); every section is headed by the file it came from."""
    write(coco_home / "AGENTS.md", "GLOBAL FILE")
    write(coco_home / "instruction" / "g.md", "GLOBAL DIRECTORY")
    write(tmp_path / "AGENTS.md", "PROJECT FILE")
    write(directory(tmp_path) / "p.md", "PROJECT DIRECTORY")

    async with plugin() as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    marks = ("GLOBAL FILE", "PROJECT FILE", "GLOBAL DIRECTORY", "PROJECT DIRECTORY")
    order = [found.index(mark) for mark in marks]
    assert order == sorted(order)
    assert f"# from {directory(tmp_path) / 'p.md'}\n\nPROJECT DIRECTORY" in found


async def test_a_section_names_its_source_and_target(tmp_path):
    """The header tells the model which file a rule came from, and the plugin
    the file says it belongs to."""
    write(directory(tmp_path) / "style.md", frontmatter("target: review", "STYLE RULE"))

    async with plugin() as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert f"# from {directory(tmp_path) / 'style.md'} → review\n\nSTYLE RULE" in found


async def test_no_source_declines(tmp_path):
    """Nothing found means ``None``: the plugin declines rather than
    contributing a preamble alone."""
    async with plugin() as ctx:
        assert fragment(ctx, tmp_path) is None


async def test_an_empty_file_contributes_nothing(tmp_path):
    """Whitespace is not guidance: an empty file is skipped, header and all."""
    write(tmp_path / "PROJECT_NOTES.md", "  \n\n")

    async with plugin(project_files=["PROJECT_NOTES.md"]) as ctx:
        assert fragment(ctx, tmp_path) is None


async def test_an_instruction_file_with_an_empty_body_is_skipped(tmp_path):
    """Frontmatter alone says nothing: a file with no body is not an instruction."""
    write(directory(tmp_path) / "hollow.md", "---\ntarget: review\n---\n   \n")

    async with plugin() as ctx:
        assert fragment(ctx, tmp_path) is None


# --- closing a source --------------------------------------------------------


@pytest.mark.parametrize(
    ("section", "gone"),
    [
        ({"project_files": []}, "PROJECT FILE"),
        ({"project_dir": ""}, "PROJECT DIRECTORY"),
        ({"global_files": []}, "GLOBAL FILE"),
        ({"global_dir": ""}, "GLOBAL DIRECTORY"),
    ],
    ids=["project-files", "project-dir", "global-files", "global-dir"],
)
async def test_an_empty_source_is_closed(tmp_path, coco_home, section: dict, gone: str):
    """An empty list or string closes its source and only its source: the
    other three still land."""
    marks = ("GLOBAL FILE", "GLOBAL DIRECTORY", "PROJECT FILE", "PROJECT DIRECTORY")
    write(coco_home / "AGENTS.md", marks[0])
    write(coco_home / "instruction" / "g.md", marks[1])
    write(tmp_path / "AGENTS.md", marks[2])
    write(directory(tmp_path) / "p.md", marks[3])

    async with plugin(**section) as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert gone not in found
    assert all(mark in found for mark in marks if mark != gone)


# --- filtering ---------------------------------------------------------------


async def test_ignore_subtracts_from_every_source(tmp_path, coco_home):
    """``ignore`` patterns are fnmatch on the file name and reach the named
    files and the directory scan alike, global sources included."""
    write(coco_home / "AGENTS.md", "GLOBAL AGENTS")
    write(tmp_path / "AGENTS.md", "PROJECT AGENTS")
    write(tmp_path / "CLAUDE.md", "CLAUDE MARKER")
    write(directory(tmp_path) / "keep.md", "KEEP")
    write(directory(tmp_path) / "skip-me.md", "SKIP")

    async with plugin(ignore=["AGENTS.md", "skip-*.md"]) as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert "AGENTS" not in found
    assert "SKIP" not in found
    assert "CLAUDE MARKER" in found
    assert "KEEP" in found


async def test_include_whitelists_the_directory_scan_alone(tmp_path):
    """``include`` keeps only the directory files it names; the named files
    are an explicit list, so it does not apply to them."""
    write(tmp_path / "AGENTS.md", "AGENTS MARKER")
    write(directory(tmp_path) / "keep.md", "KEEP")
    write(directory(tmp_path) / "other.md", "OTHER")

    async with plugin(include=["keep*.md"]) as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert "AGENTS MARKER" in found
    assert "KEEP" in found
    assert "OTHER" not in found


# --- standing instructions ---------------------------------------------------


async def test_an_instruction_file_without_frontmatter_is_standing(tmp_path):
    """A plain ``*.md`` is guidance for every turn: in the fragment, headed
    by its path, and never a note."""
    write(directory(tmp_path) / "style.md", "STYLE RULE")

    async with plugin() as ctx:
        found = fragment(ctx, tmp_path)
        assert notes(ctx, [call("read_file")]) is None

    assert found is not None
    assert f"# from {directory(tmp_path) / 'style.md'}\n\nSTYLE RULE" in found


async def test_frontmatter_without_on_is_standing(tmp_path):
    """``on`` is what makes a trigger: a block that carries only a target
    leaves the file standing, in the fragment from the first turn."""
    write(directory(tmp_path) / "style.md", frontmatter("target: review\nonce: true", "STYLE RULE"))

    async with plugin() as ctx:
        found = fragment(ctx, tmp_path)
        assert notes(ctx, [call("read_file")]) is None

    assert found is not None
    assert "STYLE RULE" in found


# --- triggers ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("block", "calls", "spec_id", "matched"),
    [
        ("on:\n  tool: read_file", [call("read_file")], "scripted", True),
        ("on:\n  tool: read_file", [call("grep")], "scripted", False),
        ("on:\n  tool: [read_file, grep]", [call("grep")], "scripted", True),
        ('on:\n  path: "docs/**/*.md"', [call("read_file", '{"path": "docs/a/b.md"}')], "scripted", True),
        ('on:\n  path: "docs/**"', [call("read_file", '{"path": "src/a.md"}')], "scripted", False),
        (
            'on:\n  path: ["src/**", "docs/**"]',
            [call("read_file", '{"path": "docs/x.md"}')],
            "scripted",
            True,
        ),
        (
            """on:\n  command: '\\bpytest\\b'""",
            [call("run_command", '{"command": "uv run pytest -q"}')],
            "scripted",
            True,
        ),
        ('on:\n  command: "pytest"', [call("run_command", '{"command": "ls"}')], "scripted", False),
        ('on:\n  error: "exit 2"', [call("run_command", "{}", result="exit 2")], "scripted", True),
        ('on:\n  error: "exit 2"', [call("run_command", "{}", result="all good")], "scripted", False),
    ],
    ids=[
        "tool-hit",
        "tool-miss",
        "tool-list-or",
        "path-fnmatch-hit",
        "path-fnmatch-miss",
        "path-list-or",
        "command-regex-hit",
        "command-regex-miss",
        "error-regex-hit",
        "error-regex-miss",
    ],
)
async def test_each_trigger_key_matches_its_own_evidence(
    tmp_path, block: str, calls: list, spec_id: str, matched: bool
):
    """A ``once`` file makes the match visible: its text rides the call when
    the key matches, and nothing rides when it does not. The model key is
    answered at assembly, not here, and has its own tests below."""
    write(directory(tmp_path) / "t.md", frontmatter(f"{block}\nonce: true", "TRIGGERED"))

    async with plugin() as ctx:
        fragment(ctx, tmp_path)
        got = notes(ctx, calls, spec=ModelSpec(id=spec_id))

    assert got == ("[instruction t]\n\nTRIGGERED" if matched else None)


async def test_the_model_key_matches_at_assembly(tmp_path):
    """A pure-``model`` trigger is answered when the fragment is assembled,
    where the turn's model is already known: the matching model's very first
    turn carries it and a different model's turn does not; ``once`` spends it
    at its first fragment, and another session starts fresh."""
    write(directory(tmp_path) / "t.md", frontmatter("on:\n  model: glm\nonce: true", "MODEL"))

    async with plugin() as ctx:
        miss = fragment(ctx, tmp_path, spec=ModelSpec(id="scripted"))
        assert miss is None, "another model's turn carries nothing"

        hit = fragment(ctx, tmp_path, spec=ModelSpec(id="glm-4"))
        assert hit is not None and "MODEL" in hit

        spent = fragment(ctx, tmp_path, spec=ModelSpec(id="glm-4"))
        assert spent is None, "once: one turn's fragment and it is gone"

        fresh = fragment(ctx, tmp_path, session=Session(id="other"), spec=ModelSpec(id="glm-4"))
        assert fresh is not None and "MODEL" in fresh, "another session starts fresh"


async def test_a_model_scoped_instruction_stands_while_the_model_matches(tmp_path):
    """Without ``once`` the model-scoped file is in every matching turn's
    fragment and drops out when the turn runs another model -- the model key
    is re-checked per turn, not armed once per session."""
    write(directory(tmp_path) / "t.md", frontmatter("on:\n  model: glm", "MODEL"))

    async with plugin() as ctx:
        on = fragment(ctx, tmp_path, spec=ModelSpec(id="glm-4"))
        assert on is not None and "MODEL" in on

        off = fragment(ctx, tmp_path, spec=ModelSpec(id="scripted"))
        assert off is None, "no standing source and the model no longer matches"

        back = fragment(ctx, tmp_path, spec=ModelSpec(id="glm-4.5"))
        assert back is not None and "MODEL" in back


async def test_a_model_scoped_once_instruction_dropped_by_the_budget_stays_unspent(tmp_path):
    """A standing file that fills the budget drops the model-scoped ``once``
    section after it; the instruction stays unspent, so once the standing file
    is gone a later turn delivers it once and only then spends it."""
    standing = write(tmp_path / "AGENTS.md", "x" * 1000)
    write(directory(tmp_path) / "t.md", frontmatter("on:\n  model: glm\nonce: true", "MODEL"))
    glm = ModelSpec(id="glm-4")

    async with plugin(project_files=["AGENTS.md"], max_chars=500) as ctx:
        clipped = fragment(ctx, tmp_path, spec=glm)
        assert clipped is not None
        assert "…(clipped)" in clipped
        assert "MODEL" not in clipped, "the model-scoped section sits after the clipped one"

        standing.unlink()
        delivered = fragment(ctx, tmp_path, spec=glm)
        assert delivered is not None and "MODEL" in delivered

        assert fragment(ctx, tmp_path, spec=glm) is None, "once: spent once delivered"


async def test_a_model_scoped_once_instruction_is_unspent_when_the_render_is_empty(tmp_path):
    """A budget smaller than the clip note renders nothing; the model-scoped
    ``once`` instruction is not spent, and a later turn with room delivers it
    once."""
    write(directory(tmp_path) / "t.md", frontmatter("on:\n  model: glm\nonce: true", "MODEL"))
    glm = ModelSpec(id="glm-4")
    instructions = Instructions()
    config = AppConfig(plugin_config={"Instructions": {"max_chars": 5}})
    await set_up(instructions, "Instructions", config=config)

    assert instructions.system_context(root=tmp_path, session=SESSION, spec=glm) is None

    instructions._cfg = InstructionConfig()
    delivered = instructions.system_context(root=tmp_path, session=SESSION, spec=glm)
    assert delivered is not None and "MODEL" in delivered
    assert instructions.system_context(root=tmp_path, session=SESSION, spec=glm) is None


async def test_a_model_scoped_once_instruction_clipped_to_its_header_stays_unspent(tmp_path):
    """A clip that leaves only the section's header -- no guidance body --
    does not spend the ``once`` instruction: the model never saw its text,
    so a later turn with room still delivers it."""
    from coco.instruction import _CLIPPED

    glm = ModelSpec(id="glm-4")
    write(directory(tmp_path) / "t.md", frontmatter("on:\n  model: glm\nonce: true", "MODEL"))

    # Case 1: a budget that fits the clip note but no section content.
    instructions = Instructions()
    config = AppConfig(plugin_config={"Instructions": {"max_chars": len(_CLIPPED)}})
    await set_up(instructions, "Instructions", config=config)
    assert instructions.system_context(root=tmp_path, session=SESSION, spec=glm) is None

    # Case 2: a standing file eats the budget, so the ``once`` section is
    # clipped to a partial header with no body characters.
    agents = write(tmp_path / "AGENTS.md", "x" * 100)
    target = directory(tmp_path) / "t.md"
    header_len = len(f"# from {target}\n\n")
    standing_len = len(f"# from {agents}\n\n") + 100
    max_chars = standing_len + header_len + len(_CLIPPED) - 9

    async with plugin(project_files=["AGENTS.md"], max_chars=max_chars) as ctx:
        clipped = fragment(ctx, tmp_path, spec=glm)
        assert clipped is not None
        assert "…(clipped)" in clipped
        assert "MODEL" not in clipped, "the clip left only the header"

        agents.unlink()
        delivered = fragment(ctx, tmp_path, spec=glm)
        assert delivered is not None and "MODEL" in delivered
        assert fragment(ctx, tmp_path, spec=glm) is None, "once: spent once delivered"


async def test_a_mixed_trigger_with_a_model_key_rides_the_round(tmp_path):
    """A trigger carrying ``model`` beside a round key is not answered at
    assembly -- the round key has nothing to match there; it fires on the
    round that satisfies both keys, and one matching key alone does not."""
    write(
        directory(tmp_path) / "t.md",
        frontmatter("on:\n  tool: read_file\n  model: glm\nonce: true", "MIXED"),
    )
    glm = ModelSpec(id="glm-4")

    async with plugin() as ctx:
        assert fragment(ctx, tmp_path, spec=glm) is None, "not an assembly-time file"
        assert notes(ctx, [call("grep")], spec=glm) is None, "the tool key misses"
        assert notes(ctx, [call("read_file")], spec=ModelSpec(id="scripted")) is None, (
            "the model key misses"
        )
        assert notes(ctx, [call("read_file")], spec=glm) == "[instruction t]\n\nMIXED"


async def test_keys_combine_with_and(tmp_path):
    """Every key present must match; one key matching alone arms nothing."""
    block = 'on:\n  tool: [read_file, grep]\n  path: "docs/**"'
    write(directory(tmp_path) / "t.md", frontmatter(f"{block}\nonce: true", "TRIGGERED"))
    both = [call("grep", '{"path": "docs/x.md"}')]
    tool_only = [call("grep", '{"path": "src/x.md"}')]
    path_only = [call("write_file", '{"path": "docs/x.md"}')]

    async with plugin() as ctx:
        fragment(ctx, tmp_path)
        assert notes(ctx, tool_only) is None
        assert notes(ctx, path_only) is None
        assert notes(ctx, both) == "[instruction t]\n\nTRIGGERED"


async def test_a_call_with_unparseable_arguments_matches_no_path_or_command(tmp_path):
    """Arguments that are not JSON match neither a path nor a command
    trigger; the tool name is still the call's own."""
    write(directory(tmp_path) / "p.md", frontmatter('on:\n  path: "docs/**"\nonce: true', "PATH"))
    write(directory(tmp_path) / "c.md", frontmatter('on:\n  command: "ls"\nonce: true', "COMMAND"))
    write(directory(tmp_path) / "t.md", frontmatter("on:\n  tool: run_command\nonce: true", "TOOL"))
    broken = [call("run_command", arguments="{not json")]

    async with plugin() as ctx:
        fragment(ctx, tmp_path)
        got = notes(ctx, broken)

    assert got == "[instruction t]\n\nTOOL"


async def test_an_argument_that_is_not_a_string_matches_nothing(tmp_path):
    """A ``path`` that is not a string cannot be matched against a pattern."""
    write(directory(tmp_path) / "t.md", frontmatter('on:\n  path: "*"\nonce: true', "TRIGGERED"))

    async with plugin() as ctx:
        fragment(ctx, tmp_path)
        got = notes(ctx, [call("read_file", '{"path": ["docs/a.md"]}')])

    assert got is None


# --- armed instructions ------------------------------------------------------


async def test_a_plain_trigger_arms_the_instruction_without_a_note(tmp_path):
    """Without ``once``, a hit arms the file for the session's later
    fragments and says nothing on the call; the fragment before the hit did
    not carry it, and one file is one section however many times it hits."""
    block = "on:\n  tool: read_file\ntarget: review"
    write(directory(tmp_path) / "s.md", "STANDING")
    write(directory(tmp_path) / "t.md", frontmatter(block, "ARMED"))

    async with plugin() as ctx:
        before = fragment(ctx, tmp_path)
        assert before is not None and "STANDING" in before and "ARMED" not in before

        assert notes(ctx, [call("read_file")]) is None

        after = fragment(ctx, tmp_path)
        assert after is not None
        assert f"# from {directory(tmp_path) / 't.md'} → review\n\nARMED" in after
        assert after.index("STANDING") < after.index("ARMED"), "armed guidance sits after the standing files"

        assert notes(ctx, [call("read_file")]) is None
        later = fragment(ctx, tmp_path)
        assert later is not None and later.count("ARMED") == 1


async def test_an_armed_instruction_stays_for_the_session_and_that_session_alone(tmp_path):
    """Armed means the rest of the session, trigger or no trigger; another
    session never sees another's armed set."""
    write(directory(tmp_path) / "s.md", "STANDING")
    write(directory(tmp_path) / "t.md", frontmatter("on:\n  tool: read_file", "ARMED"))

    async with plugin() as ctx:
        fragment(ctx, tmp_path)
        assert notes(ctx, [call("read_file")]) is None
        mine = fragment(ctx, tmp_path)
        assert mine is not None and "ARMED" in mine

        later = fragment(ctx, tmp_path)
        assert later is not None and "ARMED" in later

        other = fragment(ctx, tmp_path, session=Session(id="other"))
        assert other is not None and "ARMED" not in other and "STANDING" in other


# --- one-shot instructions ---------------------------------------------------


async def test_a_once_instruction_rides_one_call_and_is_spent(tmp_path):
    """A ``once`` hit hands its text to that one call, in discovery order,
    with or without a target; the next call gets nothing, the fragment never
    carries it, and another session starts fresh."""
    write(directory(tmp_path) / "s.md", "STANDING")
    write(directory(tmp_path) / "t.md", frontmatter("on:\n  tool: read_file\nonce: true", "FIRST"))
    write(
        directory(tmp_path) / "u.md",
        frontmatter("on:\n  tool: read_file\ntarget: auto-review\nonce: true", "SECOND"),
    )
    reads = [call("read_file")]

    async with plugin() as ctx:
        standing = fragment(ctx, tmp_path)
        assert standing is not None and "FIRST" not in standing and "SECOND" not in standing
        assert notes(ctx, reads) == "[instruction t]\n\nFIRST\n\n[instruction u → auto-review]\n\nSECOND"

        assert notes(ctx, reads) is None
        spent = fragment(ctx, tmp_path)
        assert spent is not None and "FIRST" not in spent and "SECOND" not in spent

        fragment(ctx, tmp_path)
        assert notes(ctx, reads) is None, "a new turn re-collects the file; spent stays spent"

        fragment(ctx, tmp_path, session=Session(id="other"))
        again = notes(ctx, reads, session=Session(id="other"))
        assert again is not None and "FIRST" in again


async def test_same_stem_across_directories_keeps_separate_state(tmp_path, coco_home):
    """State is keyed by the file's path, not its stem: two ``style.md`` files
    -- the operator's and the project's -- each get their own one shot on
    their own trigger, and spending one never silences the other."""
    write(
        coco_home / "instruction" / "style.md",
        frontmatter("on:\n  tool: read_file\nonce: true", "GLOBAL"),
    )
    write(directory(tmp_path) / "style.md", frontmatter("on:\n  tool: grep\nonce: true", "PROJECT"))

    async with plugin() as ctx:
        fragment(ctx, tmp_path)
        first = notes(ctx, [call("read_file")])
        second = notes(ctx, [call("grep")])

        assert first is not None and "GLOBAL" in first, "the global file's own shot"
        assert second is not None and "PROJECT" in second, "the namesake's is untouched"
        assert notes(ctx, [call("read_file")]) is None, "the global file is spent"
        assert notes(ctx, [call("grep")]) is None, "the project file is spent in its own right"


async def test_arming_one_stem_does_not_arm_its_namesake(tmp_path, coco_home):
    """Arming is keyed by path too: a hit on the operator's ``style.md``
    arms that file alone, and the project's namesake stays out of the
    fragment."""
    write(coco_home / "instruction" / "style.md", frontmatter("on:\n  tool: read_file", "GLOBAL"))
    write(directory(tmp_path) / "style.md", frontmatter("on:\n  tool: [grep]", "PROJECT"))

    async with plugin() as ctx:
        fragment(ctx, tmp_path)
        assert notes(ctx, [call("read_file")]) is None

        after = fragment(ctx, tmp_path)
        assert after is not None
        assert "GLOBAL" in after and "PROJECT" not in after


async def test_max_notes_bounds_one_call_and_the_rest_wait(tmp_path):
    """At most ``max_notes`` ride one call, in discovery order; the ones left
    out are not spent and ride the next call."""
    for stem in "abcd":
        body = frontmatter("on:\n  tool: read_file\nonce: true", stem.upper())
        write(directory(tmp_path) / f"{stem}.md", body)
    reads = [call("read_file")]

    async with plugin(max_notes=3) as ctx:
        fragment(ctx, tmp_path)
        first = notes(ctx, reads)
        assert first is not None
        assert first.count("[instruction ") == 3
        assert "[instruction d]" not in first

        assert notes(ctx, reads) == "[instruction d]\n\nD"
        assert notes(ctx, reads) is None


# --- the budget --------------------------------------------------------------


async def test_the_budget_clips_the_sections_and_drops_the_rest(tmp_path):
    """The character budget bounds the sections, preamble aside: the one
    that crosses it is cut with a note, and the ones after it are dropped."""
    write(tmp_path / "A_NOTES.md", "x" * 500)
    write(tmp_path / "B_NOTES.md", "AFTER")

    async with plugin(project_files=["A_NOTES.md", "B_NOTES.md"], max_chars=120) as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert "…(clipped)" in found
    assert found.count("x") < 500
    assert "AFTER" not in found
    assert "The files below" in found


async def test_the_budget_counts_the_separators_and_the_clip_note(tmp_path):
    """The budget is the rendered sections' total, the blank-line separators
    and the clip note included, and a budget too small for the note
    contributes nothing at all -- not a preamble over an empty list."""
    from coco.instruction import _PREAMBLE

    write(directory(tmp_path) / "a.md", "a" * 80)
    write(directory(tmp_path) / "b.md", "b" * 80)

    async with plugin(max_chars=100) as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    body = found[len(_PREAMBLE) + 2 :]
    assert len(body) <= 100
    assert body.endswith("…(clipped)")
    assert "b" * 10 not in body, "the section after the cut is dropped"

    async with plugin(max_chars=5) as ctx:
        assert fragment(ctx, tmp_path) is None


async def test_a_file_reached_by_two_sources_renders_once(tmp_path):
    """A named file that also sits inside a scanned directory -- AGENTS.md
    with ``project_dir: "."`` -- renders once: the named section wins and the
    scan skips the path already read."""
    write(tmp_path / "AGENTS.md", "ONE COPY")

    async with plugin(project_files=["AGENTS.md"], project_dir=".") as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    assert found.count("ONE COPY") == 1


# --- invalid frontmatter -----------------------------------------------------


async def reported(tmp_path: Path, text: str) -> str | None:
    """The one ``ERROR`` event's text for one instruction file, or ``None``
    when none was emitted; the file's body never reaches the fragment."""
    write(directory(tmp_path) / "bad.md", text)
    bus = EventBus()
    seen: list[Event] = []

    async def collect(event: Event) -> None:
        seen.append(event)

    async with plugin(bus=bus) as ctx:
        bus.subscribe(collect, name="collector")
        found = fragment(ctx, tmp_path)
        await bus.drain()

    assert found is None, "a refused file contributes nothing"
    return dict(seen[0].detail or {})["text"] if seen else None


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (frontmatter("on:\n  tool: [read_file, 1]"), "on.tool must be a string or a list of strings"),
        (frontmatter('on:\n  command: "("'), "on.command '(' is not a valid regular expression"),
        (frontmatter("on:\n  colour: red"), "unknown trigger 'colour'"),
        (frontmatter("on: read_file"), "on must be a mapping"),
        (frontmatter("colour: red"), "unknown frontmatter key 'colour'"),
        (frontmatter("target: [review]"), "target must be a string"),
        (frontmatter('once: "yes"'), "once must be a boolean"),
        ("---\n- a\n- b\n---\nBODY\n", "frontmatter must be a mapping"),
        ("---\non:\n  tool: read_file\nBODY\n", "frontmatter is not closed"),
    ],
    ids=[
        "tool-not-strings",
        "command-bad-regex",
        "unknown-trigger",
        "on-not-a-mapping",
        "unknown-key",
        "target-not-a-string",
        "once-not-a-bool",
        "block-not-a-mapping",
        "block-not-closed",
    ],
)
async def test_an_invalid_frontmatter_is_skipped_and_named(tmp_path, text: str, reason: str):
    """The file is skipped, and the event names the file and the reason."""
    got = await reported(tmp_path, text)

    assert got == f"instruction 'bad.md': {reason}"


async def test_an_invalid_file_is_reported_once_per_content(tmp_path, coco_home):
    """The same content is not reported again on a later turn; changed
    content is reported again, and the turn goes on either way."""
    path = write(directory(tmp_path) / "bad.md", frontmatter("on:\n  tool: [read_file, 1]", "NEVER SHOWN"))
    write(coco_home / "AGENTS.md", "GLOBAL FILE")
    bus = EventBus()
    seen: list[Event] = []

    async def collect(event: Event) -> None:
        seen.append(event)

    async with plugin(bus=bus) as ctx:
        bus.subscribe(collect, name="collector")
        first = fragment(ctx, tmp_path)
        await bus.drain()
        second = fragment(ctx, tmp_path)
        await bus.drain()

        assert first is not None and "NEVER SHOWN" not in first
        assert second is not None and "GLOBAL FILE" in second
        assert len(seen) == 1
        event = seen[0]
        assert event.kind == EventKind.ERROR
        assert dict(event.detail or {}) == {
            "category": "instruction",
            "text": "instruction 'bad.md': on.tool must be a string or a list of strings",
        }

        write(path, frontmatter("colour: red", "NEVER SHOWN"))
        fragment(ctx, tmp_path)
        await bus.drain()

    assert len(seen) == 2
    assert "unknown frontmatter key 'colour'" in dict(seen[1].detail or {})["text"]


async def test_a_file_that_recovers_is_read_again(tmp_path, coco_home):
    """A fixed file is back on the next turn: the parse cache follows the content."""
    path = write(directory(tmp_path) / "bad.md", frontmatter("colour: red", "FIXED"))

    async with plugin() as ctx:
        assert fragment(ctx, tmp_path) is None
        write(path, frontmatter("target: review", "FIXED"))
        found = fragment(ctx, tmp_path)

    assert found is not None and "FIXED" in found


# --- configuration -----------------------------------------------------------


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ({"colour": "red"}, "colour"),
        ({"max_notes": 0}, "$.max_notes"),
        ({"max_chars": -1}, "$.max_chars"),
        ({"max_notes": "lots"}, "$.max_notes"),
        ({"project_dir": ["docs"]}, "$.project_dir"),
        ({"project_files": "AGENTS.md"}, "$.project_files"),
    ],
    ids=["unknown-key", "notes-zero", "negative-budget", "notes-as-word", "dir-as-list", "files-as-string"],
)
def test_a_value_the_spec_refuses_is_a_configuration_error(section: dict, field: str):
    """The section converts through ``InstructionConfig`` before any setup: an
    unknown key, a bound below one, a negative budget or a value of the wrong
    kind names the plugin and the field."""
    with pytest.raises(ConfigError) as exc:
        real_ctx(Instructions, config=AppConfig(plugin_config={"Instructions": section}))

    assert "plugin 'Instructions' configuration failed validation" in str(exc.value)
    assert field in str(exc.value)


# --- setup -------------------------------------------------------------------


async def test_setup_without_a_section_reads_the_shipped_defaults(tmp_path, coco_home):
    """No section means the defaults: the two project names, the two
    directories and the configuration home, read on the first turn."""
    write(tmp_path / "AGENTS.md", "AGENTS MARKER")
    write(directory(tmp_path) / "p.md", "PROJECT DIRECTORY")
    write(coco_home / "AGENTS.md", "GLOBAL FILE")
    write(coco_home / "instruction" / "g.md", "GLOBAL DIRECTORY")

    async with plugin() as ctx:
        found = fragment(ctx, tmp_path)

    assert found is not None
    for mark in ("AGENTS MARKER", "PROJECT DIRECTORY", "GLOBAL FILE", "GLOBAL DIRECTORY"):
        assert mark in found


async def test_setup_registers_both_hooks_on_the_relay(tmp_path):
    """Both specs were declared before the implementation, or registration
    would have been refused; the loop's guard reads the same presence."""
    write(directory(tmp_path) / "t.md", frontmatter("on:\n  tool: read_file\nonce: true", "TRIGGERED"))

    async with plugin() as ctx:
        assert getattr(ctx.hook, "system_context", None) is not None
        assert getattr(ctx.hook, "turn_notes", None) is not None
        fragment(ctx, tmp_path)
        assert notes(ctx, [call("read_file")]) == "[instruction t]\n\nTRIGGERED"


async def test_an_assembly_without_the_plugin_has_neither_relay():
    """The loop's guard: with no instruction plugin, neither hook name exists."""
    async with assembly(plan_of()) as (ctx, asm):
        await asm.setup_all()

        assert getattr(ctx.hook, "system_context", None) is None
        assert getattr(ctx.hook, "turn_notes", None) is None
