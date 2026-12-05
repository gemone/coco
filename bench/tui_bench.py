"""TUI benchmarks. Run by hand: ``uv run python bench/tui_bench.py``.

Each case mounts the chat front and drives the same entry points the event loop
uses -- ``show_tool`` for the transcript, ``show_delta`` for a live reply -- and
times what the app thread spends on the work. A headless pilot settles layout
after each measured burst, so the numbers cover render+layout rather than the
call alone. See ``bench/README.md`` for what each case is for and the recorded
baseline.
"""

import asyncio
import statistics
import time
from collections.abc import Awaitable, Callable

from coco.agent.bridge import Bridge
from coco.agent.tui import AgentBlock, ChatApp
from rich.markdown import Markdown
from textual.containers import VerticalScroll
from textual.pilot import Pilot
from textual.widgets import Static


#: The transcript sizes the append and resize cases walk.
COUNTS = (50, 200, 500)

#: The live-buffer sizes the paint cases walk, in characters.
SIZES = (10_000, 50_000, 120_000, 250_000)

#: The tail a bounded live paint would render, in characters. The finish still
#: renders the whole reply once; only the streaming paints are bounded.
TAIL = 8_000

#: A realistic streamed body: short paragraphs, a list, a fenced block, and an
#: inline code span, repeated to whatever length a case needs.
_CHUNK = (
    "The worker records each call before it settles, so a crash leaves the\n"
    "last action visible. Two details matter here:\n\n"
    "1. the ledger is bounded, and\n"
    "2. the tail survives a clip.\n\n"
    "```python\nresult = run(step)\n```\n\n"
    "Then `_ledger_result` keeps both ends.\n\n"
)


def _body(size: int) -> str:
    """A streamed reply body of roughly ``size`` characters."""
    return (_CHUNK * (size // len(_CHUNK) + 1))[:size]


def _ms(seconds: float) -> str:
    return f"{seconds * 1000:>9.1f}ms"


async def _mounted(size: tuple[int, int] = (120, 40)):
    """A mounted chat front, entered by the caller's ``async with``."""
    app = ChatApp(Bridge())
    return app, app.run_test(size=size)


async def _timed(fn: Callable[[], Awaitable[None]]) -> float:
    started = time.perf_counter()
    await fn()
    return time.perf_counter() - started


async def case_append(app: ChatApp, pilot: Pilot, count: int) -> float:
    """Append ``count`` settled tool blocks and settle layout."""

    async def run() -> None:
        for i in range(count):
            app.show_tool(
                {
                    "tool": "read_file",
                    "args": f"src/module_{i}.py",
                    "result": "".join(f"line {j}\n" for j in range(40)),
                }
            )
        await pilot.pause()

    return await _timed(run)


async def case_resize(pilot: Pilot, width: int, height: int) -> float:
    """Relayout the whole transcript at a new terminal size."""

    async def run() -> None:
        await pilot.resize_terminal(width, height)
        await pilot.pause()

    return await _timed(run)


async def case_reply_paint(app: ChatApp, pilot: Pilot) -> list[tuple[int, float, float]]:
    """Paint a live Markdown reply at each size: update cost, then settle.

    The app throttles live paints above ``_LIVE_PAINT_LIMIT``; the bench zeroes
    the timer so each sample measures the paint itself, not the budget.
    """
    app.show_delta("")
    rows: list[tuple[int, float, float]] = []
    fed = 0
    chunk = 2_000
    for size in SIZES:
        while fed < size:
            step = min(chunk, size - fed)
            app.show_delta(_body(step))
            fed += step
        app._last_live_paint = 0.0

        started = time.perf_counter()
        app._paint_live()
        update = time.perf_counter() - started
        started = time.perf_counter()
        await pilot.pause()
        settle = time.perf_counter() - started
        rows.append((size, update, settle))
    app.finish_assistant("")
    return rows


async def case_reasoning_paint(app: ChatApp, pilot: Pilot) -> list[tuple[int, float, float]]:
    """The same walk for the plain-text thinking block."""
    app.show_reasoning("")
    rows: list[tuple[int, float, float]] = []
    fed = 0
    for size in SIZES:
        while fed < size:
            step = min(2_000, size - fed)
            app.show_reasoning(_body(step))
            fed += step
        app._last_reasoning_paint = 0.0

        started = time.perf_counter()
        app._paint_reasoning()
        update = time.perf_counter() - started
        started = time.perf_counter()
        await pilot.pause()
        settle = time.perf_counter() - started
        rows.append((size, update, settle))
    return rows


async def case_reply_tail(app: ChatApp, pilot: Pilot) -> list[tuple[int, float, float]]:
    """Paint only the last ``TAIL`` characters of each size as Markdown.

    This is the cost a bounded live paint would pay: the parser and the layout
    see a fixed-size renderable however long the accumulated reply grows.
    """
    block = AgentBlock()
    app._append(block)
    rows: list[tuple[int, float, float]] = []
    for size in SIZES:
        tail = _body(size)[-TAIL:]
        started = time.perf_counter()
        block.update(Markdown(tail))
        update = time.perf_counter() - started
        started = time.perf_counter()
        await pilot.pause()
        settle = time.perf_counter() - started
        rows.append((size, update, settle))
    return rows


async def case_segments(
    app: ChatApp, pilot: Pilot, segment: int = TAIL
) -> list[tuple[int, float]]:
    """Append one ``segment``-sized Markdown widget at each cumulative size.

    The earlier segments keep their size, so a layout cache can skip them. The
    reported time is the cost of mounting and settling one more segment, which
    is what a segmented live block pays per paint.
    """
    container = VerticalScroll()
    app._append(container)  # type: ignore[arg-type]
    await pilot.pause()
    rows: list[tuple[int, float]] = []
    mounted = 0
    for size in SIZES:
        while mounted + segment <= size:
            body = _body(segment)
            started = time.perf_counter()
            container.mount(Static(Markdown(body)))
            await pilot.pause()
            rows.append((mounted + segment, time.perf_counter() - started))
            mounted += segment
    return rows


async def case_finish(app: ChatApp, pilot: Pilot, size: int) -> float:
    """Paint one whole reply at the finish, the way a turn closes."""
    app.show_delta(_body(size))
    app._paint_live()
    started = time.perf_counter()
    app.finish_assistant("")
    await pilot.pause()
    return time.perf_counter() - started


async def case_pause(pilot: Pilot, samples: int = 5) -> float:
    """The pilot's own settle cost on an empty front: the measurement floor."""
    times: list[float] = []
    for _ in range(samples):
        started = time.perf_counter()
        await pilot.pause()
        times.append(time.perf_counter() - started)
    return statistics.median(times)


async def case_tick(app: ChatApp, pilot: Pilot, samples: int = 5) -> list[float]:
    """The cost of one idle tick, with no pending text to paint."""
    times: list[float] = []
    for _ in range(samples):
        started = time.perf_counter()
        app._tick()
        await pilot.pause()
        times.append(time.perf_counter() - started)
    return times


async def main() -> None:
    print(f"terminal 120x40; transcript counts {COUNTS}; reply sizes {SIZES}\n")

    print("-- append (settled tool blocks, layout included)")
    for count in COUNTS:
        app, runner = await _mounted()
        async with runner as pilot:
            await pilot.pause()
            total = await case_append(app, pilot, count)
        print(f"append n={count:<4} total={_ms(total)} per-block={_ms(total / count)}")

    print("\n-- resize (full relayout of the transcript)")
    for count in COUNTS:
        app, runner = await _mounted()
        async with runner as pilot:
            await pilot.pause()
            await case_append(app, pilot, count)
            wide = await case_resize(pilot, 160, 50)
            narrow = await case_resize(pilot, 80, 24)
        print(f"resize n={count:<4} 160x50={_ms(wide)} 80x24={_ms(narrow)}")

    print("\n-- live reply paint (Markdown re-parse per paint)")
    app, runner = await _mounted()
    async with runner as pilot:
        await pilot.pause()
        for size, update, settle in await case_reply_paint(app, pilot):
            print(f"reply {size:>7,} chars update={_ms(update)} settle={_ms(settle)}")

    print("\n-- live reasoning paint (plain text)")
    app, runner = await _mounted()
    async with runner as pilot:
        await pilot.pause()
        for size, update, settle in await case_reasoning_paint(app, pilot):
            print(f"think {size:>7,} chars update={_ms(update)} settle={_ms(settle)}")

    print("\n-- live reply paint, tail-bounded at 8k chars")
    app, runner = await _mounted()
    async with runner as pilot:
        await pilot.pause()
        for size, update, settle in await case_reply_tail(app, pilot):
            print(f"tail  {size:>7,} chars update={_ms(update)} settle={_ms(settle)}")

    print("\n-- live reply as 8k segment widgets (one mount per segment)")
    app, runner = await _mounted()
    async with runner as pilot:
        await pilot.pause()
        rows = await case_segments(app, pilot)
    prev = 0
    for target in SIZES:
        band = [spent for size, spent in rows if prev < size <= target]
        if band:
            print(
                f"segment up to {target:>7,} chars n={len(band):<3} "
                f"p50={_ms(statistics.median(band))} max={_ms(max(band))}"
            )
        prev = target

    print("\n-- finish (the one full render closing a reply)")
    for size in SIZES:
        app, runner = await _mounted()
        async with runner as pilot:
            await pilot.pause()
            spent = await case_finish(app, pilot, size)
        print(f"finish {size:>7,} chars update+settle={_ms(spent)}")

    print("\n-- idle tick")
    app, runner = await _mounted()
    async with runner as pilot:
        await pilot.pause()
        base = await case_pause(pilot)
        ticks = await case_tick(app, pilot)
    print(f"pause floor={_ms(base)}")
    print(f"tick p50={_ms(statistics.median(ticks))} max={_ms(max(ticks))}")


if __name__ == "__main__":
    asyncio.run(main())
