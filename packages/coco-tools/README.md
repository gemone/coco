# coco-tools

The built-in coco coding tools: seven tools over the working tree --
`read_file`, `write_file`, `edit_file`, `run_command`, `task`, `glob`, `grep`.
The file tools are the way to read and change files; `run_command` runs
programs and pipelines. Their schemas describe every parameter, because the
wire schema is the only account of a parameter the model gets.
Depends only on `coco-api` -- the tools extension point
(`ToolsSpec.tools(session, spec)`, which hands a contributor the turn's
conversation and resolved model) -- plus `anyio` for
worker threads, `trafilatura` for the web tools' extraction, and registers
through the same `coco.plugins` entry point any third-party toolset would use.
The web tools ride the same entry-point mechanism under their own key,
`web-fetch`, so existing profiles and `[web-fetch]` config sections keep
working.

`read_file` reads one text file, and also lists a directory (`glob`), searches
the file line by line (`pattern`), and reads a line range (`offset`/`limit`);
its output stays clipped at 2000 lines / 256 KB. Every full read ends with a
digest line -- the file's `sha256:` prefix, line count and byte count -- and
a repeat read of an unchanged file answers with a one-line digest instead of
the text -- the model already has it -- and `force=true` reads the bytes
again, which is the way back after a compaction dropped them.

`write_file` creates a file or overwrites one, and an overwrite needs
`expected_digest`: the `sha256:…` value on the last line of the latest
`read_file` of that file. A write composed from a stale read is refused
with no digest named -- the value can only come from a fresh read; a new
file, or one that vanished since the read, needs none. `edit_file` replaces
one exact occurrence of `old_string` (every occurrence with
`replace_all=true`, counted in the result). Every write result carries a
unified diff of what changed (one line of context, capped at 30 lines) and
the digest line of what landed, so the model can check the write without a
verification read. Two writes to one file in one round apply one after the
other under a per-path lock; writes to different files stay concurrent. After
each write, on failure too, the `WriteSpec.after_write` implementations run
(`coco.api.hooks`): each may return a note that joins the result, none can
veto the write, and one that raises is reported as the note while the write
stands. The toolset declares the spec; a consumer registers its
implementation.

`run_command` consults a command policy before a shell starts. The built-in
policy splits the line on the shell's separators and judges every segment. A
read -- `cat` (several files too), `head`, `tail`, `sed -n`, `nl`, a
line-printing `awk`, `ls`, `grep` over one file -- comes back as
`[served by read_file]` / `[served by glob]` output, a line range or the last
lines as a `read_file` slice, a chain of reads as one result whose first line
names every segment, `cat f | grep x` as a pattern read and `cat f | head -50`
as a line slice. A plain `curl` of an `http(s)://` URL comes back as
`[served by web_fetch — run_command does not fetch URLs]`. A write is denied
with the replacement named -- `sed -i`, `perl -pi`, `tee` behind a pipe too,
a redirect from a plain writer (`echo`, `cat`, `:`, `true`) onto a path
outside `/dev`, `/tmp`, `/proc` with `..` folded, `cp`/`mv` onto an existing
path under `cwd`, `dd of=`, `sort -o`, interpreter code opening a file
to write -- and a line holding one refused segment is refused whole. A stream
redirect (`2>&1`, `2>/dev/null`) and the `&>`/`&>>`/`>|` spellings of the
write redirect hide nothing: the writer behind them is judged like the bare
one. Heredoc and here-string input (`cat << EOF > f`, `python3 << 'PY'`,
`cat <<$EOF`) is denied first with `write_file` named: the content goes into
a file, then the file runs; a `curl` that sends data or writes a file, and
every `wget`, is denied with `web_fetch` named. A directory change --
`cd`, `pushd`, `popd`, alone, as a segment anywhere in the line, behind
`VAR=` assignments, the `builtin`/`command`/`exec`/`env` prefixes or a
subshell's `(` -- is denied with `cwd` named: the directory is declared
per call and validated, and a `cd` inside the line would move the shell
somewhere the declaration never named, so work across directories is separate
calls, each with its own `cwd` (`eval cd …` and `bash -c 'cd …'` are
another shell's text: the loop's command rules and the gate see those). A
segment the policy has no opinion on (`git`, a test run, `ls -la`, `pwd`), a
substitution, a glob, an absolute or `~`-relative operand under a read, and
redirects into `/dev`, `/tmp`, `/proc` run as written. A policy is a
`CommandSpec.command_policy` implementation (`coco.api.hooks`), handed the
command and the directory it will run in; the first verdict wins, so a
deployment's own policy overrides the built-in rules.
`intercept_commands: false` in the `tools` config section turns interception
off. The policy is a bash tokenizer, so on
another shell it declines everything: the platform's shell is the
`coco.api.shells` contract's to name (bash, PowerShell on Windows), and the
loop's command rules and the reviewer apply whatever the shell says.

`run_command` runs a foreground command against a timeout (default 60 s) and
returns its exit code and output; a timeout kills the command's process group
and keeps the partial output. A call may set `timeout`, up to the foreground
cap: 180 s by default, configurable through the `tools` config section key
`timeout_cap` (greater than 0). The section is the declared `ToolsConfig` --
what `coco explain tools` prints -- and a value that does not match the
declared type fails with the field named. `background=true` starts the
command as a task instead, returns its task id, and ignores `timeout` --
longer work outlives the turn. The `task`
tool inspects it with `status`, `logs`, `stop` and `list`; logs live in a
per-process temporary directory, one file per job. The toolset's `teardown`
kills every remaining job process group and removes that directory when the
session ends.

`cwd` is the directory the command runs in: an existing directory
inside the working tree or the platform temp directory, `~` expanded and
symlinks resolved; empty (the default) is the working tree itself. `work_path`,
`workdir` and `pwd` are accepted as aliases: a weak free model sent `workdir`
in 14 of 15 probes whatever the description said, so the loop maps an alias
onto `cwd` before
the call is checked, and the call runs where the model meant instead of
earning a refusal. A path
that is no directory, or outside both scopes, is refused with the scopes
named, and the subprocess (a background task too) runs in the resolved
directory. Every result states where it ran -- `(in <path>)` closes the head
line, the exit line, the `[served by …]` line, the background start -- so
the model can always confirm its location. A read the policy serves under a
declared `cwd` is handed the path under that directory; a listing's
glob is rooted at the tree, so a listing is left to the shell there.

A foreground command that returns while background children keep running names
them in its result (`background: N process(es) still running`); teardown kills
those groups too.

## Rail views

The toolset also ships the front's rail views: `views.py` holds a `ToolView`
for each built-in and web tool, contributed through the `tool_view` extension
point (`coco.api.ui`), and they are display-only -- the result text stays
what the model read, what the ledger keeps and what an export carries. Each
view reads its row off the call's arguments and result: `read_file` shows the
path decorated with the read mode (`/{glob}`, ` ~pattern`, `:offset[-end]`)
and answers a repeat read with the digest as the status, a full read's digest
line as the status over the text; `write_file` and `edit_file` reduce the
result's first line to `created (3 lines, 13 bytes)`-shaped facts with the
digest after them, and fold the diff the result carries (plus any
`after_write` note) as the body; `glob` and `grep` lift
the counts, the cap notes and the skipped-file note onto the rail; `task`
reads the job's state line; `web_fetch` strips the URL's scheme, reports the
body size, and names the `render=true` retry on a no-content page;
`web_search` counts the rows.

`run_command`'s view lifts the exit line onto the rail: the collapsed command
line as the headline, `exit 0` as the status with the call's duration the
host formats after it, the output sections folded beneath, the fold opening
with the `(in <path>)` line the result's head carries -- where it ran stays
visible, not clipped away. A non-zero exit
marks the row failed -- `exit 1` reads as a failure on the rail, a
deliberate change from the old prefix heuristics. Served calls name the
servant tool, a background start names the task, a timeout carries its
seconds and reads failed.

## The web tools

`web_fetch(url, render=false)` -- a read-only GET. trafilatura extracts the
page's main content and renders it as Markdown, so what lands in the model's
context is a few thousand readable characters instead of a 260k-character tag
soup; the page's `<title>` leads the result as a `<title>…</title>` line when
the page has one (a page without one gets no line). When the page yields no
main content -- a single-page application shell,
an empty body, a non-HTML format -- the tool says so and keeps a 2000-character
head of the raw HTML, with a pointer to `render=true` for JavaScript-rendered
pages. `run_command` serves a plain `curl` of a URL through this tool.

`web_search(query, count=8)` -- a web search, the results as title-url lines.
A Brave Search API key switches to the reliable backend, found by precedence:
`web-fetch.brave_key` (the key inline), `web-fetch.brave_secret` (a
`credentials.yaml` name, written with `coco secret set`, read through
`ctx.secret`), or the `BRAVE_API_KEY`
environment variable (a legacy lever); the keyless DuckDuckGo Lite backend is
best-effort and loses to bot
challenges, where the error says what to configure.

## JavaScript rendering

A plain GET sees the server's HTML; a single-page application renders its text
in the browser. The optional `render` extra adds a headless Chromium through
Playwright:

```
uv sync --all-packages --extra render   # or: uv add 'coco-tools[render]'
playwright install chromium
```

With the extra installed, `render=true` loads the page, waits briefly past
`domcontentloaded`, and feeds the rendered DOM through the same Markdown
extraction. Without it, `render=true` fails with the two commands above --
never a silent degraded fetch.

## Why trafilatura

Compared before settling: `markdownify` converts tags faithfully but has no
main-content detection (a nav bar becomes markdown noise); `html2text` has the
same shape problem; `readability-lxml` finds the content but its output is
HTML, needing a second converter. trafilatura does extraction and Markdown
rendering in one call, is actively maintained, and its failure mode (returns
`None`) is a clean fallback trigger.

## Assembly

Add `web-fetch` to a profile's plugin list to assemble the web tools beside
the coding tools.
