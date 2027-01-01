# coco-tools

The built-in coco coding tools: nine tools over the working tree --
`read_file`, `read_document`, `write_file`, `edit_file`, `run_command`, `task`,
`glob`, `grep`, `shell_help`.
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
the text -- the model already has it. A compaction replaces the ledger and
drops that text from context, so the first re-read after a fold answers with
the text again; `force=true` reads the bytes again at any time.

`read_file` with `glob` on a directory, `glob` and `grep` share one lazy walk that prunes tool state and generated output before entering it: `.git`, `.hg`, `.svn`, `.venv`, `venv`, `node_modules`, `__pycache__`, `.mypy_cache`, `.pytest_cache`, `.tox`, `.nox`, `dist` and `build` are skipped at any depth below the search root, and a `!` rule or a literal pattern such as `.venv/**/*.py` cannot bring them back. Entries sit on a heap ordered by path segments, so files come out in sorted path order while only the directories needed to reach the next file are read; a missing or unreadable directory contributes nothing and the rest of the tree continues. The walk reads only the `.gitignore` files at and below the search root; global gitignore, `.git/info/exclude` and rules in ancestor directories are never read. `pathspec` parses the rules: comments, escapes, anchors, trailing-slash directory rules and `!` negation work as in Git, a deeper file's rule wins over a shallower one, and a malformed line is skipped while the rest of the file still applies. In the walk, an explicit directory `path` (for `read_file`'s listing or `grep`) is a fresh trusted search root: its own rules and below apply, hard ignores apply to directories below it, and no rule from above is inherited; a directory whose own name is hard-ignored is entered as given. An explicit file `path` for `read_file` or `grep` bypasses ignore rules. A symlink to a directory passed as an explicit `path` is resolved and entered once as that root: its own `.gitignore` applies, paths keep the caller's spelling, and ancestor rules are not read. Directory symlinks below the root are never followed, so cycles cannot recurse; a symlink to a file remains searchable. On Windows the hard-ignored directory names match case-insensitively, and a directory junction is treated like a directory symlink -- never entered or listed below the root, while an explicit root junction is entered once as the root. Result caps are applied while streaming: `read_file` listings and `glob` share the 200-entry cap, counted after ignore filtering, and stop without materializing the tree; output order matches `glob`. `grep` applies its `include` and `exclude` filters, then uses `islice` for the first 2000 files and stops reading once 200 hits are reached; each file scan carries the remaining hit budget and stops at it, checking size before reading. `grep` takes `include` and `exclude` as single anchored globs matched against each candidate's path relative to the search root; `include` narrows first and `exclude` removes afterward, both before the 2000-file and 200-hit caps count. When `path` names one file, the filter matches that file's basename relative to its parent directory, and the filters still apply to the explicit file; with neither parameter every non-ignored candidate is searched as before. An empty glob, an absolute glob or a trailing-slash directory form raises a clear error (files under a directory are matched with a recursive form such as `vendor/**`); on Windows, input paths and globs accept backslash separators, and drive and UNC absolute glob forms count as absolute. A candidate whose stat/read raises `OSError` (permissions, vanished file, broken link) or whose decode is refused is skipped and counted, and the rest of the files still count; a bad regular expression still fails before the search starts. Output shape and truncation notes are unchanged, and no extra note reports skipped directories.

`read_file`, `write_file`, `edit_file` and `grep` share one strict decoder. A UTF-8, UTF-32 LE, UTF-32 BE, UTF-16 LE or UTF-16 BE BOM selects that codec and stays hidden from the text; UTF-32 BOMs are tested before UTF-16 ones because a UTF-32 LE BOM starts with the UTF-16 LE BOM, so a UTF-16 LE file whose first code unit is NUL is read as UTF-32 LE. Decoding is strict and the BOM is restored once; an invalid UTF-32 payload raises `UndecodableError` naming the encoding. Without a BOM strict UTF-8 is tried first, and BOM-less UTF-32 is never sniffed -- the NUL bytes still fail the binary check. Bytes that fail UTF-8 are judged binary when they contain NUL or a high share of non-text control bytes, and otherwise fall back to Latin-1 only when re-encoding reproduces the original bytes exactly and the text carries no binary markers. A binary or undecodable file is refused by `read_file` and `edit_file` with the path and the encoding or binary reason, without replacement characters; `grep` skips it and counts it in the trailing note. Writes encode the complete new text in memory with the file's own codec and prepend its original BOM before any filesystem write begins, so a character the codec cannot represent is refused with the file's bytes untouched and the tool never falls back to UTF-8 or a replacement character. Existing files keep their BOM and permissions across the write paths below; new files are UTF-8 without a BOM.

The line-end model is recorded per file: CRLF, LF, CR, none (no line ending) or mixed. Every view -- reads, diffs, line scanning, `edit_file` matching -- uses the LF view, so `read_file` never exposes `\r` from line endings and an LF `old_string` matches a CRLF file. `new_string` and `write_file` content are normalized to LF first, then converted to the recorded style before encoding, and the original trailing-newline presence is kept; a single-style file stays single-style across edits, CR-only stays CR, and a file with no line endings uses the platform default line ending -- CRLF on Windows, LF elsewhere -- only when inserted text carries a newline. New files use the platform default line ending (CRLF on Windows, LF elsewhere). A file with mixed line endings can be read and searched, but `edit_file` and an overwriting `write_file` refuse before writing with the path, the mixed-line-ending reason and the instruction to normalize first, leaving its bytes unchanged. Writes take two paths. An ordinary single-linked file or a new file is replaced atomically through a sibling temporary file: the complete content is encoded and written before any replacement, so a failure leaves the old file intact; the existing mode is preserved where the platform honors it, owner, group and extended attributes are copied on a best-effort basis, and a new file lands 0600 on POSIX; on Windows mode, owner and extended attributes are best-effort, and the 0600 mode is POSIX-only. A file with more than one hard link (`st_nlink > 1`) is rewritten in place instead: the new bytes are staged and fsynced in a sibling temporary file first, then the target inode is overwritten under a process-wide per-inode lock from offset 0 and truncated to the new length, keeping the inode and every hard link; a failure before the overwrite leaves the old content intact, a failure during it can leave partial content, and crash atomicity is not guaranteed for this path. The in-place open uses `O_NOFOLLOW` where the platform has it; where it is missing (Windows), the `fstat` inode identity check before writing is the guard. Text `atomic_write` encodes UTF-8 and follows the platform's newline convention: on Windows each lone LF is written as CRLF, an existing CRLF is never doubled and a lone CR stays as written; on POSIX the text's bytes are unchanged. `atomic_write_bytes` writes the bytes exactly as given. Work that needs other metadata handled does so outside the tool.

Digests and byte counts come from the raw bytes on disk, BOM included; line counts come from the LF view, and byte counts from the original bytes. UTF-8 without a BOM and with LF line endings keeps the same digest as before; a CRLF file hashes its real bytes with `\r` included, different from the old version's normalized-text digest, and within this version a read, repeat read and write of the same bytes always agree. The repeat-read cache keys on the raw-byte digest, so a byte change that decodes to the same text still forces a fresh read. `BinaryFileError`, `UndecodableError`, `UnencodableError` and `MixedLineEndingError` are `ValueError` subclasses whose messages name the path and the encoding, binary or line-ending reason; an unencodable refusal names the character and the preserved encoding. A stale digest and a decode failure stay distinct errors, and a stale-digest refusal never prints the file's current digest. An `after_write` note that rides along on a failure preserves the original error's concrete type and message, with the original exception as its cause; an error whose type cannot be rebuilt keeps the original object with the note attached.

`write_file` creates a file or overwrites one, and an overwrite needs
`expected_digest`: the `sha256:…` value on the last line of the latest
`read_file` of that file. A write composed from a stale read is refused
with no digest named -- the value can only come from a fresh read; a new
file, or one that vanished since the read, needs none. Overwriting a
single-style file converts the submitted content to that file's line-ending
style; a new file lands in the platform default line ending (CRLF on Windows, LF elsewhere). A file with mixed line endings is refused
before writing, its bytes untouched. Checked content is encoded in full and
written through the same single-linked or multiply-linked path described
above; the mode is preserved, and the inode changes for a single-linked file
while a multiply-linked file keeps its inode and hard links, with owner, group
and extended attributes copied best-effort. Preserve anything else outside the
tool when needed. `edit_file` replaces
one exact occurrence of `old_string` (every occurrence with
`replace_all=true`, counted in the result). Passing `edits`, an array of
`{old_string, new_string, replace_all?}` entries, edits several regions of one
file all-or-nothing: every entry is matched against the file as read, each
`old_string` must be non-empty and match exactly once unless `replace_all` is
set, matched spans must not overlap, and any failing entry refuses the whole
call with the entry named and the file bytes unchanged; when every entry
passes, all replacements land in one write. `edits` and
`old_string`/`new_string` (or a top-level `replace_all`) are mutually
exclusive. Every write result carries a unified diff of what changed (one line
of context, capped at 30 lines) and the digest line of what landed, so the
model can check the write without a verification read. Two writes to one file
in one round apply one after the other under a per-path lock; writes to
different files stay concurrent. After each write, on failure too, the
`WriteSpec.after_write` implementations run (`coco.api.hooks`): each may return
a note that joins the result, none can veto the write, and one that raises is
reported as the note while the write stands. The toolset declares the spec; a
consumer registers its implementation.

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
outside the character devices and the platform temp directory (the target
resolved first), `cp`/`mv` onto an existing path under `cwd`, `dd of=`,
`sort -o`, interpreter code opening a file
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
redirects onto a character device or into the temp directory run as written.
A policy is a
`CommandSpec.command_policy` implementation (`coco.api.hooks`), handed the
command and the directory it will run in; the first verdict wins, so a
deployment's own policy overrides the built-in rules.
`intercept_commands: false` in the `tools` config section turns interception
off. The policy is a bash tokenizer and covers the whole `bash` family the
`coco.api.shells` contract names -- `bash`, `zsh`, `sh`, `dash`, `ksh` and
`ash` all fold to family `bash`, so `COCO_SHELL=zsh` behaves like `bash` --
while the PowerShell family declines everything. The shell is the
`coco.api.shells` contract's to name -- the platform's default (bash,
PowerShell on Windows), or `COCO_SHELL` when a session says otherwise (a
family name such as `zsh`/`pwsh`, or the executable's path, e.g.
`/opt/pwsh-bin-7.6/pwsh`).
Shell names are matched on the case-folded basename with a trailing `.exe`
dropped; on Windows a configured executable is checked against `PATHEXT`,
and an unconfigured PowerShell falls back to `pwsh` when `powershell` is
missing on every platform. The PowerShell invocation prepends
`[Console]::OutputEncoding=[Text.Encoding]::UTF8;` so its output decodes as
UTF-8. The loop's command rules and the reviewer apply whatever the shell
says: under PowerShell `&` and `.` stay call or dot-source operators rather
than separators, backtick escapes and doubled quotes follow PowerShell
quoting, a comment starts at a token boundary and drops only its own line
(later lines still meet the rules), and `2>&1` plus `$null`/`2>$null`
stream redirects count as harmless moves. PowerShell rule matching is
case-insensitive, matching the family's case-insensitive cmdlets and
parameters, and each segment matches both as written and in its
invoked view -- a leading call or dot-source operator and the first token's
quotes stripped. `run_command`'s description reads the same contract: the tool names the
shell it will start -- the configured path when there is one -- and its
common commands and documentation lookup follow that shell -- `cat`, `ls`,
`curl`, `man`/`--help`/`help` and the heredoc/`cd`/write refusals under bash;
`Get-Content`, `Get-ChildItem`, `Invoke-WebRequest`, `write_file`/`edit_file`
guidance for file writes and here-strings, `cwd` guidance for `cd` and
`Set-Location`, and `Get-Help` under PowerShell.

`shell_help(command)` looks a command up in the session's shell: the
machine's own help first -- `help` for a bash builtin, `man` for a program,
`Get-Help <command> -Full` for a cmdlet -- and the tldr page when the machine
has none. A bash executable is recognized by its case-folded stem under
either separator, so `bash.exe` and a Windows full path count as bash; local
lookups decode UTF-8, and the PowerShell lookup sets its console output
encoding to UTF-8 before `Get-Help`. A PowerShell command's page lives under
`windows`, a POSIX one under `common` then `linux`, with macOS trying `osx`
between them; file names are looked up lowercased. The page is fetched
through `web_fetch`, never by this tool itself. The result leads with its
source (`[man] ls`, `[help] cd`, `[Get-Help] Get-ChildItem`,
`[tldr: common/ls.md]`), so the model knows whether it read the machine or
the community pages. `tools.shell_help_pages` sets the tldr base URL (default
the tldr-pages repository; empty leaves only the machine's own help).

`run_command` runs a foreground command against a timeout (default 60 s) and
returns its exit code and output; a timeout kills the command's process tree
and keeps the partial output. Every tool-started process (foreground, background
and the shell-help helpers) runs with stdin on the null device, so a command
that reads stdin gets EOF at once instead of the operator's prompt channel; a
model that needs input feeds it through the command line, a pipe or a file.
A process starts in its own group: POSIX sends
`SIGTERM` to the group (`start_new_session` and `killpg`), waits up to 1 s for
it to exit, then sends `SIGKILL` to whatever survives; Windows uses
`CREATE_NEW_PROCESS_GROUP` and `taskkill /F /T /PID`, falling back to
`proc.kill()`. Timeout, `task stop`
and `teardown` share that kill helper. A call may set `timeout`, up to the foreground
cap: 180 s by default, configurable through the `tools` config section key
`timeout_cap` (greater than 0). The section is the declared `ToolsConfig` --
what `coco explain tools` prints -- and a value that does not match the
declared type fails with the field named. `background=true` starts the
command as a task instead, returns its task id, and ignores `timeout` --
longer work outlives the turn. The `task`
tool inspects it with `status`, `logs`, `stop` and `list`; logs live in a
per-process temporary directory, one file per job. The toolset's `teardown`
kills every remaining job process tree and removes that directory when the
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
line, the exit line, the `[served by …]` line, the background start, always
spelled with POSIX separators -- so the model can always confirm its
location. A read the policy serves under a
declared `cwd` is handed the path under that directory; a listing's
glob is rooted at the tree, so a listing is left to the shell there.

A foreground command that returns while background children keep running names
them in its result (`background: N process(es) still running`); teardown kills
those trees too. Windows has no process-group liveness probe, so a foreground
result there carries no `background:` note.

## Rail views

The toolset also ships the front's rail views: `views.py` holds a neutral
`ToolDisplay` for each built-in and web tool, contributed through the
`ToolDisplaySpec.tool_view` extension point, and they are display-only -- the
result text stays what the model read, what the ledger keeps and what an
export carries. The agent loop projects each display into the `ToolCall`
resource's status (`headline`, `meta`, `detail`, plain-text `body`, `syntax`,
`failed`, `duration`). Each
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

Every tool view shares the refusal convention: a result wearing one of the
shared `coco.api.hooks.TOOL_REFUSAL_PREFIXES` -- `(error:`, `(invalid
arguments`, `(unknown tool`, `(denied`, plus the auto-review `(auto-review
denied`, `(auto-review escalated` and `(auto-review unavailable` wrappers --
or `task`'s `(unknown task: ` renders as a failed rail row with the wrapper's
reason as the status and no folded body, whatever tool produced it.

## The web tools

`web_fetch(url, render=false)` -- a read-only GET. Only `http://` and `https://`
addresses with a host are accepted: another scheme (`file:`, `data:`, `ftp:`),
a missing host, or a redirect to a non-HTTP(S) target is refused before any
fetch or render, on both the GET and the `render=true` paths. trafilatura
extracts the page's main content and renders it as Markdown, so what lands in the model's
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
environment variable (a legacy lever); the keyless path is best-effort:
DuckDuckGo Lite first, then Bing's organic results when DuckDuckGo challenges
the address, and when both refuse the error says what to configure.

## Documents

`read_document(path)` -- a read-only read of a binary document's text layer.
`read_file` refuses a binary file, so this tool takes PDFs through `pypdf` and
returns the extracted text, head-clipped at 30000 characters with the shared
`…(clipped)` marker, followed by a trailing `(N pages, M chars extracted)`
note. `path` resolves against the working tree like `read_file`; a path that
resolves outside the tree is refused. A PDF with no text layer (a scanned or
image-only document) is an error stating that no extractable text was found,
not an empty success, and any extraction failure is a tool error naming the
file. A non-PDF file is refused naming the supported formats (PDF only in this
first cut). The optional `doc` extra adds `pypdf`; without it the error names
the extra:

```
uv sync --all-packages --extra doc   # or: uv add 'coco-tools[doc]'
```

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
