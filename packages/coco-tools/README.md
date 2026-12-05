# coco-tools

The built-in coco coding tools: seven tools over the working tree --
`read_file`, `write_file`, `edit_file`, `run_command`, `task`, `glob`, `grep`.
The file tools are the way to read and change files; `run_command` runs
programs and pipelines. Their schemas describe every parameter, because the
wire schema is the only account of a parameter the model gets.
Depends only on `coco-api` -- the tools extension point -- plus `anyio` for
worker threads, and registers through the same `coco.plugins` entry point any
third-party toolset would use.

`read_file` reads one text file, and also lists a directory (`glob`), searches
the file line by line (`pattern`), and reads a line range (`offset`/`limit`);
its output stays clipped at 2000 lines / 256 KB. A repeat read of an unchanged
file answers with a one-line digest instead of the text -- the model already
has it -- and `force=true` reads the bytes again, which is the way back after
a compaction dropped them.

`run_command` consults a command policy before a shell starts. The built-in
policy serves a simple read through the file tools -- `cat`, `head`, `ls`,
`grep` over one file comes back as `[served by read_file]` / `[served by glob]`
output -- and denies a simple write with the replacement named (`sed -i`,
`tee`, a redirect from a plain writer); pipelines, chains, substitutions,
globs, and redirects into `/dev`, `/tmp`, `/proc` run as written. A policy is
a `CommandSpec.command_policy` implementation (`coco.api.hooks`); the first
verdict wins, so a deployment's own policy overrides the built-in rules.
`intercept_commands: false` in the `tools` config section turns interception
off. The policy is a bash tokenizer, so on
another shell it declines everything: the platform's shell is the
`coco.api.shells` contract's to name (bash, PowerShell on Windows), and the
loop's command rules and the reviewer apply whatever the shell says.

`run_command` runs a foreground command against a timeout (default 60 s) and
returns its exit code and output; a timeout kills the command's process group
and keeps the partial output. A call may set `timeout`, up to the foreground
cap: 180 s by default, configurable through the `tools` config section key
`timeout_cap`. `background=true` starts the command as a task instead, returns
its task id, and ignores `timeout` -- longer work outlives the turn. The `task`
tool inspects it with `status`, `logs`, `stop` and `list`; logs live in a
per-process temporary directory, one file per job. The toolset's `teardown`
kills every remaining job process group and removes that directory when the
session ends.

A foreground command that returns while background children keep running names
them in its result (`background: N process(es) still running`); teardown kills
those groups too.
