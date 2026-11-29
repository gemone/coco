# coco-tools

The built-in coco coding tools: seven tools over the working tree --
`read_file`, `write_file`, `edit_file`, `run_command`, `task`, `glob`, `grep`.
The file tools are the way to read and change files; `run_command` runs
programs and pipelines. Their schemas describe every parameter, because the
wire schema is the only account of a parameter the model gets.
Depends only on `coco-api` -- the tools extension point -- plus `anyio` for
worker threads, and registers through the same `coco.plugins` entry point any
third-party toolset would use.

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
