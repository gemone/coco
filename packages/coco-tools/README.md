# coco-tools

The built-in coco coding tools: read, write, edit, run, glob, grep over the
working tree. Depends only on `coco-api` -- the tools extension point -- plus
`anyio` for the worker thread, and registers through the same `coco.plugins`
entry point any third-party toolset would use.

`run_command` gives every command its own process group. A command that
returns while background children keep running names them in its result
(`background: N process(es) still running`); the toolset's `teardown` kills
the remaining groups when the session ends.
