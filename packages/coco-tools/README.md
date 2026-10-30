# coco-tools

The built-in coco coding tools: read, write, edit, run, glob, grep over the
working tree. Depends only on `coco-api` -- the tools extension point -- plus
`anyio` for the worker thread, and registers through the same `coco.plugins`
entry point any third-party toolset would use.
