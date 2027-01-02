# coco-mcp

Connect coco sessions to external Model Context Protocol (MCP) servers. This
plugin discovers the tools each configured server offers and exposes them to
the model as ordinary coco tools; it talks to servers with the official `mcp`
Python SDK over stdio and Streamable HTTP.

## Configuration

The plugin reads its own `mcp` section (see `coco explain mcp` for the live
schema):

```yaml
mcp:
  servers:
    fs:
      command: ["npx", "-y", "@modelcontextprotocol/server-filesystem", "/work"]
      env: {LOG_LEVEL: "error"}
      enabled: true
      timeout_seconds: 30
    remote:
      url: "https://mcp.example.com/mcp"
      headers: {X-Api-Version: "1"}
      secret: remote_token        # credentials.yaml entry, sent as Bearer
      enabled: true
  prefix: true                    # tool names: <server>__<tool>
  startup_timeout_seconds: 20
  max_result_chars: 20000
```

- A server entry has either `command` (stdio argv list, optional `env`) or
  `url` (Streamable HTTP, optional `headers` and `secret`). Both or neither is
  a configuration error at setup.
- `secret` names a credential resolved through `ctx.secret` and sent as
  `Authorization: Bearer <value>` when `headers` has no authorization entry.
- `enabled: false` keeps the entry listed without starting the server.
- `timeout_seconds` (default 30) bounds a single `tools/call`.
- `prefix` (default true) exposes each tool as `<server>__<tool>`, sanitized to
  `[A-Za-z0-9_-]`; a collision keeps the first tool and reports the later one
  once, skipping it. `prefix: false` exposes the server's raw tool names.
- `startup_timeout_seconds` (default 20) bounds starting a server and listing
  its tools; `max_result_chars` (default 20000, `0` keeps results whole) caps a
  tool result.

## Tools

One tool is contributed per discovered server tool. `description` and
`parameters` come from the server (the tool's `inputSchema` verbatim).
`read_only` is the server's `annotations.readOnlyHint` when present and
`false` otherwise, so a tool without the hint falls under the approval gate by
default and an operator can override it with an `agent-loop.permissions` entry
for `<server>__<tool>`.

A call returns the server's text content blocks joined; image blocks become a
text placeholder naming the MIME type and base64 size (image results are not
forwarded yet, #47); embedded resources and resource links become a URI line;
an `isError` result raises so the loop records it as a tool error. Requests
over `max_result_chars` are clipped. A server that drops is marked unavailable
and retried once on the next call.

A server that fails to start is reported once as an `ERROR` event
(`category: "mcp"`) and contributes no tools while the other servers continue.

## Commands

- `/mcp` lists every configured server with its state: `fs: 12 tools
  (connected)`, `remote: disabled`, `bad: failed — <reason>`.
- `/mcp reload` cancels every server and re-runs discovery, restarting failed
  servers.

## Lifecycle

Enabled servers start asynchronously from plugin setup. `notifications/
tools/list_changed` triggers a fresh `tools/list`. Shutdown closes sessions
and transports and terminates stdio children (closing stdin, then SIGTERM and
SIGKILL on the process group), so no child process is left behind.

Resources and prompts are a later step; this plugin exposes tools only.

## Install

List `mcp` in a profile's `plugins` and add an `mcp:` section to the config.
The plugin depends on `coco-api` and the `mcp` SDK alone.
