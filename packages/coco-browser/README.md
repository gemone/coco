# coco-browser

A CDP sandbox for verifying web pages: open a page, evaluate JavaScript against
the live DOM, read console errors, and close the browser. One `browser` tool,
no project files touched -- the page is where you prove the work.

Playwright drives Chromium over the DevTools Protocol. A system Chrome is
used when one is found; an installed Playwright browser is the fallback.

## Configuration

```yaml
browser:
  executable: ""          # e.g. /usr/bin/google-chrome-stable; empty searches PATH
  headless: true
  port: 0                 # 0 launches; a positive port attaches to localhost CDP
  timeout_seconds: 30.0   # per action
  max_output_chars: 4000  # 0 keeps everything
  user_data_dir: ""       # empty uses Playwright's temporary profile
```

`executable` empty means `google-chrome-stable`, `google-chrome`, `chromium`
and `chromium-browser` are searched on `PATH`, in that order. A configured path
is used as written; one that is not executable is a tool error naming it.

`user_data_dir` empty uses Playwright's temporary profile, removed at teardown;
a set path is opened as a persistent profile and is never deleted.

With `port > 0` no browser is launched: the plugin attaches to an existing CDP
endpoint at `http://127.0.0.1:<port>` and opens a new page on it.

## The `browser` tool

| Action | Arguments | Result |
| --- | --- | --- |
| `open` | `url` | Navigates the page, waits for the load event, returns the title and final URL. |
| `eval` | `expression`, `await_promise?` | Evaluates against the live page and returns the value as JSON text, clipped to `max_output_chars`. Promises are awaited. |
| `console` | none | Returns the console messages and uncaught exceptions since the last call, one `[level] text` line each. |
| `close` | none | Closes the page and the browser; idempotent. |

`eval` is the verification primitive. Reading a page's source proves what was
written; evaluating against the live page proves what rendered: measure the DOM,
read text, sample canvas pixels.

```json
{"action": "eval", "expression": "document.querySelector('h1').textContent"}
```

A canvas animation is proven by sampling the same pixel twice:

```json
{"action": "eval", "expression": "Array.from(document.querySelector('canvas').getContext('2d').getImageData(0, 0, 1, 1).data)"}
```

## Compatibility

The plugin speaks CDP through Playwright: it launches Chromium-family browsers
with `--headless=new` when `headless` is true, or attaches to any local endpoint
that exposes the standard `http://127.0.0.1:<port>/json/version` surface. Pages
run with the browser's own sandbox; nothing about the working tree is exposed to
the page.

Install it by listing `browser` in a profile.
