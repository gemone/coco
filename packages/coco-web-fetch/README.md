# coco-web-fetch

The coco web fetch tool: one HTTP(S) GET, the page's main content as Markdown.

## The tool

`web_fetch(url, render=false)` -- a read-only GET. trafilatura extracts the
page's main content and renders it as Markdown, so what lands in the model's
context is a few thousand readable characters instead of a 260k-character tag
soup. When the page yields no main content -- a single-page application shell,
an empty body, a non-HTML format -- the tool says so and keeps a 2000-character
head of the raw HTML, with a pointer to `render=true` for JavaScript-rendered
pages.

## JavaScript rendering

A plain GET sees the server's HTML; a single-page application renders its text
in the browser. The optional `render` extra adds a headless Chromium through
Playwright:

```
uv sync --all-packages --extra render   # or: uv add 'coco-web-fetch[render]'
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
``None``) is a clean fallback trigger.

## Assembly

Add `web-fetch` to a profile's plugin list to assemble it.
