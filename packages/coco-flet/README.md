# coco-flet

The Flet desktop front for the coco agent. It runs each conversation in its own
runtime tab as a resource consumer: it receives each runtime's field-only
resource definitions and list-watch data over the runtime protocol, projects
them locally through its own `coco.flet.presentation` manifest into generic
surface and component renderers, and sends `ResourceIntent` messages back. It
uses `LocalRuntimeHost` (in-process) or `ProcessRuntimeHost` (stdio daemon),
selected by `--runtime local|process` or `gui.yaml`'s `runtime`.

## Running

The native window needs the desktop client (`flet-desktop`):

```bash
uv sync --extra desktop --package coco-flet   # or: pip install 'coco-flet[desktop]'
uv run coco gui -p echo --new
uv run coco gui -p echo --runtime process
```

`coco gui` accepts the same `--profile`, `--new`, `--resume`, `--ephemeral`
and `--model` options as `coco agent`, plus `--runtime`; the current directory is registered
as the initial project. The window opens directly in the session workbench:
the left sidebar holds the session/file/notes switcher and the project/session tree, the tab
strip switches conversations, the center column holds the transcript, composer
and approval bar, and the right context column shows the Inspector or the
attention inbox (toggled from the app-bar `收件箱` button). The native title bar is hidden (`title_bar_hidden` + `frameless`);
the app bar carries the sidebar toggle and a close-window button. Sidebar and
right-context widths can be dragged at their splitters, and page resize events
update the breakpoint layout. Project and session navigation also lives in the
app bar / Ctrl+K palette; add a project from the sidebar, more menu,
Ctrl+Shift+N, or the palette. Projected overlay lists open inline inside the composer card: the Model
selector, `/model`, and the more menu's model settings open the Model resource
overlay, while `/sessions`, `/profile`, and `/commands` open their projected
overlays; actions with an input schema open a generic form dialog and a
rejected form re-renders in place with its error. Row and kind actions send
`ResourceIntent` messages through the owning runtime's port; structured
errors keep form drafts and domain results are presented by the UI (for
example a `CommandResult` toast). New session actions (`+ 新建`, Ctrl+N,
`/new`) open another runtime tab instead of replacing the current conversation,
so several sessions can run side by side; closing a tab only detaches its view.
Ctrl+K opens the command and session search palette. The default theme is dark; `system` follows platform
brightness and maps Flet's Material controls to the same tokens. On Linux,
`coco gui` probes for a running fcitx5/fcitx process before launching the
client and fills unset `GTK_IM_MODULE`, `QT_IM_MODULE`, `XMODIFIERS` and
`SDL_IM_MODULE` values with fcitx defaults; a missing or `disabled:` session bus
address is repaired to the user's `$XDG_RUNTIME_DIR/bus` socket so the GTK
fcitx module can reach fcitx5, while explicit settings such as ibus are left
alone. The composer's context-usage ring shows its details as a tap/hover
tooltip without opening the sidebar, and `Ctrl+U` shows the same tip as a
toast.

The file editor uses the in-repo Flutter extension `coco_editor` (`packages/coco-flet-editor/flutter/coco_editor`, wrapper in `coco.flet.code_editor`) for a single editable `TextField` monospace view with language-mapped highlight.js syntax highlighting, line numbers, soft wrap, visible selection highlight and sync, gutter issue markers, a right-click `添加笔记` action and a top-right `笔记` chip shown while text is selected. Selecting text shows a lightweight `添加笔记 · Ctrl+Alt+N` hint below the selection; clicking the hint/chip, the right-click action, the editor header button or pressing `Ctrl+Alt+N` opens the inline note input card and focuses it. Saving or sending submits a `note_submit` event without any modal dialog, and saved notes remain anchored as inline cards below their original line while `editor.py` keeps `CodeEditor.notes` in sync and renders the bottom list as batch management only (per-item selection plus 全选/删除所选/清空/发送所选/发送全部); sending notes fills the chosen session composer draft (never submits a turn directly), with an anchored session picker when several sessions are open. Notes live in a shared cross-file store persisted in the GUI state file; the sidebar `笔记` mode lists every file's notes grouped by file with per-note checkboxes, select-all/delete-selected/clear/send-selected/send-all actions, and clicking a note opens its file and selects the annotated range; the extension is compiled into the desktop client by `flet build linux` from `tools/flet_client`; LSP diagnostics from `lsp.py` are mapped into editor issues and the diagnostics list, sidebar file management (new file/folder, rename, delete), and an optional diagnostics-only LSP client (`lsp.py`, disabled with `lsp: false` in `gui.yaml`). Markdown transcript and preview controls receive theme-aware style sheets and a custom code theme derived from the active tokens; transient notices use floating SnackBar toasts while modal dialogs remain limited to input/confirmation/palette/detail surfaces. Files open as tabs in a code pane beside the chat; closing the last file collapses the pane, and narrow windows show a `会话 / 代码` switcher. Split panes keep independent drafts and route shortcuts to the focused pane. The shell modules are `app.py` (layout, keyboard, theme), `workspace.py` (pane tree, tab and focus model), `shell.py`
(sidebar, tabs and breakpoints), `editor.py` (project file tree, editor buffer,
diff/save/revert), `code_editor.py` (custom editor control wrapper), `workbench.py`, `inbox.py` (aggregated inbox list/detail and Inspector),
`palette.py`, `presentation.py` (the Flet-owned presentation manifest),
`resource_views.py` (generic renderers for every surface and component from
plain formatted fields), `view.py` (per-runtime `RuntimeViewState` and thread
handoff), `controller.py` (project registry, runtime host, `FrontKernel`
resource state, overlay state and intent routing), `projects.py`, `theme.py`,
`widgets.py`, plus the shared design abstractions: `icons.py` (semantic
glyph/Material icon table and state tones), `components.py` (badges, icon
badges, cards, empty states, splitters, dock handles) and `dialogs.py`
(responsive dialog bounds and option/form/info/menu/alert surfaces). The
inbox, Inspector and status bar aggregate resources across all live runtimes
with runtime-prefixed identities; `bar`, `overlay`, `inline`, `toast`,
`status`, `inspector` and `inbox` surfaces and the `list`, `form`, `detail`,
`bar`, `inline`, `status`, `inspector` and `inbox` components are rendered by
shared generic renderers. Editor tabs, file buffers, diff baselines, LSP state,
notes, workspace layout, theme/language/window preferences, drafts, form
drafts and keymap/status layouts stay in front-local state and host config
rather than resources. The legacy single-session `FletUI` plugin
(`coco.flet.front`, backed by `session.py`) remains registered as the
`coco.plugins` `flet-ui` entry point and provides the `ResourceFront` marker;
`coco gui` uses the tabbed workbench front.

The sidebar switches between `会话` (projects/sessions), `文件` (project file
tree) and `笔记` (cross-file notes). Clicking a file opens or activates a file
tab in the code pane with edit, Diff, 还原 and 保存 actions while the
conversation stays mounted; only files inside registered project roots are
editable.
Sidebar and right context panels can be resized at their splitters and swapped
by dragging the `⋮⋮` dock grip onto the other panel. Sidebar and context panels dock to any of the four workspace edges by dragging
the `⋮⋮` panel grip onto the workspace edge (the workspace center is a disabled
drop zone); dropping a panel on the other panel swaps sides, and top/bottom
panels resize by their horizontal splitter with minimum sizes enforced.
Workspace tabs are
draggable too: reorder within a strip, move between panes, or drop on a pane's
left/right/top/bottom edge to split it; the `⋮⋮` grip in each tab strip moves a
whole pane onto another pane's center (merge) or edge (split), and all
horizontal/vertical splitters resize adjacent panes. File-tree rows and session
rows are workspace drag sources: drop a file on a pane to open or split it, or
on the composer to insert an image `@path` reference or project-relative text
path; drop a session on a pane to open, reopen (hidden), or split it. Composer
drop-target highlighting ignores non-file drags and locked composers. Empty
panes collapse automatically. The split button beside the tab-strip `+` splits a
second session tab to the right and merges it back on the next press.

Configuration:

- shared: `status.yaml`, the shared root of `keymap.yaml`, attachments and
  panel rules;
- GUI-specific: `<config>/gui.yaml` (runtime mode, window geometry, theme,
  inspector, transcript width, code theme) and `keymap.yaml`'s `fronts.gui`
  block; the theme and last window size are remembered in `state.yaml`'s `gui`
  section. Each project's workspace layout (pane tree, split ratios, tab order,
  active tabs, panel docking sides and sizes, sidebar mode) is saved under
  `gui.workspace_layouts` and restored on the next launch; missing file tabs
  are dropped with a notice. Workspace shortcuts: `Ctrl+W` closes the active
  tab, `Ctrl+Tab` / `Ctrl+Shift+Tab` cycle tabs in the focused pane,
  `Ctrl+Alt+Right` / `Ctrl+Alt+Left` cycle panes, and `Ctrl+Shift+S` toggles
  the session split.
