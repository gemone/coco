# coco-flet-editor

Flutter extension package for the coco Flet code editor. It ships
`flutter/coco_editor` with the `CocoCodeEditor` control (Dart
`TextField` implementation: highlight.js syntax highlighting, line numbers,
soft wrap, selection events and sync, a `添加笔记 · Ctrl+Alt+N` hint below a
selection, a `Ctrl+Alt+N` shortcut / right-click `添加笔记` menu item opening
an inline note input card, and saved notes anchored below their lines). The
Python wrapper is `coco.flet.code_editor.CodeEditor` in `coco-flet`.

`flet build` discovers the `flutter/` directory from installed distributions,
so build the custom Linux desktop client from the repository root with the
Flet CLI (the build host is `tools/flet_client`):

```bash
uvx --from flet-cli==1.1.4 --with flet==1.1.4 flet build linux \
  --yes --skip-flutter-doctor --project coco_flet_client --artifact coco-gui \
  -o build/linux tools/flet_client
```

`flet-cli 1.1.4` expects a Flutter 3.47.x SDK on `PATH`; `--yes` lets it
download Flutter 3.47.9 into `~/flutter/3.47.9` when none is present. The
client built here was compiled with the locally installed Flutter 3.50.3.

`coco gui` launched from the repository root uses `build/linux/coco-gui`
instead of the prebuilt Flet desktop client.
