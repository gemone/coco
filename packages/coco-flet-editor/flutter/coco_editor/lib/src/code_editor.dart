import 'dart:math' as math;

import 'package:flet/flet.dart';
import 'package:flutter/services.dart' show LogicalKeyboardKey;
import 'package:highlight/highlight.dart' as hl;
import 'package:material_ui/material_ui.dart';

const String _widgetType = "CocoCodeEditor";
const String _monoFallback = "monospace";
const double _defaultFontSize = 12.5;

const Map<String, String> _defaultLabels = {
  "add_note_tooltip": "添加笔记 (Ctrl+Alt+N)",
  "note_chip": "笔记",
  "add_note_hint": "添加笔记 · Ctrl+Alt+N",
  "note_heading": "笔记 · {line}",
  "note_hint": "写笔记…",
  "note_validation": "请输入笔记内容",
  "cancel": "取消",
  "save_note": "保存笔记",
  "save_send": "保存并发送",
  "add_note": "添加笔记",
};

class CocoCodeEditorControl extends StatefulWidget {
  final Control control;

  const CocoCodeEditorControl({super.key, required this.control});

  @override
  State<CocoCodeEditorControl> createState() => _CocoCodeEditorControlState();
}

class _CocoCodeEditorControlState extends State<CocoCodeEditorControl> {
  late final _HighlightingController _controller;
  late final FocusNode _focusNode;
  late final ScrollController _scrollController;
  late final TextEditingController _noteController;
  late final FocusNode _noteFocusNode;
  TextSelection? _selection;
  String _value = "";
  bool _syncing = false;
  bool _disposed = false;
  bool _didAutoFocus = false;
  bool _chipVisible = false;
  String _lastSelectionKey = "";
  bool _noteForced = false;
  bool _noteError = false;
  Map<String, String> _labels = Map<String, String>.from(_defaultLabels);

  // Gutter layout cache: one height per logical line at the current text width.
  String? _metricsText;
  double? _metricsWidth;
  TextStyle? _metricsStyle;
  List<double>? _metrics;
  List<double>? _lastLineHeights;

  @override
  void initState() {
    super.initState();
    final initialValue = widget.control.getString("value") ?? "";
    _controller = _HighlightingController(initialValue);
    _value = initialValue;
    _selection = _controller.selection;
    _controller.addListener(_handleControllerChange);
    _focusNode = FocusNode();
    _focusNode.addListener(_handleFocusChange);
    _scrollController = ScrollController();
    _noteController = TextEditingController();
    _noteFocusNode = FocusNode();
    widget.control.addInvokeMethodListener(_invokeMethod);
  }

  @override
  void dispose() {
    _disposed = true;
    widget.control.removeInvokeMethodListener(_invokeMethod);
    _controller.removeListener(_handleControllerChange);
    _controller.dispose();
    _focusNode.removeListener(_handleFocusChange);
    _focusNode.dispose();
    _scrollController.dispose();
    _noteController.dispose();
    _noteFocusNode.dispose();
    super.dispose();
  }

  Future<dynamic> _invokeMethod(String name, dynamic args) async {
    switch (name) {
      case "focus":
        _focusNode.requestFocus();
        return null;
      case "open_note":
        _openNoteCard(focus: true);
        return null;
      case "reveal":
        _revealSelection(args);
        return null;
      default:
        throw Exception("Unknown $_widgetType method: $name");
    }
  }

  void _revealSelection(dynamic args) {
    var raw = args;
    if (args is Map && args["selection"] is Map) {
      raw = args["selection"];
    }
    final text = _controller.text;
    final maxOffset = text.length;
    var base = 0;
    var extent = 0;
    if (raw is Map) {
      base = parseInt(raw["base_offset"], 0) ?? 0;
      extent = parseInt(raw["extent_offset"], base) ?? base;
    }
    base = math.max(0, math.min(base, maxOffset));
    extent = math.max(0, math.min(extent, maxOffset));
    final selection = TextSelection(baseOffset: base, extentOffset: extent);
    _syncing = true;
    try {
      _controller.value = _controller.value.copyWith(selection: selection);
      _selection = selection;
      _value = text;
    } finally {
      _syncing = false;
    }
    _chipVisible = base != extent;
    _noteForced = false;
    _noteError = false;
    if (mounted) {
      setState(() {});
    }
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      _focusNode.requestFocus();
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (mounted) _scrollSelectionIntoView(selection);
      });
    });
  }

  void _scrollSelectionIntoView(TextSelection selection) {
    final heights = _lastLineHeights;
    if (heights == null ||
        heights.isEmpty ||
        !_scrollController.hasClients ||
        !selection.isValid) {
      return;
    }
    final text = _controller.text;
    final line = math.max(
      0,
      math.min(_lineIndexForOffset(text, selection.extentOffset), heights.length - 1),
    );
    var top = 0.0;
    for (var i = 0; i < line; i++) {
      top += heights[i];
    }
    final bottom = top + heights[line];
    final position = _scrollController.position;
    final viewport = position.viewportDimension;
    final current = position.pixels;
    var target = current;
    if (top < current + 8) {
      target = math.max(0.0, top - 8);
    } else if (bottom > current + viewport - 8) {
      target = bottom - viewport + 8;
    }
    target = math.max(
      position.minScrollExtent,
      math.min(target, position.maxScrollExtent),
    );
    if ((target - current).abs() > 0.5) {
      _scrollController.jumpTo(target);
    }
  }

  void _handleFocusChange() {
    if (_disposed) return;
    widget.control.triggerEvent(_focusNode.hasFocus ? "focus" : "blur");
  }

  void _handleControllerChange() {
    if (_disposed || _syncing) return;
    final control = widget.control;
    final text = _controller.text;
    final selection = _controller.selection;
    final valueChanged = text != _value;
    final selectionChanged = selection != _selection;
    if (!valueChanged && !selectionChanged) return;

    _value = text;
    _selection = selection;

    if (selectionChanged) {
      final key = selection.isValid
          ? "${selection.start}:${selection.end}"
          : "";
      if (key != _lastSelectionKey) {
        _lastSelectionKey = key;
        if (!_noteFocusNode.hasFocus) {
          _noteForced = false;
          _noteError = false;
          if (_noteController.text.isNotEmpty) {
            _noteController.clear();
          }
        }
      }
    }

    final updates = <String, dynamic>{};
    if (valueChanged) updates["value"] = text;
    if (selectionChanged) {
      updates["selection"] = selection.isValid ? selection.toMap() : null;
    }
    if (updates.isNotEmpty) {
      control.updateProperties(updates);
    }

    if (valueChanged) {
      control.triggerEvent("change", text);
    }

    var needsRebuild = valueChanged || selectionChanged;
    if (selectionChanged) {
      final chip = selection.isValid && !selection.isCollapsed;
      if (chip != _chipVisible) {
        _chipVisible = chip;
        needsRebuild = true;
      }
    }
    if (needsRebuild && !_disposed && mounted) {
      setState(() {});
    }

    if (selectionChanged && selection.isValid) {
      final start = math.max(0, math.min(selection.start, text.length));
      final end = math.max(0, math.min(selection.end, text.length));
      control.triggerEvent("selection_change", {
        "selected_text": start < end ? text.substring(start, end) : "",
        "selection": selection.toMap(),
      });
    }
  }

  void _annotateFromSelection() {
    _openNoteCard(focus: true);
  }

  void _openNoteCard({bool focus = false}) {
    final text = _controller.text;
    var selection = _controller.selection;
    if (!selection.isValid) {
      selection = TextSelection.collapsed(offset: text.length);
    }
    final maxOffset = text.length;
    final clamped = TextSelection(
      baseOffset: math.max(0, math.min(selection.baseOffset, maxOffset)),
      extentOffset: math.max(0, math.min(selection.extentOffset, maxOffset)),
      affinity: selection.affinity,
      isDirectional: selection.isDirectional,
    );
    _selection = clamped;
    _value = text;
    widget.control.updateProperties({"selection": clamped.toMap()});
    setState(() {
      _noteForced = true;
      _noteError = false;
    });
    if (focus) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (mounted) _noteFocusNode.requestFocus();
      });
    }
  }

  void _cancelNote() {
    _noteController.clear();
    _noteFocusNode.unfocus();
    setState(() {
      _noteForced = false;
      _noteError = false;
    });
    _focusNode.requestFocus();
  }

  void _submitNote({required bool send}) {
    final note = _noteController.text.trim();
    if (note.isEmpty) {
      setState(() => _noteError = true);
      _noteFocusNode.requestFocus();
      return;
    }
    final text = _controller.text;
    final selection = _controller.selection;
    final maxOffset = text.length;
    final base = selection.isValid
        ? math.max(0, math.min(selection.baseOffset, maxOffset))
        : maxOffset;
    final extent = selection.isValid
        ? math.max(0, math.min(selection.extentOffset, maxOffset))
        : maxOffset;
    final clamped = TextSelection(
      baseOffset: base,
      extentOffset: extent,
      affinity: selection.affinity,
      isDirectional: selection.isDirectional,
    );
    final start = math.min(base, extent);
    final end = math.max(base, extent);
    final selected = start < end ? text.substring(start, end) : "";
    final map = clamped.toMap();
    _selection = clamped;
    _value = text;
    widget.control.updateProperties({"selection": map});
    widget.control.triggerEvent("note_submit", {
      "data": {
        "note": note,
        "selection": map,
        "selected_text": selected,
        "send": send,
      },
    });
    _noteController.clear();
    _noteFocusNode.unfocus();
    setState(() {
      _noteForced = false;
      _noteError = false;
    });
    _focusNode.requestFocus();
  }

  void _syncRemote(Control control) {
    final pythonValue = control.getString("value");
    if (pythonValue != null && pythonValue != _controller.text) {
      final maxOffset = pythonValue.length;
      final previous = _controller.selection;
      final selection = previous.isValid
          ? TextSelection(
              baseOffset: math.max(0, math.min(previous.baseOffset, maxOffset)),
              extentOffset:
                  math.max(0, math.min(previous.extentOffset, maxOffset)),
              affinity: previous.affinity,
              isDirectional: previous.isDirectional,
            )
          : TextSelection.collapsed(offset: maxOffset);
      _syncing = true;
      try {
        _controller.value = TextEditingValue(
          text: pythonValue,
          selection: selection,
        );
        _value = pythonValue;
        _selection = _controller.selection;
      } finally {
        _syncing = false;
      }
    }

    final maxOffset = _controller.text.length;
    final pythonSelection = control.getTextSelection(
      "selection",
      minOffset: 0,
      maxOffset: maxOffset,
    );
    if (pythonSelection != null &&
        pythonSelection != _controller.selection) {
      _syncing = true;
      try {
        _controller.selection = pythonSelection;
        _selection = pythonSelection;
      } finally {
        _syncing = false;
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final control = widget.control;
    _labels = _parseLabels(control);
    final theme = Theme.of(context);
    final fallbackTextStyle = const TextStyle(
      fontFamily: _monoFallback,
      fontSize: _defaultFontSize,
    );
    final rawTextStyle = control.getTextStyle(
          "text_style",
          theme,
          fallbackTextStyle,
        ) ??
        fallbackTextStyle;
    // Material TextField merges bodyLarge with the supplied style; apply the
    // same merge before measuring lines so gutter rows, overlays and the
    // rendered text share identical line metrics.
    final textStyle = (theme.textTheme.bodyLarge ?? const TextStyle()).merge(
      rawTextStyle,
    );
    final language =
        (control.getString("language", "plaintext") ?? "plaintext").toLowerCase();
    final themeStyles = _parseCodeTheme(control.get("code_theme"), theme);
    _controller.configure(
      language: language,
      baseStyle: textStyle,
      themeStyles: themeStyles,
    );
    _syncRemote(control);

    final autofocus = control.getBool("autofocus", false) ?? false;
    if (autofocus && !_didAutoFocus) {
      _didAutoFocus = true;
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (mounted) _focusNode.requestFocus();
      });
    }

    final padding = control.getEdgeInsets("padding", EdgeInsets.zero) ??
        EdgeInsets.zero;
    final gutter = _parseGutter(control, theme, textStyle);
    final issues =
        gutter.showErrors ? _parseIssues(control) : const <_IssueMarker>[];
    final rootStyle = themeStyles["root"];
    final codeStyle = themeStyles["code"];
    final backgroundColor =
        rootStyle?.backgroundColor ?? codeStyle?.backgroundColor;
    final readOnly = control.getBool("read_only", false) ?? false;
    final disabled = control.disabled;
    final notes = _parseNotes(control);

    final body = Container(
        color: backgroundColor,
        padding: padding,
        child: LayoutBuilder(
          builder: (BuildContext context, BoxConstraints constraints) {
            final availableWidth = constraints.hasBoundedWidth
                ? constraints.maxWidth
                : 800.0;
            final availableHeight = constraints.hasBoundedHeight
                ? constraints.maxHeight
                : 0.0;
            final gutterVisible =
                gutter.showLineNumbers && gutter.width > 0;
            final gutterWidth = gutterVisible ? gutter.width : 0.0;
            final gutterGap = gutterVisible ? gutter.margin : 0.0;
            final textWidth =
                math.max(40.0, availableWidth - gutterWidth - gutterGap);
            final lineHeights = _lineHeights(
              context,
              _controller.text,
              textStyle,
              textWidth,
            );
            _lastLineHeights = lineHeights;

            Widget? gutterWidget;
            if (gutterVisible) {
              final lines = _controller.text.split("\n");
              final children = <Widget>[];
              for (var i = 0; i < lines.length; i++) {
                final height =
                    i < lineHeights.length ? lineHeights[i] : lineHeights.last;
                final issue = _issueAtLine(issues, i);
                final issueColor = issue == null
                    ? null
                    : _issueColor(issue.severity, theme, gutter.textStyle);
                final lineStyle =
                    gutter.textStyle.copyWith(color: issueColor);
                children.add(
                  SizedBox(
                    height: height,
                    width: gutter.width,
                    child: Align(
                      alignment: Alignment.topRight,
                      child: Row(
                        mainAxisAlignment: MainAxisAlignment.end,
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          if (issue != null)
                            Padding(
                              padding: const EdgeInsets.only(right: 4, top: 5),
                              child: Container(
                                width: 5,
                                height: 5,
                                decoration: BoxDecoration(
                                  color: issueColor,
                                  shape: BoxShape.circle,
                                ),
                              ),
                            ),
                          Text(
                            "${i + 1}",
                            style: lineStyle,
                            textAlign: TextAlign.right,
                            maxLines: 1,
                          ),
                        ],
                      ),
                    ),
                  ),
                );
              }
              gutterWidget = Container(
                width: gutter.width,
                color: gutter.background,
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: children,
                ),
              );
            }

            final field = TextField(
              controller: _controller,
              focusNode: _focusNode,
              maxLines: null,
              minLines: null,
              expands: false,
              readOnly: readOnly,
              enabled: !disabled,
              keyboardType: TextInputType.multiline,
              textInputAction: TextInputAction.newline,
              style: textStyle,
              strutStyle: StrutStyle.fromTextStyle(
                textStyle,
                forceStrutHeight: true,
              ),
              cursorColor: theme.colorScheme.primary,
              autocorrect: false,
              enableSuggestions: false,
              smartDashesType: SmartDashesType.disabled,
              smartQuotesType: SmartQuotesType.disabled,
              scrollPadding: EdgeInsets.zero,
              decoration: const InputDecoration(
                isCollapsed: true,
                border: InputBorder.none,
                enabledBorder: InputBorder.none,
                focusedBorder: InputBorder.none,
                disabledBorder: InputBorder.none,
                contentPadding: EdgeInsets.zero,
              ),
              contextMenuBuilder: _buildContextMenu,
            );
            final themedField = TextSelectionTheme(
              data: TextSelectionTheme.of(context).copyWith(
                cursorColor: theme.colorScheme.primary,
                selectionColor:
                    theme.colorScheme.primary.withValues(alpha: 0.35),
                selectionHandleColor: theme.colorScheme.primary,
              ),
              child: field,
            );

            final row = Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                if (gutterVisible) gutterWidget!,
                if (gutterVisible) SizedBox(width: gutterGap),
                Expanded(child: themedField),
              ],
            );

            final text = _controller.text;
            final selection = _controller.selection;
            final hasRange = selection.isValid && !selection.isCollapsed;
            final showInput = !disabled && _noteForced;
            final showHint = !disabled && hasRange && !showInput;
            final noteLeft =
                (gutterVisible ? gutterWidth + gutterGap : 0.0) + 8.0;
            const noteRight = 10.0;
            final cardWidth =
                math.max(120.0, availableWidth - noteLeft - noteRight);
            final overlay = <Widget>[];
            double nextFree = 0;
            double maxBottom = 0;
            double inputTop = 0;
            double inputBottom = 0;
            if (showInput) {
              final anchorLine = _anchorLineIndex(text, selection);
              inputTop = _lineBottom(lineHeights, anchorLine) + 4;
              final startOffset = selection.isValid
                  ? math.max(0, math.min(selection.start, text.length))
                  : text.length;
              final startLine = _lineIndexForOffset(text, startOffset) + 1;
              final endLine = anchorLine + 1;
              final lineLabel = _lineLabelFor(startLine, endLine);
              var quotedPreview = "";
              if (hasRange) {
                final start = math.max(
                  0,
                  math.min(
                    math.min(selection.start, selection.end),
                    text.length,
                  ),
                );
                final end = math.max(
                  0,
                  math.min(
                    math.max(selection.start, selection.end),
                    text.length,
                  ),
                );
                if (end > start) {
                  quotedPreview = _oneLinePreview(text.substring(start, end));
                }
              }
              final inputHeight = _estimateNoteInputHeight(
                _noteController.text,
                cardWidth,
                hasError: _noteError,
              );
              inputBottom = inputTop + inputHeight;
              overlay.add(
                Positioned(
                  left: noteLeft,
                  right: noteRight,
                  top: inputTop,
                  child: _buildNoteInputCard(
                    theme: theme,
                    lineLabel: lineLabel,
                    quotedPreview: quotedPreview,
                  ),
                ),
              );
              maxBottom = math.max(maxBottom, inputBottom);
            } else if (showHint) {
              final anchorLine = _anchorLineIndex(text, selection);
              inputTop = _lineBottom(lineHeights, anchorLine) + 4;
              inputBottom = inputTop + 26;
              overlay.add(
                Positioned(
                  left: noteLeft,
                  top: inputTop,
                  child: _buildNoteHintChip(theme),
                ),
              );
              maxBottom = math.max(maxBottom, inputBottom);
            }
            final sortedNotes = [...notes]..sort((a, b) {
                final byEnd = a.endLine.compareTo(b.endLine);
                return byEnd != 0 ? byEnd : a.line.compareTo(b.line);
              });
            for (final note in sortedNotes) {
              final anchorLine = math.max(0, note.endLine - 1);
              double y = _lineBottom(lineHeights, anchorLine) + 4;
              if ((showInput || showHint) &&
                  y < inputBottom &&
                  y + 70 > inputTop) {
                y = inputBottom + 6;
              }
              y = math.max(y, nextFree);
              final height = _estimateNoteCardHeight(note.note, cardWidth);
              overlay.add(
                Positioned(
                  left: noteLeft,
                  right: noteRight,
                  top: y,
                  child: IgnorePointer(
                    child: _buildAnchoredNoteCard(theme, note),
                  ),
                ),
              );
              nextFree = y + height + 6;
              maxBottom = math.max(maxBottom, y + height);
            }
            var totalHeight = 0.0;
            for (final height in lineHeights) {
              totalHeight += height;
            }
            final bottomAllowance = overlay.isEmpty
                ? 0.0
                : math.max(0.0, maxBottom - totalHeight) + 18.0;
            return SingleChildScrollView(
              controller: _scrollController,
              child: Stack(
                clipBehavior: Clip.none,
                children: [
                  ConstrainedBox(
                    constraints: BoxConstraints(
                      minHeight: availableHeight > 0 ? availableHeight : 0,
                    ),
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        row,
                        if (bottomAllowance > 0)
                          SizedBox(height: bottomAllowance),
                      ],
                    ),
                  ),
                  ...overlay,
                ],
              ),
            );
          },
        ),
      );
    final selected = _controller.selection.isValid &&
        !_controller.selection.isCollapsed;
    final showChip = selected && !disabled;
    // Keep the Stack in place for every state: swapping the body wrapper while
    // a drag-selection is in progress remounts the TextField and drops it.
    final content = Stack(
      children: [
        body,
        Positioned(
          top: 6,
          right: 10,
          child: showChip
              ? Tooltip(
                  message: _label("add_note_tooltip"),
                  child: MouseRegion(
                    cursor: SystemMouseCursors.click,
                    child: GestureDetector(
                      behavior: HitTestBehavior.opaque,
                      onTap: _annotateFromSelection,
                      child: Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 9,
                          vertical: 5,
                        ),
                        decoration: BoxDecoration(
                          color: theme.colorScheme.surface,
                          border: Border.all(
                            color: theme.colorScheme.primary
                                .withValues(alpha: 0.6),
                          ),
                          borderRadius: BorderRadius.circular(6),
                        ),
                        child: Text(
                          _label("note_chip"),
                          style: TextStyle(
                            fontSize: 11.5,
                            fontWeight: FontWeight.w600,
                            color: theme.colorScheme.primary,
                          ),
                        ),
                      ),
                    ),
                  ),
                )
              : const SizedBox.shrink(),
        ),
      ],
    );
    return LayoutControl(
      control: control,
      child: CallbackShortcuts(
        bindings: {
          const SingleActivator(
            LogicalKeyboardKey.keyN,
            control: true,
            alt: true,
          ): () {
            if (!disabled) _openNoteCard(focus: true);
          },
        },
        child: content,
      ),
    );
  }

  Map<String, String> _parseLabels(Control control) {
    final labels = Map<String, String>.from(_defaultLabels);
    final raw = control.get("labels");
    if (raw is Map) {
      raw.forEach((key, value) {
        if (key != null && value is String && value.isNotEmpty) {
          labels[key.toString()] = value;
        }
      });
    }
    return labels;
  }

  String _label(String key) => _labels[key] ?? _defaultLabels[key] ?? key;

  String _noteHeading(String lineLabel) =>
      _label("note_heading").replaceAll("{line}", lineLabel);

  List<_NoteCard> _parseNotes(Control control) {
    final raw = control.get("notes");
    if (raw is! List) return const [];
    final result = <_NoteCard>[];
    for (final item in raw) {
      if (item is! Map) continue;
      final note = (item["note"] ?? "").toString();
      if (note.trim().isEmpty) continue;
      final line = parseInt(item["line"], 1) ?? 1;
      final endLine = parseInt(item["end_line"], line) ?? line;
      result.add(
        _NoteCard(
          id: (item["id"] ?? "").toString(),
          line: line,
          endLine: endLine,
          note: note,
          quoted: (item["quoted"] ?? "").toString(),
          selected: parseBool(item["selected"], false) ?? false,
        ),
      );
    }
    return result;
  }

  int _lineIndexForOffset(String text, int offset) {
    final limit = math.max(0, math.min(offset, text.length));
    var line = 0;
    for (var i = 0; i < limit; i++) {
      if (text.codeUnitAt(i) == 10) line++;
    }
    return line;
  }

  int _anchorLineIndex(String text, TextSelection selection) {
    if (!selection.isValid) return 0;
    final start = math.max(0, math.min(selection.start, text.length));
    final end = math.max(0, math.min(selection.end, text.length));
    if (end > start) {
      return _lineIndexForOffset(text, math.max(start, end - 1));
    }
    return _lineIndexForOffset(text, start);
  }

  String _lineLabelFor(int startLine, int endLine) {
    return endLine > startLine ? "L$startLine-L$endLine" : "L$startLine";
  }

  String _oneLinePreview(String text, {int maxLength = 120}) {
    final single = text.trim().replaceAll("\n", " ⏎ ");
    if (single.length <= maxLength) return single;
    return "${single.substring(0, maxLength - 1)}…";
  }

  double _lineBottom(List<double> heights, int lineIndex) {
    if (heights.isEmpty) return 0;
    final index = math.max(0, math.min(lineIndex, heights.length - 1));
    var y = 0.0;
    for (var i = 0; i <= index; i++) {
      y += heights[i];
    }
    return y;
  }

  int _noteVisualLines(String note, double width) {
    final charsPerLine = math.max(8.0, (width - 32) / 7.0);
    final length = math.max(1, note.trim().length);
    return math.min(4, math.max(1, (length / charsPerLine).ceil()));
  }

  double _estimateNoteCardHeight(String note, double width) {
    return 32.0 + _noteVisualLines(note, width) * 17.0;
  }

  double _estimateNoteInputHeight(
    String note,
    double width, {
    required bool hasError,
  }) {
    final lines = _noteVisualLines(note.isEmpty ? "x" : note, width);
    return 80.0 + lines * 17.0 + (hasError ? 18.0 : 0.0);
  }

  Widget _buildNoteHintChip(ThemeData theme) {
    return Tooltip(
      message: _label("add_note_tooltip"),
      child: MouseRegion(
        cursor: SystemMouseCursors.click,
        child: GestureDetector(
          behavior: HitTestBehavior.opaque,
          onTap: _annotateFromSelection,
          child: Container(
            padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
            decoration: BoxDecoration(
              color: theme.colorScheme.surface,
              borderRadius: BorderRadius.circular(4),
              border: Border.all(
                color: theme.colorScheme.primary.withValues(alpha: 0.45),
              ),
            ),
            child: Text(
              _label("add_note_hint"),
              style: TextStyle(
                fontSize: 10.5,
                fontWeight: FontWeight.w600,
                color: theme.colorScheme.primary,
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _noteActionButton(
    ThemeData theme,
    String label,
    VoidCallback onTap, {
    bool primary = false,
  }) {
    final color = primary
        ? theme.colorScheme.onPrimary
        : theme.colorScheme.onSurfaceVariant;
    return MouseRegion(
      cursor: SystemMouseCursors.click,
      child: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTap: onTap,
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 5),
          decoration: BoxDecoration(
            color: primary ? theme.colorScheme.primary : null,
            border: primary
                ? null
                : Border.all(
                    color:
                        theme.colorScheme.outline.withValues(alpha: 0.5),
                  ),
            borderRadius: BorderRadius.circular(5),
          ),
          child: Text(
            label,
            style: TextStyle(
              fontSize: 11,
              fontWeight: FontWeight.w600,
              color: color,
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildNoteInputCard({
    required ThemeData theme,
    required String lineLabel,
    required String quotedPreview,
  }) {
    final borderColor = _noteError
        ? theme.colorScheme.error
        : theme.colorScheme.outline.withValues(alpha: 0.45);
    return Container(
      decoration: BoxDecoration(
        color: theme.colorScheme.surface,
        borderRadius: BorderRadius.circular(4),
        border: Border(
          left: BorderSide(color: theme.colorScheme.primary, width: 2),
          top: BorderSide(
            color: theme.colorScheme.primary.withValues(alpha: 0.35),
          ),
          right: BorderSide(
            color: theme.colorScheme.primary.withValues(alpha: 0.35),
          ),
          bottom: BorderSide(
            color: theme.colorScheme.primary.withValues(alpha: 0.35),
          ),
        ),
      ),
      padding: const EdgeInsets.fromLTRB(10, 8, 8, 8),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              Text(
                _noteHeading(lineLabel),
                style: TextStyle(
                  fontSize: 10.5,
                  fontWeight: FontWeight.w600,
                  color: theme.colorScheme.primary,
                ),
              ),
              if (quotedPreview.isNotEmpty) ...[
                const SizedBox(width: 6),
                Expanded(
                  child: Text(
                    "“$quotedPreview”",
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(
                      fontSize: 10.5,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                  ),
                ),
              ],
            ],
          ),
          const SizedBox(height: 6),
          Container(
            decoration: BoxDecoration(
              color: theme.colorScheme.onSurface.withValues(alpha: 0.05),
              borderRadius: BorderRadius.circular(5),
              border: Border.all(color: borderColor),
            ),
            padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
            child: TextField(
              controller: _noteController,
              focusNode: _noteFocusNode,
              maxLines: 4,
              minLines: 1,
              style: TextStyle(
                fontSize: 12.5,
                height: 1.4,
                color: theme.colorScheme.onSurface,
              ),
              cursorColor: theme.colorScheme.primary,
              keyboardType: TextInputType.multiline,
              textInputAction: TextInputAction.newline,
              decoration: InputDecoration(
                isCollapsed: true,
                border: InputBorder.none,
                hintText: _label("note_hint"),
                hintStyle: TextStyle(
                  fontSize: 12.5,
                  color:
                      theme.colorScheme.onSurfaceVariant.withValues(alpha: 0.7),
                ),
              ),
              onChanged: (_) {
                if (_noteError) {
                  setState(() => _noteError = false);
                }
              },
            ),
          ),
          if (_noteError)
            Padding(
              padding: const EdgeInsets.only(top: 4),
              child: Text(
                _label("note_validation"),
                style: TextStyle(
                  fontSize: 10.5,
                  color: theme.colorScheme.error,
                ),
              ),
            ),
          const SizedBox(height: 6),
          Row(
            mainAxisAlignment: MainAxisAlignment.end,
            children: [
              _noteActionButton(theme, _label("cancel"), _cancelNote),
              const SizedBox(width: 6),
              _noteActionButton(
                theme,
                _label("save_note"),
                () => _submitNote(send: false),
              ),
              const SizedBox(width: 6),
              _noteActionButton(
                theme,
                _label("save_send"),
                () => _submitNote(send: true),
                primary: true,
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildAnchoredNoteCard(ThemeData theme, _NoteCard note) {
    final preview = _oneLinePreview(note.quoted);
    final label = _lineLabelFor(note.line, note.endLine);
    final accent = theme.colorScheme.primary;
    return Container(
      decoration: BoxDecoration(
        color: theme.colorScheme.surface,
        borderRadius: BorderRadius.circular(4),
        border: Border(
          left: BorderSide(
            color: note.selected
                ? accent
                : accent.withValues(alpha: 0.55),
            width: 2,
          ),
          top: BorderSide(color: accent.withValues(alpha: 0.22)),
          right: BorderSide(color: accent.withValues(alpha: 0.22)),
          bottom: BorderSide(color: accent.withValues(alpha: 0.22)),
        ),
      ),
      padding: const EdgeInsets.fromLTRB(9, 6, 9, 7),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Text(
                _noteHeading(label),
                style: TextStyle(
                  fontSize: 10.5,
                  fontWeight: FontWeight.w600,
                  color: accent,
                ),
              ),
              if (preview.isNotEmpty) ...[
                const SizedBox(width: 6),
                Expanded(
                  child: Text(
                    "“$preview”",
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(
                      fontSize: 10.5,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                  ),
                ),
              ],
            ],
          ),
          const SizedBox(height: 3),
          Text(
            note.note,
            maxLines: 4,
            overflow: TextOverflow.ellipsis,
            style: TextStyle(
              fontSize: 12,
              height: 1.4,
              color: theme.colorScheme.onSurface,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildContextMenu(
    BuildContext context,
    EditableTextState editableTextState,
  ) {
    final items = <ContextMenuButtonItem>[
      ...editableTextState.contextMenuButtonItems,
      ContextMenuButtonItem(
        label: _label("add_note"),
        onPressed: () {
          editableTextState.hideToolbar();
          _annotateFromSelection();
        },
      ),
    ];
    return AdaptiveTextSelectionToolbar.buttonItems(
      anchors: editableTextState.contextMenuAnchors,
      buttonItems: items,
    );
  }

  List<double> _lineHeights(
    BuildContext context,
    String text,
    TextStyle style,
    double width,
  ) {
    if (_metricsText == text &&
        _metricsWidth == width &&
        _metricsStyle == style &&
        _metrics != null) {
      return _metrics!;
    }
    final lines = text.split("\n");
    final direction = Directionality.of(context);
    final strut = StrutStyle.fromTextStyle(style, forceStrutHeight: true);
    final heights = <double>[];
    // Large files fall back to uniform logical-line heights to keep typing snappy.
    if (lines.length > 3000 || text.length > 300000) {
      final base = _measureHeight(direction, style, strut, width, "A");
      heights.addAll(List<double>.filled(lines.length, base));
    } else {
      for (final line in lines) {
        heights.add(
          _measureHeight(direction, style, strut, width, line),
        );
      }
    }
    _metricsText = text;
    _metricsWidth = width;
    _metricsStyle = style;
    _metrics = heights;
    return heights;
  }

  double _measureHeight(
    TextDirection direction,
    TextStyle style,
    StrutStyle strut,
    double maxWidth,
    String value,
  ) {
    final painter = TextPainter(
      text: TextSpan(text: value, style: style),
      textDirection: direction,
      strutStyle: strut,
      maxLines: null,
    );
    painter.layout(maxWidth: maxWidth);
    final height = painter.height;
    painter.dispose();
    return height > 0
        ? height
        : (style.fontSize ?? _defaultFontSize) * (style.height ?? 1.4);
  }

  Map<String, TextStyle> _parseCodeTheme(dynamic raw, ThemeData theme) {
    final styles = <String, TextStyle>{};
    if (raw is! Map) return styles;
    raw.forEach((key, value) {
      if (key == "name") return;
      if (value is Map) {
        final style = parseTextStyle(value, theme);
        if (style != null) {
          styles[key.toString()] = style;
        }
      }
    });
    return styles;
  }

  _GutterConfig _parseGutter(
    Control control,
    ThemeData theme,
    TextStyle baseStyle,
  ) {
    final raw = control.get("gutter_style");
    final defaultStyle = baseStyle.copyWith(fontSize: 11.5);
    if (raw is! Map) {
      return _GutterConfig(
        showLineNumbers: true,
        showErrors: true,
        width: 52,
        margin: 12,
        textStyle: defaultStyle,
        background: null,
      );
    }
    final parsedStyle = parseTextStyle(raw["text_style"], theme);
    final textStyle =
        parsedStyle == null ? defaultStyle : defaultStyle.merge(parsedStyle);
    final background = raw["background_color"] == null
        ? null
        : parseColor(raw["background_color"].toString(), theme);
    return _GutterConfig(
      showLineNumbers: parseBool(raw["show_line_numbers"], true) ?? true,
      showErrors: parseBool(raw["show_errors"], true) ?? true,
      width: parseDouble(raw["width"], 52) ?? 52,
      margin: parseDouble(raw["margin"], 12) ?? 12,
      textStyle: textStyle,
      background: background,
    );
  }

  List<_IssueMarker> _parseIssues(Control control) {
    final raw = control.get("issues");
    if (raw is! List) return const [];
    final result = <_IssueMarker>[];
    for (final item in raw) {
      if (item is! Map) continue;
      final line = parseInt(item["line"], 0) ?? 0;
      var severity = (item["type"] ?? "info").toString().toLowerCase();
      if (severity.startsWith("issuetype.")) {
        severity = severity.substring("issuetype.".length);
      }
      result.add(_IssueMarker(line: line, severity: severity));
    }
    return result;
  }

  _IssueMarker? _issueAtLine(List<_IssueMarker> issues, int line) {
    _IssueMarker? best;
    for (final issue in issues) {
      if (issue.line != line) continue;
      if (best == null || issue.rank < best.rank) {
        best = issue;
      }
    }
    return best;
  }

  Color _issueColor(
    String severity,
    ThemeData theme,
    TextStyle gutterStyle,
  ) {
    switch (severity) {
      case "error":
        return theme.colorScheme.error;
      case "warning":
        return theme.brightness == Brightness.light
            ? const Color(0xFF9A6A00)
            : const Color(0xFFE3B341);
      default:
        return gutterStyle.color ?? theme.colorScheme.onSurfaceVariant;
    }
  }
}

class _NoteCard {
  final String id;
  final int line;
  final int endLine;
  final String note;
  final String quoted;
  final bool selected;

  const _NoteCard({
    required this.id,
    required this.line,
    required this.endLine,
    required this.note,
    required this.quoted,
    required this.selected,
  });
}

class _GutterConfig {  final bool showLineNumbers;
  final bool showErrors;
  final double width;
  final double margin;
  final TextStyle textStyle;
  final Color? background;

  const _GutterConfig({
    required this.showLineNumbers,
    required this.showErrors,
    required this.width,
    required this.margin,
    required this.textStyle,
    required this.background,
  });
}

class _IssueMarker {
  final int line;
  final String severity;

  const _IssueMarker({required this.line, required this.severity});

  int get rank {
    switch (severity) {
      case "error":
        return 0;
      case "warning":
        return 1;
      default:
        return 2;
    }
  }
}

class _HighlightingController extends TextEditingController {
  _HighlightingController(String initialValue) : super(text: initialValue);

  String _language = "plaintext";
  TextStyle _baseStyle = const TextStyle(
    fontFamily: _monoFallback,
    fontSize: _defaultFontSize,
  );
  Map<String, TextStyle> _themeStyles = const {};
  String _styleSignature = "";

  String? _cacheText;
  TextStyle? _cacheBase;
  TextSpan? _cacheSpan;

  void configure({
    required String language,
    required TextStyle baseStyle,
    required Map<String, TextStyle> themeStyles,
  }) {
    final signature = _signature(themeStyles);
    if (language == _language &&
        signature == _styleSignature &&
        baseStyle == _baseStyle) {
      return;
    }
    _language = language;
    _baseStyle = baseStyle;
    _themeStyles = themeStyles;
    _styleSignature = signature;
    _cacheText = null;
    _cacheBase = null;
    _cacheSpan = null;
  }

  String _signature(Map<String, TextStyle> styles) {
    final entries = styles.entries.toList()
      ..sort((a, b) => a.key.compareTo(b.key));
    final buffer = StringBuffer();
    for (final entry in entries) {
      final style = entry.value;
      buffer
        ..write(entry.key)
        ..write(':')
        ..write(style.color?.toARGB32())
        ..write(':')
        ..write(style.backgroundColor?.toARGB32())
        ..write(':')
        ..write(style.fontWeight?.value)
        ..write(':')
        ..write(style.fontStyle?.name)
        ..write(':')
        ..write(style.fontSize)
        ..write(':')
        ..write(style.fontFamily)
        ..write(';');
    }
    return buffer.toString();
  }

  @override
  TextSpan buildTextSpan({
    required BuildContext context,
    TextStyle? style,
    required bool withComposing,
  }) {
    final root = _themeStyles["root"];
    // The root token carries the pane fill color for the owner Container; a
    // span background would paint over Flutter's selection highlight.
    final base = (style ?? const TextStyle())
        .merge(_baseStyle)
        .merge(root ?? const TextStyle())
        .copyWith(backgroundColor: const Color(0x00000000));
    if (_cacheSpan != null && _cacheText == text && _cacheBase == base) {
      return _cacheSpan!;
    }

    final spans = _buildSpans(base);
    final result = spans.isEmpty
        ? TextSpan(style: base, text: text)
        : TextSpan(style: base, children: spans);
    _cacheText = text;
    _cacheBase = base;
    _cacheSpan = result;
    return result;
  }

  List<InlineSpan> _buildSpans(TextStyle base) {
    if (text.isEmpty || _language.isEmpty || _language == "plaintext") {
      return const [];
    }
    if (text.length > 300000) {
      return [TextSpan(text: text)];
    }
    hl.Result result;
    try {
      result = hl.highlight.parse(text, language: _language);
    } catch (_) {
      return [TextSpan(text: text)];
    }
    final spans = <InlineSpan>[];

    void walk(hl.Node node, TextStyle inherited) {
      final own = _styleFor(node.className);
      final merged = own == null ? inherited : inherited.merge(own);
      final children = node.children;
      if (children != null && children.isNotEmpty) {
        if (node.value != null && node.value!.isNotEmpty) {
          spans.add(TextSpan(text: node.value, style: merged));
        }
        for (final child in children) {
          walk(child, merged);
        }
      } else if (node.value != null && node.value!.isNotEmpty) {
        spans.add(TextSpan(text: node.value, style: merged));
      }
    }

    for (final node in result.nodes ?? const <hl.Node>[]) {
      walk(node, base);
    }
    if (spans.isEmpty) {
      return [TextSpan(text: text)];
    }
    return spans;
  }

  TextStyle? _styleFor(String? className) {
    final key = _themeKey(className);
    if (key == null) return null;
    final direct = _themeStyles[key];
    if (direct != null) return direct;
    // Fall back across a few highlight aliases before giving up on the token.
    switch (key) {
      case "attr":
        return _themeStyles["attribute"] ?? _themeStyles["variable"];
      case "function":
        return _themeStyles["title"] ?? _themeStyles["class_name"];
      case "class_name":
        return _themeStyles["class_name"] ?? _themeStyles["function"];
      case "tag":
        return _themeStyles["keyword"];
      case "meta":
        return _themeStyles["comment"];
    }
    return null;
  }

  String? _themeKey(String? className) {
    if (className == null || className.isEmpty) return null;
    var cls = className;
    if (cls.startsWith("hljs-")) cls = cls.substring(5);
    switch (cls) {
      case "title":
      case "function":
      case "function_":
        return "function";
      case "class":
      case "type":
        return "class_name";
      case "builtin-name":
        return "built_in";
      case "attr":
      case "attribute":
        return "attr";
      case "params":
        return "variable";
      case "punctuation":
        return "operator";
      case "selector-tag":
      case "selector-class":
      case "selector-id":
      case "meta-keyword":
      case "doctag":
      case "template-tag":
      case "name":
      case "tag":
        return "keyword";
      case "meta":
        return "comment";
      case "meta-string":
        return "string";
      case "symbol":
      case "literal":
        return "number";
      case "subst":
        return "variable";
      case "bullet":
      case "link":
        return "operator";
      case "addition":
        return "string";
      case "deletion":
        return "comment";
    }
    return cls;
  }
}
