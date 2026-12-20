"""Lightweight UI translation for the Flet front.

Chinese source strings double as msgids (gettext style), so the default
language keeps the existing UI unchanged and translations live in one table.
"""

from __future__ import annotations

import os

DEFAULT_LANGUAGE = "zh"
LOCALES = ("zh", "en")
LANGUAGE_SETTINGS = ("zh", "en", "auto")

_EN: dict[str, str] = {
    # Shared / session titles
    "当前会话": "Current session",
    "新会话": "New session",
    "新会话 {index}": "New session {index}",
    "会话": "Session",
    "会话 {index}": "Session {index}",
    "文件": "File",
    "笔记": "Notes",
    "笔记 · {count}": "Notes · {count}",
    "项目": "Project",
    "面板": "Pane",
    "面板 {index}": "Pane {index}",
    "代码 1": "Code 1",
    "代码 {index}": "Code {index}",
    "侧栏": "Sidebar",
    "上下文栏": "Context bar",
    # App bar / sidebar / shell
    "搜索项目、会话、命令…": "Search projects, sessions, commands…",
    "搜索项目、会话、命令 (Ctrl+K)": "Search projects, sessions, commands (Ctrl+K)",
    "打开/收起侧边栏 (Ctrl+B)": "Toggle sidebar (Ctrl+B)",
    "+ 新建": "+ New",
    "+ 新建会话": "+ New session",
    "新建会话": "New session",
    "收件箱": "Inbox",
    "收件箱 {count}": "Inbox {count}",
    "收件箱 · {count} 待处理": "Inbox · {count} pending",
    "更多": "More",
    "添加项目": "Add project",
    "暂无会话": "No sessions",
    "暂无项目": "No projects",
    "项目目录不可读": "Project directory is unreadable",
    "空目录": "Empty folder",
    "关闭标签": "Close tab",
    "拆分/取消拆分工作区": "Split/unsplit workspace",
    "拖动调整高度": "Drag to resize height",
    "拖动调整宽度": "Drag to resize width",
    "拖动调整分屏比例": "Drag to resize split",
    "拖动停靠或换位": "Drag to dock or reorder",
    "移动{label}": "Move {label}",
    "空面板 · 拖入标签": "Empty pane · drop a tab here",
    "会话不可用": "Session unavailable",
    # Status bar
    "{pending} 待决定": "{pending} pending",
    # Workbench / composer
    "/ 命令": "/ Commands",
    "@ 文件": "@ Files",
    "Ctrl+K 搜索": "Ctrl+K Search",
    "打开命令补全": "Open command completion",
    "引用项目文件或图片": "Reference project files or images",
    "打开命令与搜索": "Open commands and search",
    "开始对话": "Start a conversation",
    "输入消息开始 · 使用 / 命令、@ 引用文件": "Type a message to start · use / commands and @ files",
    "给 coco 发消息…": "Message coco…",
    "选择模型": "Choose model",
    "添加图片": "Add image",
    "审批与权限 · 打开待决定列表": "Approvals & permissions · open pending decisions",
    "上下文用量": "Context usage",
    "上下文用量\n尚无调用记录": "Context usage\nNo calls recorded yet",
    "上下文用量 · {percent}%": "Context usage · {percent}%",
    "当前上下文 {last_in:,} / {window:,}": "Current context {last_in:,} / {window:,}",
    "当前上下文 {last_in:,}": "Current context {last_in:,}",
    "最近输出 {last_out:,} · 累计 {calls} 次调用": "Last output {last_out:,} · {calls} calls total",
    "累计输入 {total_in:,} · 输出 {total_out:,}": "Total input {total_in:,} · output {total_out:,}",
    "Enter 发送 · Shift+Enter 换行 · / 命令 · @ 文件": "Enter to send · Shift+Enter for newline · / commands · @ files",
    "Enter 发送 · / 命令 · @ 文件": "Enter to send · / commands · @ files",
    "/ 命令 · @ 文件": "/ commands · @ files",
    "已提交, 等待会话确认": "Submitted, waiting for session confirmation",
    "关闭": "Close",
    "移除图片": "Remove image",
    "图片 #{index}": "Image #{index}",
    "图片": "Image",
    "请输入图片路径": "Enter an image path",
    "已提交 {elapsed}": "Submitted {elapsed}",
    "待批准 {elapsed}": "Awaiting approval {elapsed}",
    "运行中": "Running",
    "失败": "Failed",
    "已结束": "Ended",
    "空闲": "Idle",
    # Controller / inbox
    "会话失败": "Session failed",
    "任务失败": "Task failed",
    "任务完成": "Task completed",
    "{total} 待处理": "{total} pending",
    "全部": "All",
    "待决定": "Pending",
    "完成": "Done",
    "需要批准": "Needs approval",
    "已完成": "Completed",
    "查看": "View",
    "暂无待处理项": "Nothing pending",
    "← 返回": "← Back",
    "该条目已处理或不再存在": "This item was handled or no longer exists",
    "工作目录": "Working directory",
    "工具": "Tool",
    "允许": "Allow",
    "拒绝": "Deny",
    "始终": "Always",
    "在会话中打开 ↗": "Open in session ↗",
    "打开会话": "Open session",
    "无活动会话": "No active session",
    "快照": "Snapshot",
    "需要决定 {count}": "{count} awaiting decision",
    "无待决定项": "No pending decisions",
    "前往审批": "Go to approval",
    "本轮未改动文件": "No files changed this turn",
    "暂无后台任务": "No background tasks",
    "停止": "Stop",
    "本轮未触碰文件": "No files touched this turn",
    "尚无用量记录": "No usage records yet",
    "每次调用": "Per call",
    # Editor / files / notes
    "保存失败: {exc}": "Save failed: {exc}",
    "代码注解 · {target} · {line}": "Code annotation · {target} · {line}",
    "选中代码:\n```\n{quoted}\n```": "Selected code:\n```\n{quoted}\n```",
    "注解: {note}": "Annotation: {note}",
    "把笔记放入目标会话输入框": "Insert notes into the target session composer",
    "选择目标会话": "Choose target session",
    "文件不在已注册项目目录内": "File is not inside a registered project directory",
    "文件不存在": "File does not exist",
    "不是文件": "Not a file",
    "文件过大, 无法在编辑器中打开": "File is too large to open in the editor",
    "无法打开: {exc}": "Cannot open: {exc}",
    "二进制文件不支持文本编辑": "Binary files cannot be edited as text",
    "文件不是 UTF-8 文本": "File is not UTF-8 text",
    "新建文件": "New file",
    "新建文件夹": "New folder",
    "刷新文件": "Refresh files",
    "… 目录过大, 仅显示部分文件": "… directory too large; showing partial files",
    "重命名": "Rename",
    "重命名目录": "Rename folder",
    "删除目录": "Delete folder",
    "重命名文件": "Rename file",
    "删除文件": "Delete file",
    "路径不能为空": "Path cannot be empty",
    "请输入项目内的相对路径": "Enter a relative path inside the project",
    "路径超出项目目录": "Path is outside the project directory",
    "已存在: {relative}": "Already exists: {relative}",
    "源路径不在项目目录内": "Source path is outside the project directory",
    "路径不存在: {path}": "Path does not exist: {path}",
    "不能删除项目根目录或项目外路径": "Cannot delete the project root or a path outside the project",
    "目录非空; 仅支持删除空目录": "Directory is not empty; only empty directories can be deleted",
    "_(空文件)_": "_(empty file)_",
    "文件没有未保存的修改": "File has no unsaved changes",
    "(整行)": "(whole line)",
    "取消全选": "Deselect all",
    "全选": "Select all",
    "删除所选": "Delete selected",
    "清空": "Clear",
    "发送所选 {count}": "Send selected {count}",
    "发送所选": "Send selected",
    "发送全部 {count}": "Send all {count}",
    "LSP 诊断 · {count}": "LSP diagnostics · {count}",
    "LSP {name} 启动失败: {exc}": "LSP {name} failed to start: {exc}",
    "已修改": "Modified",
    "{count} 诊断": "{count} diagnostics",
    "编辑": "Edit",
    "预览": "Preview",
    "切换 Markdown 预览与编辑": "Toggle Markdown preview and edit",
    "注解 {count}": "Annotations {count}",
    "注解": "Annotations",
    "为选中代码或当前行添加笔记": "Add a note to the selected code or current line",
    "还原": "Revert",
    "保存": "Save",
    "关闭文件": "Close file",
    # Notes sidebar / dialogs
    "暂无笔记; 选中代码后按 Ctrl+Alt+N 添加": "No notes yet; select code and press Ctrl+Alt+N to add one",
    "打开文件并定位到该笔记": "Open file at this note",
    "(笔记对应的文件不存在)": "(The file for this note no longer exists)",
    "项目内相对路径": "Project-relative path",
    "例如 src/new_file.py": "e.g. src/new_file.py",
    "确定": "OK",
    "未选择要重命名的路径": "No path selected to rename",
    "(文件有未保存修改; 请先保存或还原再删除)": "(File has unsaved changes; save or revert before deleting)",
    "(目录非空; 仅支持删除空目录)": "(Directory is not empty; only empty directories can be deleted)",
    "删除": "Delete",
    "确定删除 {rel} ?": "Delete {rel}?",
    "没有打开的会话": "No open session",
    "Ctrl+K 搜索项目或新建一个会话": "Press Ctrl+K to search projects or create a session",
    "未打开会话": "No session open",
    " · 已修改": " · Modified",
    "{relative}{dirty} · 编辑 · Ctrl+K command": "{relative}{dirty} · Edit · Ctrl+K command",
    "模型设置": "Model settings",
    "命令与搜索": "Commands & search",
    "上级": "Up",
    "项目目录": "Project directory",
    "选择目录…": "Choose folder…",
    "取消": "Cancel",
    "添加": "Add",
    "无法读取目录: {exc}": "Cannot read directory: {exc}",
    "(没有子目录)": "(No subdirectories)",
    "… 其余目录未显示": "… more directories hidden",
    "图片路径": "Image path",
    "项目内相对路径或绝对路径": "Project-relative or absolute path",
    "项目中的图片": "Images in project",
    "项目中没有支持的图片; 可输入路径, 或关闭后用 Ctrl+V 粘贴剪贴板图片。": "No supported images in the project; enter a path, or close this dialog and press Ctrl+V to paste from the clipboard.",
    "目录不存在或无法读取": "Directory does not exist or cannot be read",
    "导出对话": "Export transcript",
    "语言：English": "Language: 中文",  # noqa: RUF001
    "(没有可用的 Agent 会话)": "(No agent session available)",
    "(Agent 输入区已锁定; 请先处理待决定项)": "(Agent input is locked; resolve pending decisions first)",
    "(无法写入会话输入框)": "(Cannot write to the session input)",
    "已填入输入框 · {title}": "Inserted into composer · {title}",
    "(已移除不存在的文件标签: {names}{more})": "(Removed missing file tabs: {names}{more})",
    # Flutter editor labels
    "添加笔记 (Ctrl+Alt+N)": "Add note (Ctrl+Alt+N)",
    "笔记 · {line}": "Note · {line}",
    "添加笔记 · Ctrl+Alt+N": "Add note · Ctrl+Alt+N",
    "写笔记…": "Write a note…",
    "请输入笔记内容": "Enter a note",
    "保存笔记": "Save note",
    "保存并发送": "Save & send",
    "添加笔记": "Add note",
}

_current = DEFAULT_LANGUAGE


def current_language() -> str:
    """Return the active UI language (``zh`` or ``en``)."""
    return _current


def resolve_language(setting: str) -> str:
    """Resolve a language setting (``zh``, ``en`` or ``auto``) to a locale."""
    value = setting.strip().lower()
    if value in LOCALES:
        return value
    if value != "auto":
        return DEFAULT_LANGUAGE
    for name in ("COCO_LANG", "LC_ALL", "LC_MESSAGES", "LANG"):
        raw = os.environ.get(name, "").strip()
        if not raw:
            continue
        locale = raw.lower().replace("-", "_")
        base = locale.split(".", 1)[0].split("@", 1)[0]
        return "zh" if base.startswith("zh") else "en"
    return DEFAULT_LANGUAGE


def set_language(locale: str) -> str:
    """Set the active UI language and return the resolved locale."""
    global _current
    _current = resolve_language(locale)
    return _current


def t(text: str, **kwargs: object) -> str:
    """Translate a Chinese source msgid; format placeholders when given."""
    template = _EN.get(text, text) if _current == "en" else text
    if kwargs:
        return template.format(**kwargs)
    return template


__all__ = [
    "DEFAULT_LANGUAGE",
    "LANGUAGE_SETTINGS",
    "LOCALES",
    "current_language",
    "resolve_language",
    "set_language",
    "t",
]
