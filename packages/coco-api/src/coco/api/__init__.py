"""The coco contract surface — the only coco module plugins may import.

``coco.api`` depends on no other coco layer; import-linter enforces it. It ships
as its own distribution, ``coco-api``, which is the only coco distribution a
plugin depends on.

Localized user-facing text is not here: it belongs to a plugin providing an I18n
capability, so a deployment that needs no translation carries none.
"""

from coco.api.commands import Command, CommandPlugin, CommandsSpec
from coco.api.config import AppConfig, CoreConfig, PathsConfig, Section
from coco.api.context import Context, EventHandler, ShutdownCallback, Subscription
from coco.api.errors import (
    BusClosed,
    BusOverflow,
    CapabilityNotFound,
    CocoError,
    ConfigError,
    ContractViolation,
    DependencyCycle,
    DependencyMissing,
    DiscoveryError,
    PluginSetupError,
    ProviderError,
    RATE_LIMITED,
    BILLING,
    AUTH,
    SERVER,
)
from coco.api.hooks import (
    PLUGGY_PROJECT,
    FinishSpec,
    HistorySpec,
    SystemSpec,
    ToolReviewSpec,
    ToolVerdict,
    WriteSpec,
    hookimpl,
    hookspec,
)
from coco.api.review import ReviewGuard
from coco.api.history import PromptHistory
from coco.api.sessions import SessionInfo, Sessions
from coco.api.models import (
    ContentPart,
    Event,
    EventKind,
    ImagePart,
    Message,
    Priority,
    Provenance,
    Role,
    Session,
    TextPart,
    ToolCall,
)
from coco.api.plugin import Plugin, StoreSlot
from coco.api.provider import (
    Delta,
    DeltaCoalescer,
    DeltaKind,
    DeltaSink,
    FailureMode,
    FailureTier,
    Model,
    ModelSpec,
)
from coco.api.tools import Tool, ToolPlugin, ToolsSpec
from coco.api.ui import (
    Panel,
    PanelAction,
    PanelField,
    PanelHost,
    PanelOption,
    PanelPlugin,
    PanelSpec,
    PanelView,
    ToolView,
    UiPlugin,
    UiSpec,
)

__all__ = [
    "AUTH",
    "BILLING",
    "PLUGGY_PROJECT",
    "RATE_LIMITED",
    "SERVER",
    "AppConfig",
    "BusClosed",
    "BusOverflow",
    "CapabilityNotFound",
    "CocoError",
    "Command",
    "CommandPlugin",
    "CommandsSpec",
    "ConfigError",
    "ContentPart",
    "Context",
    "ContractViolation",
    "CoreConfig",
    "Delta",
    "DeltaCoalescer",
    "DeltaKind",
    "DeltaSink",
    "DependencyCycle",
    "DependencyMissing",
    "DiscoveryError",
    "Event",
    "EventHandler",
    "EventKind",
    "FailureMode",
    "FailureTier",
    "FinishSpec",
    "HistorySpec",
    "ImagePart",
    "Message",
    "Model",
    "ModelSpec",
    "Panel",
    "PanelAction",
    "PanelField",
    "PanelHost",
    "PanelOption",
    "PanelPlugin",
    "PanelSpec",
    "PanelView",
    "PathsConfig",
    "Plugin",
    "PluginSetupError",
    "Priority",
    "PromptHistory",
    "Provenance",
    "ProviderError",
    "ReviewGuard",
    "Role",
    "Section",
    "Session",
    "SessionInfo",
    "Sessions",
    "ShutdownCallback",
    "StoreSlot",
    "Subscription",
    "SystemSpec",
    "TextPart",
    "Tool",
    "ToolCall",
    "ToolPlugin",
    "ToolReviewSpec",
    "ToolVerdict",
    "ToolView",
    "ToolsSpec",
    "UiPlugin",
    "UiSpec",
    "WriteSpec",
    "hookimpl",
    "hookspec",
]
