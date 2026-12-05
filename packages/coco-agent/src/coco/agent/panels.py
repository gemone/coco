"""The agent's panels: the approval bar, contributed to the front.

``agent-panels`` is the plugin. The front resolves a panel by its name when
the gate asks -- a registry read it makes per request, so setup order is
nobody's problem -- and renders the view the panel returns. The panel itself
never touches a widget: its ``open`` is the first view, its ``submit`` answers
through the host. Here that answer is the approval: ``allow`` approves, any
other value refuses, and the front takes the bar down.

The approval panel is the first panel on the extension point; the session
picker and the model menu still live in the front.
"""

from collections.abc import Mapping

from coco.api import PanelAction, PanelHost, PanelPlugin, PanelView
from coco.api.context import Context
from coco.api.hooks import hookimpl

#: The approval panel's address: the name the front's gate asks for.
APPROVAL = "approval"

#: The two answers the approval bar's buttons carry.
ALLOW = "allow"
DENY = "deny"


class ApprovalPanel:
    """The gate's question as a bar view, answered through the host.

    ``open`` renders the question with its two actions -- allow, bound to
    the ``approve`` key, and deny to ``refuse``. ``submit`` turns the pressed
    value into the pending ask's verdict and closes the bar: ``allow``
    approves, anything else refuses, so an unknown value never approves.
    """

    name = APPROVAL

    def open(self, ctx: Context, payload: str | None = None) -> PanelView:
        return PanelView(
            kind="bar",
            title=APPROVAL,
            question=str(payload or ""),
            actions=(
                PanelAction(ALLOW, "allow (y)", "approve"),
                PanelAction(DENY, "deny (n)", "refuse"),
            ),
        )

    async def submit(self, ctx: Context, value: str | Mapping[str, str], host: PanelHost) -> None:
        host.answer(value == ALLOW)


class AgentPanels(PanelPlugin):
    """The ``agent-panels`` plugin: the approval panel, nothing else yet."""

    def __init__(self) -> None:
        self._approval = ApprovalPanel()

    @hookimpl
    def panels(self) -> tuple[ApprovalPanel, ...]:
        return (self._approval,)
