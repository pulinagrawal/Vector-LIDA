"""Internal actions: procedural actions that operate on the CSM instead of the world.

In LIDA, procedural memory selects actions. Most act on the environment through
motor plans; *internal actions* act on the agent's own workspace, e.g. building
or strengthening a structure in the Current Situational Model (CSM). Their
results become ordinary CSM content that can compete for consciousness.

An :class:`InternalAction` is a peer of :class:`lidapy.actuators.MotorPlan`:
a scheme's action may be either. Executing an internal action takes a whole
cognitive cycle, during which no motor command is sent to the environment.

Example::

    def note_salient(csm, broadcast_nodes):
        best = max(broadcast_nodes, key=lambda n: n.activation)
        return [Node(f"noted:{best.content}", 1.0)]

    note = InternalAction("note_salient", note_salient)
    note.execute(csm, coalition.get_nodes())   # adds the new node to the CSM
"""
from __future__ import annotations

from collections.abc import Callable, Iterable

from lidapy.utils import Node, get_logger

logger = get_logger(__name__)

#: ``operation(csm, broadcast_nodes) -> nodes to add to the CSM`` (or None).
Operation = Callable[[object, list[Node]], Iterable[Node] | None]


class InternalAction:
    """A named operation on the CSM, selectable by procedural memory.

    Args:
        name: Action name (used in logs, traces and scheme reprs).
        operation: ``operation(csm, broadcast_nodes)``. It may modify existing CSM
            nodes in place (e.g. raise an activation) and returns any new nodes,
            which are added to the CSM.
    """

    def __init__(self, name: str, operation: Operation):
        self.name = name
        self.operation = operation

    def execute(self, csm, broadcast_nodes) -> list[Node]:
        """Run the operation and add the returned nodes to ``csm``.

        Args:
            csm: A :class:`lidapy.csm.CurrentSituationalModel`.
            broadcast_nodes: Nodes of the current conscious broadcast, i.e. the
                situation the action was selected in.

        Returns:
            The nodes the operation returned (already added to the CSM).
        """
        new_nodes = list(self.operation(csm, list(broadcast_nodes)) or [])
        for node in new_nodes:
            csm.add_node(node)
        logger.debug(f"{self.name} added {len(new_nodes)} node(s) to the CSM")
        return new_nodes

    def __repr__(self) -> str:
        return f"InternalAction({self.name})"


def is_internal(action) -> bool:
    """True if ``action`` is an :class:`InternalAction` (acts on the CSM, not the world)."""
    return isinstance(action, InternalAction)
