import math
from collections import deque
from lidapy.utils import Decayable, get_logger, unlink_node

logger = get_logger(__name__)


class OrderedNodeSet:
    """A set of nodes that iterates in insertion order.

    The CSM's node container. A plain ``set`` of nodes iterates in
    memory-address order, so ties (e.g. between equally active nodes) would
    break differently from run to run; insertion order makes runs reproducible.
    """

    def __init__(self):
        self._items: dict = {}

    def add(self, node):
        self._items[node] = None

    def remove(self, node):
        del self._items[node]

    def discard(self, node):
        self._items.pop(node, None)

    def clear(self):
        self._items.clear()

    def __contains__(self, node):
        return node in self._items

    def __iter__(self):
        return iter(list(self._items))

    def __len__(self):
        return len(self._items)


class CurrentSituationalModel(Decayable):
    def __init__(self, ccq_maxlen=50, sbcs=None, memories=None, spread_rate=0.3):
        """
        Args:
            spread_rate: Rate of spreading activation; net input ``x`` moves a node's
                activation a fraction ``1 - exp(-spread_rate * |x|)`` of the way to 1
                (excitation) or 0 (inhibition), so activations stay in [0, 1].
        """
        self.spread_rate = spread_rate

        self.nodes = OrderedNodeSet()
        Decayable.__init__(self, self.nodes)
        self.logger = get_logger(self.__class__.__name__)

        self.ccq = deque(maxlen=ccq_maxlen)  # Conscious Contents Queue
        self.sbcs = []
        self.memories = []
        
        if sbcs is not None:
            for sbc in sbcs:
                self.sbcs.append(sbc)
            self.logger.debug(f"Added {len(sbcs)} structure building codelets")

        if memories is not None:
            for memory in memories:
                self.memories.append(memory)
            self.logger.debug(f"Added {len(memories)} memories")
        
        self.logger.debug(f"Initialized CSM with ccq_maxlen={ccq_maxlen}")

    def run_structure_building_codelets(self):
        for sbc in self.sbcs:
            # Possible infinite loop if a sbc calls run_structure_building_codelets on passed csm
            new_structures = sbc.run(csm=self)
            if not new_structures:
                self.logger.debug(f"No new structures from {sbc.name}")
                continue
            for structure in new_structures:
                self.add_node(structure)
                self.logger.debug(f"Added new structure: {structure}")

    def add_node(self, node):
        self.logger.debug(f"Adding node: {node}")
        self.nodes.add(node)  # Adds a new node to the right end of the queue

    def run(self, nodes):
        self.logger.debug(f"Running CSM with {len(nodes)} nodes")
        nodes_before_decay = list(self.nodes)
        self.decay()
        for node in nodes_before_decay:
            if node not in self.nodes:
                unlink_node(node)
        for node in nodes:
            self.add_node(node)
        self.run_structure_building_codelets()
        self.run_activation_pass()
        self.logger.info(f"CSM now contains {len(self.nodes)} nodes")

    def run_activation_pass(self):
        """Spread activation along links, synchronously and bounded to [0, 1].

        Net input to each node is summed from the current activations of the nodes it is
        linked to in the CSM, for every node before any node is updated, so a node raised
        early in the pass does not spread its raised value later in the same pass. Each
        update is then a shunting step: excitation closes a fraction of the gap to 1 and
        inhibition a fraction of the gap to 0.
        """
        self.logger.debug("Running activation pass")
        net_inputs = {}
        for node in self.nodes:
            net_input = sum(neighbor.activation*strength for neighbor, strength in node.linked_nodes())
            total_strength = sum(abs(strength) for _, strength in node.linked_nodes())
            if total_strength > 0 and net_input != 0:
                net_input /= total_strength
                net_inputs[node] = net_input

        for node, net_input in net_inputs.items():
            old_activation = min(max(node.activation, 0.0), 1.0)
            # Excitation moves activation towards 1, inhibition towards 0, closing a fraction of the gap.
            clamp_target = float(net_input > 0)
            step = 1.0 - math.exp(-self.spread_rate * abs(net_input))
            node.activation = old_activation + (clamp_target - old_activation) * step
            self.logger.debug(f"Spread to {node}: {old_activation:.3f} -> {node.activation:.3f} (net {net_input:.3f})")

    def receive_broadcast(self, coalition):
        self.logger.debug(f"Received broadcast coalition: {coalition}")
        node = coalition.coalition_node
        self.ccq.appendleft(node)
        self.logger.debug(f"Added coalition node to CCQ: {node}")
        self.cue_memories(node)

    def cue_memories(self, node):
        self.logger.debug(f"Cueing memories with node: {node}")
        for memory in self.memories:
            self.logger.debug(f"Storing node in memory: {memory.__class__.__name__}")
            memory.store(node)
            cued_nodes = memory.cue([node])
            if cued_nodes:
                self.logger.debug(f"Retrieved {len(cued_nodes)} nodes from memory")
                for cued_node in cued_nodes:
                    self.add_node(cued_node)

    def get_all_nodes(self):
        nodes = list(self.nodes)
        self.logger.debug(f"Retrieved {len(nodes)} nodes from CSM")
        return nodes