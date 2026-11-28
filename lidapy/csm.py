import math
from collections import deque
from lidapy.utils import Decayable, get_logger

logger = get_logger(__name__)

class CurrentSituationalModel(Decayable):
    def __init__(self, ccq_maxlen=50, sbcs=None, memories=None, spread_rate=0.3, normalize_spread=True):
        """
        Args:
            spread_rate: Rate of spreading activation; net input ``x`` moves a node's
                activation a fraction ``1 - exp(-spread_rate * |x|)`` of the way to 1
                (excitation) or 0 (inhibition), so activations stay in [0, 1].
            normalize_spread: Divide each node's net input by the total ``|strength|`` of the
                links it came through, making it a weighted mean of neighbour activations
                rather than a sum, so densely linked clusters don't saturate.
        """
        self.spread_rate = spread_rate
        self.normalize_spread = normalize_spread

        self.nodes = set()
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
        self.decay()
        for node in nodes:
            self.add_node(node)
        self.run_structure_building_codelets()
        self.run_activation_pass()
        self.logger.info(f"CSM now contains {len(self.nodes)} nodes")

    def run_activation_pass(self):
        """Spread activation along links, synchronously and bounded to [0, 1].

        Net input to each node is summed from a snapshot of current activations before any
        node is updated, so a node raised early in the pass does not spread its raised value
        later in the same pass. Each update is then a shunting step: excitation closes a
        fraction of the gap to 1 and inhibition a fraction of the gap to 0.
        """
        self.logger.debug("Running activation pass")
        inputs = {}  # id(node) -> [node, net input, sum of |strength|]
        for src in self.nodes:
            if not hasattr(src, 'activation'):
                self.logger.warning(f"Node {src} does not have an activation attribute")
                continue
            for dst, strength in src.linked_nodes():
                entry = inputs.setdefault(id(dst), [dst, 0.0, 0.0])
                entry[1] += src.activation * strength
                entry[2] += abs(strength)

        for node, net, total_strength in inputs.values():
            if self.normalize_spread and total_strength > 0:
                net /= total_strength
            a = min(max(node.activation, 0.0), 1.0)
            if net >= 0:
                new = 1.0 - (1.0 - a) * math.exp(-self.spread_rate * net)
            else:
                new = a * math.exp(self.spread_rate * net)
            self.logger.debug(f"Spread to {node}: {node.activation:.3f} -> {new:.3f} (net {net:.3f})")
            node.activation = new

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