import randomname
import logging
import numpy as np
import copy
import math

# Configure logging
logging.basicConfig(
    level=logging.CRITICAL,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

LIDA_COMPONENTS = {
    'all': 'lidapy.lidapy',
    'ss': 'lidapy.lidapy.ss.SensorySystem',
    'lidapy': 'lidapy.lidapy',
    'sensory_memory': 'lidapy.lidapy.ss.SensoryMemory',
    'pam': 'lidapy.lidapy.pam.PerceptualAssociativeMemory',
    'csm': 'lidapy.lidapy.csm.CurrentSituationalModel',
    'global_workspace': 'lidapy.lidapy.global_workspace.GlobalWorkspace',
    'coalition': 'lidapy.lidapy.global_workspace.Coalition',
    'ps': 'lidapy.lidapy.ps.ProceduralSystem',
    'procedural_memory': 'lidapy.lidapy.ps.ProceduralMemory',
    'motor': 'lidapy.lidapy.sms.SensoryMotorSystem',
    'motor_memory': 'lidapy.lidapy.sms.SensoryMotorMemory',
    'attention': 'lidapy.lidapy.acs.AttentionCodelet',
    'sbc': 'lidapy.lidapy.sbcs.StructureBuildingCodelet'
}

def configure_logging(components=None, level=logging.INFO):
    """Configure logging levels for LIDA components.
    
    Args:
        components (dict, optional): Dictionary mapping component names to desired log levels.
                                   If None, sets all components to specified level.
        level (int, optional): Default logging level to use if components is None.
                             Uses standard logging levels (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    
    Example:
        configure_logging()  # Sets all components to INFO
        configure_logging(level=logging.DEBUG)  # Sets all components to DEBUG
        configure_logging({
            'sensory': logging.DEBUG,    # Detailed logs for sensory system
            'motor': logging.WARNING,    # Only warnings for motor system
            'pam': logging.INFO         # Normal logs for PAM
        })
    """
    # Reset handler configurations to ensure we don't have duplicate handlers
    root_logger = logging.getLogger()
    if root_logger.handlers:
        formatter = root_logger.handlers[0].formatter
        for handler in root_logger.handlers:
            handler.setLevel(logging.NOTSET)  # Set to NOTSET to respect logger levels
    
    if components is None:
        # Set all components to the same level
        logging.getLogger('lidapy').setLevel(level)
        return

    # First, resolve component names to logger names
    logger_levels = {}
    for component, comp_level in components.items():
        if component in LIDA_COMPONENTS:
            logger_name = LIDA_COMPONENTS[component]
        else:
            logger_name = component
        logger_levels[logger_name] = comp_level

    lidapy_logger = logging.getLogger(LIDA_COMPONENTS['all'])
    # Now apply all the logger levels
    for logger_name  in lidapy_logger.manager.loggerDict.keys():
        logger.propagate = True
        if logger_name in logger_levels:
            logging.getLogger(logger_name).setLevel(logger_levels[logger_name])
        # Make sure logging propagation is enabled for proper hierarchy


def get_logger(name):
    return logging.getLogger(f"lidapy.{name}")

logger = get_logger(__name__)

random_name = lambda: randomname.get_name()

class Decayable:
    def __init__(self, items, threshold=0.01, decay_rate=0.1, excess_decay_rate=1.5, decay_attribute='activation'):
        self._decayable_items = items
        self.threshold = threshold
        self.decay_rate = decay_rate
        self.beta = excess_decay_rate
        self.logger = get_logger(self.__class__.__name__)
        self.decay = self.decay_activation if decay_attribute == 'activation' else self.decay_base_activation

    def decay_base_activation(self):
        initial_count = len(self._decayable_items)
        # Create a copy that works for both lists and sets
        items_copy = list(self._decayable_items)
        for item in items_copy:
            if hasattr(item, 'base_activation'):
                old_activation = item.base_activation
                # To manage decay of activations over 1 the following formula is used.
                item.base_activation *= math.e**(-(self.beta*(1-math.e**(-self.decay_rate*item.base_activation))))
                if item.base_activation < self.threshold:
                    self._decayable_items.remove(item)
                    self.logger.debug(f"Removed item {item} with activation {item.base_activation:.3f}")
                else:
                    self.logger.debug(f"Decayed item {item} from {old_activation:.3f} to {item.activation:.3f}")
            else:
                raise ValueError(f"Item {item} does not have an activation attribute")
        removed_count = initial_count - len(self._decayable_items)
        if removed_count > 0:
            self.logger.info(f"Removed {removed_count} items below threshold {self.threshold}")

    def decay_activation(self):
        initial_count = len(self._decayable_items)
        # Create a copy that works for both lists and sets
        items_copy = list(self._decayable_items)
        for item in items_copy:
            if hasattr(item, 'activation'):
                old_activation = item.activation
                # To manage decay of activations over 1 the following formula is used.
                item.activation *= math.e**(-(self.beta*(1-math.e**(-self.decay_rate*item.activation))))
                if item.activation < self.threshold and (not hasattr(item, 'base_activation') or item.base_activation < self.threshold):
                    self._decayable_items.remove(item)
                    self.logger.debug(f"Removed item {item} with activation {item.activation:.3f}")
                else:
                    self.logger.debug(f"Decayed item {item} from {old_activation:.3f} to {item.activation:.3f}")
            else:
                raise ValueError(f"Item {item} does not have an activation attribute")
        removed_count = initial_count - len(self._decayable_items)
        if removed_count > 0:
            self.logger.info(f"Removed {removed_count} items below threshold {self.threshold}")

class Link:
    """An undirected link between nodes.

    Two links are equal when they join the same node objects, regardless of order or
    strength, so a pair of nodes is joined by at most one link.
    """
    def __init__(self, nodes, strength=1.0):
        if not isinstance(nodes, list):
            raise ValueError("nodes must be a list of Node instances")
        self.nodes = nodes
        self.strength = strength

    @property
    def key(self):
        # Identity, not value: distinct nodes with equal content are still distinct endpoints.
        return frozenset(id(node) for node in self.nodes)

    def __eq__(self, other):
        return isinstance(other, Link) and self.key == other.key

    def __hash__(self):
        return hash(self.key)

    def __repr__(self) -> str:
        return f"Link(nodes={[str(node) for node in self.nodes]}, strength={self.strength})"

    def __contains__(self, node):
        return any(n is node for n in self.nodes)

class Node:
    def __init__(self, content, activation, tags=None, links=None):
        self.content = content
        self.activation = activation
        self.tags = tags
        self.links = links
        if links is None:
            self.links = []
        if tags is None:
            self.tags = []

    def __repr__(self) -> str:
        return f"Node(content={str(self.content)}, activation={self.activation})"

    def similarity(self, other_node):
        return self.__class__.similarity_function(self, other_node)

    def copy(self):
        return copy.deepcopy(self)

    @staticmethod
    def combine_nodes(nodes, type='node'):
        """
        Combine multiple nodes into a single node.
        
        Args:
            nodes (list): List of Node instances to combine.
            type (str): Type of combination, e.g., 'node', 'coalition'.
        
        Returns:
            Node: A new Node instance combining the features of the input nodes.
        """
        if not nodes:
            return None
        if len(nodes) == 1:
            return nodes[0]
        
        combined_content = " + ".join(str(node.content) for node in nodes)
        combined_activation = sum(node.activation for node in nodes) / len(nodes)
        combined_tags = list(set(tag for node in nodes for tag in node.tags))
        
        combined_node = Node(combined_content, combined_activation, tags=combined_tags)
        # dict.fromkeys dedupes (Links compare by endpoints) while keeping a deterministic order.
        combined_node.links = list(dict.fromkeys(link for node in nodes for link in node.links))
        return combined_node

    def linked_nodes(self):
        """Yield ``(neighbour, link_strength)`` for every node linked to this one.

        Spreading activation reads this rather than updating neighbours in place, so the
        CSM can apply all updates from one snapshot of activations (see
        :meth:`~lidapy.csm.CurrentSituationalModel.run_activation_pass`).
        """
        for link in self.links:
            for node in link.nodes:
                if node is not self:
                    yield node, link.strength

def link_nodes(node1, node2):
    """Link two nodes, at most once: if they are already linked, return the existing link.

    Structure-building codelets re-run over the whole CSM every cycle, so without this
    check a pair would gain a new link per cycle and spreading activation through the
    duplicates would grow without bound.
    """
    link = Link([node1, node2], strength=node1.similarity(node2))
    if link in node1.links:
        return node1.links[node1.links.index(link)]
    node1.links.append(link)
    if link not in node2.links:
        node2.links.append(link)
    logger.debug(f"Linked nodes: {node1} <-> {node2}")
    return link

def unlink_node(node):
    """Remove every link of ``node``, from the node and from the nodes at the other end."""
    for link in node.links:
        for other in link.nodes:
            if other is not node and link in other.links:
                other.links.remove(link)
    node.links = []
    logger.debug(f"Unlinked node: {node}")

class VectorNode(Node):
    def __init__(self, content, activation, features=None, tags=None, links=None):
        super().__init__(content, activation, tags, links)
        self.features = features  # Vector representation of the node's content

    def __repr__(self) -> str:
        return f"VectorNode(content={str(self.content)}, activation={self.activation}, features={self.features})"

    def combine_features(self, other_node):
            features = self.__class__.combine_features_function(self, other_node)
            self.features = features if isinstance(features, list) else features.squeeze(0).tolist()
        
    def copy(self):
        self.features = self.features.tolist() if not isinstance(self.features, list) else self.features
        return copy.deepcopy(self)

    @classmethod
    def similarity_function(cls, one_node, other_node):
        if not isinstance(one_node, cls) or not isinstance(other_node, cls):
            raise TypeError("Both nodes must be instances of VectorNode")
        if one_node.features is None or other_node.features is None:
            return 0.0
        return one_node.features.dot(other_node.features) / (np.linalg.norm(one_node.features) * np.linalg.norm(other_node.features))