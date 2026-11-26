from httpx import get
from lidapy.codelet import Codelet
from lidapy.global_workspace import Coalition
from lidapy.utils import get_logger

logger = get_logger(__name__)

def get_most_active_node(csm):
  ''' Get highly active nodes from the CSM based on a threshold. '''
  nodes = csm.get_all_nodes()
  sorted_nodes = sorted(nodes, key=lambda node: node.activation, reverse=True)[:1]
  if sorted_nodes:
    logger.debug(f"Found most active node with activation {sorted_nodes[0].activation}")
  return sorted_nodes, None

def get_most_recent_nodes(csm):
  ''' Get highly active nodes from the CSM based on a threshold. '''
  nodes = csm.get_all_nodes()
  recent_nodes = list(filter(lambda node: node.activation>.99999, nodes))
  if recent_nodes:
    logger.debug(f"Found most recent nodes {recent_nodes}")
  return recent_nodes, None

DEFAULT_ATTENTION_CODELET = get_most_recent_nodes

class AttentionCodelet(Codelet):
    """Form coalitions, sitting out for refractory_cycles after a win."""

    def __init__(self, focus_function=DEFAULT_ATTENTION_CODELET, refractory_cycles: int = 2,
                 activation: float = 1.0, name: str | None = None):
      self.logger = get_logger(self.__class__.__name__) 

      super().__init__(name=name)
      if not callable(focus_function):
        raise ValueError("focus_function must be a function")
      self.focus_function = focus_function
      self.activation = activation
      self.refractory_cycles = refractory_cycles
      self.refractory = 0

      self.logger.debug(f"Initialized with focus_function={focus_function.__name__}")
    
    def __repr__(self) -> str:
      return f"AttentionCodelet(focus_function={self.focus_function.__name__})"

    def run(self, csm) -> Coalition | None:
      self.logger.debug(f"Running attention codelet with focus_function={self.focus_function.__name__}")
      if self.refractory > 0:
        self.refractory -= 1
        return None
      return self.form_coalition(csm)

    def won(self):
      """Start the refractory period after a broadcast."""
      self.refractory = self.refractory_cycles

    def reset(self):
      """End the refractory period."""
      self.refractory = 0

    def form_coalition(self, csm) -> Coalition | None:
      coalition = Coalition(nodes=[], attention_codelet=self)
      focus_nodes, activation = self.focus_function(csm)
      if not focus_nodes:
        self.logger.debug("No focus nodes found")
        return None
      coalition.form_coalition(focus_nodes)

      self.logger.info(f"Formed coalition with {len(focus_nodes)} nodes and activation {coalition.activation:.3f}")
      self.logger.debug(f"Focus nodes: {focus_nodes}")
      self.logger.debug(f"Coalition: {coalition} with activation {coalition.activation:.3f}")
      return coalition