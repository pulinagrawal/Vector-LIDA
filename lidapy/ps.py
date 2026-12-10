from multiprocessing import context
import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parents[1]))

from typing import List, Union
from itertools import product
from lidapy.utils import Node, Decayable, get_logger
from lidapy.internal_actions import InternalAction
from lidapy.actuators import MotorPlan
from lidapy.global_workspace import Coalition

logger = get_logger(__name__)

class Scheme:
    def __init__(self, 
                 context: List[Node]=None, 
                 action_stream: List[Union["Scheme", "SchemeUnit"]]=None,  # allow either
                 result: List[Node]=None):  # type: ignore
        self.logger = get_logger(self.__class__.__name__)
        
        if action_stream is None:
            raise ValueError("action_stream must be provided")
        
        # If action_stream contains a single element,
        # update context/result based on its type if not provided.
        if len(action_stream) == 1:
            single = action_stream[0]
            if context is None:
                context = single.context
                self.logger.debug(f"Using context from single action: {context}")
            if result is None:
                result = single.result
                self.logger.debug(f"Using result from single action: {result}")
        
        if context is None: 
            context = []
        if result is None: 
            result = []
            
        self.activation = 1.0
        self.base_activation = 1.0
        self.context = context   # List[Node]
        self.action_stream = action_stream  # List[Union[Scheme, MotorPlan]]
        self.result = result     # List[Node]
        self.logger.debug(f"Created scheme with {len(self.context)} context nodes, {len(self.action_stream)} actions, {len(self.result)} result nodes")

    def __repr__(self) -> str:
        return f"Scheme(context={self.context}, action_stream={self.action_stream}, result={self.result})"
    
    def find_best_action(self, coalition: Coalition, best_score=0) -> Union[MotorPlan|InternalAction, float]:
        self.logger.debug(f"Finding best action for coalition {coalition}")
        # Find the first action in the action_stream that matches the coalition
        best_action = None
        for action in self.action_stream:
            if isinstance(scheme_unit:=action, SchemeUnit):
                if (curr_score:= scheme_unit.get_context_match_score(coalition)) > best_score:
                    self.logger.debug(f"Found better action {scheme_unit.action} with score {curr_score:.3f}")
                    return scheme_unit.action, curr_score
                else:
                    continue
            elif isinstance(scheme:=action, Scheme):
                best_action, best_score = scheme.find_matching_action(coalition, best_score)
        self.logger.debug(f"Returning best action {best_action} with score {best_score:.3f}")
        return best_action, best_score
        
    #: Added to a node's similarity when the matched node has the context node's type.
    type_match = 0.01

    def node_match(self, context_node, node) -> float:
        """Similarity of ``node`` to ``context_node``, plus ``type_match`` if they share a type.

        An empty context node (e.g. ``FixationNode()``) has similarity 0 to anything,
        so it scores ``type_match`` against a node of its type.
        """
        bonus = self.type_match if type(node) is type(context_node) else 0.0
        return context_node.similarity(node) + bonus

    def get_context_match_score(self, coalition) -> float:
        """How well this scheme's context and the conscious broadcast fit each other.

        The mean of two scores:

        * **context fit**: for each context node, its best match in the broadcast, averaged
          over the context (is everything the scheme expects present?);
        * **broadcast coverage**: for each broadcast node, its best match in the context,
          averaged over the broadcast (does the scheme account for what is conscious?).

        Context fit alone ties every scheme whose context is a subset of the broadcast: for
        a broadcast {question, fixation, hypothesis}, a {question, fixation} scheme fits as
        fully as a {question, fixation, hypothesis} one. Coverage breaks that tie in favour
        of the scheme that accounts for the whole broadcast.
        """
        if len(self.context) == 0:
            self.logger.debug("No context, returning default score 0.5")
            return 0.5
        nodes = list(coalition.get_nodes())
        if not nodes:
            return 0.0
        context_fit = sum(max(self.node_match(c, n) for n in nodes) for c in self.context) / len(self.context)
        broadcast_coverage = sum(max(self.node_match(c, n) for c in self.context) for n in nodes) / len(nodes)
        match_score = (context_fit + broadcast_coverage) / 2
        self.logger.debug(f"Context match score: {match_score:.3f} (fit {context_fit:.3f}, coverage {broadcast_coverage:.3f})")
        return match_score
    
    def get_match_score(self, coalition) -> float:
        return self.get_context_match_score(coalition)

    def copy(self, context: List[Node]=None, 
             action_stream: List[Union["Scheme", "SchemeUnit"]]=None, 
             result: List[Node]=None) -> "Scheme":
        if context is None:
            context = self.context
        if action_stream is None:
            action_stream = [item if isinstance(item, SchemeUnit) else item.copy() for item in self.action_stream]
        if result is None:
            result = self.result
        return self.__class__(context=context, action_stream=action_stream, result=result)

    @classmethod
    def from_motor_plan(cls, motor_plan: MotorPlan, 
                        context: List[Node]=None, 
                        result: List[Node]=None):
        # Wrap motor_plan directly in the action_stream list.
        return cls(context=context, action_stream=[motor_plan], result=result)

class SchemeUnit(Scheme):
    def __init__(self, context: List[Node]=None, action: MotorPlan|InternalAction=None, result: List[Node]=None):  # type: ignore
        Scheme.__init__(self, context=context, action_stream=[], result=result)
        self.logger = get_logger(self.__class__.__name__)

        self.action = action    # a MotorPlan
        self.action_stream = [self]  # a list of MotorPlans
    
    def __repr__(self) -> str:
        return f"SchemeUnit(context={self.context}, action={self.action}, result={self.result})"

class ProceduralMemory:
    def __init__(self, actions: List[MotorPlan|InternalAction]=None, schemes :List[Scheme]=None, learning=True, decaying=True): # type: ignore
        # learning: whether run() learns new schemes from each broadcast.
        # decaying: whether schemes decay each cycle. Unreinforced schemes, innate ones
        # included, decay below threshold and are removed; set False to keep memory fixed.
        self.learning = learning
        self.decaying = decaying
        self.schemes = []
        # decay_rate is the saturation rate (alpha) of Decayable's decay; these values give the
        # per-cycle factors 0.9 (activation) and 0.991 (base activation) at activation 1.
        self.decayables = [Decayable(self.schemes, decay_rate=0.073, decay_attribute='activation'),
                           Decayable(self.schemes, decay_rate=0.006, decay_attribute='base_activation', threshold=0.1)
                          ]
        self.logger = get_logger(self.__class__.__name__)
        
        if actions is None and schemes is None:
            raise ValueError("At least one of the actions or schemes must be provided.")
        if schemes is not None:
            self.schemes += schemes
            self.logger.debug(f"Added {len(schemes)} schemes from schemes parameter")

        if actions is not None:
            new_schemes = [SchemeUnit(action=action) for action in actions]
            self.schemes += new_schemes
            self.logger.debug(f"Created and added {len(new_schemes)} schemes from actions")
        
    def add_scheme(self, scheme):
        self.schemes.append(scheme)
        self.logger.debug(f"Added new scheme: {scheme}")
    
    def receive_broadcast(self, coalition):
        self.logger.debug(f"Received broadcast coalition: {coalition}")

    def learn_schemes(self, best_matching_scheme, winning_coalition):
        best_matching_scheme.base_activation *= 1.01
        self.logger.debug(f"Learning new scheme from {best_matching_scheme} and coalition {winning_coalition}")
        new_context = {node.content: node.copy() for node in best_matching_scheme.context}
        for node in winning_coalition.get_nodes():
            if node.content in new_context:
                existing = new_context[node.content]
                if hasattr(existing, "combine_features"):
                    existing.combine_features(node)
                else:
                    existing.activation = max(existing.activation, node.activation)
            else:
                new_context[node.content] = node.copy()
        new_scheme = Scheme(context=list(new_context.values()), 
                            action_stream=best_matching_scheme.action_stream.copy(),
                            result=best_matching_scheme.result)
        best_matching_scheme.base_activation = max(best_matching_scheme.base_activation*1.01, 1.0)
        new_scheme.base_activation = max(best_matching_scheme.base_activation*1.01, 1.0)
        self.schemes.append(new_scheme)

    def find_best_matching_scheme(self, coalition :Node) -> Scheme:
        scheme_set = []
        for scheme in self.schemes:
            score = scheme.get_context_match_score(coalition)
            scheme_set.append((scheme, score))

        # best_scheme = max(self.schemes, key=lambda scheme: scheme.get_context_match_score(coalition))
        best_scheme = max(scheme_set, key=lambda x: x[1])[0]
        self.logger.info(f"Found best matching scheme {best_scheme} with score {best_scheme.get_context_match_score(coalition):.3f}")
        return best_scheme # type: ignore

    def decay(self):
        if not self.decaying:
            return
        for decayable in self.decayables:
            decayable.decay()
        self.logger.debug("Decayed all schemes")

    def run(self, winning_coalition):
        self.decay()
        self.logger.debug(f"Running with winning coalition: {winning_coalition}")
        self.receive_broadcast(winning_coalition)
        best_scheme = self.find_best_matching_scheme(winning_coalition)
        if self.learning:
            self.learn_schemes(best_scheme, winning_coalition)
        return best_scheme

class Behavior:
    '''A scheme instantiated for a winning coalition.

    The behavior tracks where it is in the scheme's behavior stream: the stream's
    actions are flattened in order (nested schemes expanded), ``position`` is
    the current one, and :meth:`advance` moves to the next.
    '''
    def __init__(self, scheme: Scheme, winning_coalition: Node):
        self.scheme = Scheme(context=winning_coalition.get_nodes(), action_stream=scheme.action_stream) # type: ignore
        # Initial activation based on match score; similarity can be negative, activation cannot.
        self.activation = max(0.0, scheme.get_match_score(winning_coalition))
        self.stream = list(self._flatten(scheme.action_stream))
        self.position = 0

    def __repr__(self) -> str:
        return f"Behavior(scheme={self.scheme}, activation={self.activation:.3f}, position={self.position}/{len(self.stream)})"

    @staticmethod
    def _flatten(action_stream):
        for item in action_stream:
            if isinstance(item, SchemeUnit):
                yield item.action
            elif isinstance(item, Scheme):
                yield from Behavior._flatten(item.action_stream)
            else:  # a bare action, e.g. from Scheme.from_motor_plan
                yield item

    def find_action(self, winning_coalition=None):
        '''The action at the current position of the stream (``None`` once the stream is finished).'''
        return self.stream[self.position] if self.position < len(self.stream) else None

    def advance(self) -> bool:
        '''Move to the next action of the stream. Returns ``False`` if the stream is finished.'''
        self.position += 1
        return not self.is_finished()

    def is_finished(self) -> bool:
        return self.position >= len(self.stream)

    def restart(self):
        self.position = 0
    

class ActionSelection(Decayable):
    def __init__(self) -> None:
        self.behaviors = []
        Decayable.__init__(self, self.behaviors)
        self.logger = get_logger(self.__class__.__name__)
        self.active_behavior = None

    def evaluate_behavior(self, behavior: Behavior):
        activation = behavior.activation
        self.logger.debug(f"Evaluating behavior {behavior} with activation {activation:.3f}")
        return activation

    def select_behavior(self):
        selected = max(self.behaviors, key=lambda b: self.evaluate_behavior(b))
        self.logger.info(f"Selected behavior {selected} with activation {selected.activation:.3f}")
        return selected    
        
    def run(self, instantiated_behavior):
        self.logger.debug("Running action selection")
        self.decay()  # Apply decay to all behaviors
        if instantiated_behavior is not None:
            self.behaviors.append(instantiated_behavior)
            self.logger.debug(f"Added new behavior {instantiated_behavior}")
        # A behavior whose stream is not finished keeps running: it moves to its next action.
        if self.active_behavior is not None and self.active_behavior.advance():
            self.logger.info(f"Continuing behavior stream {self.active_behavior}")
            return self.active_behavior
        selected_behavior = self.select_behavior()
        selected_behavior.restart()
        self.active_behavior = selected_behavior
        return selected_behavior


class ProceduralSystem:
    # LIDA procedural learning: selectionist learning reinforces a scheme's
    # base-level activation when its expected result matches the conscious
    # broadcast; otherwise instructionist learning creates a new scheme from
    # the executed context/action with the broadcast as its expected result.
    # See Kugele & Franklin, "Learning In LIDA" (2021), Section 5.5.
    def __init__(self, procedural_memory, action_selection=None, learning=True, match_threshold=0.5):
        self.pm = procedural_memory
        self.acs = action_selection if action_selection is not None else ActionSelection()
        self.selected_behavior = None
        self.logger = get_logger(self.__class__.__name__)
        self.learning = learning  # selectionist and instructionist learning from each broadcast
        self.match_threshold = match_threshold

    def run(self, winning_coalition):
        if winning_coalition is None:
            self.logger.debug("No broadcast; skipping procedural selection")
            self.selected_behavior = None
            return None
        # The new broadcast is the "result" of the previously executed
        # behavior, so learning must happen before that behavior is replaced.
        if self.learning:
            self.learn(winning_coalition)
        self.logger.debug(f"Processing coalition {winning_coalition}")
        best_scheme = self.pm.run(winning_coalition)
        self.logger.debug(f"Selected scheme {best_scheme}")
        self.selected_behavior = self.acs.run(Behavior(scheme=best_scheme, winning_coalition=winning_coalition))
        self.logger.info(f"Selected behavior {self.selected_behavior}")
        return self.selected_behavior

    def receive_broadcast(self, winning_coalition):
        """Global Workspace broadcast receiver: select a behavior for the broadcast.

        Register the procedural system in ``GlobalWorkspace(broadcast_receivers=[...])``
        and read the result from :attr:`selected_behavior` (see :meth:`run`).
        """
        self.selected_behavior = self.run(winning_coalition)

    def learn(self, winning_coalition):
        active_behavior = self.acs.active_behavior
        if active_behavior is None:
            return
        scheme = active_behavior.scheme
        broadcast_nodes = winning_coalition.get_nodes()

        match_score = 0.0
        if scheme.result and broadcast_nodes:
            match_score = max(
                node.similarity(other) for node in scheme.result for other in broadcast_nodes
            )

        if match_score >= self.match_threshold:
            # Selectionist learning: the expected result occurred, so the
            # scheme is a reliable predictor -- reinforce it. The saturating
            # update mirrors the sigmoid reinforcement/decay curve used in
            # LIDA, where reinforcement is rapid at first and slows as
            # base-level activation approaches 1.0.
            old_activation = scheme.base_activation
            scheme.base_activation = min(1.0, old_activation + (1.0 - old_activation) * 0.1)
            self.logger.debug(
                f"Selectionist learning: reinforced scheme {scheme} "
                f"({old_activation:.3f} -> {scheme.base_activation:.3f}) with match {match_score:.3f}"
            )
        else:
            # Instructionist learning: no matching expectation, so record a
            # new scheme from the executed context/action with the broadcast
            # content as its (newly observed) expected result.
            new_scheme = Scheme(
                context=scheme.context,
                action_stream=scheme.action_stream,
                result=broadcast_nodes,
            )
            self.pm.add_scheme(new_scheme)
            self.logger.debug(f"Instructionist learning: created new scheme {new_scheme}")
