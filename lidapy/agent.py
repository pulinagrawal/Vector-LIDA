"""
Environment base class and the loops that run a LIDA agent in it.

Each loop repeats a cognitive cycle: the environment applies the previous
cycle's motor commands and returns new stimuli, which flow through the agent's
modules to produce the next motor commands. The variants differ in which
modules sit between sensing and action:

- run_reactive_lida: Sensory System -> Sensory-Motor System
- run_alarm_lida:    Sensory System -> Procedural System -> Sensory-Motor System
- run_lida / minimally_conscious_agent: Sensory System -> CSM -> Global
  Workspace -> Procedural System -> Sensory-Motor System (or, for an internal
  action, the CSM)

cognitive_cycle runs one such cycle on stimuli that were already sensed, for
agents that drive their own loop (e.g. to act at episode boundaries).
"""
from abc import ABC, abstractmethod
from types import SimpleNamespace
from typing import Any

from tqdm import tqdm

from lidapy.internal_actions import is_internal
from lidapy.utils import get_logger

class Environment(ABC):
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)

    def execute(self, motor_commands):
        """
        Run one environment step.

        Args:
            motor_commands: Commands produced by the agent to apply to the
                environment. May be None or empty when the agent has none.

        Returns:
            dict[str, Any]: The sensory stimuli received from the environment
            after the commands (if any) have been applied.
        """
        if not motor_commands:
            self.logger.warning("No motor commands provided to execute.")

        if motor_commands and len(motor_commands)>0:
                self.run_commands(motor_commands)

        current_stimuli = self.current_sensory_stimuli()
        return current_stimuli

    def step(self, motor_commands):
        """
        Alias for execute(); runs one environment step."""
        return self.execute(motor_commands)

    @abstractmethod
    def run_commands(self, motor_commands):
        pass

    @abstractmethod
    def current_sensory_stimuli(self) -> dict[str, Any]:
        ''' 
        Receives/sets-up the current sensory stimuli from the 
        actual environment. '''
        pass


def _as_agent(lida_agent):
    """Accept the agent's components as a dict or as an object with attributes."""
    return SimpleNamespace(**lida_agent) if isinstance(lida_agent, dict) else lida_agent


def run_reactive_lida(environment, lida_agent, steps=100):
    """
    Run a reactive LIDA loop: stimuli -> sensory system -> sensory-motor system.

    Args:
        environment (Environment): The environment to interact with.
        lida_agent (dict or object): Components of the agent (sensory_system, sensory_motor_system).
        steps (int): Number of cycles to run.
    """
    if not isinstance(environment, Environment):
        raise ValueError("environment must be an instance of Environment class")

    lida_agent = _as_agent(lida_agent)
    motor_commands = None

    for _ in range(steps):
        current_stimuli = environment.execute(motor_commands=motor_commands)

        associated_nodes = lida_agent.sensory_system.process(current_stimuli)
        motor_commands = lida_agent.sensory_motor_system.run(
            dorsal_update=lida_agent.sensory_system.dorsal_update)


def run_alarm_lida(environment, lida_agent, steps=100):
    """
    Run an alarm-style LIDA loop where an attention codelet forms a coalition
    that is handled by the procedural system.

    Args:
        environment (Environment): The environment to interact with.
        lida_agent (dict or object): Components of the agent (sensory_system, procedural_system, sensory_motor_system).
        steps (int): Number of cycles to run.
    """
    if not isinstance(environment, Environment):
        raise ValueError("environment must be an instance of Environment class")

    from lidapy.global_workspace import Coalition
    from lidapy.acs import AttentionCodelet

    lida_agent = _as_agent(lida_agent)
    motor_commands = None

    for _ in range(steps):
        current_stimuli = environment.execute(motor_commands=motor_commands)

        associated_nodes = lida_agent.sensory_system.process(current_stimuli)

        selected_behavior = lida_agent.procedural_system.run(
            Coalition(associated_nodes, AttentionCodelet())
        )

        motor_commands = lida_agent.sensory_motor_system.run(
            selected_behavior=selected_behavior,
            dorsal_update=lida_agent.sensory_system.dorsal_update
        )

def cognitive_cycle(stimuli, lida_agent):
    """
    Run one full cognitive cycle on stimuli that have already been sensed.

    The stimuli go through the sensory system (ventral nodes to the CSM, dorsal
    nodes kept as its ``dorsal_update``); the Global Workspace broadcasts the
    winning coalition to its receivers, among them the procedural system, which
    selects a behavior. The behavior's current action then runs: an internal
    action operates on the CSM; a motor plan runs in the sensory-motor system.

    The procedural system must be one of the Global Workspace's broadcast
    receivers. The action that ran is recorded as ``lida_agent.executed_action``
    (``None`` if no action ran), for observers such as traces.

    Args:
        stimuli: The sensory stimuli for this cycle.
        lida_agent (dict or object): Agent components (sensory_system, csm, gw,
            procedural_system, sensory_motor_system).

    Returns:
        The motor commands for the environment, or None if nothing won the
        competition, no action was selected, or the action was internal.
    """
    lida_agent = _as_agent(lida_agent)
    if lida_agent.procedural_system not in lida_agent.gw.broadcast_receivers:
        raise ValueError("The procedural system must be a broadcast receiver of the Global Workspace")

    ventral_nodes = lida_agent.sensory_system.process(stimuli)
    lida_agent.csm.run(ventral_nodes)
    winning_coalition = lida_agent.gw.run(lida_agent.csm)
    action = selected_behavior = None
    if winning_coalition is not None:
        # The procedural system selected this behavior when it received the broadcast.
        selected_behavior = lida_agent.procedural_system.selected_behavior
        if selected_behavior is not None:
            action = selected_behavior.find_action(winning_coalition)
    lida_agent.executed_action = action
    if action is None:
        return None
    if is_internal(action):
        action.execute(lida_agent.csm, winning_coalition.get_nodes())
        return None
    return lida_agent.sensory_motor_system.run(selected_behavior=selected_behavior,
                                              dorsal_update=lida_agent.sensory_system.dorsal_update,
                                              winning_coalition=winning_coalition)


def execute_cognitive_cycle(current_motor_commands, environment, lida_agent):
    """
    Apply the previous cycle's motor commands, sense, and run one cognitive cycle.

    Args:
        current_motor_commands: Motor commands from the previous cycle (or None).
        environment (Environment): The environment to interact with.
        lida_agent (dict or object): Agent components, as for :func:`cognitive_cycle`.

    Returns:
        The motor commands to apply in the next cycle.
    """
    current_stimuli = environment.execute(motor_commands=current_motor_commands)
    return cognitive_cycle(current_stimuli, lida_agent)

def minimally_conscious_agent(environment, lida_agent, steps=100):
    """
    Run the minimally conscious agent for a number of cognitive cycles.

    Args:
        environment (Environment): The environment to interact with.
        lida_agent (dict or object): Agent components passed to execute_cognitive_cycle.
        steps (int): Number of cycles to run.

    Returns:
        The motor commands produced by the last cycle (not yet applied).
    """
    lida_agent = _as_agent(lida_agent)
    current_motor_commands = None
    for _ in tqdm(range(steps)):
        current_motor_commands = execute_cognitive_cycle(
            current_motor_commands, environment, lida_agent)
    return current_motor_commands

def run_lida(environment, lida_agent, steps=100):
    """
    Run the full LIDA loop: sensing, CSM, Global Workspace, procedural selection,
    and sensory-motor action, then deliver a final environment step.

    Args:
        environment (Environment): The environment to interact with.
        lida_agent (dict or object): Agent components (sensory_system, csm, gw, procedural_system,
            sensory_motor_system).
        steps (int): Number of cycles to run.
    """
    if not isinstance(environment, Environment):
        raise ValueError("environment must be an instance of Environment class")

    motor_commands = minimally_conscious_agent(environment, lida_agent, steps)

    # Apply the commands produced by the last cycle.
    environment.execute(motor_commands=motor_commands)