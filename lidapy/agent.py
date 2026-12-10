"""
Environment base class and the loops that run a LIDA agent in it.

Each loop repeats a cognitive cycle: the environment applies the previous
cycle's motor commands and returns new stimuli, which flow through the agent's
modules to produce the next motor commands. The variants differ in which
modules sit between sensing and action:

- run_reactive_lida: Sensory System -> Sensory-Motor System
- run_alarm_lida:    Sensory System -> Procedural System -> Sensory-Motor System
- run_lida / minimally_conscious_agent: Sensory System -> CSM -> Global
  Workspace -> Procedural System -> Sensory-Motor System
"""
from abc import ABC, abstractmethod
from types import SimpleNamespace
from typing import Any

from tqdm import tqdm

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
        motor_commands = lida_agent.sensory_motor_system.run(dorsal_update=associated_nodes)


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
            selected_behavior=selected_behavior, dorsal_update=associated_nodes
        )

def execute_cognitive_cycle(current_motor_commands, environment, lida_agent):
    """
    Run one full cognitive cycle: sense, update CSM, compete in the Global Workspace,
    select a behavior, and produce the next motor commands.

    Args:
        current_motor_commands: Motor commands from the previous cycle (or None).
        environment (Environment): The environment to interact with.
        lida_agent (dict or object): Agent components (sensory_system, csm, gw,
            procedural_system, sensory_motor_system).

    Returns:
        The motor commands to apply in the next cycle.
    """
    lida_agent = _as_agent(lida_agent)
    current_stimuli = environment.execute(motor_commands=current_motor_commands)
    associated_nodes = lida_agent.sensory_system.process(current_stimuli)

    lida_agent.csm.run(associated_nodes)
    winning_coalition = lida_agent.gw.run(lida_agent.csm)
    
    selected_behavior = lida_agent.procedural_system.run(winning_coalition)
    current_motor_commands = lida_agent.sensory_motor_system.run(selected_behavior=selected_behavior,
                                               dorsal_update=associated_nodes,
                                               winning_coalition=winning_coalition)
    return current_motor_commands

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