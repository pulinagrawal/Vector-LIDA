'''
I want to create a LIDA based agent that can learn from the environment and can be used to solve problems.
The agent gets information from the environment using its Sensory Memory and 
then processes it using its Perceptual Associative Memory. 
Its interface with the environment is text based.
The Sensory Memory is made using a Large Language Model (LLM).
Perceptual Associative Memory (PAM) is made using a Vector Store. 

Sensory Memory
The Sensory Memory/LLM converts the input text into vectors.
These vectors are packaged into a data structure called Node.
A Node is a vector with text and activation.

PAM
The Vector Store is a collection of nodes, each representing a text.
If a new text is encountered, it is added to the Vector Store/PAM as a new node, 
only if the dissimilarity of the new text with any existing text in the Vector Store is higher than a threshold.
Otherwise, the existing stored node for all the similar vectors receives a boost to its activation weighted by 
their similarity.

Current Situational Model (CSM)
CSM is a short term memory that stores the most recent text encountered.
It has the capability to cue PAM to retrieve the most similar nodes from the Vector Store 
based on a vector cue.
What initiates the cue?

Attention Codelet
The Attention Codelet is the mechanism that initiates the cue.##
The attention codelets look for nodes in the CSM that are similar to the vector they are looking for. 
The node that is most similar is selected and any other nodes related/connected to this node are also selected.
They are then sent to the Global Workspace as a coalition.
Attention codeletes are learnt using reinforcement learning. When something positvitely reinforces the agent,
an attention codelet can be created that looks for the vector that was positively reinforced.

Global Workspace 
The Global Workspace is the module responsible for consciousness that states that consciousness is a result of
the competition between the different coalitions in the CSM. The most highly activated coalition wins and is
broadcasted to the rest of the system.

Procedural Memory
The Procedure Memory is the module responsible for action selection.
It contains the schemas that represent what should be done when.
Schema consists of a context, an action and a result.
The conscious broadcast triggers a schema that is most similar to the contents of the conscious broadcast.
That action is then executed.
'''
from types import SimpleNamespace

import sys
from pathlib import Path
from warnings import deprecated
sys.path.append(str(Path(__file__).resolve().parent.parent))

from abc import ABC, abstractmethod
from typing import Any, dict
from lidapy.utils import get_logger
from tqdm import tqdm
import logging
logging.getLogger(__name__).setLevel(logging.INFO)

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


def run_reactive_lida(environment, lida_agent, steps=100):
    """
    Run a reactive LIDA loop: stimuli -> sensory system -> sensory-motor system.

    Args:
        environment (Environment): The environment to interact with.
        lida_agent (dict): Components of the agent (sensory_system, sensory_motor_system).
        steps (int): Number of cycles to run.
    """
    if not isinstance(environment, Environment):
        raise ValueError("environment must be an instance of Environment class")

    lida_agent = SimpleNamespace(**lida_agent)
    motor_commands = None

    for _ in range(steps):
        current_stimuli = environment.execute(motor_commands=motor_commands)

        associated_nodes = lida_agent.sensory_system.process(current_stimuli)
        motor_commands = lida_agent.sensory_motor_system.run(dorsal_update=associated_nodes)

        motor_commands = lida_agent.sensory_motor_system.get_motor_commands()


def run_alarm_lida(environment, lida_agent, steps=100):
    """
    Run an alarm-style LIDA loop where an attention codelet forms a coalition
    that is handled by the procedural system.

    Args:
        environment (Environment): The environment to interact with.
        lida_agent (dict): Components of the agent (sensory_system, procedural_system, sensory_motor_system).
        steps (int): Number of cycles to run.
    """
    if not isinstance(environment, Environment):
        raise ValueError("environment must be an instance of Environment class")

    from lidapy.global_workspace import Coalition
    from lidapy.acs import AttentionCodelet

    lida_agent = SimpleNamespace(**lida_agent)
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
        motor_commands = lida_agent.sensory_motor_system.get_motor_commands()

def execute_cognitive_cycle(current_motor_commands, environment, lida_agent):
    """
    Run one full cognitive cycle: sense, update CSM, compete in the Global Workspace,
    select a behavior, and produce the next motor commands.

    Args:
        current_motor_commands: Motor commands from the previous cycle (or None).
        environment (Environment): The environment to interact with.
        lida_agent (SimpleNamespace-like): Agent components (sensory_system, csm, gw,
            procedural_system, sensory_motor_system).

    Returns:
        The motor commands to apply in the next cycle.
    """
    current_stimuli = environment.execute(motor_commands=current_motor_commands)
    associated_nodes = lida_agent.sensory_system.process(current_stimuli)

    lida_agent.csm.run(associated_nodes)
    winning_coalition = lida_agent.gw.run(lida_agent.csm)
    
    selected_behavior = lida_agent.procedural_system.run(winning_coalition)
    current_motor_commands = lida_agent.sensory_motor_system.run(selected_behavior=selected_behavior, 
                                                                    dorsal_update=associated_nodes,
                                                                    winning_coalition=winning_coalition)
    return lida_agent.sensory_motor_system.get_motor_commands()

def minimally_conscious_agent(environment, lida_agent, steps=100):
    """
    Run the minimally conscious agent for a number of cognitive cycles.

    Args:
        environment (Environment): The environment to interact with.
        lida_agent: Agent components passed to execute_cognitive_cycle.
        steps (int): Number of cycles to run.
    """
    current_motor_commands = None
    for _ in tqdm(range(steps)):
        current_motor_commands = execute_cognitive_cycle(
            current_motor_commands, environment, lida_agent)

def run_lida(environment, lida_agent, steps=100):
    """
    Run the full LIDA loop: sensing, CSM, Global Workspace, procedural selection,
    and sensory-motor action, then deliver a final environment step.

    Args:
        environment (Environment): The environment to interact with.
        lida_agent: Agent components (sensory_system, csm, gw, procedural_system,
            sensory_motor_system).
        steps (int): Number of cycles to run.
    """
    if not isinstance(environment, Environment):
        raise ValueError("environment must be an instance of Environment class")

    motor_commands = None

    for _ in range(steps):
        current_stimuli = environment.execute(motor_commands=motor_commands)
        associated_nodes = lida_agent.sensory_system.process(current_stimuli)

        lida_agent.csm.run(associated_nodes)
        winning_coalition = lida_agent.gw.run(lida_agent.csm)

        selected_behavior = lida_agent.procedural_system.run(winning_coalition)
        motor_commands = lida_agent.sensory_motor_system.run(
            selected_behavior=selected_behavior, dorsal_update=associated_nodes
        )
        motor_commands = lida_agent.sensory_motor_system.get_motor_commands()

    current_stimuli = environment.execute(motor_commands=motor_commands)