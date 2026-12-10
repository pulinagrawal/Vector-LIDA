# lidapy

**lidapy** is a Python implementation of the **LIDA** (Learning Intelligent Decision Agent) cognitive
architecture. It gives you LIDA's modules as plain Python classes (sensory memory, perceptual
associative memory, the Current Situational Model, attention codelets, the Global Workspace,
procedural memory, action selection and the sensory-motor system). You wire them into an agent,
plug in your own feature detectors and motor plans, and run the agent in an environment one
cognitive cycle at a time.

The library is meant for building and studying cognitive agents. You can run it with hand-coded
symbolic nodes or with learned embeddings. See [`gemma_vqa_agent/`](gemma_vqa_agent/README.md) for a
full agent that answers visual questions with active perception.

---

## The cognitive cycle

LIDA models cognition as a repeating **cognitive cycle** with three phases:

1. **Understanding.** Sensors' feature detectors turn raw stimuli into `Node`s. Perceptual
   associative memory (PAM) adds the nodes they recall, and the nodes enter the **Current
   Situational Model** (CSM). In the CSM, structure-building codelets combine them and activation
   spreads along links.
2. **Attention (consciousness).** Attention codelets form **coalitions** of CSM nodes. The coalitions
   compete in the **Global Workspace**, and the most active one is **broadcast** to every registered
   receiver.
3. **Action selection.** The **Procedural System** matches the broadcast against its schemes and
   instantiates a **behavior**, and action selection picks one. The behavior's action is either a
   **motor plan**, which the **Sensory-Motor System** turns into motor commands for the environment,
   or an **internal action**, which changes the CSM directly.

![The LIDA cognitive architecture](docs/images/lida.jpg)

How the diagram maps onto lidapy:

| Diagram | lidapy |
| --- | --- |
| Sensory Memory, ventral and dorsal streams | `SensoryMemory` / `SensorySystem` (`ss.py`), with `Sensor`s holding `ventral` and `dorsal` detectors |
| Perceptual Associative Memory | `PerceptualAssociativeMemory` (`pam.py`), e.g. backed by `ContextualAssociativeMemory` |
| Workspace: Current Situational Model, Structure Building Codelets, Conscious Contents Queue | `CurrentSituationalModel` (`csm.py`, its `ccq`), `StructureBuildingCodelet` (`sbcs.py`) |
| Attention Codelets, Global Workspace | `AttentionCodelet` (`acs.py`), `Coalition` and `GlobalWorkspace` (`global_workspace.py`) |
| Procedural Memory, Action Selection | `ProceduralMemory` / `LearningProceduralMemory`, `ActionSelection`, wrapped by `ProceduralSystem` (`ps.py`) |
| Sensory Motor Memory, Motor Plan Execution | `SensoryMotorMemory`, `MotorPlanExecution`, wrapped by `SensoryMotorSystem` (`sms.py`) |
| Internal & External Environment | Your `Environment` subclass (`agent.py`); internal actions (`internal_actions.py`) act on the CSM |
| Spatial, Transient Episodic and Declarative Memory | Not implemented yet. `episodic.py` is a stub; any object with `store`/`cue` can be attached via `CurrentSituationalModel(memories=[...])` |

One call to [`cognitive_cycle`](lidapy/agent.py) runs the implemented part of this cycle once.

---

## Modules

| Module | Main classes | Role |
| --- | --- | --- |
| [`lidapy/sensors.py`](lidapy/sensors.py) | `Sensor`, `feature_detector` | A named sensor with **ventral** (what) and **dorsal** (where/how) feature detectors |
| [`lidapy/ss.py`](lidapy/ss.py) | `SensoryMemory`, `SensorySystem` | Runs the detectors; ventral nodes go to PAM and the CSM, dorsal nodes to the sensory-motor system |
| [`lidapy/pam.py`](lidapy/pam.py) | `PerceptualAssociativeMemory` | Recalls associated nodes for each percept and learns from the broadcast |
| [`lidapy/associative_memory.py`](lidapy/associative_memory.py) | `ContextualAssociativeMemory` | A generic `(context, stimulus[, last_action]) → content` memory for PAM |
| [`lidapy/memory.py`](lidapy/memory.py) | `Memory` | Abstract base for memories (`find_associated_nodes`, `store`, `learn`) |
| [`lidapy/csm.py`](lidapy/csm.py) | `CurrentSituationalModel` | Working memory: decay, structure building, bounded spreading activation, conscious contents queue |
| [`lidapy/sbcs.py`](lidapy/sbcs.py) | `StructureBuildingCodelet` | `focus_function(csm)` picks nodes and `build_function(nodes)` builds new structures |
| [`lidapy/acs.py`](lidapy/acs.py) | `AttentionCodelet` | `focus_function(csm)` returns node lists, each of which becomes a coalition. Codelets are refractory after winning |
| [`lidapy/global_workspace.py`](lidapy/global_workspace.py) | `Coalition`, `GlobalWorkspace` | Coalition competition and the conscious broadcast |
| [`lidapy/ps.py`](lidapy/ps.py) | `Scheme`, `SchemeUnit`, `ProceduralMemory`, `Behavior`, `ActionSelection`, `ProceduralSystem` | Scheme matching, behavior streams, selectionist and instructionist procedural learning |
| [`lidapy/procedural_learning.py`](lidapy/procedural_learning.py) | `LearningProceduralMemory`, `Reflex` | Reward-driven procedural memory: ε-greedy selection, credit assignment, chunking into streams |
| [`lidapy/internal_actions.py`](lidapy/internal_actions.py) | `InternalAction`, `is_internal` | Actions that operate on the CSM instead of the world |
| [`lidapy/actuators.py`](lidapy/actuators.py) | `MotorPlan` | A policy `policy(dorsal_update, broadcast)`. A function emits one command and a generator emits one per `yield` |
| [`lidapy/sms.py`](lidapy/sms.py) | `SensoryMotorSystem`, `SensoryMotorMemory`, `MotorPlanExecution` | Runs motor plans and returns motor commands |
| [`lidapy/agent.py`](lidapy/agent.py) | `Environment`, `cognitive_cycle`, `run_lida`, … | The environment interface and the agent loops |
| [`lidapy/utils.py`](lidapy/utils.py) | `Node`, `Link`, `link_nodes`, `Decayable`, `configure_logging` | Core data types, decay and logging |
| [`lidapy/util/hopfield.py`](lidapy/util/hopfield.py) | `ModernHopfield` | A modern Hopfield network (attention-style associative retrieval) |

[`lidapy/README.md`](lidapy/README.md) documents each module in detail, with examples.

---

## Installation

lidapy is not packaged yet. Clone the repository and put its root on your `PYTHONPATH`:

```bash
git clone <repo-url> lidapy
cd lidapy
python -m venv .venv && source .venv/bin/activate
pip install numpy tqdm randomname httpx pytest
export PYTHONPATH=$PWD
```

You need **Python 3.10 or later**, because the code uses `X | Y` type unions. Development uses Python 3.13.

---

## Quickstart

This agent lives in a one-dimensional corridor. It senses its position and can step left or right.
It runs the full LIDA cycle: sensing, the CSM, attention, broadcast, procedural selection and motor
execution.

```python
from lidapy.agent import Environment, run_lida
from lidapy.sensors import Sensor
from lidapy.ss import SensoryMemory, SensorySystem
from lidapy.csm import CurrentSituationalModel
from lidapy.acs import AttentionCodelet
from lidapy.global_workspace import GlobalWorkspace
from lidapy.ps import ProceduralMemory, ProceduralSystem
from lidapy.sms import SensoryMotorSystem
from lidapy.actuators import MotorPlan
from lidapy.utils import Node


class Percept(Node):
    """A symbolic node: two percepts are similar iff their contents are equal."""
    def similarity(self, other):
        return float(self.content == getattr(other, "content", None))


class Corridor(Environment):
    def __init__(self):
        super().__init__()
        self.position = 0

    def run_commands(self, motor_commands):        # apply the agent's commands
        self.position += motor_commands["move"]

    def current_sensory_stimuli(self):             # what the agent senses next
        return {"position": self.position}


# 1. Perception: a ventral feature detector turns stimuli into nodes.
def see_position(stimuli):
    return Percept(f"at {stimuli['position']}", activation=1.0)

# 2. Action: motor plans return {actuator_name: value}.
left  = MotorPlan("left",  lambda dorsal_update, broadcast: {"move": -1})
right = MotorPlan("right", lambda dorsal_update, broadcast: {"move": +1})

# 3. Wire the modules together.
sensory_system    = SensorySystem(sensory_memory=SensoryMemory([Sensor("eye", ventral=[see_position])]))
csm               = CurrentSituationalModel()
procedural_system = ProceduralSystem(ProceduralMemory(actions=[left, right]))
sms               = SensoryMotorSystem(actuators=[{"name": "move"}], motor_plans=[left, right])
gw = GlobalWorkspace(attention_codelets=[AttentionCodelet(refractory_cycles=0)],
                     broadcast_receivers=[csm, procedural_system, sms])

agent = dict(sensory_system=sensory_system, csm=csm, gw=gw,
             procedural_system=procedural_system, sensory_motor_system=sms)

# 4. Run 20 cognitive cycles.
env = Corridor()
run_lida(env, agent, steps=20)
print("final position:", env.position)
```

Some points to note:

- **Nodes need a similarity.** Procedural memory matches scheme contexts to the broadcast with
  `node.similarity(other)`. Subclass `Node` and define `similarity`, for example as content equality
  for symbols or cosine similarity for embeddings.
- **The procedural system must be a broadcast receiver.** `cognitive_cycle` checks this. Behavior
  selection happens when the Global Workspace broadcasts, and the selected behavior is then read from
  `procedural_system.selected_behavior`.
- **An agent is a dict or an object.** It must provide `sensory_system`, `csm`, `gw`,
  `procedural_system` and `sensory_motor_system`.

---

## Running an agent

[`lidapy/agent.py`](lidapy/agent.py) provides one environment interface and several loops of
increasing depth:

| Function | Path through the architecture |
| --- | --- |
| `run_reactive_lida(env, agent, steps)` | Sensory System → Sensory-Motor System |
| `run_alarm_lida(env, agent, steps)` | Sensory System → Procedural System → Sensory-Motor System |
| `run_lida(env, agent, steps)` | The full cycle, then applies the last commands to the environment |
| `minimally_conscious_agent(env, agent, steps)` | The full cycle, and returns the last commands without applying them |
| `cognitive_cycle(stimuli, agent)` | **One** full cycle on stimuli you have already sensed. Use it to drive your own loop, for example to reward or reset at episode boundaries |

To define an environment, subclass `Environment` and implement two methods:

- `run_commands(motor_commands)` applies one cycle's commands. A command is a dict that maps actuator
  names to values.
- `current_sensory_stimuli()` returns a `dict[str, Any]`, which is passed to every feature detector.

After each cycle, `agent.executed_action` records the action that ran (or `None`), which you can use
for traces and analysis.

---

## Extending lidapy

Every module is meant to be replaced or extended. These are the main extension points:

| To change… | Provide… |
| --- | --- |
| What the agent perceives | Feature detectors `detector(stimuli)` returning a `Node`, a `list[Node]` or `None`, attached to a `Sensor` as `ventral` or `dorsal` |
| What percepts recall | A `Memory` subclass, or a `ContextualAssociativeMemory`, passed to `PerceptualAssociativeMemory` |
| How working memory builds structure | A `StructureBuildingCodelet(focus_function, build_function)` in `CurrentSituationalModel(sbcs=[...])` |
| What competes for consciousness | An `AttentionCodelet(focus_function, refractory_cycles=..., activation=...)` |
| Who hears the broadcast | Any object with `receive_broadcast(coalition)`, added to `GlobalWorkspace(broadcast_receivers=[...])` |
| What the agent can do | A `MotorPlan(name, policy)` for the world, or an `InternalAction(name, operation)` for the CSM |
| When actions apply | A `SchemeUnit(context=[...], action=...)`, or a multi-step `Scheme(action_stream=[...])` |
| How actions are learned | `ProceduralSystem(learning=True)` (selectionist and instructionist) or `LearningProceduralMemory` (reward) |
| Node representation | A `Node` subclass with its own `similarity`, and optionally `combine_nodes` and `copy` |

Some defaults are worth knowing:

- **Attentional blink.** A codelet whose coalition wins is refractory for `refractory_cycles` (2 by
  default), so other content gets a turn. Pass `refractory_cycles=0` to disable this, and call
  `GlobalWorkspace.reset()` between episodes.
- **Decay.** The CSM, the Global Workspace, procedural memory and action selection all decay their
  items every cycle, and they remove an item once both its `activation` and its `base_activation`
  are below threshold. Give long-lived nodes a high `base_activation`. Pass
  `ProceduralMemory(decaying=False)` to keep a fixed set of schemes.
- **Determinism.** The CSM stores nodes in insertion order (`OrderedNodeSet`), so ties break the same
  way in every run.

---

## Logging

All loggers live under the `lidapy.` namespace and are silent by default (`CRITICAL`):

```python
import logging
from lidapy.utils import configure_logging

configure_logging(level=logging.INFO)            # every component
configure_logging({"csm": logging.DEBUG,         # or per component
                   "global_workspace": logging.INFO})
```

---

## Example: a VQA agent with active perception

[`gemma_vqa_agent/`](gemma_vqa_agent/README.md) is a complete lidapy agent that answers
multiple-choice visual questions. It sees a low-resolution periphery and a high-resolution fovea,
learns where to look and when to zoom, and builds its answer in the CSM with internal actions. The
answer is reported when it wins the competition for consciousness. The example shows most of the
library's features: dorsal and ventral detectors, internal actions, `LearningProceduralMemory`,
attention codelets with refractory periods, and custom node types with embedding similarity.

---

## Tests

```bash
PYTHONPATH=. python -m pytest lidapy/tests
```

The tests cover actuators and motor plans, attention and the Global Workspace, links and spreading
activation, the procedural system, procedural learning, contextual associative memory and the
sensory system.

---

## Repository layout

```text
lidapy/                 the library
├── tests/              unit tests
├── util/               supporting algorithms (modern Hopfield network)
└── README.md           per-module usage guide
gemma_vqa_agent/        example agent: visual question answering with active perception
docs/images/            figures used in this README
```

---

## References

If you use lidapy in your research, please cite the LIDA tutorial paper:

S. Franklin, T. Madl, S. Strain, U. Faghihi, D. Dong, S. Kugele, J. Snaider, P. Agrawal and S. Chen.
"A LIDA cognitive model tutorial." *Biologically Inspired Cognitive Architectures*, 16, 105–130, 2016.

```bibtex
@article{franklin2016lida,
  title={A LIDA cognitive model tutorial},
  author={Franklin, Stan and Madl, Tamas and Strain, Steve and Faghihi, Usef and Dong, Daqi and Kugele, Sean and Snaider, Javier and Agrawal, Pulin and Chen, Sheng},
  journal={Biologically Inspired Cognitive Architectures},
  volume={16},
  pages={105--130},
  year={2016},
  publisher={Elsevier}
}
```
