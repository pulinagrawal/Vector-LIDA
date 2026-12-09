# LIDA 

## Usage

### Sensors
Define sensors in the following format:

```python
sensors = [
    {"name": "vision_sensor1", "modality": "image"},
    {"name": "vision_sensor2", "modality": "image"},
    {"name": "hand_location", "modality": "internal_state"}
]
```

For more details on available sensors and their default configurations, please refer to the [lidapy/sensors.py](./sensors.py) file.

### Feature Detectors
Define feature detectors as either a dictionary of functions with their corresponding names or a function or list of functions (dictionary with name as key will be automatically created, useful for debugging):

```python
def face_detector(sensory_stimuli):
    '''
    sensory_stimuli: dict
    {
        "vision_sensor1": image_data,
        "vision_sensor2": image_data,
        "hand_location": internal_state_data
    }
    '''
    # Your face detection logic here
    # TODO return content instead of Node, node creation logic should be abstracted
    return Node(content=detected_face)

def object_detector(sensory_stimuli):
    ''' similar to face_detector '''
    pass

feature_detectors = {
    "face_detector": face_detector,
    "object_detector": object_detector
}
```

### Actuators
Actuators are like motors that can be controlled by the system. They can be used to perform actions based on the commands emitted by motor_plans.

Define actuators in the following format:

```python
actuators = [
    {"name": "speech_actuator", "modality": "speech"},
    {"name": "motor_actuator", "modality": "motor"}
]
```

For more details on actuators, please refer to the [lidapy/actuators.py](./actuators.py) file.

### Attention and the global workspace

An `AttentionCodelet`'s `focus_function(csm)` returns a list of node lists;
`form_coalitions` turns each non-empty list into a `Coalition`, so one codelet
can enter several coalitions into the workspace per cycle. The coalitions'
activation is the nodes' mean activation weighted by the codelet's activation.

`AttentionCodelet` and `GlobalWorkspace` implement the attentional blink by
default. A broadcast consumes its winning coalition and makes its codelet
refractory for the next two cycles, during which it forms no coalitions and
its other coalitions are withdrawn. The
workspace returns `None` when there is no eligible coalition.

Set `AttentionCodelet(focus_function, refractory_cycles=0)` to disable the
refractory period for a codelet, or choose another duration. Call
`GlobalWorkspace.reset()` to clear coalitions and refractory periods between
episodes.

### Motor Plans
Motor plans emit motor commands based on the dorsal stream input (the current sensory parameters) and the
conscious broadcast, which the Global Workspace delivers to the `SensoryMotorSystem`. A policy is always called as
`policy(dorsal_update, broadcast)`. A plain function's `return` is one command that ends the plan; a generator emits
one command per `yield` and ends the plan when it returns.

Define motor plans in the following format:

```python
actuators = [{'name': 'move'}]
actions = ['left', 'right', 'up', 'down']
def random_move(dorsal_update, broadcast):
    # Your random move logic here
    return {'move': random.choice(range(len(actions)))}

motor_plans = [MotorPlan('random_move', random_move)]
```

### Perceptual Associative Memory (contextual associations)
`PerceptualAssociativeMemory` takes any `lidapy.memory.Memory`. For a generic, task-agnostic one, use
`ContextualAssociativeMemory` from [lidapy/associative_memory.py](./associative_memory.py). It stores
`(context, stimulus[, last_action]) -> content` associations and recalls them when sensory memory
produces a matching stimulus under a matching context:

```python
from lidapy.associative_memory import ContextualAssociativeMemory
from lidapy.pam import PerceptualAssociativeMemory

memory = ContextualAssociativeMemory(
    context_threshold=0.9,    # None = ignore context
    stimulus_threshold=0.9,
    action_threshold=None,    # e.g. 1.0 = last action must match exactly
)
pam = PerceptualAssociativeMemory(memory=memory)

# learn: in context C, stimulus S (reached by action A) evokes X
memory.associate(context=goal_vec, stimulus=obs_vec, content="door", last_action="left")

# recall: PAM cues every node from sensory memory under the current context
memory.set_context(goal_vec, last_action="left")   # or pass context_provider=callable
recalled = pam.cue(nodes)   # -> AssociationNode(content="door", activation=strength*sims)
```

Contexts, stimuli and actions can be numpy vectors, nodes with `features`, or plain symbols. Similarity is
cosine for vectors and equality otherwise, and it can be overridden per field. Recalled associations
that reach consciousness are reinforced via `PerceptualAssociativeMemory.receive_broadcast` → `learn()`.

### Internal actions and procedural learning

`lidapy/internal_actions.py` and `lidapy/procedural_learning.py` let procedural memory learn
behaviour from reward, including actions that change working memory rather than the world.

- **`InternalAction(name, operation)`**: `operation(csm, broadcast_nodes)` returns new nodes, which are
  added to the CSM. A scheme's action can be a `MotorPlan` (external) or an `InternalAction`; use
  `is_internal(action)` to dispatch.
- **`LearningProceduralMemory(actions, reflexes=...)`** (a `ProceduralMemory` subclass):
  - an action can be given as a `SchemeUnit(context=[NodeType(), ...], action=...)`. A scheme is
    considered only if the broadcast shares at least one node type with its context, and a context
    node whose type is present matches at least `TYPE_MATCH` (0.01), so empty nodes match by type
    only, weakly;
  - `select(broadcast_nodes)` checks reflexes, then continues a running behaviour stream, then
    explores (ε-greedy) or picks the best context-matching scheme or stream, always among applicable
    actions (it returns `None` if there are none);
  - `reward(r)` credits each step of the episode to a context-specific scheme (merged or created),
    updates base activations towards the discounted reward, and chunks rewarded sequences into
    streams;
  - `select`, `credit` and `chunk` are separate methods so each can be overridden.

```python
from lidapy.procedural_learning import LearningProceduralMemory, Reflex

pm = LearningProceduralMemory(["left", "right"], reflexes=[Reflex(is_goal, "stop")], epsilon=0.1)
action = pm.select(coalition.get_nodes())    # every cycle
pm.reward(+1.0)                              # at the end of the episode
```

Contexts are matched by node type and similarity (`node.similarity`, otherwise content equality), so
the machinery works with symbolic nodes as well as embeddings.
