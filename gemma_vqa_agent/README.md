# EmbeddingGemma 2 LIDA agent for VQA with active perception

A [LIDA](../README.md) cognitive agent that answers multiple-choice visual questions by **looking**
and by **building its answer in working memory**. It never sees the whole image in detail at once.
It gets a low-resolution *periphery* of the whole scene and a high-resolution *fovea* under its
current fixation, and it has to decide whether to zoom in or look elsewhere next.

Nothing in the agent computes the answer directly:

- **Perception** only detects: question, hypotheses, periphery and fixations (into the CSM), plus
  *zoom* and *look* targets (into the dorsal stream).
- **Procedural memory** learns, from right/wrong feedback, *which operation to perform in which
  context*. An operation is either a cue-directed eye movement (`zoom` or `look`) or an **internal action** that operates on
  the CSM.
- The `support` internal actions create and strengthen an **`AnswerNode`** in the CSM.
- The answer becomes **conscious** when its coalition out-competes the perceptual coalitions in the
  Global Workspace, where attention codelets take turns because each is refractory after winning.
  That is the agent's confidence. An innate **`report`** reflex then sends whatever answer
  is in the broadcast.

All perception happens in the shared text/image embedding space of
[`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2), a 768-d space shared by
text and images. The agent only ever compares embeddings.

## Contents

```
gemma_vqa_agent/
├── agent.py         VQALidaAgent (cognitive cycle, train/evaluate loop), VQAConfig, CLI
├── debug_viewer.py  step through a trained agent cycle by cycle, with rendered vision
├── actions.py       zoom:* / look:* motor plans, support:* internal actions, report reflex
├── perception.py    ActivePerception: feature detectors (ventral) and zoom/look targets (dorsal)
├── environment.py   VQAEnvironment (periphery / fovea / saccade / answer), synthetic + JSON data
├── embedders.py     Embedder interface (+ embed_composite), EmbeddingGemma2Embedder, ToyEmbedder
├── nodes.py         Node types: question, hypothesis, periphery, fixation, region, answer
└── tests/           offline tests (toy embedder) + optional real-model test
lidapy/internal_actions.py      InternalAction: an action that operates on the CSM
lidapy/procedural_learning.py   LearningProceduralMemory: context-specific schemes, streams, reflexes
lidapy/associative_memory.py    generic (context, stimulus[, last_action]) -> content PAM memory
```

## Architecture

One environment step is one cognitive cycle:

```
 stimuli ──► Sensory memory detectors ──► CSM (decays) ──► Global Workspace ──► Procedural memory ──► action
 (periphery,  question+hypotheses (onset)        refractory codelets:     reflex: report if an   ├ motor: {"eye": box}
  fovea,      periphery (onset)                   scene, fixation, hyp.,   AnswerNode is          │        {"answer": …}
  question)   fixation (eye moves)                integration, answer     conscious              └ internal: runs on the CSM
                 │                                                        else learned scheme /      (passes activation
                                                                          stream / innate default     to an AnswerNode)
                 └─ dorsal stream: look targets (periphery), zoom targets (fovea) ──► zoom/look motor plans
                     ▲                                                                                   │
                     └───────────────────────── feedback ──► reward(±1) ──► credit + chunk ◄──────────────┘
```

### Consciousness: refractory attention codelets (`lidapy/acs.py`, `lidapy/global_workspace.py`)

Five attention codelets, one per concern, compete in the stock `GlobalWorkspace`, whose `AttentionCodelet`s
are refractory after a win:

| codelet | coalition | codelet activation |
|---|---|---|
| scene | question + periphery | `deliberation_level` (0.6) |
| fixation | question + newest fixation | `deliberation_level` |
| integration | question + fixations already conscious this episode | `deliberation_level` |
| hypothesis | hypotheses + newest fixation | `deliberation_level` |
| answer | strongest AnswerNode | 1.0 |

- A coalition's activation is the mean activation of its nodes times its codelet's activation.
- The winner is broadcast and leaves the workspace. Its codelet is then **refractory** for
  `refractory_cycles` (2) cycles. This is LIDA's attentional blink: concerns take turns in
  consciousness instead of one coalition winning every cycle.
- Percepts enter the CSM at onset (question and periphery at episode start, a fixation at each new
  fixation) and then decay by `csm_decay` per cycle. The perceptual coalitions therefore weaken
  during an episode unless the agent looks somewhere new.
- **Confidence emerges from competition:** an answer is reported when its coalition beats the
  perceptual ones. Early in an episode that takes strong support. As percepts fade, a weaker answer
  is enough, so urgency grows over time.

### Actions (`actions.py`)

Every action is cue-directed and content-agnostic. Procedural memory picks *the operation and the
cue*; embedding similarity decides *where the eye lands* or *which hypothesis gets support*.

| action | kind | scheme expects | effect |
|---|---|---|---|
| `zoom:question` | motor | QuestionNode | fixate the half-size box of the current fixation most similar to the question |
| `zoom:hypotheses` | motor | HypothesisNode | same, best match to any hypothesis |
| `look:question` | motor | QuestionNode | fixate the half-size box of the scene (previewed from the periphery) most similar to the question |
| `look:hypotheses` | motor | HypothesisNode | same, best match to any hypothesis |
| `support:fixation` | internal | FixationNode | strengthen the AnswerNode of the hypothesis most similar to the latest fixation |
| `support:periphery` | internal | PeripheryNode | same, cued by the whole-scene periphery |
| `support:situation` | internal | QuestionNode, FixationNode | same, cued by `embed_composite(question, conscious fixations)` |
| `report` | motor reflex | AnswerNode | send the answer of the AnswerNode in the broadcast |

`support` passes activation from a conscious cue to an answer. It adds
`a_cue × gain × (p_best − 1/K) × K/(K−1)` to the AnswerNode, where `a_cue` is the cue's current
activation and `p` is a softmax over the cue's cosine similarity to the K hypotheses. A flat match
adds nothing, and a faded percept adds little. Cues come only from the broadcast (or, for the
situation, from what has been conscious), never directly from the CSM.

Each action's innate scheme has a context of **empty nodes** (e.g. `FixationNode()`), one per node
type it is about. An action is selectable only if the broadcast shares at least one of those types,
so a scene broadcast offers the question-cued saccades, `support:periphery` and `support:situation`;
a fixation or integration broadcast offers the question-cued saccades, `support:fixation` and
`support:situation`; and a hypothesis broadcast offers the hypothesis-cued saccades,
`support:fixation` and `support:situation`. A type that is present adds only `TYPE_MATCH` (0.01) to the match, so innate
schemes score very low and any learned scheme with positive value outranks them. A saccade's cue is its expected type: the eye goes to the
dorsal target that best matches the broadcast nodes of that type. The Global Workspace delivers the
broadcast to the sensory motor system (`lidapy.sms.SensoryMotorSystem`, a broadcast receiver), which
runs the selected motor plan as `policy(dorsal_update, broadcast)`: the dorsal update supplies the
candidate targets and the broadcast filters them. Motor plans never read the CSM.

Nothing stops an old fixation from being supported again once the fixation codelet's refractory period
ends. There is no evidence bookkeeping; such a repeat is simply weaker, because the fixation has
decayed. The AnswerNode also decays, so an answer stays strong only while evidence keeps arriving.

### Procedural learning (`lidapy/procedural_learning.py`)

- **Innate schemes:** one scheme per action, the untrained default. Its context holds empty nodes of the
  types the action is about; it is applicable when the broadcast shares at least one of them, and
  then scores `context_match × innate_activation` (at most 0.01 × 0.25), the bar learned schemes must
  beat. Exploration also picks only
  applicable actions.
- **Context-specific schemes:** at the end of an episode, each step (broadcast context, action) is
  merged into the most similar learned scheme for that action (similarity ≥ `merge_threshold`), or a
  new one is created. Its base activation moves towards the discounted reward
  (`b += α(γ^(T−1−t)·r − b)`). A learned scheme that matches the context replaces the innate default,
  so a punished action is really avoided.
- **Behaviour streams:** a rewarded episode of two or more steps is chunked into a stream. A selected
  stream runs one unit per cycle and is abandoned when the next unit's context no longer matches.
- **Reflexes** (`report`) are checked first and are never learned.

Contexts are broadcasts, not questions: the same scheme applies wherever the question, periphery and
fixation embeddings look alike.

### Active perception: overlapping half-size boxes

```
peripheral vision (once per episode)            foveal vision (one set of bounds at a time)
whole image → PeripheryNode                     zoom: the fovea's bounds get their own 9
9 overlapping half-size boxes → look targets          overlapping half-size boxes
  offsets 0, 1/4, 1/2 per axis:                       → zoom targets (high-res previews)
┌───────┬───────┐  quadrants, plus boxes             look boxes  1/2 of the image
│   ┌───┼───┐   │  straddling their borders          zoom        1/4
├───┼───F───┼───┤  F = fovea start, the centre box   zoom again  1/8  (deepest, min_box 0.12)
│   └───┼───┘   │
└───────┴───────┘
```

- **Peripheral vision:** one embedding of the whole image (the `PeripheryNode`, into the CSM), plus 9
  overlapping half-size boxes at offsets 0, ¼ and ½ of the image along each axis: the four quadrants
  and the boxes that straddle their borders. Each box is embedded from the *low-resolution
  periphery* (96 px), and these boxes are the **look** targets. Because they overlap, an object on a
  quadrant border is always fully inside some box.
- **Foveal vision:** always one box, the fovea's **bounds** (`stimuli["bounds"]`). The episode starts
  with bounds on the centre half-size box (`start_bounds`). The fovea image is the region within the
  bounds at 384 px; each time the eye moves, it becomes a fixation node.
- **Zoom:** 9 overlapping half-size boxes within the current bounds, each embedded from the
  *high-resolution fovea*, are the **zoom** targets. From a look box (½ of the image), zoom goes to
  ¼ and then ⅛. Below `min_box` (0.12) `zoom` has no targets. `look` returns to a half-size box, so
  it also serves as "zoom out".

Look and zoom targets reach the motor plans as the **dorsal update** and never enter the CSM. There
is no record of where the eye has been. Returning to an earlier box is allowed and gives a fresh
fixation.

## Installation

From the repository root (the `LLLIDA` directory), in the project's virtual environment:

```bash
pip install "sentence-transformers>=6.1" transformers torchvision pillow numpy tqdm randomname pytest
```

- `torchvision` is required. EmbeddingGemma 2's processor needs it even for images, and loading the
  model fails without it.
- The first real run downloads the model weights (~1.4 GB) to `~/.cache/huggingface`.
- The model runs on CUDA (bfloat16), Apple MPS (float32) or CPU (float32). The model card warns
  against float16.

## Usage

```bash
# offline, toy embedder: untrained baseline vs trained
python -m gemma_vqa_agent.agent --embedder toy --train 0   --test 60
python -m gemma_vqa_agent.agent --embedder toy --train 200 --test 60 -v

# EmbeddingGemma 2 served by Ollama (recommended on a Mac: quantised, runs in Ollama's process)
ollama pull embeddinggemma-2:740m     # once; the server must be running
python -m gemma_vqa_agent.agent --embedder ollama --train 30 --test 30 --deterministic

# EmbeddingGemma 2 through Sentence Transformers / PyTorch (keep runs small, see Resource notes)
python -m gemma_vqa_agent.agent --embedder gemma --train 20 --test 10
```

Main options: `--train N` (0 = untrained), `--test M`, `--seed`, `--deterministic` (insertion-ordered
CSM, so the same seed reproduces a run exactly; also in the debug viewer), `--epsilon`, `--merge-threshold`
(lower generalises more), `--toy-acuity` (the toy can't see blobs below this fraction of the view,
so small objects need zooming), `--truncate-dim`, `-v` (per-question action sequences).

Python API:

```python
from gemma_vqa_agent.agent import VQAConfig, VQALidaAgent
from gemma_vqa_agent.embedders import make_embedder
from gemma_vqa_agent.environment import VQAEnvironment, synthetic_samples

agent = VQALidaAgent(make_embedder("toy", min_blob_fraction=0.02), VQAConfig())
agent.run(VQAEnvironment(synthetic_samples(200, seed=0)), learn=True)    # train
env = VQAEnvironment(synthetic_samples(60, seed=1))
agent.run(env, learn=False)                                               # evaluate (frozen)
print(env.accuracy(), len(agent.procedural_memory.learned), len(agent.procedural_memory.streams))
```

## Debugging: step through the agent

```bash
python -m gemma_vqa_agent.debug_viewer --train 200 --episodes 10     # interactive window
python -m gemma_vqa_agent.debug_viewer --train 50 --save-frames out/ --no-show   # PNG per cycle
```

The window shows the scene with the peripheral field, the foveal window, earlier fixations, the
zoom targets (blue) and look targets (teal), and the next eye movement. It also shows the periphery and fovea images exactly
as the agent receives them, and the cycle's internals: CSM activations, each codelet's coalition or
refractory state, the broadcast, how procedural memory chose the action, the `support` arithmetic or
saccade ranking, and the command sent. Keys: →/space next cycle, `e` end of episode, `r` toggle
targets, `s` save frame, `d` debugger, `q` quit. Options: `--learn` keeps learning while viewing,
and `--csm-decay`, `--refractory`, `--deliberation`, `--gain` and `--max-cycles` override the config.
`DebugSession` can also be driven from Python or pdb (`rec = session.step()`).

## Current results (toy embedder, acuity 0.02)

Type-sharing gate with `TYPE_MATCH` 0.01, zoom/look, 100 held-out questions (seed 99), default config:

| training episodes | held-out accuracy | mean cycles | timeouts |
|---|---|---|---|
| 0 (innate defaults only) | 0.65 | 9.4 | 43 |
| 200 | 0.60 | 7.3 | 31 |

Training makes the agent faster and times out less often. The accuracy difference is within noise
(about ±0.05 standard error at n = 100).

## Tests

```bash
python -m pytest gemma_vqa_agent/tests lidapy/tests -q                                 # offline, ~10 s
RUN_EMBEDDINGGEMMA2=1 python -m pytest gemma_vqa_agent/tests -q -k embeddinggemma2     # real model
```

The offline tests check the mechanics: perception, `support` building the AnswerNode, the answer
reported only once conscious, zoom/look targeting, fresh fixations on revisits, situation composition, internal actions sending no
command, timeouts being punished, and the training loop. The generic tests in
`lidapy/tests/test_procedural_learning.py` use symbolic nodes and string actions.

## Resource notes

- Each new fixation embeds 1 fovea crop plus up to `grid²` (9) thumbnails.
- **Memory:** an earlier larger real-model run drove an Apple-silicon Mac into heavy swap and filled
  the disk. Keep real-model runs small (`--train 20 --test 10`), check `sysctl vm.swapusage` first,
  and use `--truncate-dim 256` or `VQAConfig(grid=2)` if memory is tight.
- Text embeddings are cached in memory; image embeddings are not.
- **Ollama** (`--embedder ollama`, `OllamaEmbedder`): `embeddinggemma-2:740m` is NVFP4-quantised
  (1.3 GB) and runs on the GPU in Ollama's process, so the agent's process stays small. Images are
  sent as `{"image": <base64 PNG>}` inputs to `/api/embed`; about 0.4 s per image on an
  Apple-silicon Mac, so roughly 15 s per question. Use `--ollama-model` for another model name.

## Design notes and limitations

- **Multiple choice only.** `support` ranks the given choices.
- **Learning signal is sparse.** One ±1 per episode is spread over ~10 steps. Many schemes are
  created (hundreds after 200 episodes), and contexts are 768-d embeddings, so generalisation depends
  heavily on `merge_threshold`.
- **Look targets are only as good as the periphery.** With the toy embedder's acuity limit, small
  objects are invisible in the 96 px periphery, so `look` has no guidance and explores blindly. With
  EmbeddingGemma 2, raise `periphery_px` if colour blobs aren't detected at that resolution.
- **Timeouts are punished.** Reaching `max_cycles_per_episode` forces an answer and gives reward −1
  even if it is right, so "never commit" is not learned.
- **Deferred:** an EmbeddingGemma 2 interleaved multi-image `embed_composite`, `inhibit`/`compose`
  internal actions, a salience codelet, PAM perceptual learning, saving/loading procedural memory.
- **`lidapy.agent` import.** `environment.py` subclasses `lidapy.agent.Environment` when it can be
  imported; otherwise it falls back to an identical local base class.
- **Toy embedder caveats.** Shapes clipped by a crop border can be misclassified, and same-coloured
  objects merge into one blob.
