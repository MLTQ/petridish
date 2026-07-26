# lab.ts

## Purpose

Owns the slower-cadence two-GPU experiment laboratory independently from the
high-frequency organism WebSocket. It polls measured hardware, corpus runs, and
stepping-stone benchmark artifacts; compares bounded histories; and submits
validated launch or stop requests.

## Components

### `LaboratoryView`
- **Does**: Coordinates polling, stable DOM updates, selection, and control actions.
- **Interacts with**: `/api/lab` routes and laboratory IDs in `index.html`.
- **Does**: Feeds measured run and benchmark summaries to `LaboratoryHighlights`,
  then focuses its evidence cards back onto the authoritative table rows.

### `renderGpus`
- **Does**: Shows actual utilization, power, memory, and compute-process count per GPU.

### `renderRuns`
- **Does**: Presents task, cell type, hardware, update, loss, throughput, and state.
- **Rationale**: Comparison is bounded to five curves so the complete lifecycle
  ablation matrix remains visible without unbounded chart density.

### `drawChart`
- **Does**: Draws comparable rolling loss against optimizer update using measured JSONL records.

### `renderRunDiagnostics`
- **Does**: Shows measured physical/conducting topology, token/context/graph reach,
  cell and edge turnover, pruning pressure, and the latest fixed-prompt generation
  for each selected corpus run.
- **Does**: Shows authoritative topology/lifecycle gate reasons and remaining warm-up
  or plateau budget so zero turnover is not mistaken for a reset or broken mutation.
- **Does**: Shows matched graph-silencing and source-rotation accuracy/loss deltas so
  an evolved connectome is credited only when its actual routing improves prediction.
- **Does**: Separates global topology rotation from within-neuron weight/source
  reassignment and broadcast-workspace silence, distinguishing edge existence,
  synaptic assignment, and advertisement shortcuts on identical validation bytes.
- **Does**: Labels validation and active-shard causal audits separately. A shard
  silence/rotation/reassignment result can prove where memorized computation lives
  without being presented as held-out language generalization.
- **Does**: Aggregates held-out position accuracy into `p0–3`, `p4–15`, and `p16+`
  bands, separating organism startup/settling from steady-state token prediction.
- **Does**: Places exact corpus unigram and bigram accuracy beside those bands so
  improvements are judged against real frequency/context baselines, not 1/vocabulary.
- **Does**: Shows signed held-out model-minus-unigram and model-minus-bigram accuracy
  directly, preventing modal-token accuracy from being read as contextual learning.
- **Does**: Places smoothed unigram/bigram perplexity beside accuracy so distributed
  learning below the modal token is not mistaken for total failure.
- **Rationale**: Loss alone cannot establish that a cellular routing or lifecycle
  mechanism is functioning.

### `renderBenchmarks` / `drawBenchmarkChart`
- **Does**: Tabulates persisted architecture sweeps and plots the newest matched
  task/profile/update cohort on a shared 0–100% held-out accuracy scale.
- **Does**: Keeps replication seeds in the matched cohort; artifact IDs distinguish
  repeated runs directly.
- **Does**: Directly labels curves by artifact ID and states whether the newest cohort
  used deterministic or ordinary seeded execution.
- **Does**: Labels matched process-global branch RNG separately from deterministic
  kernels, because stochastic lifecycle mutation uses both guarantees.
- **Does**: Shows atomic live progress, completion state, elapsed time, and measured
  peak CUDA allocation when the benchmark publisher provides them.
- **Does**: Keeps the persisted benchmark learning-rate scale in its intervention
  identity rather than merging stability retries into a default-rate cohort.
- **Does**: Shows effective batch and precision, and matches benchmark curves on
  microticks, broadcast, learning-rate scale, absolute-position signal, batch, and
  precision plus position-phase augmentation and scheduled-feedback
  probability/warm-up, feedback estimator/temperature, and first-target loss weight
  so recurrent-order, clock-template, exposure-bias, credit-allocation, and
  reduced-memory controls never merge with their baselines.
- **Does**: Shows failed runs with their persisted exception type/message and keeps
  an empty pre-evaluation failure from producing invalid chart axes.
- **Does**: Shows final held-out accuracy for each queried binding slot so a
  one-memory solution is visible without inferring it from the aggregate curve.
- **Does**: Shows final accuracy at each supervised stream position so persistent
  context decay is visible instead of averaged away.
- **Does**: Shows final matched graph-silence, endpoint-rotation, and within-neuron
  weight-reassignment costs beside route reachability; an artifact without the
  audit is labeled pending rather than assumed causal.
- **Does**: Shows zero-overlap held-out rule pairs beside free-running token accuracy,
  exact nonconstant sequence count, and invalid-token rate; legacy artifacts say when
  the nontrivial metric is unavailable, while incomplete runs are labeled audit
  pending and cannot masquerade as compositional success.
- **Does**: Shows presented-value coverage and distractor errors when available,
  separating value storage from correct key/value association.
- **Does**: Shows owner-address distinctness, entropy, and overlap only for artifacts
  that measured an owner map.
- **Does**: Shows recovery intervention identity, final living-cell/edge counts, and
  cumulative births/deaths when matched-recovery artifacts provide them.
- **Does**: Retains parsing of historical recovery artifacts while the active UI
  hides the lesion-oriented topology-recovery subchart.
- **Does**: Marks the measured checkpoint where each run changes curriculum
  difficulty; peak and final values remain separately visible in the table.
- **Rationale**: A high peak before a curriculum transition must not be mistaken
  for retention at the harder level.

### `launch` / `stop` / `evaluateCheckpoint`
- **Does**: Submit bounded, task-aware Tiny Shakespeare or TinyStories commands and
  preserve authoritative server status.
- **Does**: Launch both corpus organisms at 68×68 so their 64- or 66-port banks
  remain one physical column per boundary.
- **Does**: Selects and displays named lifecycle interventions so baseline and
  balanced/replacement ablations remain distinguishable in manifests and diagnostics.
- **Does**: Labels recovery-only as non-turnover stun/repair so reversible overload
  cannot be confused with death/replacement biology.
- **Does**: Launches an explicit microtick budget and flags runs whose budget is
  shorter than the measured minimum sensory-to-output route.
- **Does**: Launches, persists, and displays exact broadcast-workspace gain so
  local-only corpus routing is distinguishable from legacy/global runs.
- **Does**: Launches a recorded power-of-two lexical curriculum independently from
  the fixed distributed I/O population size.
- **Does**: Selects byte-complete TinyStories tokenization by default, locks its
  vocabulary to 256, and labels legacy wordpieces as capable of producing `<unk>`.
- **Does**: Launches and displays continuous state-carrying experience separately
  from the cold-window control; legacy runs are labeled windowed rather than guessed
  to be continuous.
- **Does**: Displays measured electrical-state age in tokens beside routing so a
  nominal continuous run cannot masquerade as one while repeatedly reinitializing.
- **Does**: Displays a saved-state evaluation copy versus an identical-token,
  disposable zero-state ablation copy and their signed accuracy/loss state-value
  deltas. Neither copy overwrites or resets the checkpointed organism. The checkpoint
  electrical age is shown explicitly.
- **Does**: Derives the loss delta from saved/cold loss for historical records written
  before the backend published that signed field explicitly.
- **Does**: Launches and displays the bounded electrical-retention intervention so
  indefinite persistence and homeostatic relaxation remain distinguishable.
- **Does**: Shows optional h1/h2/h4/h8/h16 held-out accuracy from the identical-token
  electrical-memory horizon evaluation.
- **Does**: Launches and displays persistent state-lane count and their measured age
  range independently from tensor batch size.
- **Does**: Displays checkpointed lane stream domains as `lanes×tokens @ phases`,
  making replay-preserving mixed curricula and incomplete domain-specific phase
  coverage visible rather than inferring them from one global shard label.
- **Does**: Displays measured active/cold lane count and unique corpus-cursor phases,
  so allocating sixteen lanes cannot masquerade as sixteen distinct experiences.
- **Does**: Displays minimum and maximum lane occupancy per cursor phase so full
  coverage and balanced duplicate coverage remain distinguishable.
- **Does**: Summarizes the newest four visits to every lane as mean and min–max
  accuracy, distinguishing broad consolidation from one inherited trajectory.
- **Does**: Separately summarizes lanes appended by the current phase as soon as each
  has one measured visit, exposing cold-bank transfer before enough updates exist for
  a four-visit summary of every inherited lane.
- **Does**: When lanes occupy multiple stream domains, groups those same per-lane
  accuracies by domain so old-prefix replay and new-corpus learning are measured
  separately inside the one organism.
- **Does**: Shows bounded explicit trainer failures in the authoritative run-status
  cell instead of labeling pre-checkpoint OOM as an ordinary stop.
- **Does**: Offers `Retry same organism` only for a failed stopped run with an atomic
  checkpoint and only when the backend advertises fail-closed retry support. The
  result reports the immutable organism ID and checkpoint fingerprint; the browser
  supplies only a GPU and cannot alter phase, curriculum, graph, or state.
- **Does**: Offers `Resume same phase` only when a stopped checkpoint has not reached
  its recorded target and the backend advertises exact-phase resume. The browser
  supplies only a GPU; no phase, policy, curriculum, or lane fields are accepted.
- **Does**: Launches and displays fixed/adaptive topology independently from the
  selected lifecycle profile, and accepts a measured `failed` run state.
- **Does**: Launches and displays prune-only phases separately from adaptive
  prune-plus-grow and fixed conducting controls.
- **Does**: Launches a bounded common learning-rate scale so stability controls are
  recorded in the immutable manifest rather than applied out of band.
- **Does**: Continues a checkpointed organism into a named topology/lifecycle phase
  without accepting architecture, geometry, connectome, weight, or state replacements.
- **Does**: Optionally forks the selected stopped checkpoint before continuation so
  two named branches can receive different interventions from byte-identical cells,
  graph, weights, optimizer, RNG, cursors, and electrical memory. Branch ancestry and
  checkpoint update remain visible beside the immutable organism lineage.
- **Does**: Labels the current phase `CANONICAL LIVING LINE` or `COUNTERFACTUAL ·
  never merged`; the continuation request persists that experimental role rather
  than inferring scientific authority from a shared organism ID.
- **Does**: Can change a continued TinyStories organism to a deterministic repeated
  experience shard without resetting or replacing any organism-owned state.
- **Does**: Can explicitly expand existing carried stream domains without appending
  trajectories. Phase labels distinguish this from cold-lane allocation, and the
  checkbox is capability-gated against older servers.
- **Does**: Displays the measured fraction of the current optimizer window whose
  token indices lie beyond that trajectory's pre-expansion domain, plus affected
  rows, so configured breadth cannot masquerade as lived novel input.
- **Does**: Can expand a continued organism's persistent experience lanes without
  exposing a shrink operation; existing lane positions and electrical histories stay
  organism-owned while newly allocated lanes begin cold at independent phases.
- **Does**: Accepts an exact numeric target rather than a preset dropdown; blank
  preserves the current count, and the input minimum follows the selected checkpoint
  so phase-gap interventions such as 96→105 remain expressible but shrinkage does not.
- **Does**: Supports up to 512 lanes so an organism can retain successive old
  trajectory banks while appending complete 64-phase banks for broader domains. The
  UI explicitly labels that new lanes—not old lanes—take the selected larger shard.
- **Does**: Enables that control only when the serving backend advertises support,
  preventing an older API from silently ignoring the requested curriculum.
- **Does**: Applies the backend-advertised maximum lane count to launch and
  continuation controls; older 32-lane servers keep larger phase-coverage options
  disabled.
- **Does**: States the continuation invariant directly in the controls: cells,
  connectome, weights, optimizer, stream position, and electrical memory persist,
  while checkpoint evaluations operate only on disposable copies.
- **Does**: Displays the immutable lineage ID and current phase, and marks measured
  phase boundaries directly on the existing rolling-loss trace. Exact branches also
  expose branch depth, parent update, and the first twelve hexadecimal digits of the
  byte-identical parent-checkpoint fingerprint so a copied organism cannot be mistaken
  for a fresh initialization.
- **Does**: Displays the exact source-checkpoint fingerprint for ordinary continued
  phases as well as counterfactual branches, making full-state continuation directly
  auditable instead of merely implied by a shared organism ID.
- **Does**: Calls a fixed-topology phase a learned graph that is frozen but still
  conducting, so mutation control cannot be mistaken for bypassing the connectome.
- **Does**: Keeps measured novel-token exposure visible after the one-time domain
  expansion phase; later phases retain their wider carried domains even when they do
  not reapply the expansion operation.
- **Does**: Shows cumulative phase novel sensory tokens and affected windows beside
  the instantaneous window value, so polling during familiar replay cannot make a
  breadth experiment appear to have seen no new text.
- **Does**: Shows the current repeated-shard size or full-stream curriculum directly
  beside the lineage phase before the next held-out audit is available.
- **Does**: Displays rolling training and held-out accuracy separately in the run
  table, which makes in-shard memorization versus validation transfer explicit.
- **Does**: Prefers phase-local rolling loss/accuracy when the trainer publishes it;
  this segments curriculum statistics without resetting organism-owned history.
- **Does**: Shows pre-clipping bias/readout/token/rule/synapse gradient norms beside
  routing diagnostics, together with total norm, configured ceiling, and clip scale,
  to localize frequency-only learning failures and clipped instability.
- **Does**: Summarizes up to 160 current-phase clip scales as the median, tenth
  percentile, and fraction at or below 0.1. This distinguishes sustained optimizer
  starvation from an isolated recurrent-gradient spike without mixing curriculum
  phases or implying that the organism itself restarted.
- **Does**: Offers a capability-gated optional continuation ceiling from 0.01 through
  100. Blank preserves the checkpoint value; a supplied value is recorded as a
  same-organism optimizer intervention rather than a reconstructed run default.
- **Does**: Offers a capability-gated zero-to-4,096 adaptive growth budget and shows
  the measured cap beside edge turnover, preventing an uncapped proposal wave from
  masquerading as ordinary gradual plasticity.
- **Does**: Offers capability-gated axon construction cost, endpoint reserve, and
  probation utility controls, and reports mature proposals blocked by energy,
  capacity, or the safety cap plus actual construction energy spent.
- **Does**: Disables the historical disposable auxiliary controls when the backend
  advertises persistent-state training. Existing phase weight/scope/loss remains
  visible as provenance, but no new cold-context optimizer intervention can be sent;
  zero-weight runs are labeled `persistent-state gradients only` in diagnostics.
- **Does**: Separates phase-local grown/pruned edge counts from lifetime totals when
  the matching phase boundary recorded its starting counters.
- **Does**: Offers read-only evaluation on stopped checkpoints so new causal metrics
  can be collected without continuing training or changing plasticity phase; the
  button appears only when the serving backend advertises the matching route.
- **Does**: Offers a separately labeled warm active-shard trajectory audit only when
  the current phase has a bounded shard and the backend advertises support;
  validation stays a separate action.
- **Does**: Offers an explicitly cold, read-only independent-context probe. It keeps
  the organism's learned cells, directed graph, and parameters, zeros only disposable
  probe activations, and never installs probe state into the checkpoint. This is a
  topology/parameter generalization diagnostic, not an organism reset and not the
  authoritative warm conversational trajectory.
- **Does**: Offers and displays a separately capability-gated full-corpus cold probe
  for TinyStories, including matched graph counterfactuals, without replacing the
  active-shard probe or validation result.
- **Does**: Offers and displays an exact next-trajectory audit separately from the
  random-offset shard audit, including the matched recurrent lane and graph
  counterfactuals plus that lane's checkpointed stream domain.
- **Does**: On a mixed-domain organism, offers one explicit read-only audit button for
  the first lane in each measured domain and displays the newest causal result for
  every audited lane instead of replacing them with the last completed audit.
- **Does**: Infers representative lanes cumulatively for pre-selector diagnostics;
  append-only domain ordering makes old persistent checkpoints immediately auditable.
- **Does**: Displays fixed audit seed/sample size plus generation special/unknown
  rates and the validation unknown rate, so modal collapse cannot masquerade as
  readable token prediction.
- **Does**: Renders direct-routing controls with microticks, minimum hops, and
  one-token output reach instead of recall-only columns, with the measured task's
  chance baseline drawn directly on the accuracy plot.
- **Does**: Renders distributed context controls with sequence length, dependency
  horizon, and token/context/graph reach on the same measured accuracy surface.
- **Does**: Places delayed-copy memory between direct routing and XOR composition
  without changing the chart or topology semantics.
- **Does**: Places repeated copy/invert token streams after XOR composition and
  preserves their dependency horizon plus per-position accuracy.
- **Does**: Treats fixed-latency contextual pipelines as token controls, preserving
  their physical route budget and delayed per-position accuracy.
- **Does**: Treats masked context-settling clocks as a distinct token control so
  context-propagation time is not conflated with output latency.
- **Does**: Treats the decorrelated settled pipeline as the combined causal control,
  preserving its longer dependency horizon and delayed position metrics.
- **Does**: Treats the balanced second-order grammar as an autoregressive token
  control with a measured 25% baseline and seven true next-token positions.
- **Does**: Treats the disjoint-rule-pair grammar as a separate compositional cohort
  and surfaces its free-running audit independently from teacher-forced accuracy.
- **Does**: Keeps broadcast-on/off identity in the persisted intervention label so
  global-workspace shortcuts are not conflated with physical dendritic routing.

## Contracts

| Dependent | Expects | Breaking changes |
|-----------|---------|------------------|
| `main.ts` | `LaboratoryView.start()` is non-blocking | Constructor/start signature |
| `index.html` | Laboratory IDs use native controls and two measured SVG plots | ID or element changes |
| Backend | `/api/lab` payloads retain documented camelCase fields | API schema changes |

## Notes

- Polling is serialized so a slow request cannot accumulate stale UI work.
- Capability selectors advertise only architectures implemented by the backend.
- No synthetic progress is shown; missing values remain an em dash.
