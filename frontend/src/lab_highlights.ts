export interface HighlightMetric {
  update?: number;
  accuracy?: number;
  loss?: number;
  unigramBaselineAccuracy?: number;
  bigramBaselineAccuracy?: number;
  graphSilencedAccuracyDelta?: number;
  sourceRotatedAccuracyDelta?: number;
  evaluationSplit?: string;
  trajectoryLane?: number | null;
}

export interface HighlightRun {
  id: string;
  task: string;
  architecture: string;
  status: string;
  hasCheckpoint: boolean;
  organismId: string | null;
  currentRole?: "canonical" | "counterfactual";
  phaseHistory: Array<{ index: number; name: string }>;
  latestTrain: HighlightMetric | null;
  latestHeldOut: HighlightMetric | null;
  latestTrainingAudit: HighlightMetric | null;
  latestFullCorpusContextAudit?: HighlightMetric | null;
  latestTrajectoryAudit: HighlightMetric | null;
  latestTrajectoryAudits?: HighlightMetric[];
}

export interface HighlightBenchmark {
  id: string;
  task: string;
  architecture: string;
  intervention: string | null;
  status: string;
  completedSteps: number;
  steps: number | null;
  artifactMtime: number;
  autoregressiveFeedbackProbability: number;
  autoregressiveFeedbackMode?: "detached" | "straight_through";
  autoregressiveFeedbackTemperature?: number;
  checkpoints: Array<{ heldOutAccuracy: number }>;
  finalGraphAudit: {
    silencedAccuracyDelta: number;
    sourceRotatedAccuracyDelta: number;
    weightReassignedAccuracyDelta: number;
  } | null;
  freeRunningAudit: {
    tokenAccuracy: number;
    sequenceAccuracy: number;
    nonConstantCases?: number;
    exactNonConstantSequences?: number;
    invalidTokenRate: number;
  } | null;
}

interface HighlightCallbacks {
  inspectRun: (runId: string) => void;
  inspectBenchmark: (benchmarkId: string) => void;
}

interface RankedRun {
  run: HighlightRun;
  metric: HighlightMetric;
}

export class LaboratoryHighlights {
  public constructor(
    private readonly host: HTMLElement,
    private readonly summary: HTMLOutputElement,
    private readonly callbacks: HighlightCallbacks,
  ) {}

  public render(
    runs: HighlightRun[],
    benchmarks: HighlightBenchmark[],
  ): void {
    const saved = runs.filter((run) => run.hasCheckpoint);
    const completed = benchmarks.filter((benchmark) => benchmark.status === "complete");
    const closedLoop = completed.filter((benchmark) => benchmark.freeRunningAudit);
    this.summary.value = [
      `${saved.length} checkpointed organism${saved.length === 1 ? "" : "s"}`,
      `${completed.length} completed control${completed.length === 1 ? "" : "s"}`,
      `${closedLoop.length} closed-loop audit${closedLoop.length === 1 ? "" : "s"}`,
    ].join(" · ");

    const cards: HTMLElement[] = [];
    const bestHeldOut = this.bestRun(saved, (run) => run.latestHeldOut);
    const bestWarm = this.bestRun(saved, (run) => this.bestWarmMetric(run));
    if (bestHeldOut) {
      cards.push(this.runCard(
        "Best held-out organism",
        bestHeldOut,
        "validation accuracy",
        this.baselineContext(bestHeldOut.metric),
      ));
    } else if (saved.length > 0) {
      const mostAdvanced = [...saved].sort(
        (left, right) => (right.latestTrain?.update ?? 0) - (left.latestTrain?.update ?? 0),
      )[0];
      if (mostAdvanced) cards.push(this.checkpointCard(mostAdvanced));
    } else {
      cards.push(this.emptyVaultCard());
    }
    if (bestWarm) {
      const split = (bestWarm.metric.evaluationSplit ?? "trajectory").replaceAll("_", " ");
      const lane = bestWarm.metric.trajectoryLane === undefined
        || bestWarm.metric.trajectoryLane === null
        ? ""
        : ` · lane ${bestWarm.metric.trajectoryLane}`;
      cards.push(this.runCard(
        "Strongest lived trajectory",
        bestWarm,
        `${split} accuracy${lane}`,
        this.graphContext(bestWarm.metric),
      ));
    }

    const compositional = this.bestCompositionalBenchmark(completed);
    if (compositional) cards.push(this.compositionalCard(compositional));
    const latest = [...benchmarks].sort(
      (left, right) => right.artifactMtime - left.artifactMtime,
    )[0];
    if (latest) cards.push(this.latestExperimentCard(latest));

    this.host.replaceChildren(...cards.slice(0, 4));
  }

  private bestRun(
    runs: HighlightRun[],
    metricFor: (run: HighlightRun) => HighlightMetric | null,
  ): RankedRun | null {
    let best: RankedRun | null = null;
    for (const run of runs) {
      const metric = metricFor(run);
      if (!this.finite(metric?.accuracy)) continue;
      if (!best || (metric?.accuracy ?? -Infinity) > (best.metric.accuracy ?? -Infinity)) {
        best = { run, metric: metric as HighlightMetric };
      }
    }
    return best;
  }

  private bestWarmMetric(run: HighlightRun): HighlightMetric | null {
    const metrics = [
      ...(run.latestTrajectoryAudits ?? []),
      run.latestTrajectoryAudit,
      run.latestTrainingAudit,
    ].filter((metric): metric is HighlightMetric => (
      metric !== null && this.finite(metric.accuracy)
    ));
    return metrics.sort(
      (left, right) => (right.accuracy ?? -Infinity) - (left.accuracy ?? -Infinity),
    )[0] ?? null;
  }

  private bestCompositionalBenchmark(
    benchmarks: HighlightBenchmark[],
  ): HighlightBenchmark | null {
    const candidates = benchmarks.filter((benchmark) => (
      benchmark.task === "token_compositional_grammar"
      && benchmark.freeRunningAudit !== null
    ));
    candidates.sort((left, right) => {
      const leftExact = left.freeRunningAudit?.exactNonConstantSequences ?? -1;
      const rightExact = right.freeRunningAudit?.exactNonConstantSequences ?? -1;
      if (leftExact !== rightExact) return rightExact - leftExact;
      return (right.freeRunningAudit?.tokenAccuracy ?? -Infinity)
        - (left.freeRunningAudit?.tokenAccuracy ?? -Infinity);
    });
    return candidates[0] ?? null;
  }

  private runCard(
    label: string,
    ranked: RankedRun,
    metricLabel: string,
    evidence: string,
  ): HTMLElement {
    const { run, metric } = ranked;
    const phase = run.phaseHistory.at(-1);
    const card = this.card(label, run.id, run.status);
    card.append(
      this.metric(this.percent(metric.accuracy), metricLabel),
      this.detail(
        `${run.architecture.toUpperCase()} · ${this.taskLabel(run.task)} · `
        + `update ${(run.latestTrain?.update ?? metric.update ?? 0).toLocaleString()}`,
      ),
      this.detail(
        `saved ${run.currentRole === "counterfactual" ? "counterfactual" : "living line"}`
        + `${phase ? ` · p${phase.index} ${phase.name}` : ""}`
        + `${run.organismId ? ` · ${run.organismId.replace(/^organism-/, "").slice(0, 8)}` : ""}`,
      ),
    );
    if (evidence) card.append(this.evidence(evidence));
    card.append(this.action("Inspect organism", () => this.callbacks.inspectRun(run.id)));
    return card;
  }

  private checkpointCard(run: HighlightRun): HTMLElement {
    const card = this.card("Latest saved organism", run.id, run.status);
    card.append(
      this.metric((run.latestTrain?.update ?? 0).toLocaleString(), "optimizer updates"),
      this.detail(`${run.architecture.toUpperCase()} · ${this.taskLabel(run.task)}`),
      this.evidence("Checkpoint is present; no held-out evaluation is available yet."),
      this.action("Inspect organism", () => this.callbacks.inspectRun(run.id)),
    );
    return card;
  }

  private emptyVaultCard(): HTMLElement {
    const card = this.card("Saved organism vault", "Run store unavailable", "offline");
    card.classList.add("empty");
    card.append(
      this.metric("—", "checkpoint-backed models"),
      this.detail("Mount the remote run directory to rank living organisms."),
      this.evidence("Benchmark evidence remains available below; no model file is invented locally."),
    );
    return card;
  }

  private compositionalCard(benchmark: HighlightBenchmark): HTMLElement {
    const audit = benchmark.freeRunningAudit;
    const exact = audit?.exactNonConstantSequences;
    const cases = audit?.nonConstantCases;
    const metric = exact === undefined || cases === undefined
      ? this.percent(audit?.tokenAccuracy)
      : `${exact}/${cases}`;
    const metricLabel = exact === undefined
      ? "free-running token accuracy"
      : "nonconstant sequences exact";
    const card = this.card("Best closed-loop composition", benchmark.id, benchmark.status);
    card.append(
      this.metric(metric, metricLabel),
      this.detail(
        `${benchmark.architecture.toUpperCase()} · token accuracy `
        + `${this.percent(audit?.tokenAccuracy)} · invalid ${this.percent(audit?.invalidTokenRate)}`,
      ),
      this.evidence(
        benchmark.finalGraphAudit
          ? `graph silence ${this.signedPercent(-benchmark.finalGraphAudit.silencedAccuracyDelta)}`
            + ` · endpoint rotation ${this.signedPercent(-benchmark.finalGraphAudit.sourceRotatedAccuracyDelta)}`
          : "Causal graph audit pending.",
      ),
      this.action("Inspect artifact", () => this.callbacks.inspectBenchmark(benchmark.id)),
    );
    return card;
  }

  private latestExperimentCard(benchmark: HighlightBenchmark): HTMLElement {
    const mode = benchmark.autoregressiveFeedbackMode ?? "detached";
    const temperature = benchmark.autoregressiveFeedbackTemperature ?? 1;
    const feedback = benchmark.autoregressiveFeedbackProbability > 0
      ? `${mode.replace("_", "-")} @ ${temperature} · `
        + `${this.percent(benchmark.autoregressiveFeedbackProbability)} self-context`
      : "teacher-forced control";
    const heldOut = benchmark.checkpoints.at(-1)?.heldOutAccuracy;
    const card = this.card("Latest controlled experiment", benchmark.id, benchmark.status);
    card.append(
      this.metric(
        `${benchmark.completedSteps.toLocaleString()}`
        + `${benchmark.steps === null ? "" : `/${benchmark.steps.toLocaleString()}`}`,
        "updates completed",
      ),
      this.detail(`${feedback} · ${benchmark.architecture.toUpperCase()}`),
      this.evidence(
        `${benchmark.intervention ?? "baseline intervention"}`
        + `${heldOut === undefined ? "" : ` · held out ${this.percent(heldOut)}`}`,
      ),
      this.action("Inspect artifact", () => this.callbacks.inspectBenchmark(benchmark.id)),
    );
    return card;
  }

  private card(label: string, title: string, status: string): HTMLElement {
    const card = document.createElement("article");
    card.className = "model-highlight";
    const header = document.createElement("header");
    const eyebrow = document.createElement("span");
    eyebrow.className = "eyebrow";
    eyebrow.textContent = label;
    const state = document.createElement("span");
    state.className = `highlight-state ${status}`;
    state.textContent = status;
    const heading = document.createElement("h3");
    heading.textContent = title;
    header.append(eyebrow, state, heading);
    card.append(header);
    return card;
  }

  private metric(value: string, label: string): HTMLElement {
    const host = document.createElement("div");
    host.className = "highlight-metric";
    const strong = document.createElement("strong");
    strong.textContent = value;
    const span = document.createElement("span");
    span.textContent = label;
    host.append(strong, span);
    return host;
  }

  private detail(value: string): HTMLElement {
    const detail = document.createElement("p");
    detail.className = "highlight-detail";
    detail.textContent = value;
    return detail;
  }

  private evidence(value: string): HTMLElement {
    const evidence = document.createElement("p");
    evidence.className = "highlight-evidence";
    evidence.textContent = value;
    return evidence;
  }

  private action(label: string, callback: () => void): HTMLButtonElement {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "highlight-action";
    button.textContent = label;
    button.addEventListener("click", callback);
    return button;
  }

  private baselineContext(metric: HighlightMetric): string {
    const bigram = metric.bigramBaselineAccuracy;
    if (this.finite(bigram) && this.finite(metric.accuracy)) {
      return `model − bigram ${this.signedPercent(
        (metric.accuracy as number) - (bigram as number),
      )} · loss ${this.number(metric.loss)}`;
    }
    const unigram = metric.unigramBaselineAccuracy;
    if (this.finite(unigram) && this.finite(metric.accuracy)) {
      return `model − unigram ${this.signedPercent(
        (metric.accuracy as number) - (unigram as number),
      )} · loss ${this.number(metric.loss)}`;
    }
    return `held-out loss ${this.number(metric.loss)} · baseline comparison unavailable`;
  }

  private graphContext(metric: HighlightMetric): string {
    if (this.finite(metric.graphSilencedAccuracyDelta)) {
      return `graph silence ${this.signedPercent(
        -(metric.graphSilencedAccuracyDelta as number),
      )}`
        + `${this.finite(metric.sourceRotatedAccuracyDelta)
          ? ` · endpoint rotation ${this.signedPercent(
            -(metric.sourceRotatedAccuracyDelta as number),
          )}`
          : ""}`;
    }
    return "Matched causal graph audit unavailable for this trajectory.";
  }

  private taskLabel(task: string): string {
    if (task === "tiny_stories") return "token language";
    if (task === "tiny_shakespeare") return "character language";
    return task.replaceAll("_", " ");
  }

  private percent(value: number | undefined): string {
    return this.finite(value) ? `${((value as number) * 100).toFixed(1)}%` : "—";
  }

  private signedPercent(value: number): string {
    return `${value >= 0 ? "+" : ""}${(value * 100).toFixed(1)} pp`;
  }

  private number(value: number | undefined): string {
    return this.finite(value) ? (value as number).toFixed(3) : "—";
  }

  private finite(value: number | undefined): boolean {
    return value !== undefined && Number.isFinite(value);
  }
}
