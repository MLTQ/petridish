"""Laboratory discovery and process-control contracts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from petridish.laboratory import (
    ContinueSpec, EvaluateSpec, ForkSpec, Laboratory, LaunchSpec, ResumeSpec,
    RetrySpec,
)


def test_metrics_are_bounded_and_ignore_partial_json(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "control"
    run.mkdir(parents=True)
    records = [{"type": "train", "update": update} for update in range(6)]
    (run / "metrics.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records) + "\n{partial",
        encoding="utf-8",
    )
    laboratory = Laboratory(tmp_path, run_root=tmp_path / "runs")

    assert [record["update"] for record in laboratory.metrics("control", limit=3)] == [4, 5]


def test_training_shard_audit_is_not_mislabeled_as_validation(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "control"
    run.mkdir(parents=True)
    (run / "metrics.jsonl").write_text(
        "\n".join(
            (
                json.dumps({"type": "held_out", "update": 10, "accuracy": 0.2}),
                json.dumps(
                    {
                        "type": "training_audit", "update": 10,
                        "accuracy": 0.8, "evaluationSplit": "training",
                    }
                ),
                json.dumps(
                    {
                        "type": "random_context_audit", "update": 10,
                        "accuracy": 0.6, "evaluationSplit": "random_context",
                    }
                ),
                json.dumps(
                    {
                        "type": "full_corpus_context_audit", "update": 10,
                        "accuracy": 0.4,
                        "evaluationSplit": "full_corpus_context",
                    }
                ),
                json.dumps(
                    {
                        "type": "trajectory_audit", "update": 10,
                        "accuracy": 0.9, "evaluationSplit": "trajectory",
                        "trajectoryLane": 0, "trajectoryStreamTokens": 2_048,
                    }
                ),
                json.dumps(
                    {
                        "type": "trajectory_audit", "update": 10,
                        "accuracy": 0.7, "evaluationSplit": "trajectory",
                        "trajectoryLane": 16, "trajectoryStreamTokens": 4_096,
                    }
                ),
                json.dumps(
                    {
                        "type": "trajectory_audit", "update": 11,
                        "accuracy": 1.0, "evaluationSplit": "trajectory",
                        "trajectoryLane": 0, "trajectoryStreamTokens": 2_048,
                    }
                ),
            )
        ),
        encoding="utf-8",
    )
    laboratory = Laboratory(tmp_path, run_root=tmp_path / "runs")

    summary = laboratory._discover_runs({})[0]

    assert summary["latestHeldOut"]["accuracy"] == 0.2
    assert summary["latestTrainingAudit"]["accuracy"] == 0.8
    assert summary["latestTrainingAudit"]["evaluationSplit"] == "training"
    assert summary["latestRandomContextAudit"]["accuracy"] == 0.6
    assert summary["latestRandomContextAudit"]["evaluationSplit"] == "random_context"
    assert summary["latestFullCorpusContextAudit"]["accuracy"] == 0.4
    assert summary["latestFullCorpusContextAudit"]["evaluationSplit"] == (
        "full_corpus_context"
    )
    assert summary["latestTrajectoryAudit"]["accuracy"] == 1.0
    assert summary["latestTrajectoryAudit"]["evaluationSplit"] == "trajectory"
    assert [record["trajectoryLane"] for record in summary["latestTrajectoryAudits"]] == [
        0, 16,
    ]
    assert [record["accuracy"] for record in summary["latestTrajectoryAudits"]] == [
        1.0, 0.7,
    ]


def test_run_discovery_repairs_lagging_phase_metadata_from_training_metrics(
    tmp_path: Path,
) -> None:
    run = tmp_path / "runs" / "control"
    run.mkdir(parents=True)
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "configuration": {
                    "stateLanes": 1, "trainingShardTokens": 2_048,
                    "topologyProfile": "fixed", "lifecycleProfile": "off",
                },
                "phaseHistory": [
                    {"index": 6, "name": "older phase", "startUpdate": 3_000}
                ],
            }
        ),
        encoding="utf-8",
    )
    (run / "metrics.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "type": "train", "update": update, "phaseIndex": 7,
                    "phaseName": "1024-byte recovery curriculum",
                    "stateLanes": 2, "trainingShardTokens": 1_024,
                    "topologyProfile": "fixed", "timestamp": float(update),
                }
            )
            for update in (3_501, 3_502)
        ) + "\n",
        encoding="utf-8",
    )
    laboratory = Laboratory(tmp_path, run_root=tmp_path / "runs")

    summary = laboratory._discover_runs({})[0]

    assert summary["configuration"]["stateLanes"] == 2
    assert summary["configuration"]["trainingShardTokens"] == 1_024
    assert summary["phaseHistory"][-1] == {
        "index": 7,
        "name": "1024-byte recovery curriculum",
        "startUpdate": 3_500,
        "targetUpdate": 3_502,
        "structure": False,
        "topologyProfile": "fixed",
        "lifecycleProfile": "off",
        "trainingShardTokens": 1_024,
            "stateLanes": 2,
            "gradientClip": 1.0,
            "randomOffsetAuxiliaryWeight": 0.0,
            "randomOffsetAuxiliaryScope": "active_shard",
            "startedAt": 3_501.0,
        "recoveredFromMetrics": True,
    }


def test_run_id_cannot_escape_root(tmp_path: Path) -> None:
    laboratory = Laboratory(tmp_path, run_root=tmp_path / "runs")

    with pytest.raises(ValueError, match="run id"):
        laboratory.metrics("../outside")


def test_launch_is_disabled_by_default(tmp_path: Path) -> None:
    laboratory = Laboratory(tmp_path, run_root=tmp_path / "runs")

    with pytest.raises(PermissionError, match="disabled"):
        laboratory.launch(LaunchSpec("trial", "GPU-example"))


def test_checkpoint_fork_preserves_exact_organism_and_records_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_root = tmp_path / "runs"
    source = run_root / "source"
    source.mkdir(parents=True)
    checkpoint = b"persistent cells, graph, weights, optimizer, rng, and state"
    (source / "latest.pt").write_bytes(checkpoint)
    manifest = {
        "version": 2,
        "runId": "source",
        "organismId": "organism-preserved",
        "pid": 0,
        "phaseHistory": [{"index": 3, "name": "consolidated"}],
        "configuration": {"stateLanes": 16},
    }
    (source / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (source / "metrics.jsonl").write_text(
        json.dumps({"type": "train", "update": 5250}) + "\n",
        encoding="utf-8",
    )
    laboratory = Laboratory(tmp_path, run_root=run_root, control_enabled=True)
    monkeypatch.setattr(laboratory, "_git_commit", lambda: "fork-commit")

    result = laboratory.fork_run(ForkSpec("source", "prune-branch"))

    branch = run_root / "prune-branch"
    branch_manifest = json.loads((branch / "manifest.json").read_text())
    branch_records = [
        json.loads(line) for line in (branch / "metrics.jsonl").read_text().splitlines()
    ]
    digest = hashlib.sha256(checkpoint).hexdigest()
    assert result == {
        "runId": "prune-branch",
        "organismId": "organism-preserved",
        "parentCheckpoint": {"runId": "source", "update": 5250, "sha256": digest},
        "phaseRole": "counterfactual",
        "status": "checkpointed",
    }
    assert (branch / "latest.pt").read_bytes() == checkpoint
    assert (branch / "latest.pt").stat().st_ino != (source / "latest.pt").stat().st_ino
    assert branch_manifest["organismId"] == manifest["organismId"]
    assert branch_manifest["phaseHistory"] == manifest["phaseHistory"]
    assert branch_manifest["parentCheckpoint"] == result["parentCheckpoint"]
    assert branch_manifest["branchRootRunId"] == "source"
    assert branch_manifest["branchDepth"] == 1
    assert branch_manifest["currentRole"] == "counterfactual"
    assert branch_manifest["pid"] == 0
    assert branch_records[-1]["type"] == "branch"
    assert branch_records[-1]["checkpointSha256"] == digest
    assert branch_records[-1]["phaseRole"] == "counterfactual"
    assert json.loads((source / "manifest.json").read_text()) == manifest


def test_checkpoint_fork_rejects_a_running_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "runs" / "source"
    source.mkdir(parents=True)
    (source / "latest.pt").write_bytes(b"state")
    (source / "manifest.json").write_text(
        json.dumps({"organismId": "organism-live", "pid": 42}), encoding="utf-8"
    )
    laboratory = Laboratory(
        tmp_path, run_root=tmp_path / "runs", control_enabled=True
    )
    monkeypatch.setattr(laboratory, "_pid_alive", lambda _: True)

    with pytest.raises(ValueError, match="already running"):
        laboratory.fork_run(ForkSpec("source", "unsafe-branch"))

    assert not (tmp_path / "runs" / "unsafe-branch").exists()


def test_snapshot_advertises_checkpoint_evaluation_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    laboratory = Laboratory(tmp_path, run_root=tmp_path / "runs")
    monkeypatch.setattr(laboratory, "_gpu_snapshot", lambda: ([], []))
    monkeypatch.setattr(laboratory, "_discover_runs", lambda active: [])
    monkeypatch.setattr(laboratory, "_discover_benchmarks", lambda: [])

    capabilities = laboratory.snapshot()["capabilities"]
    assert capabilities["checkpointEvaluation"] is True
    assert capabilities["trainingShardAudit"] is True
    assert capabilities["randomContextAudit"] is True
    assert capabilities["fullCorpusContextAudit"] is True
    assert capabilities["trainingShardCurriculum"] is True
    assert capabilities["persistentDomainExpansion"] is True
    assert capabilities["stateLaneExpansion"] is True
    assert capabilities["stateLaneDomains"] is True
    assert capabilities["maximumStateLanes"] == 512
    assert capabilities["phaseBalancedLaneExpansion"] is True
    assert capabilities["checkpointFork"] is True
    assert capabilities["sameLineageRetry"] is True
    assert capabilities["samePhaseResume"] is True
    assert capabilities["persistentStateTraining"] is True
    assert capabilities["randomOffsetAuxiliary"] is False
    assert capabilities["randomOffsetAuxiliaryScope"] is False
    assert capabilities["tokenizerProfiles"] == ["wordpiece", "byte"]


def test_failed_phase_retry_preserves_checkpoint_command_and_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = tmp_path / "runs" / "persistent"
    run.mkdir(parents=True)
    checkpoint = b"same cells graph weights state optimizer sampler and rng"
    (run / "latest.pt").write_bytes(checkpoint)
    command = [
        "/trusted/python", "-m", "petridish.train_shakespeare",
        "--checkpoint-dir", str(run), "--resume", "--resume-plasticity",
        "--organism-id", "organism-persistent", "--phase-index", "11",
        "--phase-name", "replacement lifecycle", "--updates", "6750",
    ]
    phase_history = [
        {"index": 11, "name": "replacement lifecycle", "startUpdate": 6250}
    ]
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "runId": "persistent", "organismId": "organism-persistent",
                "pid": 0, "command": command, "phaseHistory": phase_history,
            }
        ),
        encoding="utf-8",
    )
    (run / "metrics.jsonl").write_text(
        "\n".join(
            (
                json.dumps({"type": "phase", "update": 6250}),
                json.dumps({"type": "train", "update": 6532}),
                json.dumps({"type": "failure", "failureType": "ValueError"}),
            )
        ) + "\n",
        encoding="utf-8",
    )
    laboratory = Laboratory(
        tmp_path, run_root=tmp_path / "runs", control_enabled=True
    )
    monkeypatch.setattr(
        laboratory, "_gpu_snapshot", lambda: ([{"uuid": "GPU-example"}], [])
    )
    launched: dict[str, object] = {}

    def fake_start(
        run_id: str, gpu_uuid: str, launch_command: list[str], directory: Path
    ) -> SimpleNamespace:
        launched.update(
            run_id=run_id, gpu_uuid=gpu_uuid, command=launch_command,
            directory=directory,
        )
        return SimpleNamespace(pid=1234)

    monkeypatch.setattr(laboratory, "_start_process", fake_start)
    monkeypatch.setattr(laboratory, "_git_commit", lambda: "retry-commit")

    result = laboratory.retry_run(RetrySpec("persistent", "GPU-example"))

    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert launched["command"] == command
    assert launched["directory"] == run
    assert (run / "latest.pt").read_bytes() == checkpoint
    assert manifest["organismId"] == "organism-persistent"
    assert manifest["phaseHistory"] == phase_history
    assert manifest["command"] == command
    assert manifest["retryCount"] == 1
    assert result["organismId"] == "organism-persistent"
    assert result["checkpointSha256"] == hashlib.sha256(checkpoint).hexdigest()
    assert records[-1]["type"] == "retry"
    assert records[-1]["checkpointSha256"] == result["checkpointSha256"]

    summary = laboratory._discover_runs({})[0]
    assert summary["latestFailure"] is None


def test_retry_rejects_any_command_that_can_construct_a_fresh_organism(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = tmp_path / "runs" / "unsafe"
    run.mkdir(parents=True)
    (run / "latest.pt").touch()
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "organismId": "organism-preserved", "pid": 0,
                "command": [
                    "/python", "-m", "petridish.train_shakespeare",
                    "--checkpoint-dir", str(run), "--no-resume",
                    "--organism-id", "organism-preserved",
                ],
            }
        ),
        encoding="utf-8",
    )
    (run / "metrics.jsonl").write_text(
        json.dumps({"type": "failure", "failureType": "RuntimeError"}) + "\n",
        encoding="utf-8",
    )
    laboratory = Laboratory(
        tmp_path, run_root=tmp_path / "runs", control_enabled=True
    )
    monkeypatch.setattr(
        laboratory, "_gpu_snapshot", lambda: ([{"uuid": "GPU-example"}], [])
    )

    with pytest.raises(ValueError, match="same-lineage"):
        laboratory.retry_run(RetrySpec("unsafe", "GPU-example"))


def test_deliberate_stop_resumes_the_same_phase_from_fingerprinted_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = tmp_path / "runs" / "persistent"
    run.mkdir(parents=True)
    checkpoint = b"same organism after deliberate interim audit"
    (run / "latest.pt").write_bytes(checkpoint)
    phase_history = [
        {
            "index": 14, "name": "phase-complete breadth",
            "startUpdate": 8750, "targetUpdate": 11750,
            "structure": False, "topologyProfile": "fixed",
            "lifecycleProfile": "off", "trainingShardTokens": 4096,
            "stateLanes": 96,
        }
    ]
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "runId": "persistent", "organismId": "organism-persistent",
                "pid": 0,
                "command": ["python", "-m", "petridish.train_shakespeare", "--evaluate-only"],
                "phaseHistory": phase_history,
            }
        ),
        encoding="utf-8",
    )
    (run / "metrics.jsonl").write_text(
        "\n".join(
            (
                json.dumps({"type": "phase", "update": 8750}),
                json.dumps({"type": "train", "update": 10020}),
                json.dumps({"type": "training_audit", "update": 10020}),
            )
        ) + "\n",
        encoding="utf-8",
    )
    laboratory = Laboratory(
        tmp_path, run_root=tmp_path / "runs", control_enabled=True
    )
    monkeypatch.setattr(
        laboratory, "_gpu_snapshot", lambda: ([{"uuid": "GPU-example"}], [])
    )
    launched: dict[str, object] = {}

    def fake_start(
        run_id: str, gpu_uuid: str, command: list[str], directory: Path
    ) -> SimpleNamespace:
        launched.update(command=command, directory=directory)
        return SimpleNamespace(pid=5678)

    monkeypatch.setattr(laboratory, "_start_process", fake_start)
    monkeypatch.setattr(laboratory, "_git_commit", lambda: "resume-commit")

    result = laboratory.resume_run(ResumeSpec("persistent", "GPU-example"))

    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    command = launched["command"]
    assert isinstance(command, list)
    assert command[command.index("--updates") + 1] == "11750"
    assert command[command.index("--phase-index") + 1] == "14"
    assert command[command.index("--phase-name") + 1] == "phase-complete breadth"
    assert command[command.index("--organism-id") + 1] == "organism-persistent"
    assert "--resume" in command and "--resume-plasticity" in command
    assert "--evaluate-only" not in command
    assert "--training-shard-tokens" not in command
    assert "--state-lanes" not in command
    assert manifest["phaseHistory"] == phase_history
    assert manifest["command"] == command
    assert manifest["resumeCount"] == 1
    assert (run / "latest.pt").read_bytes() == checkpoint
    assert result["phaseIndex"] == 14
    assert result["targetUpdate"] == 11750
    assert result["checkpointSha256"] == hashlib.sha256(checkpoint).hexdigest()
    assert records[-1]["type"] == "resume"
    assert records[-1]["phaseIndex"] == 14


def test_spec_preserves_single_column_geometry(tmp_path: Path) -> None:
    laboratory = Laboratory(tmp_path, run_root=tmp_path / "runs", control_enabled=True)

    with pytest.raises(ValueError, match="68×68"):
        laboratory._validate_spec(LaunchSpec("trial", "GPU-example", field_size=64))
    with pytest.raises(ValueError, match="68×68"):
        laboratory._validate_spec(
            LaunchSpec("trial", "GPU-example", task="tiny_stories", field_size=64)
        )

    laboratory._validate_spec(
        LaunchSpec("trial", "GPU-example", task="tiny_stories", field_size=68)
    )


def test_laboratory_preserves_named_lifecycle_profile(tmp_path: Path) -> None:
    laboratory = Laboratory(tmp_path, run_root=tmp_path / "runs", control_enabled=True)
    spec = LaunchSpec(
        "trial", "GPU-example", task="tiny_stories", field_size=68,
        lifecycle=True, lifecycle_profile="balanced",
    )

    laboratory._validate_spec(spec)
    command = laboratory._trainer_command(spec, tmp_path / "runs" / "trial")

    assert command[command.index("--lifecycle-profile") + 1] == "balanced"
    assert "--lifecycle" in command


def test_laboratory_can_launch_a_true_fixed_connectome(tmp_path: Path) -> None:
    laboratory = Laboratory(tmp_path, run_root=tmp_path / "runs", control_enabled=True)
    spec = LaunchSpec(
        "trial", "GPU-example", task="tiny_stories", field_size=68,
        lifecycle=False, structure=False,
    )

    command = laboratory._trainer_command(spec, tmp_path / "runs" / "trial")

    assert "--no-lifecycle" in command
    assert "--no-structure" in command


def test_checkpoint_continuation_preserves_run_lineage_and_changes_only_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "runs" / "trial"
    run.mkdir(parents=True)
    (run / "latest.pt").touch()
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "runId": "trial",
                "task": "tiny_stories",
                "architecture": "esn",
                "configuration": {
                    "structure": False, "lifecycleProfile": "off", "updates": 500,
                    "stateLanes": 1, "trainingShardTokens": 2_048,
                    "randomOffsetAuxiliaryWeight": 0.25,
                    "randomOffsetAuxiliaryScope": "full_corpus",
                },
            }
        ),
        encoding="utf-8",
    )
    (run / "metrics.jsonl").write_text(
        "\n".join(
            (
                json.dumps({"type": "train", "update": 500, "loss": 3.5}),
                json.dumps(
                    {
                        "type": "diagnostic", "update": 500,
                        "cumulativeGrownEdges": 320,
                        "cumulativePrunedEdges": 448,
                        "cumulativeBirths": 3, "cumulativeDeaths": 5,
                    }
                ),
            )
        ) + "\n",
        encoding="utf-8",
    )
    laboratory = Laboratory(
        tmp_path, run_root=tmp_path / "runs", control_enabled=True
    )
    monkeypatch.setattr(
        laboratory, "_gpu_snapshot",
        lambda: ([{"uuid": "GPU-example"}], []),
    )
    launched: dict[str, object] = {}

    def fake_start(
        run_id: str, gpu_uuid: str, command: list[str], directory: Path
    ) -> SimpleNamespace:
        launched.update(
            run_id=run_id, gpu_uuid=gpu_uuid, command=command, directory=directory
        )
        return SimpleNamespace(pid=1234)

    monkeypatch.setattr(laboratory, "_start_process", fake_start)
    monkeypatch.setattr(laboratory, "_git_commit", lambda: "phase-commit")

    result = laboratory.continue_run(
        ContinueSpec(
            "trial", "GPU-example", additional_updates=1_000,
            structure=True, topology_profile="prune_only", lifecycle_profile="off",
            phase_role="canonical",
            training_shard_tokens=8_192,
            state_lanes=16,
            gradient_clip=5.0,
            max_grown_per_generation=64,
            axon_growth_cost=0.08,
            axon_growth_energy_reserve=0.25,
            new_axon_initial_utility=0,
        )
    )

    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    command = launched["command"]
    checkpoint_sha256 = hashlib.sha256(b"").hexdigest()
    assert isinstance(command, list)
    assert result["runId"] == "trial"
    assert result["organismId"] == manifest["organismId"]
    assert result["checkpointSha256"] == checkpoint_sha256
    assert result["phaseRole"] == "canonical"
    assert manifest["lastContinuationCheckpointSha256"] == checkpoint_sha256
    assert manifest["currentRole"] == "canonical"
    assert manifest["configuration"]["updates"] == 1_500
    assert manifest["configuration"]["structure"] is True
    assert manifest["configuration"]["topologyProfile"] == "prune_only"
    assert manifest["configuration"]["trainingShardTokens"] == 8_192
    assert manifest["configuration"]["stateLanes"] == 16
    assert manifest["configuration"]["gradientClip"] == 5.0
    assert manifest["configuration"]["maxGrownPerGeneration"] == 64
    assert manifest["configuration"]["axonGrowthCost"] == 0.08
    assert manifest["configuration"]["axonGrowthEnergyReserve"] == 0.25
    assert manifest["configuration"]["newAxonInitialUtility"] == 0
    assert manifest["configuration"]["randomOffsetAuxiliaryWeight"] == 0
    assert manifest["configuration"]["randomOffsetAuxiliaryScope"] == "full_corpus"
    assert manifest["phaseHistory"][-1]["topologyProfile"] == "prune_only"
    assert manifest["phaseHistory"][-1]["role"] == "canonical"
    assert manifest["phaseHistory"][-1]["trainingShardTokens"] == 8_192
    assert manifest["phaseHistory"][-1]["stateLanes"] == 16
    assert manifest["phaseHistory"][-1]["gradientClip"] == 5.0
    assert manifest["phaseHistory"][-1]["maxGrownPerGeneration"] == 64
    assert manifest["phaseHistory"][-1]["axonGrowthCost"] == 0.08
    assert manifest["phaseHistory"][-1]["axonGrowthEnergyReserve"] == 0.25
    assert manifest["phaseHistory"][-1]["newAxonInitialUtility"] == 0
    assert manifest["phaseHistory"][-1]["randomOffsetAuxiliaryWeight"] == 0
    assert manifest["phaseHistory"][-1]["randomOffsetAuxiliaryScope"] == "full_corpus"
    assert manifest["phaseHistory"][-1]["startGrownEdges"] == 320
    assert manifest["phaseHistory"][-1]["startPrunedEdges"] == 448
    assert manifest["phaseHistory"][-1]["startBirths"] == 3
    assert manifest["phaseHistory"][-1]["startDeaths"] == 5
    assert manifest["phaseHistory"][-1]["sourceCheckpointSha256"] == checkpoint_sha256
    assert [phase["startUpdate"] for phase in manifest["phaseHistory"]] == [0, 500]
    assert command[command.index("--updates") + 1] == "1500"
    assert "--resume-plasticity" in command
    assert "--structure" in command
    assert command[command.index("--topology-profile") + 1] == "prune_only"
    assert command[command.index("--training-shard-tokens") + 1] == "8192"
    assert command[command.index("--state-lanes") + 1] == "16"
    assert command[command.index("--gradient-clip") + 1] == "5.0"
    assert command[command.index("--max-grown-per-generation") + 1] == "64"
    assert command[command.index("--axon-growth-cost") + 1] == "0.08"
    assert command[command.index("--axon-growth-energy-reserve") + 1] == "0.25"
    assert command[command.index("--new-axon-initial-utility") + 1] == "0"
    assert command[command.index("--random-offset-auxiliary-weight") + 1] == "0.0"
    assert "--random-offset-auxiliary-scope" not in command
    assert "--no-resume" not in command
    assert records[-1]["type"] == "phase"
    assert records[-1]["organismId"] == manifest["organismId"]
    assert records[-1]["phaseRole"] == "canonical"
    assert records[-1]["trainingShardTokens"] == 8_192
    assert records[-1]["stateLanes"] == 16
    assert records[-1]["gradientClip"] == 5.0
    assert records[-1]["maxGrownPerGeneration"] == 64
    assert records[-1]["axonGrowthCost"] == 0.08
    assert records[-1]["axonGrowthEnergyReserve"] == 0.25
    assert records[-1]["newAxonInitialUtility"] == 0
    assert records[-1]["randomOffsetAuxiliaryWeight"] == 0
    assert records[-1]["randomOffsetAuxiliaryScope"] == "full_corpus"
    assert records[-1]["startGrownEdges"] == 320
    assert records[-1]["startPrunedEdges"] == 448
    assert records[-1]["sourceCheckpointSha256"] == checkpoint_sha256


def test_curriculum_breadth_requires_append_only_lanes_and_never_shrinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = tmp_path / "runs" / "trial"
    run.mkdir(parents=True)
    (run / "latest.pt").touch()
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "runId": "trial", "organismId": "organism-preserved",
                "task": "tiny_stories", "pid": 0,
                "configuration": {
                    "contextLength": 64, "trainingShardTokens": 2_048,
                    "stateLanes": 16, "streamMode": "continuous",
                },
                "phaseHistory": [{"index": 3, "name": "2k"}],
            }
        ),
        encoding="utf-8",
    )
    (run / "metrics.jsonl").write_text(
        json.dumps(
            {
                "type": "train", "update": 100, "phaseIndex": 3,
                "trainingShardTokens": 2_048, "stateLanes": 16,
            }
        ) + "\n",
        encoding="utf-8",
    )
    laboratory = Laboratory(
        tmp_path, run_root=tmp_path / "runs", control_enabled=True
    )
    monkeypatch.setattr(
        laboratory, "_gpu_snapshot", lambda: ([{"uuid": "GPU-example"}], [])
    )

    with pytest.raises(ValueError, match="gradient clip"):
        laboratory.continue_run(
            ContinueSpec(
                "trial", "GPU-example", gradient_clip=100.1,
                structure=False, topology_profile="fixed",
            )
        )

    with pytest.raises(ValueError, match="growth budget"):
        laboratory.continue_run(
            ContinueSpec(
                "trial", "GPU-example", max_grown_per_generation=4_097,
                structure=False, topology_profile="fixed",
            )
        )

    with pytest.raises(ValueError, match="axon growth cost"):
        laboratory.continue_run(
            ContinueSpec(
                "trial", "GPU-example", axon_growth_cost=1.01,
                structure=False, topology_profile="fixed",
            )
        )

    with pytest.raises(ValueError, match="energy reserve"):
        laboratory.continue_run(
            ContinueSpec(
                "trial", "GPU-example", axon_growth_energy_reserve=-0.01,
                structure=False, topology_profile="fixed",
            )
        )

    with pytest.raises(ValueError, match="new axon utility"):
        laboratory.continue_run(
            ContinueSpec(
                "trial", "GPU-example", new_axon_initial_utility=0.101,
                structure=False, topology_profile="fixed",
            )
        )

    with pytest.raises(ValueError, match="disposable cold-context"):
        laboratory.continue_run(
            ContinueSpec(
                "trial", "GPU-example", random_offset_auxiliary_weight=10.1,
                structure=False, topology_profile="fixed",
            )
        )

    with pytest.raises(ValueError, match="auxiliary scope"):
        laboratory.continue_run(
            ContinueSpec(
                "trial", "GPU-example", random_offset_auxiliary_scope="unknown",
                structure=False, topology_profile="fixed",
            )
        )

    with pytest.raises(ValueError, match="requires appended lanes"):
        laboratory.continue_run(
            ContinueSpec(
                "trial", "GPU-example", training_shard_tokens=4_096,
                state_lanes=16, structure=False, topology_profile="fixed",
            )
        )
    with pytest.raises(ValueError, match="cannot shrink"):
        laboratory.continue_run(
            ContinueSpec(
                "trial", "GPU-example", training_shard_tokens=1_024,
                state_lanes=32, structure=False, topology_profile="fixed",
            )
        )

    launched: dict[str, object] = {}

    def fake_start(
        run_id: str, gpu_uuid: str, command: list[str], directory: Path
    ) -> SimpleNamespace:
        launched.update(command=command)
        return SimpleNamespace(pid=1234)

    monkeypatch.setattr(laboratory, "_start_process", fake_start)
    monkeypatch.setattr(laboratory, "_git_commit", lambda: "domain-expansion")
    laboratory.continue_run(
        ContinueSpec(
            "trial", "GPU-example", training_shard_tokens=4_096,
            expand_existing_lane_domains=True, state_lanes=16,
            structure=False, topology_profile="fixed",
        )
    )
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    command = launched["command"]
    assert isinstance(command, list)
    assert "--expand-existing-lane-domains" in command
    assert manifest["phaseHistory"][-1]["expandedExistingLaneDomains"] is True
    assert manifest["configuration"]["expandedExistingLaneDomains"] is True


def test_continuation_recovers_phase_and_curriculum_from_latest_checkpoint_metric(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "runs" / "trial"
    run.mkdir(parents=True)
    (run / "latest.pt").touch()
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "runId": "trial",
                "organismId": "organism-preserved",
                "task": "tiny_stories",
                "configuration": {
                    "updates": 3_500,
                    "stateLanes": 1,
                    "trainingShardTokens": 2_048,
                },
                "phaseHistory": [
                    {
                        "index": 6, "name": "stale manifest phase",
                        "startUpdate": 3_000, "targetUpdate": 3_500,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (run / "metrics.jsonl").write_text(
        json.dumps(
            {
                "type": "train", "update": 4_250, "phaseIndex": 7,
                "trainingShardTokens": 1_024, "stateLanes": 2,
            }
        ) + "\n",
        encoding="utf-8",
    )
    laboratory = Laboratory(
        tmp_path, run_root=tmp_path / "runs", control_enabled=True
    )
    monkeypatch.setattr(
        laboratory, "_gpu_snapshot", lambda: ([{"uuid": "GPU-example"}], [])
    )
    monkeypatch.setattr(
        laboratory, "_start_process",
        lambda *_args: SimpleNamespace(pid=1234),
    )

    with pytest.raises(ValueError, match="cannot discard"):
        laboratory.continue_run(
            ContinueSpec(
                "trial", "GPU-example", additional_updates=100,
                structure=False, topology_profile="fixed", lifecycle_profile="off",
                state_lanes=1,
            )
        )

    result = laboratory.continue_run(
        ContinueSpec(
            "trial", "GPU-example", additional_updates=100,
            structure=False, topology_profile="fixed", lifecycle_profile="off",
            state_lanes=16,
        )
    )

    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    command = manifest["command"]
    assert result["organismId"] == "organism-preserved"
    assert result["phaseIndex"] == 8
    assert manifest["configuration"]["updates"] == 4_350
    assert manifest["configuration"]["trainingShardTokens"] == 1_024
    assert manifest["configuration"]["stateLanes"] == 16
    assert manifest["phaseHistory"][-1]["index"] == 8
    assert manifest["phaseHistory"][-1]["trainingShardTokens"] == 1_024
    assert "--training-shard-tokens" not in command
    assert command[command.index("--state-lanes") + 1] == "16"


def test_checkpoint_evaluation_is_read_only_and_keeps_the_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "runs" / "trial"
    run.mkdir(parents=True)
    (run / "latest.pt").touch()
    phase_history = [
        {
            "index": 2, "name": "adaptive topology", "startUpdate": 1_000,
            "targetUpdate": 1_500, "structure": True, "lifecycleProfile": "off",
        }
    ]
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "runId": "trial", "organismId": "organism-test",
                "phaseHistory": phase_history,
            }
        ),
        encoding="utf-8",
    )
    laboratory = Laboratory(
        tmp_path, run_root=tmp_path / "runs", control_enabled=True
    )
    monkeypatch.setattr(
        laboratory, "_gpu_snapshot", lambda: ([{"uuid": "GPU-example"}], [])
    )
    launched: dict[str, object] = {}

    def fake_start(
        run_id: str, gpu_uuid: str, command: list[str], directory: Path
    ) -> SimpleNamespace:
        launched.update(command=command)
        return SimpleNamespace(pid=4321)

    monkeypatch.setattr(laboratory, "_start_process", fake_start)
    monkeypatch.setattr(laboratory, "_git_commit", lambda: "eval-commit")

    result = laboratory.evaluate_run(
        EvaluateSpec(
            "trial", "GPU-example", state_horizons=True,
            evaluation_split="training",
        )
    )

    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    command = launched["command"]
    assert isinstance(command, list)
    assert result["status"] == "evaluating"
    assert "--evaluate-only" in command
    assert "--state-horizon-eval" in command
    assert command[command.index("--evaluation-split") + 1] == "training"
    assert command[command.index("--eval-batches") + 1] == "16"
    assert "--resume-plasticity" not in command
    assert command[command.index("--organism-id") + 1] == "organism-test"
    assert command[command.index("--phase-index") + 1] == "2"
    assert manifest["phaseHistory"] == phase_history

    random_context_command = laboratory._evaluation_command(
        run, organism_id="organism-test", phase_index=2,
        phase_name="adaptive topology", state_horizons=False,
        evaluation_split="random_context", trajectory_lane=None,
    )
    assert random_context_command[
        random_context_command.index("--evaluation-split") + 1
    ] == "random_context"
    assert "--resume-plasticity" not in random_context_command

    full_corpus_command = laboratory._evaluation_command(
        run, organism_id="organism-test", phase_index=2,
        phase_name="adaptive topology", state_horizons=False,
        evaluation_split="full_corpus_context", trajectory_lane=None,
    )
    assert full_corpus_command[
        full_corpus_command.index("--evaluation-split") + 1
    ] == "full_corpus_context"


def test_checkpoint_evaluation_selects_one_saved_trajectory_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "runs" / "trial"
    run.mkdir(parents=True)
    (run / "latest.pt").touch()
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "runId": "trial", "organismId": "organism-test",
                "phaseHistory": [{"index": 3, "name": "mixed domains"}],
            }
        ),
        encoding="utf-8",
    )
    laboratory = Laboratory(
        tmp_path, run_root=tmp_path / "runs", control_enabled=True
    )
    monkeypatch.setattr(
        laboratory, "_gpu_snapshot", lambda: ([{"uuid": "GPU-example"}], [])
    )
    launched: dict[str, object] = {}

    def fake_start(
        run_id: str, gpu_uuid: str, command: list[str], directory: Path
    ) -> SimpleNamespace:
        launched["command"] = command
        return SimpleNamespace(pid=4321)

    monkeypatch.setattr(laboratory, "_start_process", fake_start)
    monkeypatch.setattr(laboratory, "_git_commit", lambda: "eval-commit")

    laboratory.evaluate_run(
        EvaluateSpec(
            "trial", "GPU-example", evaluation_split="trajectory",
            trajectory_lane=16,
        )
    )

    command = launched["command"]
    assert isinstance(command, list)
    assert command[command.index("--evaluation-split") + 1] == "trajectory"
    assert command[command.index("--trajectory-lane") + 1] == "16"

    with pytest.raises(ValueError, match="requires the trajectory"):
        laboratory._evaluation_command(
            run, organism_id="organism-test", phase_index=3,
            phase_name="mixed domains", state_horizons=False,
            evaluation_split="validation", trajectory_lane=0,
        )


def test_laboratory_preserves_bounded_learning_rate_scale(tmp_path: Path) -> None:
    laboratory = Laboratory(tmp_path, run_root=tmp_path / "runs", control_enabled=True)
    spec = LaunchSpec(
        "trial", "GPU-example", task="tiny_stories", field_size=68,
        learning_rate_scale=0.25,
    )

    laboratory._validate_spec(spec)
    command = laboratory._trainer_command(spec, tmp_path / "runs" / "trial")

    assert command[command.index("--learning-rate-scale") + 1] == "0.25"
    with pytest.raises(ValueError, match="learning-rate scale"):
        laboratory._validate_spec(
            LaunchSpec("invalid", "GPU-example", learning_rate_scale=0.0)
        )


def test_laboratory_preserves_bounded_broadcast_gain(tmp_path: Path) -> None:
    laboratory = Laboratory(tmp_path, run_root=tmp_path / "runs", control_enabled=True)
    spec = LaunchSpec(
        "trial", "GPU-example", task="tiny_stories", field_size=68,
        message_steps=16, broadcast_gain=0.0,
    )

    laboratory._validate_spec(spec)
    command = laboratory._trainer_command(spec, tmp_path / "runs" / "trial")

    assert command[command.index("--broadcast-gain") + 1] == "0.0"
    with pytest.raises(ValueError, match="broadcast gain"):
        laboratory._validate_spec(
            LaunchSpec("invalid", "GPU-example", broadcast_gain=2.1)
        )


def test_laboratory_preserves_token_vocabulary_curriculum(tmp_path: Path) -> None:
    laboratory = Laboratory(tmp_path, run_root=tmp_path / "runs", control_enabled=True)
    spec = LaunchSpec(
        "trial", "GPU-example", task="tiny_stories", field_size=68,
        vocabulary_size=128,
    )

    laboratory._validate_spec(spec)
    command = laboratory._trainer_command(spec, tmp_path / "runs" / "trial")

    assert command[command.index("--vocabulary-size") + 1] == "128"
    with pytest.raises(ValueError, match="vocabulary size"):
        laboratory._validate_spec(
            LaunchSpec("invalid", "GPU-example", vocabulary_size=100)
        )


def test_laboratory_enforces_byte_complete_tokenizer_contract(tmp_path: Path) -> None:
    laboratory = Laboratory(tmp_path, run_root=tmp_path / "runs", control_enabled=True)
    spec = LaunchSpec(
        "trial", "GPU-example", task="tiny_stories", field_size=68,
        vocabulary_size=256, tokenizer_profile="byte",
    )

    laboratory._validate_spec(spec)
    command = laboratory._trainer_command(spec, tmp_path / "runs" / "trial")

    assert command[command.index("--tokenizer-profile") + 1] == "byte"
    assert command[command.index("--vocabulary-size") + 1] == "256"
    with pytest.raises(ValueError, match="256-token"):
        laboratory._validate_spec(
            LaunchSpec(
                "invalid", "GPU-example", task="tiny_stories",
                vocabulary_size=128, tokenizer_profile="byte",
            )
        )


def test_laboratory_records_continuous_experience_or_cold_control(tmp_path: Path) -> None:
    laboratory = Laboratory(tmp_path, run_root=tmp_path / "runs", control_enabled=True)
    spec = LaunchSpec(
        "trial", "GPU-example", task="tiny_stories", field_size=68,
        stream_mode="continuous", state_retention=0.9, state_lanes=2,
    )

    command = laboratory._trainer_command(spec, tmp_path / "runs" / "trial")

    assert command[command.index("--stream-mode") + 1] == "continuous"
    assert command[command.index("--state-retention") + 1] == "0.9"
    assert command[command.index("--state-lanes") + 1] == "2"
    with pytest.raises(ValueError, match="stream mode"):
        laboratory._validate_spec(
            LaunchSpec("invalid", "GPU-example", stream_mode="reset-everything")
        )
    with pytest.raises(ValueError, match="state retention"):
        laboratory._validate_spec(
            LaunchSpec("invalid", "GPU-example", state_retention=1.1)
        )
    with pytest.raises(ValueError, match="state lanes"):
        laboratory._validate_spec(
            LaunchSpec("invalid", "GPU-example", state_lanes=513)
        )
    laboratory._validate_spec(
        LaunchSpec("valid", "GPU-example", state_lanes=512)
    )


def test_laboratory_records_prune_only_without_disabling_structure(tmp_path: Path) -> None:
    laboratory = Laboratory(tmp_path, run_root=tmp_path / "runs", control_enabled=True)
    spec = LaunchSpec(
        "trial", "GPU-example", task="tiny_stories", field_size=68,
        topology_profile="prune_only",
    )

    laboratory._validate_spec(spec)
    command = laboratory._trainer_command(spec, tmp_path / "runs" / "trial")

    assert command[command.index("--topology-profile") + 1] == "prune_only"
    assert "--structure" in command
    with pytest.raises(ValueError, match="topology profile"):
        laboratory._validate_spec(
            LaunchSpec("invalid", "GPU-example", topology_profile="regrow-everything")
        )
    with pytest.raises(ValueError, match="phase role"):
        laboratory.continue_run(
            ContinueSpec(
                "invalid", "GPU-example", phase_role="replacement-organism"
            )
        )


def test_legacy_lifecycle_flag_resolves_to_recorded_baseline(tmp_path: Path) -> None:
    laboratory = Laboratory(tmp_path, run_root=tmp_path / "runs", control_enabled=True)
    spec = LaunchSpec(
        "trial", "GPU-example", task="tiny_stories", field_size=68,
        lifecycle=True,
    )

    command = laboratory._trainer_command(spec, tmp_path / "runs" / "trial")

    assert command[command.index("--lifecycle-profile") + 1] == "baseline"


def test_explicit_profile_is_authoritative_over_compatibility_flag(tmp_path: Path) -> None:
    laboratory = Laboratory(tmp_path, run_root=tmp_path / "runs", control_enabled=True)
    spec = LaunchSpec(
        "trial", "GPU-example", task="tiny_stories", field_size=68,
        lifecycle=False, lifecycle_profile="balanced",
    )

    command = laboratory._trainer_command(spec, tmp_path / "runs" / "trial")

    assert command[command.index("--lifecycle-profile") + 1] == "balanced"
    assert "--lifecycle" in command


def test_discovery_summarizes_latest_train_and_evaluation(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "trial"
    run.mkdir(parents=True)
    (run / "latest.pt").touch()
    (run / "manifest.json").write_text(
        json.dumps({"task": "tiny_shakespeare", "architecture": "gru"}), encoding="utf-8"
    )
    (run / "metrics.jsonl").write_text(
        "\n".join(
            (
                json.dumps({"type": "train", "update": 10, "loss": 3.5}),
                json.dumps({"type": "diagnostic", "update": 10, "edgeCount": 812}),
                json.dumps({"type": "held_out", "update": 10, "loss": 3.6}),
            )
        ),
        encoding="utf-8",
    )
    laboratory = Laboratory(tmp_path, run_root=tmp_path / "runs")

    summary = laboratory._discover_runs({})[0]

    assert summary["status"] == "checkpointed"
    assert summary["latestTrain"]["loss"] == 3.5
    assert summary["latestHeldOut"]["loss"] == 3.6
    assert summary["latestDiagnostics"]["edgeCount"] == 812


def test_zombie_trainer_is_not_reported_as_alive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    process = tmp_path / "123"
    process.mkdir()
    (process / "stat").write_text(
        "123 (python trainer) Z 1 2 3 4\n", encoding="utf-8"
    )
    kill_called = False

    def unexpected_kill(_pid: int, _signal: int) -> None:
        nonlocal kill_called
        kill_called = True

    monkeypatch.setattr("petridish.laboratory.os.kill", unexpected_kill)

    assert not Laboratory._pid_alive(123, proc_root=tmp_path)
    assert not kill_called


def test_nonfinite_ended_run_is_reported_as_failed(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "diverged"
    run.mkdir(parents=True)
    (run / "latest.pt").touch()
    (run / "metrics.jsonl").write_text(
        json.dumps({"type": "train", "update": 40, "loss": float("nan")}) + "\n",
        encoding="utf-8",
    )

    summary = Laboratory(tmp_path, run_root=tmp_path / "runs")._discover_runs({})[0]

    assert summary["status"] == "failed"


def test_explicit_trainer_failure_is_reported_before_a_checkpoint(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "oom"
    run.mkdir(parents=True)
    failure = {
        "type": "failure", "failureType": "OutOfMemoryError",
        "failureMessage": "CUDA out of memory",
    }
    (run / "metrics.jsonl").write_text(json.dumps(failure) + "\n", encoding="utf-8")

    summary = Laboratory(tmp_path, run_root=tmp_path / "runs")._discover_runs({})[0]

    assert summary["status"] == "failed"
    assert summary["latestFailure"] == failure


def test_snapshot_discovers_bounded_benchmark_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark_root = tmp_path / "benchmarks"
    benchmark_root.mkdir()
    (benchmark_root / "recall-gru.json").write_text(
        json.dumps(
            {
                "task": "associative_recall",
                "profile": "compact24",
                "architecture": "gru",
                "recallMode": "fixed_2",
                "seed": 11,
                "steps": 40,
                "seconds": 9.5,
                "status": "complete",
                "completedSteps": 40,
                "peakCudaAllocatedGiB": 1.25,
                "messageSteps": 12,
                "broadcastGain": 0.0,
                "learningRateScale": 0.25,
                "positionSignal": "none",
                "positionPhaseAugmentation": True,
                "firstTargetLossWeight": 4.0,
                "autoregressiveFeedbackProbability": 0.25,
                "autoregressiveFeedbackWarmup": 600,
                "autoregressiveFeedbackMode": "straight_through",
                "autoregressiveFeedbackTemperature": 0.8,
                "batchSize": 4,
                "ampMode": "bfloat16",
                "cudaAllocatorConfig": "expandable_segments:True",
                "outputCount": 64,
                "sequenceLength": 2,
                "dependencyTokens": 1,
                "contextReachableOutputs": 64,
                "chanceAccuracy": 0.125,
                "finalGraphAudit": {
                    "referenceAccuracy": 0.75,
                    "silencedAccuracyDelta": 0.50,
                    "sourceRotatedAccuracyDelta": 0.45,
                },
                "freeRunningAudit": {
                    "split": "held_out_rule_pairs",
                    "cases": 32,
                    "tokenAccuracy": 0.625,
                    "sequenceAccuracy": 0.25,
                    "invalidTokenRate": 0.0,
                },
                "splitProvenance": {
                    "kind": "held_out_rule_pair_composition",
                    "trainingStateCount": 96,
                    "heldOutStateCount": 32,
                    "stateOverlap": 0,
                },
                "checkpoints": [
                    {"update": 20, "heldOutAccuracy": 0.75, "recallPairs": 1},
                    {"update": 40, "heldOutAccuracy": 0.5, "recallPairs": 2},
                ],
            }
        ),
        encoding="utf-8",
    )
    laboratory = Laboratory(tmp_path, benchmark_root=benchmark_root)
    monkeypatch.setattr(laboratory, "_gpu_snapshot", lambda: ([], []))

    benchmark = laboratory.snapshot()["benchmarks"][0]

    assert benchmark["id"] == "recall-gru"
    assert benchmark["architecture"] == "gru"
    assert benchmark["recallMode"] == "fixed_2"
    assert benchmark["completedSteps"] == 40
    assert benchmark["peakCudaAllocatedGiB"] == 1.25
    assert benchmark["messageSteps"] == 12
    assert benchmark["broadcastGain"] == 0.0
    assert benchmark["learningRateScale"] == 0.25
    assert benchmark["positionSignal"] == "none"
    assert benchmark["positionPhaseAugmentation"] is True
    assert benchmark["firstTargetLossWeight"] == 4.0
    assert benchmark["autoregressiveFeedbackProbability"] == 0.25
    assert benchmark["autoregressiveFeedbackWarmup"] == 600
    assert benchmark["autoregressiveFeedbackMode"] == "straight_through"
    assert benchmark["autoregressiveFeedbackTemperature"] == 0.8
    assert benchmark["batchSize"] == 4
    assert benchmark["ampMode"] == "bfloat16"
    assert benchmark["cudaAllocatorConfig"] == "expandable_segments:True"
    assert benchmark["outputCount"] == 64
    assert benchmark["sequenceLength"] == 2
    assert benchmark["dependencyTokens"] == 1
    assert benchmark["contextReachableOutputs"] == 64
    assert benchmark["chanceAccuracy"] == 0.125
    assert benchmark["finalGraphAudit"]["silencedAccuracyDelta"] == 0.50
    assert benchmark["freeRunningAudit"]["tokenAccuracy"] == 0.625
    assert benchmark["splitProvenance"]["stateOverlap"] == 0
    assert benchmark["checkpoints"][-1]["recallPairs"] == 2


def test_running_benchmark_is_visible_before_first_checkpoint(tmp_path: Path) -> None:
    benchmark_root = tmp_path / "benchmarks"
    benchmark_root.mkdir()
    (benchmark_root / "running.json").write_text(
        json.dumps(
            {
                "task": "associative_recall", "architecture": "gru",
                "status": "running", "completedSteps": 0, "checkpoints": [],
            }
        ),
        encoding="utf-8",
    )

    benchmark = Laboratory(
        tmp_path, benchmark_root=benchmark_root
    )._discover_benchmarks()[0]

    assert benchmark["status"] == "running"
    assert benchmark["checkpoints"] == []


def test_failed_benchmark_is_visible_before_first_checkpoint(tmp_path: Path) -> None:
    benchmark_root = tmp_path / "benchmarks"
    benchmark_root.mkdir()
    (benchmark_root / "failed.json").write_text(
        json.dumps(
            {
                "task": "token_stream", "architecture": "gru",
                "status": "failed", "completedSteps": 0, "checkpoints": [],
                "failureType": "OutOfMemoryError",
                "failureMessage": "CUDA out of memory",
            }
        ),
        encoding="utf-8",
    )

    benchmark = Laboratory(
        tmp_path, benchmark_root=benchmark_root
    )._discover_benchmarks()[0]

    assert benchmark["status"] == "failed"
    assert benchmark["failureType"] == "OutOfMemoryError"
    assert benchmark["failureMessage"] == "CUDA out of memory"
    assert benchmark["checkpoints"] == []
