"""Runs the real Strands Agent/Swarm stack offline, with only the model faked."""

from __future__ import annotations

import json
from pathlib import Path

from aidlc_runner.agents.executor import create_executor
from aidlc_runner.agents.simulator import create_simulator
from aidlc_runner.config import RunnerConfig
from aidlc_runner.metrics import MetricsCollector
from aidlc_runner.progress import AgentProgressHandler, SwarmProgressHook
from strands.models.model import Model
from strands.multiagent import Swarm


class ScriptedModel(Model):
    """Replays a list of turns: a string is final text, a tuple is a tool call."""

    def __init__(self, turns: list) -> None:
        self.turns = list(turns)
        self.tool_names: set[str] = set()

    def update_config(self, **model_config) -> None:
        pass

    def get_config(self) -> dict:
        return {}

    async def structured_output(self, *args, **kwargs):
        raise NotImplementedError
        yield

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.tool_names = {spec["name"] for spec in tool_specs or []}
        turn = self.turns.pop(0)
        yield {"messageStart": {"role": "assistant"}}
        if isinstance(turn, str):
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": turn}}}
            stop_reason = "end_turn"
        else:
            name, args = turn
            tool_use = {"name": name, "toolUseId": f"id-{len(self.turns)}"}
            yield {"contentBlockStart": {"start": {"toolUse": tool_use}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(args)}}}}
            stop_reason = "tool_use"
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": stop_reason}}
        yield {
            "metadata": {
                "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
                "metrics": {"latencyMs": 1},
            }
        }


def test_swarm_runs_tools_handoff_hooks_and_metrics(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    rules_dir = tmp_path / "aidlc-rules"
    rules_dir.mkdir()

    config = RunnerConfig()
    collector = MetricsCollector(config)
    executor_handler = AgentProgressHandler("executor", collector=collector)
    executor = create_executor(
        run_folder=tmp_path,
        rules_dir=rules_dir,
        model_config=config.models.executor,
        aws_region="us-east-1",
        callback_handler=executor_handler,
    )
    simulator = create_simulator(
        run_folder=tmp_path,
        vision_content="vision",
        model_config=config.models.simulator,
        aws_region="us-east-1",
        callback_handler=AgentProgressHandler("simulator", collector=collector),
    )
    executor.model = ScriptedModel([
        ("write_file", {"path": "workspace/app.py", "content": "x = 1\n"}),
        ("handoff_to_agent", {"agent_name": "simulator", "message": "please review"}),
        "handing off",
    ])
    simulator.model = ScriptedModel(["approved"])

    swarm = Swarm(
        [executor, simulator],
        entry_point=executor,
        max_handoffs=5,
        max_iterations=5,
        execution_timeout=30,
        node_timeout=30,
        repetitive_handoff_detection_window=5,
        repetitive_handoff_min_unique_agents=2,
    )
    swarm.hooks.add_hook(SwarmProgressHook(collector=collector))
    result = swarm("begin")

    assert str(result.status) == "Status.COMPLETED"
    assert [node.node_id for node in result.node_history] == ["executor", "simulator"]
    assert (tmp_path / "workspace" / "app.py").read_text() == "x = 1\n"
    assert {"read_file", "write_file", "load_rule", "run_command"} <= executor.model.tool_names
    assert executor_handler.tool_count == 2

    metrics = collector.build_metrics(result, tmp_path)
    assert metrics["handoff_patterns"]["sequence"] == ["executor", "simulator"]
    assert metrics["tokens"]["per_agent"]["simulator"]["input_tokens"] == 10
    assert metrics["context_size"]["per_agent"]["executor"]["sample_count"] >= 2
