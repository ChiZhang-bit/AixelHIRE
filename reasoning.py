"""Question-adaptive operator routing, optimization, and execution for AixelHIRE."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from retrieval.coarse_to_fine import RetrievalResult

OPERATORS = {"filter", "extract", "aggregate", "answer"}


class LLM(Protocol):
    def text(self, prompt: str) -> str: ...
    def json(self, prompt: str) -> Any: ...


@dataclass
class Evidence:
    id: str
    content: Any
    schema: list[str] = field(default_factory=list)
    modality: str = "unknown"
    token_length: int = 0
    distance: float = 0.0


@dataclass
class PlanNode:
    id: str
    operator: str
    instruction: str = ""
    inputs: list[str] = field(default_factory=list)
    threshold: float | None = None


@dataclass
class ExecutionPlan:
    nodes: list[PlanNode]

    @classmethod
    def from_value(cls, value: dict[str, Any]) -> "ExecutionPlan":
        return cls([PlanNode(**node) for node in value.get("nodes", [])])


@dataclass
class OptimizedStep:
    kind: str
    node_ids: list[str]


@dataclass
class OptimizedPlan:
    plan: ExecutionPlan
    steps: list[OptimizedStep]


class PromptLLM:
    def __init__(self, model: str, temperature: float = 0.1, backend: str = "openai"):
        if backend not in {"openai", "local"}:
            raise ValueError("backend must be 'openai' or 'local'")
        self.model, self.temperature, self.backend = model, temperature, backend

    def text(self, prompt: str) -> str:
        if self.backend == "local":
            from utils.request_gpt import request_local_llm
            return request_local_llm(prompt, model=self.model, temperature=self.temperature)
        from utils.request_gpt import request_gpt_chat_openai
        return request_gpt_chat_openai(prompt, model=self.model, temperature=self.temperature)

    def json(self, prompt: str) -> Any:
        if self.backend == "local":
            raw = self.text(prompt).strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            return json.loads(raw)
        from utils.request_gpt import request_gpt_json_openai
        return request_gpt_json_openai(prompt, model=self.model, temperature=self.temperature)


def validate_plan(plan: ExecutionPlan) -> list[str]:
    """Return structural and operator errors found in an execution plan."""
    errors: list[str] = []
    ids = [node.id for node in plan.nodes]
    if len(ids) != len(set(ids)):
        errors.append("Node ids must be unique")
    if not plan.nodes or plan.nodes[-1].operator != "answer" or sum(n.operator == "answer" for n in plan.nodes) != 1:
        errors.append("Exactly one answer node must terminate the plan")
    for position, node in enumerate(plan.nodes):
        if node.operator not in OPERATORS:
            errors.append(f"Unknown operator: {node.operator}")
        if node.operator == "filter" and position != 0:
            errors.append("Filter, when present, must be first")
        for dependency in node.inputs:
            if dependency not in ids[:position]:
                errors.append(f"{node.id} has a missing or forward dependency: {dependency}")
        if node.operator == "aggregate" and node.inputs:
            producers = {n.id: n.operator for n in plan.nodes[:position]}
            if any(producers[dependency] not in {"extract", "aggregate"} for dependency in node.inputs):
                errors.append("Aggregate may consume only extract or aggregate outputs")
    return errors


class OperatorRouter:
    """Generate and validate a question-specific DAG from lightweight evidence metadata."""

    def __init__(self, llm: LLM, retries: int = 2, prompt_path: str | Path = "prompt_template/router.md"):
        self.llm, self.retries = llm, retries
        self.template = Path(prompt_path).read_text(encoding="utf-8")

    def route(self, question: str, evidence: list[Evidence]) -> ExecutionPlan:
        """Generate a valid operator DAG, retrying with validation feedback."""
        context = [{"id": item.id, "schema": item.schema, "modality": item.modality,
                    "token_length": item.token_length, "distance": item.distance} for item in evidence]
        feedback = ""
        for _ in range(self.retries + 1):
            prompt = self.template.replace("{{question}}", question)
            prompt = prompt.replace("{{evidence_context}}", json.dumps(context, ensure_ascii=False))
            prompt = prompt.replace("{{validation_feedback}}", feedback)
            raw = self.llm.json(prompt)
            plan = ExecutionPlan.from_value(raw if isinstance(raw, dict) else {})
            errors = validate_plan(plan)
            if not errors:
                return plan
            feedback = json.dumps(errors)
        raise ValueError(f"Router failed to produce a valid plan: {feedback}")


class OperatorOptimizer:
    """Apply horizontal batching, then vertical fusion, as specified in Eq. 17."""

    def optimize(self, plan: ExecutionPlan) -> OptimizedPlan:
        errors = validate_plan(plan)
        if errors:
            raise ValueError("Invalid execution plan: " + "; ".join(errors))
        nodes = {node.id: node for node in plan.nodes}
        positions = {node.id: index for index, node in enumerate(plan.nodes)}
        levels: dict[str, int] = {}
        for node in plan.nodes:
            levels[node.id] = 0 if not node.inputs else 1 + max(levels[x] for x in node.inputs)

        # Omega_H: group independent nodes of the same LLM operator and DAG level.
        horizontal: list[list[str]] = []
        used: set[str] = set()
        for node in plan.nodes:
            if node.id in used:
                continue
            peers = [other.id for other in plan.nodes if other.id not in used and other.operator == node.operator
                     and levels[other.id] == levels[node.id] and other.operator in {"extract", "aggregate"}]
            group = peers if len(peers) > 1 else [node.id]
            horizontal.append(group)
            used.update(group)

        # Omega_V: fuse a single-consumer extract/aggregate chain when no materialized result is required.
        consumers = {node.id: [other.id for other in plan.nodes if node.id in other.inputs] for node in plan.nodes}
        steps: list[OptimizedStep] = []
        consumed: set[str] = set()
        for group in horizontal:
            if any(node_id in consumed for node_id in group):
                continue
            if len(group) > 1:
                steps.append(OptimizedStep("batch", group))
                continue
            first_id = group[0]
            first = nodes[first_id]
            next_ids = consumers[first_id]
            if (first.operator in {"extract", "aggregate"} and len(next_ids) == 1):
                second = nodes[next_ids[0]]
                if second.operator in {"extract", "aggregate"} and second.inputs == [first_id]:
                    steps.append(OptimizedStep("fusion", [first_id, second.id]))
                    consumed.add(second.id)
                    continue
            steps.append(OptimizedStep("single", [first_id]))
        steps.sort(key=lambda step: min(positions[node_id] for node_id in step.node_ids))
        return OptimizedPlan(plan, steps)


def route_operator_plan(question: str, evidence: list[Evidence], llm: LLM, retries: int = 2) -> ExecutionPlan:
    """Create a validated question-specific operator plan."""
    return OperatorRouter(llm, retries).route(question, evidence)


def optimize_operator_plan(plan: ExecutionPlan) -> OptimizedPlan:
    """Optimize a valid plan through batching and operator fusion."""
    return OperatorOptimizer().optimize(plan)


class Reasoner:
    def __init__(self, llm: LLM, filter_threshold: float = 0.65):
        self.llm, self.filter_threshold = llm, filter_threshold
        self.router = OperatorRouter(llm)
        self.optimizer = OperatorOptimizer()
        self.templates = {name: Path(f"prompt_template/{name}_op.md").read_text(encoding="utf-8")
                          for name in ("extract", "aggregate", "answer", "fusion")}

    def run(self, question: str, evidence: list[Evidence], plan: ExecutionPlan | None = None) -> dict[str, Any]:
        """Route, optimize, and execute a reasoning plan over retrieved evidence."""
        original = plan or self.router.route(question, evidence)
        optimized = self.optimizer.optimize(original)
        nodes = {node.id: node for node in original.nodes}
        values: dict[str, Any] = {"$evidence": evidence}
        trace: list[dict[str, Any]] = []
        for step in optimized.steps:
            step_nodes = [nodes[node_id] for node_id in step.node_ids]
            if step.kind == "fusion":
                first, second = step_nodes
                instruction = json.dumps([{"operator": first.operator, "instruction": first.instruction},
                                          {"operator": second.operator, "instruction": second.instruction}])
                values[first.id] = {"fused_into": second.id}
                values[second.id] = self._call("fusion", question, instruction, self._source(first, values))
            elif step.kind == "batch":
                self._execute_batch(step_nodes[0].operator, step_nodes, question, values)
            else:
                self._execute_single(step_nodes[0], question, values)
            trace.append({"kind": step.kind, "nodes": step.node_ids})
        answer_node = next(node for node in original.nodes if node.operator == "answer")
        return {"answer": values[answer_node.id], "plan": [asdict(node) for node in original.nodes],
                "optimized_plan": [asdict(step) for step in optimized.steps], "trace": trace}

    def _execute_single(self, node: PlanNode, question: str, values: dict[str, Any]) -> None:
        source = self._source(node, values)
        if node.operator == "filter":
            threshold = node.threshold if node.threshold is not None else self.filter_threshold
            values[node.id] = [item for item in source if not isinstance(item, Evidence) or item.distance <= threshold]
        else:
            values[node.id] = self._call(node.operator, question, node.instruction, source)

    def _execute_batch(self, operator: str, nodes: list[PlanNode], question: str,
                       values: dict[str, Any]) -> None:
        tasks = [{"id": node.id, "instruction": node.instruction,
                  "data": self._serial(self._source(node, values))} for node in nodes]
        prompt = self.templates[operator].replace("{{question}}", question).replace("{{instruction}}", "BATCH")
        parsed = self.llm.json(prompt.replace("{{data}}", json.dumps(tasks, ensure_ascii=False)))
        if not isinstance(parsed, dict) or any(node.id not in parsed for node in nodes):
            raise ValueError(f"Batched {operator} call did not return every node id")
        for node in nodes:
            values[node.id] = parsed[node.id]

    def _call(self, operator: str, question: str, instruction: str, data: Any) -> Any:
        prompt = self.templates[operator].replace("{{question}}", question).replace("{{instruction}}", instruction)
        return self.llm.text(prompt.replace("{{data}}", json.dumps(self._serial(data), ensure_ascii=False)))

    @staticmethod
    def _source(node: PlanNode, values: dict[str, Any]) -> Any:
        if not node.inputs:
            return values["$evidence"]
        collected = [values[dependency] for dependency in node.inputs]
        return collected[0] if len(collected) == 1 else collected

    @staticmethod
    def _serial(value: Any) -> Any:
        if isinstance(value, Evidence):
            return asdict(value)
        if isinstance(value, list):
            return [Reasoner._serial(item) for item in value]
        return value


def retrieval_to_evidence(results: list[RetrievalResult], units: dict[str, Any], index=None, query=None) -> list[Evidence]:
    """Convert retrieved items into block-level evidence for reasoning."""
    output = []
    for result in results:
        item = units[result.item_id]
        for block in item.children:
            distance = index.graphs[1].distance(query, block.id) if index is not None and query is not None else result.distance
            output.append(Evidence(block.id, block.content, block.schema, block.modality,
                                   len(block.content.split()), distance))
    return output
