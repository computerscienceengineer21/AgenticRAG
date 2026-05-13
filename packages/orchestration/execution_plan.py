"""Execution plan for workflow orchestration."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from packages.shared.types import ExecutionMode, ExecutionStatus


@dataclass
class ExecutionStep:
    """
    Individual step in an execution plan.
    
    Attributes:
        step_id: Unique step identifier
        agent_name: Name of agent to execute
        input_data: Input data for the step
        dependencies: List of step IDs this step depends on
        parameters: Step parameters
        status: Execution status
    """

    step_id: UUID = field(default_factory=uuid4)
    agent_name: str = ""
    input_data: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[UUID] = field(default_factory=list)
    parameters: Dict[str, Any] = field(default_factory=dict)
    status: ExecutionStatus = ExecutionStatus.PENDING


@dataclass
class ExecutionPlan:
    """
    Plan for executing a workflow.
    
    Contains the sequence of steps, estimated costs, and execution mode.
    
    Attributes:
        plan_id: Unique plan identifier
        steps: List of execution steps
        estimated_cost: Estimated execution cost
        estimated_latency: Estimated latency in milliseconds
        execution_mode: Mode of execution (sync/async/streaming)
        metadata: Plan metadata
    """

    plan_id: UUID = field(default_factory=uuid4)
    steps: List[ExecutionStep] = field(default_factory=list)
    estimated_cost: Optional[float] = None
    estimated_latency: Optional[float] = None
    execution_mode: ExecutionMode = ExecutionMode.ASYNC
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_step(
        self,
        agent_name: str,
        input_data: Dict[str, Any],
        dependencies: Optional[List[UUID]] = None,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> ExecutionStep:
        """
        Add a step to the execution plan.
        
        Args:
            agent_name: Name of agent to execute
            input_data: Input data for the step
            dependencies: Optional list of dependent step IDs
            parameters: Optional step parameters
            
        Returns:
            Created ExecutionStep
        """
        step = ExecutionStep(
            agent_name=agent_name,
            input_data=input_data,
            dependencies=dependencies or [],
            parameters=parameters or {},
        )
        self.steps.append(step)
        return step

    def get_step(self, step_id: UUID) -> Optional[ExecutionStep]:
        """
        Get a step by ID.
        
        Args:
            step_id: Step identifier
            
        Returns:
            ExecutionStep or None if not found
        """
        for step in self.steps:
            if step.step_id == step_id:
                return step
        return None

    def get_ready_steps(self) -> List[ExecutionStep]:
        """
        Get steps that are ready to execute.
        
        A step is ready if:
        - Its status is PENDING
        - All its dependencies are COMPLETED
        
        Returns:
            List of ready steps
        """
        ready_steps = []
        for step in self.steps:
            if step.status != ExecutionStatus.PENDING:
                continue
                
            # Check if all dependencies are completed
            dependencies_met = all(
                dep_step.status == ExecutionStatus.COMPLETED
                for dep_id in step.dependencies
                if (dep_step := self.get_step(dep_id)) is not None
            )
            
            if dependencies_met:
                ready_steps.append(step)
                
        return ready_steps

    def is_complete(self) -> bool:
        """
        Check if all steps are complete.
        
        Returns:
            True if all steps are completed or failed
        """
        return all(
            step.status in (ExecutionStatus.COMPLETED, ExecutionStatus.FAILED)
            for step in self.steps
        )

    def __repr__(self) -> str:
        """String representation."""
        return f"ExecutionPlan(id={self.plan_id}, steps={len(self.steps)})"
