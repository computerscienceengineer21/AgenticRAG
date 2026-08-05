"""
Decision Tree Executor for Query Transformation.

Maps orchestration planner decisions to QueryTransformAgent tool configuration.
Implements the query transform stage of the RAG pipeline flowchart.
"""

from __future__ import annotations

from typing import Dict, List

import structlog

from packages.retrieval.query_transform.schemas import (
    QueryTransformConfig,
    ToolExecutionConfig,
)

logger = structlog.get_logger(__name__)


class QueryTransformDecisionTreeExecutor:
    """
    Translates high-level query transform decisions into tool execution config.
    
    Based on the RAG pipeline flowchart:
    1. Query clarity check
    2. Ambiguity handling (too_broad → narrow_scope, multiple_meanings → variants)
    3. Query type transformation (factoid → keyword_expansion, etc.)
    """

    # Mapping from decision tree transformation names to tool names
    CLARITY_TRANSFORMATION_MAP = {
        "none": [],
        "narrow_scope": ["query_rewrite"],  # Rewrite to narrow scope
        "generate_variants": ["query_rewrite"],  # Generate multiple variants
    }

    TYPE_TRANSFORMATION_MAP = {
        "keyword_expansion": ["keyword_generation", "synonym_expansion"],
        "semantic_rewrite": ["query_rewrite", "semantic_expansion"],
        "sub_query_decomposition": ["decomposition"],
        "comparison_query_generation": ["query_rewrite", "entity_extraction"],
        "summary_focused_rewrite": ["query_rewrite"],
        "technical_entity_extraction": ["entity_extraction", "acronym_expansion"],
    }

    def __init__(self) -> None:
        self.logger = logger.bind(component="qt_decision_tree_executor")

    def build_tool_config(
        self,
        query_transform_decisions: Dict,
        base_config: QueryTransformConfig | None = None,
        planning_enabled: bool = False,
    ) -> QueryTransformConfig:
        """
        Build QueryTransformConfig from orchestration planner decisions.

        Args:
            query_transform_decisions: Decision map from orchestration planner
                {
                    "is_query_clear": bool,
                    "ambiguity_type": "none" | "too_broad" | "multiple_meanings",
                    "clarity_transformation": "none" | "narrow_scope" | "generate_variants",
                    "type_transformation": "keyword_expansion" | "semantic_rewrite" | ...
                }
            base_config: Optional base configuration to extend
            planning_enabled: Append the grounded ``retrieval_planning`` tool, and
                drop ``decomposition`` — the planner decomposes against real evidence,
                so running both would pay for two decompositions and then use the
                blind one nowhere.

        Returns:
            QueryTransformConfig with tools configured according to decision tree
        """
        is_query_clear = query_transform_decisions.get("is_query_clear", True)
        ambiguity_type = query_transform_decisions.get("ambiguity_type", "none")
        clarity_transformation = query_transform_decisions.get("clarity_transformation", "none")
        type_transformation = query_transform_decisions.get("type_transformation", "semantic_rewrite")

        self.logger.info(
            "building_tool_config_from_decisions",
            is_query_clear=is_query_clear,
            ambiguity_type=ambiguity_type,
            clarity_transformation=clarity_transformation,
            type_transformation=type_transformation,
        )

        tools: List[ToolExecutionConfig] = []
        order = 10

        # Step 1: Always run ambiguity detection first (to validate LLM decision)
        tools.append(
            ToolExecutionConfig(
                name="ambiguity_detection",
                enabled=True,
                order=order,
                config={"ambiguity_threshold": 0.6},
            )
        )
        order += 10

        # Step 2: Apply clarity transformation if query is unclear
        if not is_query_clear and clarity_transformation != "none":
            clarity_tools = self.CLARITY_TRANSFORMATION_MAP.get(clarity_transformation, [])
            
            for tool_name in clarity_tools:
                config_extra = {}
                
                # Configure based on ambiguity type
                if tool_name == "query_rewrite":
                    if ambiguity_type == "too_broad":
                        config_extra = {
                            "max_queries": 1,
                            "instruction": "narrow_scope"
                        }
                    elif ambiguity_type == "multiple_meanings":
                        config_extra = {
                            "max_queries": 3,
                            "instruction": "generate_variants"
                        }
                
                tools.append(
                    ToolExecutionConfig(
                        name=tool_name,
                        enabled=True,
                        order=order,
                        depends_on=["ambiguity_detection"],
                        config=config_extra,
                    )
                )
                order += 10

        # Step 3: Apply query type-specific transformation
        type_tools = self.TYPE_TRANSFORMATION_MAP.get(type_transformation, [])
        
        for tool_name in type_tools:
            # Avoid duplicate tools
            if any(t.name == tool_name for t in tools):
                continue

            # The grounded planner decomposes against evidence it can actually see;
            # the blind decomposition would only produce a second, worse split that
            # nothing downstream reads.
            if planning_enabled and tool_name == "decomposition":
                continue


            config_extra = {}
            depends_on = ["ambiguity_detection"]
            
            # Add dependency on clarity transformation if it was applied
            if not is_query_clear and clarity_transformation != "none":
                clarity_tool_names = self.CLARITY_TRANSFORMATION_MAP.get(clarity_transformation, [])
                if clarity_tool_names:
                    depends_on.append(clarity_tool_names[0])
            
            # Configure based on transformation type
            if tool_name == "decomposition":
                config_extra = {"max_queries": 5}
            elif tool_name == "keyword_generation":
                config_extra = {"max_keywords": 10}
            elif tool_name == "entity_extraction":
                config_extra = {"extract_technical_terms": type_transformation == "technical_entity_extraction"}
            
            tools.append(
                ToolExecutionConfig(
                    name=tool_name,
                    enabled=True,
                    order=order,
                    depends_on=depends_on,
                    config=config_extra,
                )
            )
            order += 10

        # Step 4: Always run retrieval strategy selection last
        tools.append(
            ToolExecutionConfig(
                name="retrieval_strategy",
                enabled=True,
                order=order,
                depends_on=[t.name for t in tools if t.name != "retrieval_strategy"],
            )
        )
        order += 10

        # Step 5: Grounded planning, after everything else so it reads the best
        # available working_query. Deliberately declares no dependencies: it is the
        # most valuable call in the pipeline and must not be skipped because a cheap
        # upstream classifier failed. It works from the query and the corpus digest.
        if planning_enabled:
            tools.append(
                ToolExecutionConfig(
                    name="retrieval_planning",
                    enabled=True,
                    order=order,
                    depends_on=[],
                )
            )

        self.logger.info(
            "tool_config_built",
            num_tools=len(tools),
            tool_names=[t.name for t in tools],
        )

        # Build config
        if base_config:
            return base_config.model_copy(update={"tools": tools})
        
        from packages.retrieval.query_transform.schemas import LLMProviderConfig
        
        return QueryTransformConfig(
            tools=tools,
            llm=LLMProviderConfig(
                provider="ollama",
                model="gemma4:31b-cloud",
                temperature=0.0,
                max_tokens=1024,
                base_url="http://localhost:11434",
            ),
            enable_token_tracking=True,
            max_rewritten_queries=5,
            max_keyword_queries=10,
            max_semantic_queries=5,
            max_decomposed_queries=5,
        )

    def validate_decisions(self, query_transform_decisions: Dict) -> bool:
        """
        Validate that LLM decisions are consistent with flowchart rules.
        
        Args:
            query_transform_decisions: Decision map from LLM
            
        Returns:
            True if decisions are valid, False otherwise
        """
        is_query_clear = query_transform_decisions.get("is_query_clear", True)
        ambiguity_type = query_transform_decisions.get("ambiguity_type", "none")
        clarity_transformation = query_transform_decisions.get("clarity_transformation", "none")

        # Rule 1: If query is clear, ambiguity_type should be "none"
        if is_query_clear and ambiguity_type != "none":
            self.logger.warning(
                "decision_inconsistency",
                rule="clear_query_no_ambiguity",
                is_query_clear=is_query_clear,
                ambiguity_type=ambiguity_type,
            )
            return False

        # Rule 2: If query is unclear, clarity_transformation should not be "none"
        if not is_query_clear and clarity_transformation == "none":
            self.logger.warning(
                "decision_inconsistency",
                rule="unclear_query_needs_transformation",
                is_query_clear=is_query_clear,
                clarity_transformation=clarity_transformation,
            )
            return False

        # Rule 3: Ambiguity type should match clarity transformation
        if ambiguity_type == "too_broad" and clarity_transformation not in ["none", "narrow_scope"]:
            self.logger.warning(
                "decision_inconsistency",
                rule="too_broad_needs_narrow_scope",
                ambiguity_type=ambiguity_type,
                clarity_transformation=clarity_transformation,
            )
            return False

        if ambiguity_type == "multiple_meanings" and clarity_transformation not in ["none", "generate_variants"]:
            self.logger.warning(
                "decision_inconsistency",
                rule="multiple_meanings_needs_variants",
                ambiguity_type=ambiguity_type,
                clarity_transformation=clarity_transformation,
            )
            return False

        return True
