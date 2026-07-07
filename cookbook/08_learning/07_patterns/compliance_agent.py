"""
Pattern: Compliance Agent with Persistent Context
=================================================
A compliance assistant that remembers entities, updates risk notes,
and logs review decisions.

This pattern combines:
- Entity Memory: Organizations, vendors, controls, and risk notes
- Session Context: Current review state and follow-up items
- Decision Log: Recommendations with reasoning and alternatives

The agent can recall prior entity context before updating a risk note
or summarizing a compliance decision.

See also: 04_entity_memory/ and 09_decision_logs/ for individual stores.
"""

from agno.agent import Agent
from agno.db.postgres import PostgresDb
from agno.learn import (
    DecisionLogConfig,
    EntityMemoryConfig,
    LearningMachine,
    LearningMode,
    SessionContextConfig,
)
from agno.models.openai import OpenAIResponses

# ---------------------------------------------------------------------------
# Create Agent
# ---------------------------------------------------------------------------

db = PostgresDb(db_url="postgresql+psycopg://ai:ai@localhost:5532/ai")


def create_compliance_agent(review_id: str, organization_id: str) -> Agent:
    """Create a compliance agent for one review workflow."""
    return Agent(
        id="compliance-memory-agent",
        name="Compliance Memory Agent",
        model=OpenAIResponses(id="gpt-5.5"),
        db=db,
        instructions=[
            "You are a compliance review assistant.",
            "Do not provide legal advice; flag final compliance decisions for human review.",
            "Remember organizations, vendors, controls, incidents, and risk notes as entity memories.",
            "Recall existing entity context before updating a risk note.",
            "When you make a compliance recommendation, log the decision with reasoning and alternatives.",
            "Keep summaries factual and include open follow-up items.",
        ],
        learning=LearningMachine(
            session_context=SessionContextConfig(
                enable_planning=True,
            ),
            entity_memory=EntityMemoryConfig(
                mode=LearningMode.AGENTIC,
                namespace=f"org:{organization_id}:compliance",
            ),
            decision_log=DecisionLogConfig(
                mode=LearningMode.AGENTIC,
                enable_agent_tools=True,
                agent_can_save=True,
                agent_can_search=True,
            ),
        ),
        session_id=review_id,
        markdown=True,
    )


# ---------------------------------------------------------------------------
# Run Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from rich.pretty import pprint

    org_id = "northwind"

    # Review 1: Remember an entity and the initial risk note
    print("\n" + "=" * 60)
    print("REVIEW 1: Remember vendor context")
    print("=" * 60 + "\n")

    agent = create_compliance_agent("vendor_review_001", org_id)
    agent.print_response(
        "Create a compliance note for vendor AtlasPay. "
        "AtlasPay processes EU customer payments, has SOC 2 Type II, "
        "and uses subprocessors in Ireland. Current risk note: DPA is signed, "
        "but the latest penetration test summary is still missing.",
        stream=True,
    )

    print("\n--- Entity Memory ---")
    pprint(
        agent.learning_machine.entity_memory_store.search(query="AtlasPay", limit=10)
    )

    # Review 2: Recall the entity and update the risk note
    print("\n" + "=" * 60)
    print("REVIEW 2: Recall and update risk note")
    print("=" * 60 + "\n")

    agent = create_compliance_agent("vendor_review_002", org_id)
    agent.print_response(
        "Before deciding, recall what we know about AtlasPay. "
        "Update the risk note: the penetration test summary arrived today, "
        "but it lists one medium finding pending remediation by July 31, 2026. "
        "Summarize whether procurement can proceed with a mitigation condition.",
        stream=True,
    )

    print("\n--- Updated Entity Memory ---")
    pprint(
        agent.learning_machine.entity_memory_store.search(query="AtlasPay", limit=10)
    )

    print("\n--- Logged Decisions ---")
    decision_store = agent.learning_machine.decision_log_store
    if decision_store:
        decision_store.print(agent_id="compliance-memory-agent", limit=5)
