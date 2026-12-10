import json
from pathlib import Path
from typing import TypedDict, Optional

from dotenv import load_dotenv
from langchain_litellm import ChatLiteLLM
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from gen_ai_hub.proxy.native.sap.client import RPTClient

from config.agents import APPRAISER_AGENT, LEAD_DETECTIVE

from gen_ai_hub.document_grounding.client import RetrievalAPIClient
from gen_ai_hub.document_grounding.models.retrieval import (
    RetrievalSearchInput,
    RetrievalSearchFilter,
)
from gen_ai_hub.orchestration.models.document_grounding import DataRepositoryType

# Load credentials before initializing clients.
load_dotenv(dotenv_path=Path(__file__).parent / ".env")

rpt1_client = RPTClient()

# Model used in this exercise's material.
model = ChatLiteLLM(
    model="sap/gemini-2.5-flash-lite",
    temperature=0,
)


class AgentState(TypedDict):
    payload: dict
    suspect_names: str
    appraisal_result: Optional[str]
    evidence_analysis: Optional[str]
    intelligence_report: Optional[str]   # ← NEW
    final_conclusion: Optional[str]
    messages: list


def call_rpt1(payload: dict) -> str:
    try:
        response = rpt1_client.predict(
            body=payload,
            model_name="sap-rpt-1-large",
        )

        if response is None:
            return "Error calling RPT-1: empty response"

        return json.dumps(response.model_dump(), indent=2)

    except Exception as e:
        return f"Error calling RPT-1: {e}"

def call_grounding_service(user_question: str) -> str:
    """Search the evidence database for information about suspects, alibis, and motives."""
    retrieval_client = RetrievalAPIClient()

    search_filter = RetrievalSearchFilter(
        id="vector",
        dataRepositoryType=DataRepositoryType.VECTOR.value,
        dataRepositories=["0d3b132a-cbe1-4c75-abe7-adfbbab7e002"],  # 👈 Replace with your pipeline ID
        searchConfiguration={
            "maxChunkCount": 5  # Retrieve top 5 most relevant document chunks
        },
    )

    search_input = RetrievalSearchInput(
        query=user_question,
        filters=[search_filter],
    )

    response = retrieval_client.search(search_input)
    return json.dumps(response.model_dump(), indent=2)

def call_sonar_pro_search(query: str) -> str:
    """Search the web using Perplexity's sonar-pro model for real-time intelligence."""
    from litellm import completion
    try:
        response = completion(
            model="sap/sonar-pro",
            messages=[
                {
                    "role": "system",
                    "content": "You are a web search assistant specializing in criminal intelligence. Search for accurate, recent information and always provide source citations with URLs and dates."
                },
                {
                    "role": "user",
                    "content": query
                }
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error calling sonar-pro web search: {str(e)}"


def appraiser_node(state: AgentState) -> dict:
    print("\nAppraiser Agent starting...")

    try:
        rpt1_result = call_rpt1(state["payload"])

        if rpt1_result.startswith("Error"):
            appraisal_result = rpt1_result
        else:
            response = model.invoke([
                SystemMessage(content=APPRAISER_AGENT["prompt"]),
                HumanMessage(content=(
                    "Write an appraisal summary using these predictions:\n\n"
                    f"{rpt1_result}"
                )),
            ])
            appraisal_result = response.content

    except Exception as e:
        appraisal_result = f"Error during appraisal: {e}"

    return {
        "appraisal_result": appraisal_result,
        "messages": state["messages"] + [
            {"role": "assistant", "content": appraisal_result}
        ],
    }


def evidence_analyst_node(state: AgentState) -> dict:
    print("\nEvidence Analyst starting...")

    try:
        suspects = [
            name.strip()
            for name in state["suspect_names"].split(",")
            if name.strip()
        ]

        evidence_results = []

        for suspect in suspects:
            print(f"Searching evidence for: {suspect}")

            query = (
                f"Find evidence and information about {suspect} "
                "related to the art theft"
            )

            result = call_grounding_service(query)
            evidence_results.append(
                f"Evidence for {suspect}:\n{result}"
            )

        evidence_analysis = "\n\n".join(evidence_results)

    except Exception as e:
        evidence_analysis = f"Error during evidence analysis: {e}"

    return {
        "evidence_analysis": evidence_analysis,
        "messages": state["messages"] + [
            {"role": "assistant", "content": evidence_analysis}
        ],
    }


def intelligence_researcher_node(state: AgentState) -> dict:
    print("\n🔍 Intelligence Researcher starting web search...")

    try:
        print(f"  Searching public records for: {state['suspect_names']}")
        query = (
            f"Background check for suspects {state['suspect_names']}: "
            f"criminal record, art theft involvement, security technician background, Europe. "
            f"Also include similar museum art theft incidents with no forced entry, insider job patterns, criminal networks in Europe."
        )
        result = call_sonar_pro_search(query)

        raw_results = f"Intelligence Research Complete:\n\n{result}"

        response = model.invoke([
            SystemMessage(content=WEB_RESEARCHER_AGENT["prompt"]),
            HumanMessage(content=f"Here are the web search results. Write a concise intelligence report:\n\n{raw_results}"),
        ])

        intelligence_report = response.content
        print("✅ Intelligence research complete")

        return {
            "intelligence_report": intelligence_report,
            "messages": state["messages"] + [{"role": "assistant", "content": intelligence_report}],
        }
    except Exception as e:
        error_msg = f"Error during intelligence research: {e}"
        print(f"❌ {error_msg}")
        return {
            "intelligence_report": error_msg,
            "messages": state["messages"] + [{"role": "assistant", "content": error_msg}],
        }


def lead_detective_node(state: AgentState) -> dict:
    print("\nLead Detective analyzing findings...")

    try:
        prompt = LEAD_DETECTIVE["prompt"](
            state["appraisal_result"] or "No appraisal available",
            state["evidence_analysis"] or "No evidence available",
            state["suspect_names"],
        )

        response = model.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content=(
                "Provide a case summary. Clearly distinguish "
                "available findings from missing evidence."
            )),
        ])

        conclusion = response.content

    except Exception as e:
        conclusion = f"Error during final analysis: {e}"

    return {
        "final_conclusion": conclusion,
        "messages": state["messages"] + [
            {"role": "assistant", "content": conclusion}
        ],
    }


def build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("appraiser", appraiser_node)
    workflow.add_node("evidence_analyst", evidence_analyst_node)
    workflow.add_node("lead_detective", lead_detective_node)

    workflow.add_edge(START, "appraiser")
    workflow.add_edge("appraiser", "evidence_analyst")
    workflow.add_edge("evidence_analyst", "lead_detective")
    workflow.add_edge("lead_detective", END)

    return workflow.compile()


investigator_graph = build_graph()