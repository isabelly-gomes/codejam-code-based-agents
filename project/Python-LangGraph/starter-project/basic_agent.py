import json
from pathlib import Path
from typing import TypedDict, Optional

from dotenv import load_dotenv
from langchain_litellm import ChatLiteLLM
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from gen_ai_hub.proxy.native.sap.client import RPTClient

from payload import payload


# 1. Load credentials from the .env beside this file.
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path)


# 2. Initialize the SAP RPT-1 client.
rpt1_client = RPTClient()


# 3. Define the information passed through the graph.
class AgentState(TypedDict):
    appraisal_result: Optional[str]
    messages: list


# 4. Define the function that calls RPT-1.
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
        return f"Error calling RPT-1: {str(e)}"


# 5. Configure the LLM that writes the report.
model = ChatLiteLLM(
    model="sap/amazon--nova-pro",
    temperature=0,
)

system_prompt = """You are an experienced Stolen Goods Loss Appraiser
specializing in fine art and valuables.
Your goal is to provide a professional insurance appraisal report.
You receive predictions from RPT-1 and turn them into a clear summary.
Never guess values yourself.
Include explainability results only when present in the response."""


# 6. Call RPT-1, then send its predictions to the LLM.
def appraiser_node(state: AgentState) -> dict:
    print("\nAppraiser Agent starting...")

    rpt1_result = call_rpt1(payload)

    # Report a prediction failure without generating an appraisal.
    if rpt1_result.startswith("Error"):
        print("RPT-1 prediction failed.")
        return {
            "appraisal_result": rpt1_result,
            "messages": state["messages"] + [
                {"role": "assistant", "content": rpt1_result}
            ],
        }

    print("RPT-1 predictions received.")

    response = model.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=(
            "Here are the RPT-1 predictions for the stolen items. "
            "Write a professional appraisal summary, including "
            "the explainability results if available:\n\n"
            f"{rpt1_result}"
        )),
    ])

    appraisal_result = response.content
    print("Appraisal complete.")

    return {
        "appraisal_result": appraisal_result,
        "messages": state["messages"] + [
            {"role": "assistant", "content": appraisal_result}
        ],
    }


# 7. Connect START -> appraiser -> END.
def build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("appraiser", appraiser_node)
    workflow.add_edge(START, "appraiser")
    workflow.add_edge("appraiser", END)

    return workflow.compile()


# 8. Run the graph and print its result.
def main():
    app = build_graph()

    result = app.invoke({
        "appraisal_result": None,
        "messages": [],
    })

    print("\n" + "=" * 50)
    print("Insurance Appraiser Report:")
    print("=" * 50)
    print(result["appraisal_result"])


if __name__ == "__main__":
    main()