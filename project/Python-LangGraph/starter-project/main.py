from investigator_graph import investigator_graph
from payload import payload


def main():
    result = investigator_graph.invoke({
        "payload": payload,
        "suspect_names": "Sophie Dubois, Marcus Chen, Viktor Petrov",
        "appraisal_result": None,
        "evidence_analysis": None,
        "final_conclusion": None,
        "messages": [],
    })

    sections = [
        ("Appraisal Result", "appraisal_result"),
        ("Evidence Analysis", "evidence_analysis"),
        ("Investigation Report", "final_conclusion"),
    ]

    for title, field in sections:
        print("\n" + "=" * 50)
        print(title)
        print("=" * 50)
        print(result[field] or "(not set)")


if __name__ == "__main__":
    main()