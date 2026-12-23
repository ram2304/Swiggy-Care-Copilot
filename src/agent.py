from pathlib import Path
import re
import json

import pandas as pd

from src.tools import (
    get_order_details,
    check_delay_compensation,
    predict_refund_risk,
    search_policy
)

from src.memory import Memory, MAX_CONTEXT_TOKENS
from src.text import classify_ticket
from src.llm import build_prompt, mock_llm
from src.rag import MIN_SCORE


ROOT = Path(__file__).resolve().parents[1]


# E2 - Agent loop

def run_agent(message, session):

    message = str(message).strip()
    trace = []

    # Conversation memory

    history = session.history_for_prompt()

    tokens = sum(len(item["text"].split()) for item in history)

    dropped = len(history) < len(session.buffer)

    recalled = []

    memory_source = "None"

    perception = {
        "text": message,
        "order_id": None,
        "category": None
    }

    def finish(answer):
        session.add_turn(message, answer)

        return {
            "answer": answer,
            "trace": trace,
            "perception": perception,
            "buffer_tokens": tokens,
            "older_turns_dropped": dropped,
            "recalled": recalled,
            "memory_source": memory_source
        }

    def call_tool(tool, argument, reason):

        observation = tool(argument)

        trace.append({
            "thought": reason,
            "action": tool.__name__,
            "action_input": argument,
            "observation": observation
        })

        return observation

    # Perceive and validate input

    if not message:
        return finish("Sorry, please enter a customer care question.")

    order_ids = re.findall(
        r"\b(?:ORD(?!ERS?\b)[\w-]*|ord\d[\w-]*)",
        message
    )

    if any(
        not re.fullmatch(r"ORD\d{6}", order_id)
        for order_id in order_ids
    ):
        return finish(
            "Sorry, enter a valid order ID such as ORD000123."
        )

    category, confidence = classify_ticket(message)

    order_id = order_ids[0] if order_ids else None

    perception["category"] = category
    perception["order_id"] = order_id

    session.update_facts(message)

    recalled = session.recall(message)

    lower = message.lower()

    name = session.key_facts.get("name", "Unknown")
    city = session.key_facts.get("city", "Unknown")
    last_order = session.key_facts.get("last_order_id", None)

    chunks = []

    # Reason - explicit rules

    if not order_id and (
        "what did i ask earlier" in lower
        or "what did i ask before" in lower
    ):

        memory_source = "Vector memory"

        if recalled:

            previous = recalled[0]

            chunks = [{
                "id": "MEMORY",
                "text": (
                    f"In turn {previous['turn']}, you asked: "
                    f"{previous['text']} "
                    f"Similarity score: {previous['score']:.4f}."
                )
            }]

    elif not order_id and "remind me" in lower:

        memory_source = "Key facts"

        chunks = [{
            "id": "MEMORY",
            "text": (
                f"Your name is {name}. "
                f"You complained about order {last_order}."
            )
        }]

    else:

        # Reuse remembered order for lateness or compensation

        if not order_id and last_order:

            if any(
                word in lower
                for word in ["compensation", "late", "delay"]
            ):
                order_id = last_order
                memory_source = "Remembered order ID"

        if order_id:

            # Act - order details must be checked first

            details = call_tool(
                get_order_details,
                order_id,
                "Validate and retrieve order information."
            )

            if "error" in details:
                return finish(
                    f"Sorry, {details['error']} Please check the order ID."
                )

            compensation = call_tool(
                check_delay_compensation,
                order_id,
                "Apply P01 to the recorded delivery delay."
            )

            chunks = [{
                "id": "P01",
                "text": (
                    f"Order {order_id} in {details['city']} had a "
                    f"promised delivery time of "
                    f"{details['promised_eta_min']} minutes and an actual "
                    f"delivery time of {details['actual_delivery_min']} "
                    f"minutes. Delivery delay: "
                    f"{compensation['delay_min']} minutes. "
                    f"Compensation: INR "
                    f"{compensation['compensation_inr']} wallet credit."
                )
            }]

            # Include other order details in the context

            chunks[0]["text"] += (
                f" Payment: {details['payment_mode']}. "
                f"Order value: INR {details['order_value_inr']}. "
                f"Membership: {details['membership_level']}."
            )

            if "risk" in lower:

                risk = call_tool(
                    predict_refund_risk,
                    order_id,
                    "The customer requested a refund-risk estimate."
                )

                chunks.insert(0, {
                    "id": "P12",
                    "text": (
                        f"Order {order_id} has an estimated refund-risk "
                        f"probability of {risk['risk_probability']:.2%}. "
                        f"Risk flag: {risk['risk_flag']}. "
                        "High-risk orders require human review before "
                        "automatic rejection."
                    )
                })

        elif re.search(r"\b(?:i am|my name is)\b", lower):

            memory_source = "Key facts"

            chunks = [{
                "id": "MEMORY",
                "text": (
                    f"Hello {name} from {city}. "
                    "How may I help you today?"
                )
            }]

        else:

            result = call_tool(
                search_policy,
                message,
                f"Route the {category} ticket to policy retrieval."
            )

            found = result["results"]

            if found and found[0]["score"] >= MIN_SCORE:
                chunks = found

    # Observe - build the grounded prompt

    prompt_history = {
        "key_facts": session.key_facts,
        "conversation_buffer": history,
        "recalled_turns": recalled
    }

    prompt = build_prompt(message, chunks, prompt_history)

    answer = mock_llm(prompt)

    return finish(answer)


# E5 - Scripted conversation from the capstone

CONVERSATION = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?"
]


# E7 - Required single-message scenarios

SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", 104, 100),
    ("Order ORD000047 arrived late", 58, 50),
    ("ORD000009 reached after a long wait", 30, 50),
    ("ORD000001 was a bit late", 29, 0),
    ("ORD000002 was fine, just checking the status", 8, 0),
    ("ORD999999 never reached me", None, None),
    ("Where is ORD00026?", None, None),
    ("How long does a card refund take?", None, None)
]


if __name__ == "__main__":

    session = Memory()
    transcript = []

    print("\nScripted conversation:")

    for turn, message in enumerate(CONVERSATION, start=1):

        result = run_agent(message, session)

        tools = [
            step["action"] for step in result["trace"]
        ]

        recalled = [
            f"Turn {item['turn']}: {item['score']:.4f}"
            for item in result["recalled"]
        ]

        assert result["buffer_tokens"] <= MAX_CONTEXT_TOKENS

        transcript.append({
            "Turn": turn,
            "User": message,
            "Answer": result["answer"],
            "Tools": ", ".join(tools) or "None",
            "Buffer tokens": result["buffer_tokens"],
            "Older turns dropped": result["older_turns_dropped"],
            "Recalled turns": ", ".join(recalled) or "None",
            "Memory source": result["memory_source"]
        })

        print(f"\nTurn {turn}: {message}")
        print("Answer:", result["answer"])
        print("Tools:", tools)
        print("Buffer tokens:", result["buffer_tokens"])
        print("Older turns dropped:", result["older_turns_dropped"])
        print("Recalled:", recalled)

    # Check the three required memory behaviours

    turn3 = transcript[2]["Answer"]
    turn11 = transcript[10]["Answer"]
    turn12 = transcript[11]["Answer"]

    memory_checks = {
        "Turn 3 remembered order": (
            "ORD000266" in turn3
            and "104" in turn3
            and "INR 100" in turn3
        ),
        "Turn 11 key facts": (
            "Aarav" in turn11
            and "ORD000266" in turn11
            and transcript[10]["Older turns dropped"]
        ),
        "Turn 12 vector recall": (
            "turn 6" in turn12.lower()
            and "mobile number" in turn12.lower()
        )
    }

    print("\nMemory validation:")

    for name, passed in memory_checks.items():
        print(name, ":", "PASS" if passed else "FAIL")

    # Scenario evaluation

    rows = []

    for i, (message, expected_delay, expected_amount) in enumerate(
        SCENARIOS, start=1
    ):

        result = run_agent(message, Memory())

        actions = [step["action"] for step in result["trace"]]

        compensation = next(
            (
                step["observation"]
                for step in result["trace"]
                if step["action"] == "check_delay_compensation"
            ),
            {}
        )

        delay = compensation.get("delay_min")
        amount = compensation.get("compensation_inr")

        if i <= 5:
            passed = (
                delay == expected_delay
                and amount == expected_amount
                and compensation.get("policy_id") == "P01"
            )
        elif i == 6:
            passed = (
                actions == ["get_order_details"]
                and "error" in result["trace"][0]["observation"]
            )
        elif i == 7:
            passed = actions == [] and "valid order ID" in result["answer"]
        else:
            passed = (
                "search_policy" in actions
                and result["answer"].endswith("[P02]")
            )

        expected = (
            f"Delay {expected_delay}, INR {expected_amount}"
            if i <= 5
            else [
                "Unknown order; only get_order_details",
                "Malformed ID; no tools",
                "Policy P02 cited"
            ][i - 6]
        )

        rows.append({
            "Scenario": i,
            "Message": message,
            "Expected": expected,
            "Tools called": ", ".join(actions) or "None",
            "Delay": delay if delay is not None else "-",
            "Compensation INR": amount if amount is not None else "-",
            "Answer": result["answer"],
            "Result": "PASS" if passed else "FAIL"
        })

    scenarios = pd.DataFrame(rows)

    print("\nScenario evaluation:")
    print(scenarios[[
        "Scenario", "Delay", "Compensation INR", "Result"
    ]].to_string(index=False))

    # Invalid input and refund-risk tool validation

    empty = run_agent("   ", Memory())

    malformed = run_agent("Where is ORD00026?", Memory())

    unknown = run_agent("ORD999999 never reached me", Memory())

    risk = run_agent("What is the refund risk for ORD000266?", Memory())

    assert empty["trace"] == []
    assert malformed["trace"] == []
    assert [x["action"] for x in unknown["trace"]] == [
        "get_order_details"
    ]

    # Generate Part E report

    report = [
        "# Part E - Care Agent",
        "",
        "## E1 - Agent Tools",
        "",
        "| Tool | Purpose |",
        "|---|---|",
        "| get_order_details | Look up cleaned order information |",
        "| check_delay_compensation | Apply P01 thresholds |",
        "| predict_refund_risk | Use the champion refund-risk model |",
        "| search_policy | Retrieve top-3 relevant policies |",
        "",
        "## E2 - Agent Rules",
        "",
        "| Condition | Action |",
        "|---|---|",
        "| Empty message or malformed ID | Refuse without tools |",
        "| Unknown order ID | get_order_details only, then refuse |",
        "| Valid order ID | Retrieve details and check compensation |",
        "| Explicit refund-risk question with order | Also predict risk |",
        "| Compensation question without ID | Use remembered order |",
        "| Personal reminder | Read key facts |",
        "| Earlier question recall | Search vector memory |",
        "| Introduction | Store and acknowledge key facts |",
        "| Other customer-care query | Classify and search policies |",
        "",
        "The loop follows perceive, reason, act and observe.",
        "",
        "## E3 - Invalid Input Validation",
        "",
        f"- Empty input: {empty['answer']}",
        f"- Malformed ID: {malformed['answer']}",
        f"- Unknown ID: {unknown['answer']}",
        "",
        "### Unknown-order tool trace",
        "",
        "```json",
        json.dumps(unknown["trace"], indent=2),
        "```",
        "",
        "## E4 - Memory",
        "",
        "- Conversation buffer stores user and AI messages.",
        "- Key facts retain name, city and last order ID.",
        "- Vector memory stores and retrieves embedded user turns.",
        "- The prompt buffer is limited to 150 whitespace-separated words.",
        "- Older messages remain in long-term memory.",
        "",
        "## E5 - Scripted Conversation",
        "",
        pd.DataFrame(transcript).to_markdown(index=False),
        "",
        "## E6 - Memory Validation",
        "",
        *[
            f"- {name}: {'PASS' if passed else 'FAIL'}"
            for name, passed in memory_checks.items()
        ],
        "",
        "## E7 - Scenario Evaluation",
        "",
        scenarios.to_markdown(index=False),
        "",
        "### Refund-risk tool demonstration",
        "",
        risk["answer"],
        "",
        "```json",
        json.dumps(risk["trace"], indent=2),
        "```",
        "",
        "## Single Agent versus Multiple Agents",
        "",
        "- A single agent is sufficient for this small project.",
        "- It keeps routing and memory management simple.",
        "- Explicit rules make tool decisions easier to inspect.",
        "- Multiple agents would become useful at a larger scale.",
        "- A triage agent could classify and forward customer requests.",
        "- An order agent could handle order details and compensation.",
        "- A policy agent could retrieve relevant care policies.",
        "- A coordinator would share customer context and combine results."
    ]

    (ROOT / "docs/agent_report.md").write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    passed_count = (scenarios["Result"] == "PASS").sum()

    print("\nScenarios passed:", passed_count, "/8")
    print("Empty-message validation: PASS")
    print("Malformed-ID validation: PASS")
    print("Unknown-ID validation: PASS")

    print("\nPart E agent report generated successfully.")