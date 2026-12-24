"""the case graph: one run per customer message, from the cleaned message to the reply.

    input_guard -> intake -> pass_answer                                   (a person's question is open: the words go
                          |                                                 to their ticket, as the answer or beside it;
                          |                                                 on to triage with what else they say, back
                          |                                                 to intake when the case was settled since)
                          -> ask_again                                     (about our open question, but no answer)
                          -> fixed_reply                                   (outside the case list, or unclear; a
                          |                                                 safety or legal message opens a case
                          |                                                 for a person)
                          -> unread                                        (every free model's daily quota is used
                          |                                                 up: a case for a person, unread)
                          -> triage -> case_manager -> order_status        (where is my order: template, no model)
                               ^                    -> promotions_investigator -> policy_provider -> communicator
                               |                    -> plan -> schedule <-> investigate   (a claim: its checks run)
                               |                                  -> reconcile -> decide
                               |                    -> decide   (cancellation: the short path, no check, no model)
                               |                         decide (the rules, the router, how to pay when acting alone)
                               |                           -> act (refund, wallet credit or cancel, under a key)
                               |                           -> review (a case the router gates) -> act | to_person
                               |                           -> to_person (a person decides; the decision is kept)
                               |                           -> explain (nothing owed, already refunded, or a
                               |                                      cancellation an earlier run already made)
                               |                    -> waiting_for_person  (a case type with no path yet, or a plan
                               |                                           whose checks cannot all run)
                               |     then close_case moves the case to where its part of the reply left it; a
                               |     case it hands to a person goes on the run's hand-over list (the chat
                               |     service opens its ticket after the run, see ticket_graph)
                               +---- the next issue in the message, until none is left; then reply

each issue in a message gets its own case and its own part of one reply. an issue that needs a
question (which order? which coupon? which item? a photo? cancel it?) waits for the answer; the reply ends with one
question, and the other issues that need one wait in it. a person's question comes first, whichever chat the customer
writes in, since their ticket waits for the answer; ours is asked again after it. a message that answers a person is
read for what else it says too, and one that says something else leaves their question open.

a message about a problem this chat already worked (conversation.py) stays on its case: a question about how it
stands is answered from what was done, or goes to the person who has it; where is my order and a coupon are read
again; a dispute looks at the claim again. the run notes how each problem stands, for the next message.

a photo is looked at for an item or a quality problem. any other case that goes to a person keeps it; when hivemind
settles the problem itself, the customer is told it was not used. one sent before its problem is clear waits for the
next message (photos_left).

an answer to our question (a photo, an order id, yes or no) counts whatever else the message says: that question's
problem goes on, or is left, beside the rest. a safety or legal message is answered alone, and the answer is kept for
the customer's next message.

intake reads a typed message while the injection check looks at it side by side; the issues of a message it
flags go to a person at the approval router.

rules choose the path, which checks run and what they add up to; no model does. a node that cannot reach the backend or
the model raises, and the chat service answers with the "having trouble" reply instead of a guess; when intake's models
have all used up their daily quota, a person reads the message instead.
"""

from langgraph.graph import END, START, StateGraph

from hivemind_agents.contracts import RunState
from hivemind_agents.nodes.answers import (communicator_node, order_status_node, policy_node, promotions_node,
                                           waiting_node)
from hivemind_agents.nodes.checks import after_plan, fan_out, investigate_node, plan_node, reconcile_node, schedule_node
from hivemind_agents.nodes.closing import after_close_case, close_case_node, reply_node
from hivemind_agents.nodes.deciding import (act_node, after_decide, after_review, decide_node, explain_node,
                                            review_node, to_person_node)
from hivemind_agents.nodes.issues import after_case_manager, after_triage, case_manager_node, triage_node
from hivemind_agents.nodes.reading import (after_intake, after_pass_answer, ask_again_node, fixed_reply_node,
                                           guard_node, intake_node, pass_answer_node)
from hivemind_agents.nodes.run import RunContext
from hivemind_agents.nodes.special_cases import unread_node

# a few nodes per issue; this is far above any real message and still stops a run that never ends
RECURSION_LIMIT = 200


def build_graph():
    graph = StateGraph(RunState, context_schema=RunContext)
    graph.add_node("input_guard", guard_node)
    graph.add_node("intake", intake_node)
    graph.add_node("pass_answer", pass_answer_node)
    graph.add_node("fixed_reply", fixed_reply_node)
    graph.add_node("unread", unread_node)
    graph.add_node("ask_again", ask_again_node)
    graph.add_node("triage", triage_node)
    graph.add_node("case_manager", case_manager_node)
    graph.add_node("order_status", order_status_node)
    graph.add_node("promotions_investigator", promotions_node)
    graph.add_node("policy_provider", policy_node)
    graph.add_node("communicator", communicator_node)
    graph.add_node("waiting_for_person", waiting_node)
    graph.add_node("plan", plan_node)
    graph.add_node("schedule", schedule_node)
    graph.add_node("investigate", investigate_node)
    graph.add_node("reconcile", reconcile_node)
    graph.add_node("decide", decide_node)
    graph.add_node("review", review_node)
    graph.add_node("act", act_node)
    graph.add_node("to_person", to_person_node)
    graph.add_node("explain", explain_node)
    graph.add_node("close_case", close_case_node)
    graph.add_node("reply", reply_node)

    graph.add_edge(START, "input_guard")
    graph.add_edge("input_guard", "intake")
    graph.add_conditional_edges("intake", after_intake, ["pass_answer", "ask_again", "fixed_reply", "unread", "triage"])
    graph.add_conditional_edges("pass_answer", after_pass_answer, [END, "intake", "triage"])
    graph.add_edge("fixed_reply", END)
    graph.add_edge("unread", END)
    graph.add_edge("ask_again", END)
    graph.add_conditional_edges("triage", after_triage, ["case_manager", "triage", "reply"])
    graph.add_conditional_edges("case_manager", after_case_manager,
                                ["close_case", "order_status", "promotions_investigator", "plan", "decide",
                                 "waiting_for_person"])
    graph.add_conditional_edges("plan", after_plan, ["schedule", "waiting_for_person"])
    graph.add_conditional_edges("schedule", fan_out, ["investigate", "reconcile"])
    graph.add_edge("investigate", "schedule")
    graph.add_edge("reconcile", "decide")
    graph.add_conditional_edges("decide", after_decide, ["act", "review", "to_person", "explain"])
    graph.add_conditional_edges("review", after_review, ["act", "to_person"])
    graph.add_edge("act", "close_case")
    graph.add_edge("to_person", "close_case")
    graph.add_edge("explain", "close_case")
    graph.add_edge("order_status", "close_case")
    graph.add_edge("promotions_investigator", "policy_provider")
    graph.add_edge("policy_provider", "communicator")
    graph.add_edge("communicator", "close_case")
    graph.add_edge("waiting_for_person", "close_case")
    graph.add_conditional_edges("close_case", after_close_case, ["triage", "reply"])
    graph.add_edge("reply", END)
    return graph.compile()
