// hivemind's 25 parts on the map: 10 ai agents (a part that calls an ai model) and 15 plain-code parts

export type Kind = "agent" | "code";

export const KIND: Record<Kind, string> = { agent: "An AI agent.", code: "Not an agent: plain code, no AI." };

// id: [column, row, name lines, kind, what it does]
export const P: Record<string, [number, number, string[], Kind, string]> = {
  identity: [-5, 0, ["Identity", "check"], "code", "Makes sure the customer is signed in and the order is theirs."],
  guard: [-4.5, -1, ["Input", "guard"], "agent",
    "Hides private details with rules and small models on this machine, then asks an AI whether the message tries to give HiveMind orders."],
  intake: [-3.5, -1, ["Intake", "& triage"], "agent", "Its AI reads what the problem is, which order and which items."],
  manager: [-4, 0, ["Case", "manager"], "code", "Opens the case and keeps its state."],
  lead: [-3.5, 1, ["Case", "lead"], "agent", "Plans which checks to run. It never looks anything up itself."],
  validator: [-3, 0, ["Plan", "validator"], "code", "Refuses a plan that loops, costs too much or skips a must-run check."],
  progress: [0, 2, ["Progress", "reporter"], "code",
    "Tells the customer what is being looked at, only when a check really starts."],
  scheduler: [-2, 0, ["Scheduler"], "code", "Starts every check as soon as what it needs is ready, side by side."],
  order: [-1.5, -1, ["Order"], "code", "Reads the order, its items and any swap the store made."],
  payment: [-1, -2, ["Payment"], "code", "Reads what was charged and what was already refunded."],
  store: [0, -2, ["Inventory", "& store"], "agent",
    "Reads the packing scans and stock-outs at the dark store. Its AI reads the incident notes."],
  delivery: [1, -2, ["Delivery"], "agent", "Reads the trip and the handover. Its AI reads the partner's note."],
  media: [1.5, -1, ["Media", "analyst"], "agent",
    'Its AI looks at a photo and answers a fixed list of questions. "Can\'t tell" never counts against the customer.'],
  history: [-1.5, 1, ["Customer", "history"], "code", "Reads the customer's past orders and claims."],
  risk: [-1, 2, ["Risk", "& fraud"], "code", "Rates a claim by fixed rules. It can only bring in a person, never refuse a claim."],
  promo: [1, 2, ["Promotions"], "code", "Checks an offer's terms against the order."],
  policy: [1.5, 1, ["Policy", "text"], "code", "Hands over the business's own policy wording for this kind of case."],
  reconciler: [2, 0, ["Evidence", "reconciler"], "agent",
    "Reads the whole board and says what is proven, what is not and what clashes."],
  rules: [3, 0, ["Policy", "engine"], "code", "Applies the business's rules: what is allowed, and up to how much."],
  router: [3.5, -1, ["Approval", "router"], "code",
    "Decides who may say yes: HiveMind alone, after a second look, or a person."],
  planner: [4, 0, ["Resolution", "planner"], "code",
    "Picks how to put it right. Meant to use a model; plain code does it for now."],
  reviewer: [3.5, 1, ["Independent", "reviewer"], "agent", "A second AI opinion, on risky cases only."],
  gateway: [4.5, 1, ["Action", "gateway"], "code",
    "The only part that can change an order or move money, and each change happens once."],
  ticket: [4.5, -1, ["Escalation", "& ticket"], "agent",
    "Hands the case file to a person and carries their decision back. Its AI writes the summary."],
  comm: [5, 0, ["Customer", "communicator"], "agent",
    "Writes the reply. Code checks every amount and promise in it before it is shown."],
};

export const isAgent = (id: string) => P[id]?.[3] === "agent";
export const nameOf = (id: string) => (P[id] ? P[id][2].join(" ") : id);
