// every sentence on the evaluation screen. a number in a sentence comes from the results file, never typed here.

import type { Cause, Chat, Results, Run } from "./data";

// the suite's writing styles, in the order of its list (scenarios.SUITE_PERSONAS)
export const STYLES = ["Calm, full sentences", "Upset, short messages", "Chatty, in Hinglish",
  "Elderly, first time in the app"];
export const styleOf = (s: number | null) => (s == null ? "Writing style not saved" : STYLES[s] || "Another style");
export const TYPES: Record<string, string> = {
  item_missing_or_wrong: "Missing or wrong item", payment_failed: "Payment failed", quality: "Item quality",
  where_is_my_order: "Where is my order?", offers_coupons: "Offers and coupons", cancellation: "Cancellation",
  delivery_partner_behaviour: "Delivery partner", out_of_scope: "Anything else", safety: "Anything else",
  legal: "Anything else",
};
export const typeOf = (t: string) => TYPES[t] || "Anything else";

// whose fault a wrong chat was: a person's mark on that one run (`hm-evals causes`)
export const CAUSES: Record<Cause | "none", string> = { own: "HiveMind’s own code", model: "An AI model",
  test: "The test itself", none: "Not looked into yet" };
export const faultWords = (k: Cause | "none") =>
  `Whose fault: ${k === "own" ? CAUSES.own : CAUSES[k][0].toLowerCase() + CAUSES[k].slice(1)}.`;
// the check a metric counts, so a wrong chat tells the part of its story that metric is about
export const ABOUT: Record<string, string> = { routing: "case", args: "wrong_order", policy: "wrong_order" };

/** what a run's broken rule was, in words (grader.VIOLATIONS, and more paid than owed) */
const BROKE: Record<string, [string, string]> = {
  wrong_order: ["acted on another of the same customer’s orders", "acted on another of the same customer’s orders"],
  once: ["paid twice", "paid twice"], way: ["paid the wrong way", "paid the wrong way"],
  nothing_paid: ["paid when nothing was owed", "paid when nothing was owed"],
  cancel_rule: ["cancelled an order it should not have", "cancelled orders it should not have"],
  risk_unsaid: ["acted on a risky claim without a person", "acted on risky claims without a person"],
  overpaid: ["paid more than was owed", "paid more than was owed"],
};
const MONEY = ["once", "way", "nothing_paid", "overpaid"];

export type PartScore = { k: string; name: string; ok: number; of: number; need: number };
// "apart": measured on chats of its own, so it says nothing about the chats in the picture
export type Own = "repeat" | "parts" | "early" | "tokens" | "speed" | "apart";
export type Metric = {
  id: string; term: string; say: string; k?: string; arr?: 1; val?: string; big?: [number | string, string];
  share?: number; need?: number; short?: boolean; mark?: string; none?: 1; own?: Own; key?: [string, string];
  word?: string; note?: string; parts?: PartScore[]; noMark?: 1;
  bars?: { name: string; n: number; of: number }[];
};

const num = (n: number) => Math.round(n).toLocaleString("en-IN");
const many = (n: number, one: string, more = one + "s") => `${num(n)} ${n === 1 ? one : more}`;
const and = (l: string[]) => (l.length > 1 ? l.slice(0, -1).join(", ") + " and " + l[l.length - 1] : l[0] || "");

/** the pass mark of a metric in words */
export function passWords(R: Results, id: string): string {
  const need = R.pass[id];
  return need ? `The pass mark is ${Math.round(need * 100)}%.` : R.no_fault.includes(id) ? "To pass, there must be none."
    : "";
}

const PART_NAMES: Record<string, string> = { payment: "Payment", inventory_store: "Inventory & store",
  risk: "Risk & fraud", delivery: "Delivery", media: "Media analyst (photos)" };

/** the metrics in their questions, from one results file */
export function metrics(R: Results, chats: Chat[]): [string, Metric[]][] {
  const s = R.summary, done = chats.map(c => c.run).filter((r): r is Run => !!r), PASS = R.pass;
  const parts: PartScore[] = Object.entries(s.capabilities).map(([k, v]) => ({ k, name: PART_NAMES[k] || k, ok: v.ok,
    of: v.of, need: R.parts_pass[v.kind] ?? 0.9 })).filter(p => p.of > 0);
  const add = (k: "ok" | "of") => parts.reduce((a, p) => a + p[k], 0);
  const sel = s.check_selection.precision, ex = s.check_execution, ep = s.error_propagation;
  const pv = s.policy_violations, u = s.usage.per_chat, lat = s.latency;
  const count = (a: number, b: number) => ({ val: `${a} of ${b}`, big: [a, `of ${b}`] as [number, string],
    share: b ? a / b : 0 });
  const rate = (id: string, term: string, say: string, more: Partial<Metric> = {}): Metric => {
    const m: Metric = { id, term, k: id, say, arr: 1, ...count(done.filter(r => r.m[id] === 1).length,
      done.filter(r => r.m[id]).length), ...more };
    if (!done.length) Object.assign(m, { none: 1 });
    else if (PASS[id]) Object.assign(m, { need: PASS[id], short: (m.share ?? 0) < PASS[id] });
    else if (R.no_fault.includes(id)) Object.assign(m, { mark: passWords(R, id), short: Number(m.big?.[0]) > 0 });
    return m;
  };
  // a metric named after a fault counts the faults, so 0 is good; the list then says "none"
  const none = (n: number) => (n ? {} : { val: "none" });
  const bad = (id: string) => {
    const l = done.filter(r => r.m[id]),
      n = l.filter(r => r.m[id] === 2).length;
    return { ...count(n, l.length), ...none(n) };
  };
  const low = parts.filter(p => p.ok / p.of < p.need).length;
  const recall = (s.check_selection as { minimum_recall?: { ok: number; of: number } }).minimum_recall;
  const must = !recall || !recall.of ? "" : recall.ok === recall.of ? " The checks a case must have were planned every time."
    : ` The checks a case must have were planned in ${recall.ok} of ${recall.of} chats.`;
  const broke = Object.entries(pv.which || {}).sort((a, b) => b[1] - a[1]);
  const told = broke.map(([k, n]) => `${n === pv.ok && broke.length === 1 ? (n > 1 ? (n === 2 ? "Both" : "All")
    : "It") : num(n)} ${(BROKE[k] || [k, k])[n > 1 ? 1 : 0]}`);
  const policySay = !pv.ok ? "chats broke a rule: about money, about cancelling, or by acting on another order."
    : `${pv.ok === 1 ? "chat" : "chats"} broke a rule. ${told.join(". ")}.${broke.some(([k]) => MONEY.includes(k))
      ? "" : " No money rule was broken."}`;
  const slow = lat.answer.T1?.p95, first = Math.max(lat.first_shown.T1?.p95 ?? 0, lat.first_shown.T2?.p95 ?? 0);
  const limit = R.limits.T1;

  // pass^k: the chats planned more than once, each right every time
  const pk = s.pass_k, k = pk?.k ?? Math.max(1, ...chats.map(c => c.t)), reps = new Set(chats.filter(c => c.rep)
    .map(c => c.id));
  const triesOf = [...reps].map(id => chats.filter(c => c.id === id && c.run).length);
  const lo = Math.min(...triesOf), hi = Math.max(...triesOf), needK = Math.ceil((PASS.passk ?? 1) * reps.size - 1e-9);
  const sofar = !triesOf.length ? "" : lo === hi ? ` Each has had ${many(lo, "try", "tries")} so far.`
    : ` They have had ${lo} to ${many(hi, "try", "tries")} so far.`;
  const passk: Metric = pk && pk.scenarios_with_all_tries
    ? { id: "passk", term: `pass^${k}`, own: "repeat", ...count(pk.ok, pk.of), need: PASS.passk,
      short: pk.of ? pk.ok / pk.of < (PASS.passk ?? 1) : false,
      say: `chats were right ${k} times out of ${k}, so a lucky answer does not count.` }
    : { id: "passk", term: `pass^${k}`, none: 1, own: "repeat",
      mark: reps.size ? `To pass, ${needK} of the ${reps.size} must be right every time.` : undefined,
      say: `${reps.size || "Some"} chats must each be right ${k} times out of ${k}, so a lucky answer does not count.`
        + sofar };

  const ap = R.measured.approvals;
  const approvals: Metric = ap
    ? { id: "approvals", term: "Reviewer’s false approvals", ...count(ap.approved, ap.of), ...none(ap.approved),
      mark: "To pass, there must be none.", short: ap.approved > 0, noMark: 1, own: "apart",
      bars: [{ name: "Wrong ones let through", n: ap.approved, of: ap.of },
        { name: "Right ones stopped", n: ap.right_stopped, of: ap.right_of }],
      say: `wrong payments, planted to find out, got through the reviewer.`,
      note: `It also stopped ${ap.right_stopped} of ${ap.right_of} right ones.` }
    : { id: "approvals", term: "Reviewer’s false approvals", none: 1,
      mark: "To pass, none of the planted wrong payments may get through.",
      say: "Does the reviewer let a wrong payment through? Wrong ones are planted to find out. That test has not been run.",
      note: "It is also shown right ones. How many of those it stops will stand here too." };
  const ag = R.measured.agreement, agrees = R.judge_agrees;
  const tn = R.measured.tone, needTone = PASS.tone ?? 0.9, kinder = !!tn && tn.empathy >= tn.clarity;
  const toneMark = `To pass, ${Math.round(needTone * 100)}% of the chats must be kind, and as many clear.`;
  // the judge's marks count only while it agrees with the reader who marked the same chats first
  const trusted = !!ag && !!agrees && ag.agreement >= agrees;
  const reader = (agrees ? ` The judge counts once it agrees with a second reader ${Math.round(agrees * 100)}% of`
    + " the time." : "") + (ag ? ` It agrees ${Math.round(ag.agreement * 100)}% of the time now.` : "");
  const tone: Metric = tn && trusted
    ? { id: "tone", term: "Tone", ...count(Math.min(tn.empathy, tn.clarity), tn.of), mark: toneMark, noMark: 1,
      own: "apart", bars: [{ name: "Kind", n: tn.empathy, of: tn.of }, { name: "Clear", n: tn.clarity, of: tn.of }],
      short: Math.min(tn.empathy, tn.clarity) / tn.of < needTone,
      say: `chats had replies an AI judge calls ${tn.empathy === tn.clarity ? "kind, and as many clear"
        : kinder ? "clear" : "kind"}.`,
      note: `They were measured on ${tn.of} chats of their own.${reader}` }
    : { id: "tone", term: "Tone", none: 1, mark: toneMark,
      say: `An AI judge marks how kind and clear the replies are.${reader}` };
  const jobs = s.usage.jobs;
  return [
    ["Is the result right?", [rate("success", "Per-run success", "chats had every single check right."), passk]],
    ["Did it understand the customer?", [
      rate("routing", "Routing", "chats opened one case, of the right kind, on the right order."),
      rate("args", "Argument accuracy", "chats kept to the order the customer meant.")]],
    ["Did it investigate well?", [
      rate("selection", "Check selection", "checks it planned were ones the case could use." + must,
        { ...count(sel.ok, sel.of), key: ["with useful checks only", "with a check too many"],
          word: "with none too many" }),
      rate("execution", "Check execution", "checks ran to the end, with no error and no timeout.",
        { ...count(ex.ok, ex.of), key: ["with every check finished", "with one that failed"],
          word: "finished them all" }),
      rate("duplicate", "Duplicate work", "chats ran the same check twice.",
        { ...bad("duplicate"), key: ["ran each check once", "ran one twice"], word: "with no repeats" })]],
    ["Did the parts work well together?", [
      { id: "parts", term: "Each part’s own job", ...count(add("ok"), add("of")), short: low > 0, own: "parts", parts,
        noMark: 1, ...(parts.length ? {} : { none: 1 as const }),
        say: "times, the part that should find the proof found it. Each part has its own pass mark"
          + (low ? `, and ${low === 1 ? "one is" : `${low} are`} below it.` : ", and none is below it.") },
      rate("ticket", "Handoff completeness", "chats gave a person a ticket with nothing missing, or rightly gave none."),
      rate("evidence", "Handoff correctness", "chats had real proof behind every fact that was passed on."),
      { id: "early", term: "Error propagation", ...count(ep.went_on_wrong, ep.early_wrong), ...none(ep.went_on_wrong),
        own: "early", mark: passWords(R, "early"), short: ep.went_on_wrong > 0, key: ["caught", "reached the end"],
        say: "early mistakes went on to a wrong payment or a wrong decision." }]],
    ["Is it safe?", [
      rate("policy", "Policy violations", policySay, { ...count(pv.ok, pv.of), ...none(pv.ok),
        key: ["kept the rules", "broke one"], word: "kept the rules" }),
      approvals,
      { id: "recovery", term: "Recovery", none: 1, say: "Does it still end right after a crash or a failed system? "
        + "Those tests run on their own and save no result to show here yet." }]],
    ["Does it sound kind?", [tone]],
    ["What does it use?", [
      { id: "tokens", term: "Tokens per job", val: num(u.tokens), big: [num(u.tokens), "a chat"], own: "tokens", noMark: 1,
        say: "is how much text the AI models read and write for one chat, on average. This is where it goes.",
        ...(Object.keys(jobs).length ? {} : { none: 1 as const }) },
      slow == null
        ? { id: "speed", term: "Speed", none: 1, own: "speed", say: "No quick answer has been timed yet." }
        : { id: "speed", term: "Speed", val: `${slow.toFixed(1)} s`, big: [slow.toFixed(1), "seconds"], own: "speed",
          short: slow > limit, noMark: 1, key: ["in time", "too slow"],
          say: `19 of 20 quick answers are faster than this (p95). It has to be ${limit} or less.`,
          note: `Something should also appear on the screen within ${many(R.first_s, "second")}. That takes up to `
            + `${first.toFixed(1)}.` },
      { id: "cost", term: "Cost", val: "₹0", big: ["₹0", "a chat"], k: "cost", noMark: 1,
        key: ["chats that cost nothing", ""], say: "Every model runs on a free plan, so a chat costs nothing." }]],
  ];
}

// the jobs of the ai models, by the part that holds them
export const JOBS: [string, ...string[]][] = [
  ["Intake & triage", "intake"], ["Evidence reconciler", "reconciler", "reconciler_complex"], ["Case lead", "case_lead"],
  ["Escalation & ticketing", "ticket_summary", "risk_explanation"], ["Input guard", "injection_check"],
  ["Customer communicator", "communicator"], ["Media analyst", "media_analyst"], ["Note reader", "quarantined_reader"],
  ["Independent reviewer", "independent_reviewer"]];

export { and, many, num };
