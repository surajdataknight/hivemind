// the made-up customers in groups, by what their recent orders hold: what a group shares is said once, over it, and
// what one of them has besides is said with their name

import type { SignInOption } from "./api";

export type Person = { id: string; name: string; also?: string };
export type Group = { title: string; people: Person[] };

const sentence = (parts: string[]) => {
  const text = parts.join(" and ");
  return text.charAt(0).toUpperCase() + text.slice(1);
};

export function signInGroups(options: SignInOption[]): Group[] {
  const byFirst = new Map<string, SignInOption[]>();
  for (const option of options) {
    const first = option.hints[0] ?? "";
    byFirst.set(first, [...(byFirst.get(first) ?? []), option]);
  }
  return [...byFirst.values()].map((people) => {
    const shared = people[0].hints.filter((hint) => people.every((p) => p.hints.includes(hint)));
    return {
      title: sentence(shared),
      people: people.map((p) => {
        const more = p.hints.filter((hint) => !shared.includes(hint));
        return { id: p.customer_id, name: p.name, ...(more.length ? { also: `also ${more.join(" and ")}` } : {}) };
      }),
    };
  });
}
