import { describe, expect, it } from "vitest";
import { signInGroups } from "./signInGroups";

const one = (customer_id: string, name: string, ...hints: string[]) => ({ customer_id, name, hints });

describe("the customers to sign in as", () => {
  it("says once what a group shares, and with a name what that one has besides", () => {
    const groups = signInGroups([
      one("CUST-1", "Lakshmi", "an order on its way", "an order not packed yet"),
      one("CUST-2", "Maria", "a coupon that was not accepted"),
      one("CUST-3", "Aarav", "an order on its way", "an order not packed yet", "a coupon that was applied"),
    ]);
    expect(groups).toEqual([
      {
        title: "An order on its way and an order not packed yet",
        people: [{ id: "CUST-1", name: "Lakshmi" }, { id: "CUST-3", name: "Aarav", also: "also a coupon that was applied" }],
      },
      { title: "A coupon that was not accepted", people: [{ id: "CUST-2", name: "Maria" }] },
    ]);
  });

  it("leaves nobody out, also with no hint or with a hint only some of the group have", () => {
    const options = [one("CUST-1", "A"), one("CUST-2", "B", "x"), one("CUST-3", "C", "x", "y"), one("CUST-4", "D", "y")];
    const groups = signInGroups(options);
    expect(groups.flatMap((g) => g.people.map((p) => p.id)).sort()).toEqual(options.map((o) => o.customer_id));
    expect(groups.map((g) => g.title)).toEqual(["", "X", "Y"]);
    expect(groups[1].people[1].also).toBe("also y");
    expect(signInGroups([])).toEqual([]);
  });
});
