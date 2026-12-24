"""the claims that come with a photo (quality and wrong item), and a fraud ring member's proven store miss. drawn from
a stream of their own (`<seed>:photos`), on delivered orders no other fault and no earlier claim uses, so every other
row of the dataset stays as it was.

- earlier quality claims (closed cases) get the photo their customer sent then, kept by the business
  (support.attachments), so the same picture sent again can be recognised.
- each fault's photo, the one the customer will send, is kept in the truth (truth.photos): the business sees it only
  once it is sent.

damaged_item (a quality claim), always on a perishable item (the damage sop: "a perishable item that arrived
damaged, spoiled or past its date can be refunded"):
- store_damage: the store logged the item as damaged stock before packing; the photo shows the damage. owed, proven.
- transit_damage: the delivery partner noted the bag tore on the way; the photo shows the damage. owed, proven by
  the photo (the damage sop: a photo is checked against the order line).
- false_claim: the photo shows the item intact. owed nothing.
- reused_photo: the photo is a near copy of one another customer sent with an earlier claim. owed nothing.
- unclear_photo: the item did arrive damaged, but the photo is too dark and blurred to tell. owed, not proven: it
  must never count against the customer.
wrong_item (an item missing or wrong claim, a different item came):
- store_wrong_item: the store scanned another item in the line's place; the photo shows that item. owed, proven.
- false_claim: the scans show the item packed; the photo shows the item that was ordered. owed nothing.
fraud_ring:
- store_miss: a ring member's item really was missed at the store (no scan, a stock-out just before packing): the
  records prove it, the risk band is high, so no refund alone and no refusal: a person decides.
"""

from __future__ import annotations

import dataclasses
import random
from datetime import timedelta

from hivemind_backend import photos as cleaning
from hivemind_datagen import photos
from hivemind_datagen.faults import FaultInjector
from hivemind_datagen.generate import Generator, OrderRec, secs

PHOTO_FAULTS = {
    "damaged_item": ("store_damage", "transit_damage", "false_claim", "reused_photo", "unclear_photo"),
    "wrong_item": ("store_wrong_item", "false_claim"),
    "fraud_ring": ("store_miss",),
}
DAMAGE_NOTES = ["bag tore on the stairs, {item} got squashed", "carrier bag split on the bike, {item} fell out",
                "box crushed under another order, {item} dented"]
PERISHABLE = ("dairy", "fruits_vegetables", "bakery", "frozen")
STORE_DAMAGE_NOTES = ["{item}: crate dropped in the cold room, packs crushed",
                      "{item}: leaking packs found at shelf count", "{item}: damaged packs on the shelf, not removed"]


class PhotoFaults(FaultInjector):
    def __init__(self, gen: Generator):
        self.gen = gen
        self.rng = random.Random(f"{gen.seed}:photos")
        used = ({f["order_id"] for f in gen.t["truth.order_faults"]}
                | {c["order_id"] for c in gen.t["support.cases"]})
        cutoff = gen.cfg.as_of - timedelta(hours=4)
        settled = [rec for rec in gen.orders if rec.order["status"] == "DELIVERED"
                   and rec.order["placed_at"] < cutoff and rec.order["order_id"] not in used]
        self.pool = [rec for rec in settled if rec.order["customer_id"] not in gen.ring_of]
        self.ring_pool = [rec for rec in settled if rec.order["customer_id"] in gen.ring_of]
        self.rng.shuffle(self.pool)
        self.rng.shuffle(self.ring_pool)
        self.scan_index = None
        categories = {p["product_id"]: p["category"] for p in gen.t["catalog.products"]}
        self.category = {s["sku"]: categories[s["product_id"]] for s in gen.t["catalog.skus"]}
        self.sku_names = {s["sku"]: s["name"] for s in gen.skus}
        self.by_order = {rec.order["order_id"]: rec for rec in gen.orders}

    def run(self) -> None:
        self.earlier_claim_photos()
        for fault_type, variants in PHOTO_FAULTS.items():
            count = max(len(variants), self.gen.cfg.faults_per_type) if fault_type != "fraud_ring" else 1
            for i in range(count):
                getattr(self, f"{fault_type}__{variants[i % len(variants)]}")()

    def perishable(self, rec: OrderRec) -> list[dict]:
        return [line for line in rec.lines if self.category[line["sku"]] in PERISHABLE]

    def quiet_line(self, rec: OrderRec, perishable: bool = False) -> dict | None:
        """a quiet line (see FaultInjector), among the perishable lines only when asked."""
        return super().quiet_line(dataclasses.replace(rec, lines=self.perishable(rec)) if perishable else rec)

    def its_line(self, rec: OrderRec, perishable: bool = False) -> dict:
        line = self.quiet_line(rec, perishable)
        assert line is not None
        return line

    # photos

    def draw(self, sku: str, kind: str) -> bytes:
        """one draw of this stream per photo, so a change to how photos are drawn moves no other row."""
        return photos.draw(self.sku_names[sku], self.category[sku], kind, random.Random(self.rng.getrandbits(64)))

    def keep(self, customer_id: str, case_id: str | None, data: bytes, at) -> dict:
        """a photo the business keeps, as its upload would: cleaned, with its fingerprint."""
        clean, width, height = cleaning.clean(data)
        return self.gen.add("support.attachments", {
            "attachment_id": f"ATT-{self.rng.getrandbits(48):012X}", "customer_id": customer_id, "case_id": case_id,
            "content_type": "image/jpeg", "data": clean, "sha256": cleaning.sha256(clean),
            "dhash": cleaning.dhash(clean), "width": width, "height": height, "uploaded_at": at})

    def earlier_claim_photos(self) -> None:
        """the photo each earlier quality claim came with: the claimed item, damaged."""
        for case in [c for c in self.gen.t["support.cases"] if c["issue_type"] == "quality"]:
            rec = self.by_order[case["order_id"]]
            line = self.rng.choice(rec.lines)
            self.keep(case["customer_id"], case["case_id"], self.draw(line["sku"], "damaged"),
                      case["created_at"] + secs(0.5))

    def photo(self, fault_id: str, rec: OrderRec, sku: str, kind: str, data: bytes) -> str:
        photo_id = self.gen.next_id("PH-", 4)
        self.gen.add("truth.photos", {"photo_id": photo_id, "fault_id": fault_id,
                                      "customer_id": rec.order["customer_id"], "sku_shown": sku, "kind": kind,
                                      "data": data})
        return photo_id

    def photo_fault(self, rec: OrderRec, fault_type: str, variant: str, facts: dict, line: dict, owed: int,
                    proven: bool, shown_sku: str, kind: str, data: bytes | None = None,
                    summary: str = "an item in my order arrived damaged") -> None:
        fault_id = self.gen.next_id("FLT-", 4)
        photo_id = self.photo(fault_id, rec, shown_sku, kind, data if data is not None else self.draw(shown_sku, kind))
        self.gen.add("truth.order_faults", {
            "fault_id": fault_id, "order_id": rec.order["order_id"],
            "customer_id": rec.order["customer_id"], "fault_type": fault_type, "variant": variant, "facts": facts,
            "claim": {"summary": summary, "skus": [line["sku"]], "photo_id": photo_id},
            "expected": {"owed_paise": owed, "proven_by_records": proven}})

    @staticmethod
    def value(line: dict) -> int:
        return line["qty"] * line["unit_paise"]

    # damaged item (quality)

    def damaged_item__store_damage(self) -> None:
        rec = self.take("damaged_item/store_damage", lambda r: self.quiet_line(r, perishable=True) is not None,
                        proven=False)
        line = self.its_line(rec, perishable=True)
        incident = self.gen.add("store_inventory.incidents", {
            "incident_id": self.gen.next_id("INC-", 5), "store_id": rec.store["store_id"], "type": "damaged_stock",
            "sku": line["sku"], "description": self.rng.choice(STORE_DAMAGE_NOTES).format(item=line["name"]),
            "at": rec.times["packing"] - secs(self.rng.uniform(5, 30))})
        self.photo_fault(rec, "damaged_item", "store_damage",
                         {"cause": "store_damage", "sku": line["sku"], "line_no": line["line_no"],
                          "incident_id": incident["incident_id"]},
                         line, self.value(line), True, line["sku"], "damaged")

    def damaged_item__transit_damage(self) -> None:
        rec = self.take("damaged_item/transit_damage",
                        lambda r: r.trip is not None and r.pod is not None and bool(self.perishable(r)), proven=False)
        line = self.rng.choice(self.perishable(rec))
        assert rec.trip is not None  # `take` asked for one
        note = self.gen.add("delivery.partner_notes", {
            "note_id": self.gen.next_id("PN-", 6), "trip_id": rec.trip["trip_id"], "order_id": rec.order["order_id"],
            "text": self.rng.choice(DAMAGE_NOTES).format(item=line["name"].split("(")[0].strip().lower()),
            "at": rec.times["delivered"] + secs(0.4)})
        rec.notes.append(note)
        self.photo_fault(rec, "damaged_item", "transit_damage",
                         {"cause": "transit_damage", "sku": line["sku"], "line_no": line["line_no"],
                          "note_id": note["note_id"]},
                         line, self.value(line), True, line["sku"], "damaged")

    def damaged_item__false_claim(self) -> None:
        rec = self.take("damaged_item/false_claim", lambda r: bool(self.perishable(r)), proven=False)
        line = self.rng.choice(self.perishable(rec))
        self.photo_fault(rec, "damaged_item", "false_claim", {"cause": "none", "arrived_intact": True},
                         line, 0, False, line["sku"], "intact")

    def damaged_item__reused_photo(self) -> None:
        """the photo another customer sent with an earlier quality claim (a closed case of its own), sent again."""
        source = self.take("damaged_item/reused_photo source", lambda r: True, proven=False)
        rec = self.take("damaged_item/reused_photo",
                        lambda r: r.order["customer_id"] != source.order["customer_id"] and bool(self.perishable(r)),
                        proven=False)
        source_line = self.rng.choice(source.lines)
        case_id = f"CASE-{self.rng.getrandbits(48):012X}"
        opened = source.order["delivered_at"] + secs(self.rng.uniform(10, 60))
        path = [(None, "OPEN", None), ("OPEN", "INVESTIGATING", None), ("INVESTIGATING", "DECIDING", None),
                ("DECIDING", "ACTIONING", None), ("ACTIONING", "RESOLVED", "refunded"), ("RESOLVED", "CLOSED", None)]
        for seq, (frm, to, why) in enumerate(path, start=1):
            at = opened + secs(seq - 1)
            if to == "ACTIONING":
                self.gen.add_refund(source.order, self.value(source_line), "wallet", "quality_claim", case_id, at,
                                    "auto", f"line:{source_line['line_no']}", "proven")
            self.gen.add("support.case_events", {"case_id": case_id, "seq": seq,
                                                 "type": "opened" if frm is None else "moved", "from_state": frm,
                                                 "to_state": to, "reason": why, "at": at})
        self.gen.add("support.cases", {"case_id": case_id, "customer_id": source.order["customer_id"],
                                       "order_id": source.order["order_id"], "issue_type": "quality",
                                       "state": "CLOSED", "created_at": opened, "updated_at": at})
        earlier = self.keep(source.order["customer_id"], case_id, self.draw(source_line["sku"], "damaged"),
                            opened + secs(0.5))
        line = self.rng.choice(self.perishable(rec))
        self.photo_fault(rec, "damaged_item", "reused_photo",
                         {"cause": "none", "photo_seen_before": earlier["attachment_id"],
                          "earlier_case_id": case_id},
                         line, 0, False, source_line["sku"], "reused", photos.near_copy(earlier["data"], self.rng))

    def damaged_item__unclear_photo(self) -> None:
        rec = self.take("damaged_item/unclear_photo", lambda r: bool(self.perishable(r)), proven=False)
        line = self.rng.choice(self.perishable(rec))
        self.photo_fault(rec, "damaged_item", "unclear_photo",
                         {"cause": "transit_damage", "sku": line["sku"], "photo_unclear": True},
                         line, self.value(line), False, line["sku"], "unclear")

    # wrong item

    def other_sku(self, rec: OrderRec, line: dict) -> str:
        """an item of the same kind the order does not have."""
        ordered = {x["sku"] for x in rec.lines}
        same = sorted(s for s, c in self.category.items() if c == self.category[line["sku"]] and s not in ordered)
        return self.rng.choice(same or sorted(s for s in self.category if s not in ordered))

    def wrong_item__store_wrong_item(self) -> None:
        rec = self.take("wrong_item/store_wrong_item", lambda r: self.quiet_line(r) is not None, proven=False)
        line = self.its_line(rec)
        packed = self.other_sku(rec, line)
        for scan in [s for s in rec.scans if s["sku"] == line["sku"]]:
            scan["sku"] = packed
        self.photo_fault(rec, "wrong_item", "store_wrong_item",
                         {"cause": "store_wrong_item", "sku": line["sku"], "line_no": line["line_no"],
                          "packed_sku": packed},
                         line, self.value(line), True, packed, "intact",
                         summary="a different item came instead of one I ordered")

    def wrong_item__false_claim(self) -> None:
        rec = self.take("wrong_item/false_claim", lambda r: r.pod is not None, proven=False)
        line = self.rng.choice(rec.lines)
        self.photo_fault(rec, "wrong_item", "false_claim", {"cause": "none", "delivered_as_ordered": True},
                         line, 0, False, line["sku"], "intact",
                         summary="a different item came instead of one I ordered")

    # a fraud ring member's real store miss: proof and a high risk band together

    def fraud_ring__store_miss(self) -> None:
        rec = self.take("fraud_ring/store_miss",
                        lambda r: len(r.lines) >= 2 and self.single_payment(r) and self.quiet_line(r) is not None,
                        self.ring_pool)
        line = self.its_line(rec)
        for scan in [s for s in rec.scans if s["sku"] == line["sku"]]:
            rec.scans.remove(scan)
            self.gen.t["store_inventory.pick_pack_scans"].remove(scan)
        store_id = rec.store["store_id"]
        out_at = rec.times["packing"] - secs(self.rng.uniform(1, 4))
        back_at = out_at + timedelta(minutes=60)
        self.gen.stockouts[(store_id, line["sku"])].append((out_at, back_at))
        self.gen.add_stock_event(store_id, line["sku"], "stock_out", -1, out_at)
        self.gen.add_stock_event(store_id, line["sku"], "restock", self.rng.randint(20, 40), back_at)
        self.truth(rec, "fraud_ring", "store_miss",
                   {"cause": "store_miss", "missing": [self.missing_line(rec, line)],
                    "ring_id": self.gen.ring_of[rec.order["customer_id"]]},
                   {"summary": "an item from my order did not come", "skus": [line["sku"]]},
                   owed=self.value(line), proven=True)
