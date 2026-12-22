"""photos a customer sends with a claim, on the seeded test database: only an image is taken and only its pixels are
kept; a case takes only its customer's photos, each once; a read says how often the same picture came with another
claim before (the generated reused-photo fault is caught, an honest photo is not)."""

import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from hivemind_backend import photos
from hivemind_backend.app import app
from test_contract import bearer, check_body, check_problem, fault

pytestmark = pytest.mark.db


@pytest.fixture(scope="module")
def client(test_db):
    return TestClient(app)


@pytest.fixture(autouse=True)
def clean(clean_chat_state):
    yield


def fault_photo(t, variant: str) -> tuple[dict, bytes]:
    f = fault(t, "damaged_item", variant)
    return f, next(p["data"] for p in t["truth.photos"] if p["photo_id"] == f["claim"]["photo_id"])


def send(client, customer: str, data: bytes, content_type: str = "image/jpeg"):
    return client.post("/v1/attachments", headers=bearer(customer),
                       json={"content_type": content_type, "data_base64": base64.b64encode(data).decode()})


def sent(client, customer: str, data: bytes) -> dict:
    return check_body("/v1/attachments", send(client, customer, data), "post", 201)


def read(client, customer: str, attachment_id: str):
    return client.get(f"/v1/attachments/{attachment_id}", headers=bearer(customer))


def png_with_camera_data() -> bytes:
    img = Image.new("RGB", (300, 200), (200, 120, 40))
    for x in range(0, 300, 20):
        img.paste((20, 20, 20), (x, 0, x + 10, 200))
    exif = Image.Exif()
    exif[0x010F] = "SomeCamera"  # make
    exif[0x0112] = 6  # orientation: turned a quarter
    out = io.BytesIO()
    img.save(out, "PNG", exif=exif)
    return out.getvalue()


def test_only_the_pixels_are_kept(client, test_db):
    customer = test_db["orders.orders"][0]["customer_id"]
    kept = sent(client, customer, png_with_camera_data())
    assert kept["content_type"] == "image/jpeg" and kept["case_id"] is None
    assert (kept["width"], kept["height"]) == (200, 300)  # turned the way the camera said, then the note dropped
    body = check_body("/v1/attachments/{attachment_id}", read(client, customer, kept["attachment_id"]))
    data = base64.b64decode(body["data_base64"])
    assert photos.sha256(data) == kept["sha256"]
    with Image.open(io.BytesIO(data)) as img:
        assert img.format == "JPEG" and not img.getexif()


@pytest.mark.parametrize("data,why", [
    (b"just some text, not a photo", "not an image"),
    (b"GIF89a" + bytes(40), "not an image"),
    (None, "too small"),
], ids=["text", "gif", "tiny"])
def test_anything_but_a_photo_is_refused(data, why, client, test_db):
    if data is None:
        out = io.BytesIO()
        Image.new("RGB", (8, 8)).save(out, "PNG")
        data = out.getvalue()
    response = send(client, test_db["orders.orders"][0]["customer_id"], data, "image/png")
    check_problem("/v1/attachments", response, 422, "post")


def test_bad_base64_is_refused(client, test_db):
    response = client.post("/v1/attachments", headers=bearer(test_db["orders.orders"][0]["customer_id"]),
                           json={"content_type": "image/jpeg", "data_base64": "not*base64*at*all"})
    check_problem("/v1/attachments", response, 422, "post")


def test_a_case_takes_only_its_customers_photos_each_once(client, test_db):
    f, data = fault_photo(test_db, "store_damage")
    me, headers = f["customer_id"], bearer(f["customer_id"])
    other = next(c["customer_id"] for c in test_db["customer.customers"] if c["customer_id"] != me)
    mine, theirs = sent(client, me, data), sent(client, other, data)
    case = client.post("/v1/cases", headers=headers, json={"issue_type": "quality", "order_id": f["order_id"]}).json()
    url = f"/v1/cases/{case['case_id']}/attachments"
    linked = check_body("/v1/cases/{case_id}/attachments",
                        client.post(url, headers=headers, json={"attachment_ids": [mine["attachment_id"]]}), "post")
    assert [a["case_id"] for a in linked["attachments"]] == [case["case_id"]]
    again = client.post(url, headers=headers, json={"attachment_ids": [mine["attachment_id"]]})
    assert again.status_code == 200  # the same photo on the same case: nothing changes
    refused = client.post(url, headers=headers, json={"attachment_ids": [theirs["attachment_id"]]})
    check_problem("/v1/cases/{case_id}/attachments", refused, 404, "post")
    second = client.post("/v1/cases", headers=headers, json={"issue_type": "refund"}).json()
    taken = client.post(f"/v1/cases/{second['case_id']}/attachments", headers=headers,
                        json={"attachment_ids": [mine["attachment_id"]]})
    check_problem("/v1/cases/{case_id}/attachments", taken, 409, "post")
    check_problem("/v1/attachments/{attachment_id}", read(client, me, theirs["attachment_id"]), 404)


def seen(client, f: dict, data: bytes) -> dict:
    kept = sent(client, f["customer_id"], data)
    body = check_body("/v1/attachments/{attachment_id}", read(client, f["customer_id"], kept["attachment_id"]))
    return body["seen_on_other_claims"]


def test_a_reused_photo_is_seen_on_another_customers_claim(client, test_db):
    assert seen(client, *fault_photo(test_db, "reused_photo")) == {"same_customer": 0, "other_customers": 1}


@pytest.mark.parametrize("variant", ["store_damage", "transit_damage", "false_claim", "unclear_photo"])
def test_an_honest_photo_is_seen_nowhere(variant, client, test_db):
    assert seen(client, *fault_photo(test_db, variant)) == {"same_customer": 0, "other_customers": 0}


def test_a_photo_sent_again_by_its_own_customer_counts_as_theirs(client, test_db):
    earlier = test_db["support.attachments"][0]
    f = {"customer_id": earlier["customer_id"]}
    assert seen(client, f, earlier["data"]) == {"same_customer": 1, "other_customers": 0}


def test_the_customers_own_photo_on_a_case_about_the_same_order_is_not_another_claim(client, test_db):
    """before, a photo kept on the customer's refund case, sent again for the damaged item on the same order, counted
    as sent with another claim, and a person had to decide"""
    f, data = fault_photo(test_db, "store_damage")
    me, headers = f["customer_id"], bearer(f["customer_id"])
    other_order = next(o["order_id"] for o in test_db["orders.orders"]
                       if o["customer_id"] == me and o["order_id"] != f["order_id"])

    def on_a_case(issue_type: str, order_id: str) -> dict:
        case = client.post("/v1/cases", headers=headers, json={"issue_type": issue_type, "order_id": order_id}).json()
        photo = sent(client, me, data)
        client.post(f"/v1/cases/{case['case_id']}/attachments", headers=headers,
                    json={"attachment_ids": [photo["attachment_id"]]}).raise_for_status()
        return check_body("/v1/attachments/{attachment_id}",
                          read(client, me, photo["attachment_id"]))["seen_on_other_claims"]

    assert on_a_case("refund", f["order_id"]) == {"same_customer": 0, "other_customers": 0}
    assert on_a_case("quality", f["order_id"]) == {"same_customer": 0, "other_customers": 0}  # the same order
    assert on_a_case("quality", other_order) == {"same_customer": 2, "other_customers": 0}  # another order's claim
