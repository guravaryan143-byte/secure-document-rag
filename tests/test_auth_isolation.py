"""Authentication, authorisation and per-user data isolation."""
import time
import uuid

import jwt
import pytest

from app.security.tokens import AUDIENCE, ISSUER
from app.utils.errors import VectorStoreError
from conftest import make_settings


def _code(r):
    return r.json()["error"]["code"]


def test_register_login_me_flow(ctx):
    r = ctx.client.post("/api/auth/register", json={"username": "alice", "password": "correct-horse-battery"})
    assert r.status_code == 201 and r.json()["token_type"] == "bearer" and r.json()["expires_in"] == 3600
    login = ctx.client.post("/api/auth/login", json={"username": "ALICE", "password": "correct-horse-battery"})  # case-insensitive
    assert login.status_code == 200
    me = ctx.client.get("/api/auth/me", headers={"Authorization": f"Bearer {login.json()['access_token']}"})
    assert me.json()["username"] == "alice"


def test_passwords_are_hashed_never_stored_in_plaintext(ctx):
    ctx.register("alice", "correct-horse-battery")
    stored = ctx.app.state.services.db.get_user_by_username("alice").password_hash
    assert stored.startswith("scrypt$") and "correct-horse-battery" not in stored


def test_duplicate_weak_and_unknown_fields_rejected(ctx):
    ctx.register("alice")
    assert _code(ctx.client.post("/api/auth/register", json={"username": "Alice", "password": "another-long-password"})) == "USERNAME_TAKEN"
    assert ctx.client.post("/api/auth/register", json={"username": "bob", "password": "short"}).status_code == 422
    assert ctx.client.post("/api/auth/register", json={"username": "b o b!", "password": "long-enough-password"}).status_code == 422
    assert ctx.client.post("/api/auth/register", json={"username": "bob", "password": "long-enough-password", "is_admin": True}).status_code == 422


def test_login_errors_do_not_reveal_which_part_was_wrong(ctx):
    ctx.register("alice")
    wrong_pw = ctx.client.post("/api/auth/login", json={"username": "alice", "password": "nope-nope-nope"})
    unknown = ctx.client.post("/api/auth/login", json={"username": "ghost", "password": "nope-nope-nope"})
    assert wrong_pw.status_code == unknown.status_code == 401 and wrong_pw.json()["error"] == {**unknown.json()["error"], "request_id": wrong_pw.json()["error"]["request_id"]}


DOC = str(uuid.uuid4())


@pytest.mark.parametrize("method,path", [
    ("get", "/api/auth/me"), ("get", "/api/documents"), ("post", "/api/query"), ("post", "/api/documents/upload"),
    ("delete", f"/api/documents/{DOC}"), ("get", f"/api/documents/{DOC}/sources"),
])
def test_protected_endpoints_require_a_token(ctx, method, path):
    assert getattr(ctx.client, method)(path).status_code == 401


def _forge(secret, **overrides):
    claims = {"sub": "x", "iat": int(time.time()), "exp": int(time.time()) + 600, "iss": ISSUER, "aud": AUDIENCE, **overrides}
    return jwt.encode(claims, secret, algorithm="HS256")


def test_forged_expired_and_tampered_tokens_are_rejected(ctx):
    h = ctx.register()
    uid = ctx.client.get("/api/auth/me", headers=h).json()["id"]
    secret = "t" * 48
    good = h["Authorization"].split()[1]
    bad_tokens = {
        "tampered": good[:-3] + ("aaa" if not good.endswith("aaa") else "bbb"),
        "wrong secret": _forge("w" * 48, sub=uid),
        "alg none": jwt.encode({"sub": uid, "exp": int(time.time()) + 600, "iat": int(time.time()), "iss": ISSUER, "aud": AUDIENCE}, key="", algorithm="none"),
        "wrong audience": _forge(secret, sub=uid, aud="someone-else"),
        "no expiry": jwt.encode({"sub": uid, "iat": int(time.time()), "iss": ISSUER, "aud": AUDIENCE}, secret, algorithm="HS256"),
        "garbage": "not.a.jwt",
    }
    for label, token in bad_tokens.items():
        r = ctx.client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 401, label
    expired = ctx.client.get("/api/auth/me", headers={"Authorization": "Bearer " + _forge(secret, sub=uid, exp=int(time.time()) - 5)})
    assert expired.status_code == 401 and _code(expired) == "TOKEN_EXPIRED"
    assert ctx.client.get("/api/auth/me", headers={"Authorization": "Bearer " + _forge(secret, sub="no-such-user")}).status_code == 401


def test_users_cannot_see_or_touch_each_others_documents(ctx):
    """Test 6: unauthorised access to another user's document is rejected on every operation."""
    alice, bob = ctx.register("alice"), ctx.register("bobby")
    doc = ctx.upload_report(alice)
    assert ctx.client.get("/api/documents", headers=bob).json()["documents"] == []
    assert _code(ctx.client.get(f"/api/documents/{doc['id']}/sources", headers=bob)) == "DOCUMENT_NOT_FOUND"
    assert ctx.client.delete(f"/api/documents/{doc['id']}", headers=bob).status_code == 404
    r = ctx.ask(bob, "What was the revenue growth in 2025?", document_ids=[doc["id"]])
    ghost = ctx.ask(bob, "What was the revenue growth in 2025?", document_ids=[str(uuid.uuid4())])
    assert r.status_code == ghost.status_code == 404 and _code(r) == _code(ghost)  # no existence oracle
    assert len(ctx.client.get("/api/documents", headers=alice).json()["documents"]) == 1  # untouched by bob's delete
    assert ctx.ask(alice, "What was the revenue growth in 2025?").json()["answered"] is not None


def test_unscoped_search_only_returns_the_callers_chunks(ctx):
    alice, bob = ctx.register("alice"), ctx.register("bobby")
    a_doc = ctx.upload_report(alice, filename="alice.pdf")
    assert ctx.ask(bob, "What was the revenue growth in 2025?").json()["reason"] == "no_documents"
    b_doc = ctx.upload_report(bob, filename="bob.pdf")
    body = ctx.ask(bob, "What was the revenue growth in 2025?").json()
    assert body["sources"] and {s["document_id"] for s in body["sources"]} == {b_doc["id"]}
    assert a_doc["id"] not in str(body)


def test_vector_layer_enforces_isolation_by_itself(ctx):
    """Defence in depth: even a buggy caller cannot cross tenants through the vector store."""
    alice, bob = ctx.register("alice"), ctx.register("bobby")
    a_doc = ctx.upload_report(alice)
    store = ctx.app.state.services.vectors
    bob_id = ctx.client.get("/api/auth/me", headers=bob).json()["id"]
    alice_id = ctx.client.get("/api/auth/me", headers=alice).json()["id"]
    import asyncio
    vec = asyncio.run(ctx.app.state.services.embedder.embed_query("revenue growth 2025"))
    assert store.query(vec, user_id=bob_id, document_ids=None, top_k=10) == []
    assert store.query(vec, user_id=bob_id, document_ids=[a_doc["id"]], top_k=10) == []  # alice's doc id + bob's identity
    assert store.query(vec, user_id=alice_id, document_ids=None, top_k=10)
    with pytest.raises(VectorStoreError):
        store.query(vec, user_id="", document_ids=None, top_k=5)  # there is no unscoped search
    store.delete_document(bob_id, a_doc["id"])  # bob "deleting" alice's doc at vector level does nothing
    assert store.list_chunk_locations(alice_id, a_doc["id"])


def test_client_supplied_document_ids_are_never_trusted(ctx):
    h = ctx.register()
    r = ctx.upload(h, b"A short text document about gardening and tomatoes.", "g.txt", "text/plain", )
    assert r.json()["id"] != "client-chosen" and uuid.UUID(r.json()["id"])
    assert ctx.client.get("/api/documents/not-a-uuid/sources", headers=h).status_code == 422
    assert ctx.client.post("/api/query", headers=h, json={"question": "x", "document_ids": ["../../etc/passwd"]}).status_code == 422


def test_registration_can_be_closed(make_ctx):
    ctx = make_ctx(allow_registration=False)
    r = ctx.client.post("/api/auth/register", json={"username": "alice", "password": "correct-horse-battery"})
    assert r.status_code == 403 and _code(r) == "REGISTRATION_CLOSED"


def test_repeated_failed_logins_lock_the_account_temporarily(make_ctx):
    ctx = make_ctx(login_max_failures=3)
    ctx.register("alice", "correct-horse-battery")
    for _ in range(3):
        assert ctx.client.post("/api/auth/login", json={"username": "alice", "password": "wrong-wrong-wrong"}).status_code == 401
    locked = ctx.client.post("/api/auth/login", json={"username": "alice", "password": "correct-horse-battery"})
    assert locked.status_code == 429 and "Retry-After" in locked.headers


def test_rate_limits(make_ctx):
    ctx = make_ctx(rate_limit_query_per_minute=3)
    h = ctx.register()
    assert [ctx.ask(h, "hello there").status_code for _ in range(3)] == [200, 200, 200]
    r = ctx.ask(h, "hello there")
    assert r.status_code == 429 and _code(r) == "RATE_LIMITED" and int(r.headers["Retry-After"]) >= 1

    ctx = make_ctx(rate_limit_auth_per_minute=3)
    codes = [ctx.client.post("/api/auth/login", json={"username": "u", "password": "p"}).status_code for _ in range(5)]
    assert codes[:3] == [401, 401, 401] and codes[3:] == [429, 429]


def test_global_per_ip_flood_protection(make_ctx):
    ctx = make_ctx(rate_limit_default_per_minute=5)
    codes = [ctx.client.get("/api/auth/me").status_code for _ in range(7)]
    assert codes[:5] == [401] * 5 and codes[5:] == [429, 429]
    assert ctx.client.get("/api/health").status_code == 200  # liveness probe is exempt
