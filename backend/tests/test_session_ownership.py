import pytest
from fastapi.testclient import TestClient

import api.main as main
import sessions
from auth_jwt import issue_token

PHONE_A = "+919876543210"
PHONE_B = "+919123456780"


@pytest.fixture()
def client():
    return TestClient(main.app)


def headers(phone):
    return {"Authorization": f"Bearer {issue_token(phone)}"}


def test_other_user_cannot_use_any_session_endpoint(client):
    action_id, _ = sessions.create_session(phone=PHONE_A, prompt_count=1)
    gaze_id, _ = sessions.create_gaze_session(phone=PHONE_A, dot_count=1)

    requests = [
        client.get("/enroll/reveal", params={"session_id": action_id, "index": 0}, headers=headers(PHONE_B)),
        client.post("/enroll/verify-prompt", headers=headers(PHONE_B), json={
            "session_id": action_id, "prompt_index": 0,
        }),
        client.get("/enroll/gaze-reveal", params={"session_id": gaze_id, "index": 0}, headers=headers(PHONE_B)),
        client.post("/enroll/gaze-verify", headers=headers(PHONE_B), json={
            "session_id": gaze_id, "index": 0,
        }),
        client.post("/call/join-verify", headers=headers(PHONE_B), json={
            "frames": [], "gaze_session_id": gaze_id,
        }),
    ]

    assert [response.status_code for response in requests] == [403] * 5
    assert all(response.json() == {"detail": "session_not_owned"} for response in requests)


def test_owner_can_use_each_session_endpoint_without_ownership_error(client):
    action_id, _ = sessions.create_session(phone=PHONE_A, prompt_count=1)
    gaze_id, _ = sessions.create_gaze_session(phone=PHONE_A, dot_count=1)

    requests = [
        client.get("/enroll/reveal", params={"session_id": action_id, "index": 0}, headers=headers(PHONE_A)),
        client.post("/enroll/verify-prompt", headers=headers(PHONE_A), json={
            "session_id": action_id, "prompt_index": 0,
        }),
        client.get("/enroll/gaze-reveal", params={"session_id": gaze_id, "index": 0}, headers=headers(PHONE_A)),
        client.post("/enroll/gaze-verify", headers=headers(PHONE_A), json={
            "session_id": gaze_id, "index": 0,
        }),
        client.post("/call/join-verify", headers=headers(PHONE_A), json={
            "frames": [], "gaze_session_id": gaze_id,
        }),
    ]

    assert all(response.status_code != 403 for response in requests)
