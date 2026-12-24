import pytest
from fastapi.testclient import TestClient

from hivemind_backend.app import app


@pytest.fixture
def client(test_db):
    return TestClient(app)
