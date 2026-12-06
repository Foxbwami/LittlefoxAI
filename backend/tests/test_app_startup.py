import unittest

from backend.server.app import app, MODEL_AVAILABLE


class ApplicationStartupTests(unittest.TestCase):
    def setUp(self):
        app.config.update(TESTING=True, SECRET_KEY="test-secret")
        self.client = app.test_client()

    def test_app_imports_and_homepage_loads_without_model_checkpoint(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        # A clean checkout is expected to start even when trained weights are absent.
        self.assertFalse(MODEL_AVAILABLE)

    def test_profile_identity_is_session_scoped_not_client_supplied(self):
        first = app.test_client()
        second = app.test_client()

        first_identity = first.get("/profile").get_json()["user_id"]
        second_identity = second.get("/profile").get_json()["user_id"]
        self.assertNotEqual(first_identity, second_identity)

        first.post(
            "/profile",
            json={
                "user_id": "attacker-selected-user",
                "name": "Session One",
                "personality": "direct",
            },
        )
        first_profile = first.get("/profile").get_json()
        second_profile = second.get("/profile").get_json()

        self.assertEqual(first_profile["name"], "Session One")
        self.assertNotEqual(first_profile["user_id"], "attacker-selected-user")
        self.assertEqual(second_profile["name"], "")

    def test_code_execution_endpoint_is_forbidden(self):
        response = self.client.post(
            "/tools",
            json={"tool": "execute", "code": "print('not allowed')"},
        )
        self.assertEqual(response.status_code, 403)


if __name__ == "__main__":
    unittest.main()
