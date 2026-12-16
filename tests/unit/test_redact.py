from evolv.security.redact import redact_object, redact_text

JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
AWS = "AKIAIOSFODNN7EXAMPLE"


def test_secret_object_is_refused():
    assert redact_object({"kind": "Secret", "data": {"a": "b"}}) == {
        "kind": "Secret",
        "redacted": True,
    }


def test_env_value_redacted_by_name_and_placeholder_is_stable():
    pod = {
        "kind": "Pod",
        "spec": {
            "containers": [
                {
                    "name": "app",
                    "env": [
                        {"name": "DB_PASSWORD", "value": "hunter2"},
                        {"name": "LOG_LEVEL", "value": "info"},
                    ],
                }
            ]
        },
    }
    out = redact_object(pod)
    env = out["spec"]["containers"][0]["env"]
    assert env[0]["value"].startswith("[REDACTED:env:")
    assert env[1]["value"] == "info"
    assert redact_object(pod)["spec"]["containers"][0]["env"][0]["value"] == env[0]["value"]


def test_secret_key_ref_keeps_reference_only():
    pod = {
        "kind": "Pod",
        "spec": {
            "containers": [
                {
                    "name": "a",
                    "env": [
                        {"name": "X", "valueFrom": {"secretKeyRef": {"name": "s", "key": "k"}}}
                    ],
                }
            ]
        },
    }
    env = redact_object(pod)["spec"]["containers"][0]["env"]
    assert env[0]["valueFrom"] == {"secretKeyRef": {"name": "s", "key": "k"}}
    assert "value" not in env[0]


def test_managed_fields_and_last_applied_dropped():
    obj = {
        "kind": "Pod",
        "metadata": {
            "name": "p",
            "managedFields": [{"x": 1}],
            "annotations": {
                "kubectl.kubernetes.io/last-applied-configuration": "{}",
                "note": "keep",
            },
        },
    }
    out = redact_object(obj)
    assert "managedFields" not in out["metadata"]
    assert out["metadata"]["annotations"] == {"note": "keep"}


def test_patterns():
    assert JWT not in redact_text(f"token {JWT} seen")
    assert AWS not in redact_text(f"key {AWS}")
    assert "hunter2" not in redact_text("connect postgres://user:hunter2@db:5432/x")
    assert "password=hunter2" not in redact_text("password=hunter2")
    assert "[REDACTED:" in redact_text("password=hunter2")


def test_pattern_guards_keep_boundary_credentials_redacted():
    bearer = "Bearer " + "a" * 12
    gcp = "AIza" + "A" * 35
    pem = "-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----"
    assert bearer not in redact_text(bearer)
    assert gcp not in redact_text(gcp)
    assert "abc" not in redact_text(pem)
    assert "password=abcdef" not in redact_text("password=abcdef")


def test_configmap_data_redacted():
    out = redact_object({"kind": "ConfigMap", "data": {"db.host": "db.internal"}})
    assert out["data"]["db.host"].startswith("[REDACTED:configmap:")
