"""The model catalogue: ``provider.*`` parsing and ``provider/model`` resolution."""

from typing import Any

import pytest

from coco.agent.catalogue import (
    CatalogueError,
    SelectionError,
    choices,
    parse_params,
    providers,
    resolve,
)
from coco.api.provider import CachePolicy, FailureMode, FailureTier, ModelSpec


def catalogue() -> dict[str, Any]:
    """One provider with connection fields and two models, plus a model-less one."""
    return {
        "provider": {
            "glm": {
                "type": "openai",
                "url": "https://open.bigmodel.cn/api/paas/v4",
                "secret": "glm_api_key",
                "headers": {"X-Team": "coco"},
                "timeout": 30,
                "extra_body": {"reasoning": {"effort": "low"}},
                "model": {
                    "glm-5.3": {
                        "id": "glm-4.5",
                        "params": {"max_tokens": 8192},
                        "meta": {"context_window": 128000},
                    },
                    "fast": {"id": "glm-4.5-air"},
                },
            },
            "empty": {"type": "anthropic"},
        }
    }


def test_providers_keep_configuration_order_and_model_less_providers():
    glm, empty = providers(catalogue())
    assert (glm.name, glm.type) == ("glm", "openai")
    assert glm.url == "https://open.bigmodel.cn/api/paas/v4"
    assert glm.secret == "glm_api_key"
    assert glm.headers == {"X-Team": "coco"}
    assert glm.timeout == 30.0
    assert glm.extra_body == {"reasoning": {"effort": "low"}}
    assert [(model.name, model.id) for model in glm.models] == [
        ("glm-5.3", "glm-4.5"),
        ("fast", "glm-4.5-air"),
    ]
    assert glm.models[0].params == {"max_tokens": 8192}
    assert glm.models[0].meta == {"context_window": 128000}
    assert (glm.models[1].params, glm.models[1].meta) == ({}, {})
    assert empty.name == "empty"
    assert empty.models == ()


def test_choices_build_the_fully_resolved_call_spec():
    first, _ = choices(catalogue())
    assert first.selection == "glm/glm-5.3"
    assert first.label == "glm / glm-5.3 (glm-4.5)"
    assert first.type == "openai"
    assert first.spec.id == "glm-4.5"
    assert first.spec.url == "https://open.bigmodel.cn/api/paas/v4"
    assert first.spec.secret == "glm_api_key"
    assert first.spec.headers == {"X-Team": "coco"}
    assert first.spec.timeout == 30.0
    assert first.spec.extra_body == {"reasoning": {"effort": "low"}}
    assert first.spec.params == {"max_tokens": 8192}
    assert first.meta == {"context_window": 128000}


def test_params_and_meta_are_separate_channels():
    """Request params reach the call spec; metadata rides beside it and never
    does -- the two tables are read from different keys and never mix."""
    config = {
        "provider": {
            "local": {
                "type": "openai",
                "model": {
                    "m": {
                        "id": "wire",
                        "params": {"temperature": 0.2},
                        "meta": {"context_window": 128000},
                    }
                },
            }
        }
    }
    (choice,) = choices(config)
    assert choice.spec.params == {"temperature": 0.2}
    assert choice.meta == {"context_window": 128000}


def test_model_endpoint_fields_override_the_provider():
    """A model entry may point at its own endpoint, credential, headers,
    timeout and extra body; each set key replaces the provider's value."""
    config = {
        "provider": {
            "glm": {
                "type": "openai",
                "url": "https://provider.example/v1",
                "secret": "provider_key",
                "headers": {"X-Scope": "provider"},
                "timeout": 30,
                "extra_body": {"reasoning": {"effort": "low"}},
                "model": {
                    "m": {
                        "id": "wire",
                        "url": "https://model.example/v1",
                        "secret": "model_key",
                        "headers": {"X-Scope": "model"},
                        "timeout": 5,
                        "extra_body": {"reasoning": {"effort": "high"}},
                    }
                },
            }
        }
    }
    (choice,) = choices(config)
    assert choice.spec.url == "https://model.example/v1"
    assert choice.spec.secret == "model_key"
    assert choice.spec.headers == {"X-Scope": "model"}
    assert choice.spec.timeout == 5.0
    assert choice.spec.extra_body == {"reasoning": {"effort": "high"}}


def test_model_endpoint_fields_inherit_the_provider_when_absent():
    choice, _ = choices(catalogue())
    assert choice.spec.url == "https://open.bigmodel.cn/api/paas/v4"
    assert choice.spec.secret == "glm_api_key"
    assert choice.spec.headers == {"X-Team": "coco"}
    assert choice.spec.timeout == 30.0
    assert choice.spec.extra_body == {"reasoning": {"effort": "low"}}


def test_failure_tiers_parse_into_the_call_spec():
    config = {
        "provider": {
            "local": {
                "type": "openai",
                "model": {
                    "m": {
                        "id": "wire",
                        "failure_tiers": [
                            {
                                "mode": "rate_limit",
                                "after": 2,
                                "every": 3,
                                "count": 4,
                                "status": 429,
                            },
                            {"mode": "timeout", "seconds": 1.5},
                        ],
                    }
                },
            }
        }
    }
    (choice,) = choices(config)
    assert choice.spec.failure_tiers == (
        FailureTier(
            mode=FailureMode.RATE_LIMIT,
            after=2,
            every=3,
            count=4,
            status=429,
        ),
        FailureTier(mode=FailureMode.TIMEOUT, seconds=1.5),
    )


def test_a_model_without_failure_tiers_injects_none():
    choice, _ = choices(catalogue())
    assert choice.spec.failure_tiers == ()


@pytest.mark.parametrize(
    "tiers",
    [
        {},
        3,
        [3],
        [{"mode": "rate_limit", "unknown": 1}],
        [{"mode": "not-a-mode"}],
        [{"mode": "rate_limit", "after": -1}],
        [{"mode": "rate_limit", "every": 0}],
        [{"mode": "rate_limit", "count": -1}],
        [{"mode": "rate_limit", "status": 99}],
        [{"mode": "rate_limit", "status": 600}],
        [{"mode": "timeout", "seconds": -1}],
        [{"mode": "rate_limit", "after": True}],
        [{"mode": "rate_limit", "count": "2"}],
        [{"mode": "timeout", "seconds": "1"}],
    ],
)
def test_a_malformed_failure_tier_is_a_catalogue_error(tiers):
    config = {
        "provider": {
            "local": {
                "type": "openai",
                "model": {"m": {"id": "wire", "failure_tiers": tiers}},
            }
        }
    }
    with pytest.raises(CatalogueError):
        choices(config)


def test_a_bare_model_spec_carries_no_failure_tiers():
    assert ModelSpec(id="wire").failure_tiers == ()


def test_meta_is_free_form():
    """Metadata is whatever the configuration says: nested tables and lists
    survive as they are, and a model without metadata carries an empty table."""
    meta = {
        "context_window": 128000,
        "capabilities": ["tools", "vision"],
        "vendor": {"tier": "pro"},
    }
    config = {
        "provider": {
            "local": {
                "type": "openai",
                "model": {
                    "m": {"id": "wire", "meta": meta},
                    "bare": {"id": "wire-2"},
                },
            }
        }
    }
    rich, bare = choices(config)
    assert rich.meta == meta
    assert rich.spec.params == {}
    assert bare.meta == {}


@pytest.mark.parametrize(
    "entry",
    [
        {"id": "wire", "max_tokens": 8192},
        {"id": "wire", "temperature": 0.2},
        {"id": "wire", "context_window": 128000},
        {"id": "wire", "params": {}, "seed": 1},
    ],
)
def test_only_the_declared_keys_fit_a_model_entry(entry):
    """Any other key is a typo -- notably a request parameter written at the
    entry's top level instead of under ``params``."""
    with pytest.raises(CatalogueError) as exc:
        choices({"provider": {"local": {"type": "openai", "model": {"m": entry}}}})
    assert "unknown keys" in str(exc.value)


@pytest.mark.parametrize("value", [[], 3, "x"])
def test_params_and_meta_must_be_tables(value):
    """Both channel keys take a mapping or nothing at all."""
    for key in ("params", "meta"):
        config = {
            "provider": {"local": {"type": "openai", "model": {"m": {"id": "w", key: value}}}}
        }
        with pytest.raises(CatalogueError):
            choices(config)


def test_resolve_finds_the_named_model():
    assert resolve(catalogue(), "glm/fast").spec.id == "glm-4.5-air"


@pytest.mark.parametrize("selection", ["", "glm", "glm/", "/fast", "glm/ghost", "ghost/fast"])
def test_a_malformed_or_unknown_selection_is_a_selection_error(selection):
    with pytest.raises(SelectionError):
        resolve(catalogue(), selection)


@pytest.mark.parametrize(
    "config",
    [
        {"provider": []},
        {"provider": {"glm": []}},
        {"provider": {"glm": {"model": {}}}},
        {"provider": {"glm": {"type": "openai", "unknown": 1}}},
        {"provider": {"glm": {"type": "openai", "url": 3}}},
        {"provider": {"glm": {"type": "openai", "secret": 3}}},
        {"provider": {"glm": {"type": "openai", "headers": {"X": 3}}}},
        {"provider": {"glm": {"type": "openai", "timeout": True}}},
        {"provider": {"a/b": {"type": "openai"}}},
        {"provider": {"glm": {"type": "openai", "model": []}}},
        {"provider": {"glm": {"type": "openai", "model": {"m": {}}}}},
        {"provider": {"glm": {"type": "openai", "model": {"m": {"params": {}, "meta": {}}}}}},
        {"provider": {"glm": {"type": "openai", "model": {"m/e": {"id": "x"}}}}},
        {"provider": {"glm": {"type": "openai", "model": {"m": {"id": "x", "url": 3}}}}},
        {"provider": {"glm": {"type": "openai", "model": {"m": {"id": "x", "secret": 3}}}}},
        {"provider": {"glm": {"type": "openai", "model": {"m": {"id": "x", "headers": {"X": 3}}}}}},
        {"provider": {"glm": {"type": "openai", "model": {"m": {"id": "x", "timeout": True}}}}},
        {"provider": {"glm": {"type": "openai", "model": {"m": {"id": "x", "extra_body": []}}}}},
    ],
)
def test_invalid_configuration_is_a_catalogue_error(config):
    with pytest.raises(CatalogueError) as exc:
        choices(config)
    assert not isinstance(exc.value, SelectionError), "parse errors are not stale selections"


def test_a_broken_catalogue_is_not_a_selection_error():
    with pytest.raises(CatalogueError) as exc:
        resolve({"provider": [1]}, "glm/x")
    assert not isinstance(exc.value, SelectionError)


def test_an_empty_provider_section_is_an_empty_catalogue():
    assert choices({}) == ()
    assert providers({}) == ()


def test_a_model_cache_policy_parses_into_the_call_spec():
    config = {
        "provider": {
            "local": {
                "type": "anthropic",
                "model": {
                    "m": {
                        "id": "wire",
                        "cache": {
                            "enabled": True,
                            "ttl": "1h",
                            "retention": "24h",
                            "key": "session-key",
                        },
                    }
                },
            }
        }
    }
    (choice,) = choices(config)
    assert choice.spec.cache == CachePolicy(
        enabled=True, ttl="1h", retention="24h", key="session-key"
    )


def test_absent_cache_policy_defaults_to_off():
    choice, _ = choices(catalogue())
    assert choice.spec.cache is None
    assert ModelSpec(id="wire").cache is None


@pytest.mark.parametrize(
    "cache",
    [
        [],
        "on",
        {"enabled": "yes"},
        {"ttl": "10m"},
        {"ttl": 5},
        {"retention": "forever"},
        {"key": 3},
        {"unknown": True},
    ],
)
def test_a_malformed_cache_policy_is_a_catalogue_error(cache):
    config = {
        "provider": {
            "local": {
                "type": "openai",
                "model": {"m": {"id": "wire", "cache": cache}},
            }
        }
    }
    with pytest.raises(CatalogueError) as exc:
        choices(config)
    assert "cache" in str(exc.value)


@pytest.mark.parametrize(
    "key", ["cache_control", "prompt_cache_key", "prompt_cache_retention"]
)
def test_reserved_cache_params_are_rejected_by_the_catalogue(key):
    config = {
        "provider": {
            "local": {
                "type": "openai",
                "model": {"m": {"id": "wire", "params": {key: "x"}}},
            }
        }
    }
    with pytest.raises(CatalogueError) as exc:
        choices(config)
    assert key in str(exc.value)


def test_the_model_form_rejects_reserved_cache_params():
    with pytest.raises(ValueError) as exc:
        parse_params("prompt_cache_key=session")
    assert "prompt_cache_key" in str(exc.value)
