"""The model catalogue: ``[provider.*]`` parsing and ``provider/model`` resolution."""

from typing import Any

import pytest

from coco.agent.catalogue import (
    CatalogueError,
    SelectionError,
    choices,
    providers,
    resolve,
)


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
                    "glm-5.3": {"id": "glm-4.5", "max_tokens": 8192},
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
        {"provider": {"glm": {"type": "openai", "model": {"m/e": {"id": "x"}}}}},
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
