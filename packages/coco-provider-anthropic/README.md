# coco-provider-anthropic

The Anthropic Messages API as a coco `Model` adapter, over the official
`anthropic` SDK; the wire mapping lives in `convert.py` so tests pin it without
a client or a network. It is a stateless wire interface: the caller resolves one
`coco.api.provider.ModelSpec` per call, and the adapter maps it to the SDK. The
package depends only on `coco-api` -- the provider facade contract -- never on
the application or the core.

Setup:

1. Store the key encrypted -- the value never sits on disk in plaintext:

   ```bash
   coco secret set anthropic_api_key
   ```

2. Configure a provider instance per endpoint under `provider` in
   `config.yaml`. `type` names the adapter; `secret` names a credential, not
   the key itself. A provider holds any number of models, each keyed by model
   name and carrying `id`, `params`, optional `meta` and an optional `cache`
   policy: `id` is the wire model id, `params` is the request-parameter table,
   `meta` is free-form metadata that is never sent to the API, and `cache`
   enables prompt-cache breakpoints (`enabled`, optional `ttl` of `5m` or
   `1h`; off by default so request bodies stay unchanged when disabled):

   ```yaml
   provider:
     anthropic:
       type: anthropic
       secret: anthropic_api_key
       model:
         claude-sonnet-4-5:
           id: claude-sonnet-4-5
           params:
             max_tokens: 1024
     proxy:
       type: anthropic
       url: https://proxy.example.com
       secret: proxy_key
       model:
         claude-opus-5-5:
           id: claude-opus-5-5
   ```

   `url` defaults to `https://api.anthropic.com`, `timeout` to 120 seconds, and
   an empty `secret` means a keyless endpoint (the SDK receives a placeholder
   key). `max_tokens` is required by the API: the adapter supplies 1024 when
   `params` does not set it. The parser is strict: an unknown provider key, an
   unknown model-entry key and a model entry without `id` fail when the
   catalogue is read. The adapter refuses request parameters that collide with
   the keys it builds itself (`model`, `messages`, `input`, `tools`, `timeout`,
   `extra_body`, `stream`, `system`, `instructions`, `cache_control`,
   `prompt_cache_key`, `prompt_cache_retention`).

3. Select a model by `provider/model`. `coco agent` injects every installed
   adapter the profile does not already list, so the bundled `agent` profile
   reaches this adapter. The bundled `anthropic` profile lists it alongside the
   agent loop:

   ```bash
   coco agent -p anthropic
   ```

   Inside the session:

   ```
   /model anthropic/claude-sonnet-4-5
   ```

   The chat front remembers a selection in `state.yaml`; with configured models
   and no selection it opens the menu.

The add-model form writes this configuration and asks only for the credential
name; the value is stored separately with `coco secret set`. Every call carries
its own `ModelSpec` (`id`, `url`, `secret`, `headers`, `timeout`, `extra_body`,
`params`), so a model configured after assembly is callable without a restart.
With caching enabled, the adapter marks the system prompt, the last tool
definition and the trailing conversation block with ephemeral `cache_control`
breakpoints; with caching disabled the request body is unchanged. Responses
carry `cache_read_input_tokens` and `cache_creation_input_tokens` in
`Message.usage` when the wire reports them, in both streaming and
non-streaming modes.
A missing credential raises `coco.api.errors.ProviderError` naming
`coco secret set`; the adapter reads no configuration at setup. Streaming is
caller-driven: passing `on_delta` makes the adapter send a streaming request
and call the sink with each non-empty delta, tagged `TEXT` for the reply body
or `REASONING` for the `thinking_delta` stream; without one the request is
non-streaming and the reply returns buffered. Thinking stays display-only: it
never enters the authoritative reply and is never persisted or sent back.
`stream` stays reserved -- the adapter sets it itself. One async SDK client
is cached per endpoint, credential and header set, and a rotated credential
rebuilds it. The client sends the default user agent `coco/<version>`; a
spec's `headers` override it. Errors raise `ProviderError`, naming the adapter;
a prompt over the model's context limit -- HTTP 400 or 413, a structured error
code, or a message saying the prompt is too long / exceeds the context window
-- carries the normalized reason `context_overflow`.
