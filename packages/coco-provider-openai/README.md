# coco-provider-openai

The official OpenAI SDK as coco `Model` adapters: Chat Completions (`openai`,
wire mapping in `convert.py`) and the Responses API (`openai-responses`,
`convert_responses.py`). Both are stateless wire interfaces: the caller resolves
one `coco.api.provider.ModelSpec` per call, and the adapter maps it to the SDK.
The package depends only on `coco-api` -- the provider facade contract -- never
on the application or the core.

Setup:

1. Store the key encrypted -- the value never sits on disk in plaintext:

   ```bash
   coco secret set openai_api_key
   ```

2. Configure a provider instance per endpoint under `provider` in
   `config.yaml`. `type` names the adapter; `secret` names a credential, not
   the key itself. A provider holds any number of models, each keyed by model
   name and carrying `id`, `params`, optional `meta` and an optional `cache`
   policy: `id` is the wire model id, `params` is the request-parameter table,
   `meta` is free-form metadata that is never sent to the API, and `cache`
   enables prompt caching (`enabled`, optional `key` sent as
   `prompt_cache_key`, optional `retention` of `in_memory` or `24h` sent as
   `prompt_cache_retention`; off by default so request bodies stay unchanged
   when disabled):

   ```yaml
   provider:
     openai:
       type: openai
       secret: openai_api_key
       model:
         gpt-4o-mini:
           id: gpt-4o-mini
     gateway:
       type: openai
       url: https://gateway.example.com/v1
       secret: gateway_key
       headers:
         X-Team: coco
       timeout: 30.0
       model:
         o3:
           id: o3
           params:
             max_tokens: 8192
           meta:
             display_name: o3
   ```

   `url` defaults to `https://api.openai.com/v1`, `timeout` to 120 seconds, and
   an empty `secret` means a keyless endpoint (the SDK receives a placeholder
   key). The parser is strict: an unknown provider key, an unknown model-entry
   key and a model entry without `id` fail when the catalogue is read. The
   adapter refuses request parameters that collide with the keys it builds
   itself (`model`, `messages`, `input`, `tools`, `timeout`, `extra_body`,
   `stream`, `stream_options`, `system`, `instructions`, `cache_control`,
   `prompt_cache_key`, `prompt_cache_retention`). The Responses adapter
   normalizes the output-cap name instead: a spec's `max_tokens` translates
   to `max_output_tokens` when `max_output_tokens` is absent, an explicit
   `max_output_tokens` passes through unchanged, and a spec carrying both
   keys is refused.

   The Responses adapter uses the same shape with
   `type: openai-responses`:

   ```yaml
   provider:
     responses:
       type: openai-responses
       secret: openai_api_key
       model:
         gpt-5-mini:
           id: gpt-5-mini
   ```

3. Select a model by `provider/model`. `coco agent` injects every installed
   adapter the profile does not already list, so the bundled `agent` profile
   reaches both types. The bundled `openai` and `openai-responses` profiles
   list one adapter each alongside the agent loop:

   ```bash
   coco agent -p openai
   coco agent -p openai-responses
   ```

   Inside the session:

   ```
   /model openai/gpt-4o-mini
   ```

   The chat front remembers a selection in `state.yaml`; with configured models
   and no selection it opens the menu.

The add-model form writes this configuration and asks only for the credential
name; the value is stored separately with `coco secret set`. Every call carries
its own `ModelSpec` (`id`, `url`, `secret`, `headers`, `timeout`, `extra_body`,
`params`), so a model configured after assembly is callable without a restart.
With caching enabled, the adapter forwards `prompt_cache_key` and
`prompt_cache_retention` when configured; with caching disabled the request
body is unchanged. Both wire families parse cached-prompt counts
(`prompt_tokens_details.cached_tokens` on Chat Completions and
`input_tokens_details.cached_tokens` on Responses) into
`Message.usage["cache_read_input_tokens"]` in streaming and non-streaming
modes. The cached count is a subset of `input_tokens`.
A missing credential raises `coco.api.errors.ProviderError` naming
`coco secret set`; the adapter reads no configuration at setup. Streaming is
caller-driven: passing `on_delta` makes the adapter send a streaming request
and call the sink with each non-empty delta, tagged `TEXT` for the reply body
or `REASONING` for display-only thinking; without one the request is
non-streaming and the reply returns buffered. Chat Completions forwards
`delta.reasoning_content` (DeepSeek) or `delta.reasoning` (some gateways) as
reasoning; Responses forwards `response.reasoning_summary_text.delta` and
`response.reasoning_text.delta`. Reasoning never enters the reply and is never
persisted or sent back. `stream` stays reserved -- the adapter sets it
itself. One async SDK client is cached per endpoint, credential and header
set, and a rotated credential rebuilds it. Clients send the default user agent
`coco/<version>`; a spec's `headers` override it. Errors raise `ProviderError`,
naming the adapter; a prompt over the model's context limit -- HTTP 400 or 413,
a structured `context_length_exceeded` code, a stream `error` /
`response.failed` event naming it, or a message saying the maximum context
length was exceeded -- carries the normalized reason `context_overflow`.
