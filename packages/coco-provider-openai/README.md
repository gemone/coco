# coco-provider-openai

The official OpenAI SDK as coco `Model` providers: two adapters -- Chat
Completions (`openai`, wire mapping in `convert.py`) and the Responses API
(`openai-responses`, `convert_responses.py`) -- sharing the credential check,
the named-config pool and one SDK client per named config. Depends only on
`coco-api` -- the provider facade contract -- never on the application or
the core.

Setup:

1. Store the key encrypted -- the value never sits on disk in plaintext:

   ```bash
   coco secret set openai_api_key
   ```

2. Optional per-deployment settings under the plugin's own section of
   `config.toml`. Named configs are the switchable instances; an entry may
   carry `base_url` (any OpenAI-compatible endpoint: vLLM, gateways), its own
   `api_key_secret`, `headers`, `extra_body` and `timeout`:

   ```toml
   [openai]
   default = "fast"

   [openai.models.fast]
   model = "gpt-4o-mini"

   [openai.models.deep]
   model = "o3"
   base_url = "https://gateway/v1"
   api_key_secret = "openai_gateway_key"
   ```

   The Responses adapter reads the same shape from its own
   `[openai-responses]` section.

3. The bundled profiles pair the agent loop with each adapter:

   ```bash
   coco chat -p openai
   coco chat -p openai-responses
   ```

Inside a session, `/model <name>` switches to a named config. Clients send
the default user agent `coco/<version>`; an entry's `headers` override it.
Errors raise `coco.api.errors.ProviderError`, naming the adapter.

## Presets

A static catalogue on the plugin class (`presets`) lists the models a chat front offers on a fresh install: `gpt-4o-mini`, `gpt-4o`, `o3` (Chat Completions), `gpt-5` (Responses). It is read without any setup and maintained next to the adapter -- update it with the vendor's model directory.
