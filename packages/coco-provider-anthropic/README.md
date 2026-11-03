# coco-provider-anthropic

The Anthropic Messages API as a coco `Model` provider, over the official
`anthropic` SDK; the wire mapping lives in `convert.py` so tests pin it
without a client or a network. Depends only on `coco-api` -- the provider
facade contract -- never on the application or the core.

Setup:

1. Store the key encrypted -- the value never sits on disk in plaintext:

   ```bash
   coco secret set anthropic_api_key
   ```

2. Optional per-deployment settings under the plugin's own section of
   `config.toml`. `max_tokens` is the API's one required generation
   parameter; an entry may carry `base_url` (proxies), its own
   `api_key_secret`, `headers`, `extra_body` and `timeout`:

   ```toml
   [anthropic]
   default = "deep"

   [anthropic.models.deep]
   model = "claude-sonnet-4-5"
   max_tokens = 1024
   base_url = "https://proxy.example.com/v1"
   ```

3. Use the bundled profile, which pairs this provider with the agent loop:

   ```bash
   coco chat -p anthropic
   ```

Inside a session, `/model <name>` switches to a named config. The client
sends the default user agent `coco/<version>`; an entry's `headers` override
it. Errors raise `coco.api.errors.ProviderError`, naming the provider.

## Presets

A static catalogue on the plugin class (`presets`) lists the models a chat front offers on a fresh install: `claude-sonnet-5-5`, `claude-opus-5-5`, `claude-haiku-5-5`. It is read without any setup and maintained next to the adapter -- update it with the vendor's model directory.
