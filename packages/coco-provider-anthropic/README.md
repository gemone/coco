# coco-provider-anthropic

The Anthropic Messages API as a coco `Model` provider. Depends only on
`coco-api` -- the provider facade contract -- plus `anyio` for the worker
thread; the HTTP call itself is the stdlib client, so there is no SDK to pin.

Setup:

1. Store the key encrypted -- the value never sits on disk in plaintext:

   ```bash
   coco secret set anthropic_api_key
   ```

2. Optional per-deployment settings under the plugin's own section of
   `config.toml` (`max_tokens` is the API's one required generation
   parameter; `base_url` supports proxies; an entry may name its own secret
   with `api_key_secret`):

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
   coco-agent chat -p anthropic
   ```

Limitation of this first version: only plain user/assistant turns are mapped;
a `tool` message in the conversation raises `ProviderError`. Errors raise
`coco.api.provider.ProviderError`, naming the provider and the HTTP status.
