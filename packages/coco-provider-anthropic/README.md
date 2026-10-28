# coco-provider-anthropic

The Anthropic Messages API as a coco `Model` provider. Depends only on
`coco-api` -- the provider facade contract -- plus `anyio` for the worker
thread; the HTTP call itself is the stdlib client, so there is no SDK to pin.

Setup:

1. Put the key in `~/.config/coco/credentials.toml`:

   ```toml
   anthropic_api_key = "sk-ant-..."
   ```

2. Optional per-deployment settings under the plugin's own section of
   `config.toml` (`max_tokens` is the API's one required generation
   parameter):

   ```toml
   [anthropic]
   model = "claude-sonnet-4-5"
   max_tokens = 1024
   ```

3. Use the bundled profile, which pairs this provider with the agent loop:

   ```bash
   coco-agent chat -p anthropic
   ```

Limitation of this first version: only plain user/assistant turns are mapped;
a `tool` message in the conversation raises `ProviderError`. Errors raise
`coco.api.provider.ProviderError`, naming the provider and the HTTP status.
