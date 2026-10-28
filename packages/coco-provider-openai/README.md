# coco-provider-openai

The OpenAI Chat Completions backend as a coco `Model` provider. Depends only
on `coco-api` -- the provider facade contract -- plus `anyio` for the worker
thread; the HTTP call itself is the stdlib client, so there is no SDK to pin.

Setup:

1. Store the key encrypted -- the value never sits on disk in plaintext:

   ```bash
   coco secret set openai_api_key
   ```

2. Optional per-deployment settings under the plugin's own section of
   `config.toml`. Named configs are the switchable instances; `base_url`
   makes any OpenAI-compatible endpoint work (vLLM, gateways); an entry may
   point at its own secret with `api_key_secret`:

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

3. The bundled `openai` profile pairs the agent loop with this provider:

   ```bash
   coco-agent chat -p openai
   ```

   Inside a session, `/model <name>` switches to a named config.

Errors raise `coco.api.provider.ProviderError`, naming the provider and the
HTTP status.
