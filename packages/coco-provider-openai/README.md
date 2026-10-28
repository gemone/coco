# coco-provider-openai

The OpenAI Chat Completions backend as a coco `Model` provider. Depends only
on `coco-api` -- the provider facade contract -- plus `anyio` for the worker
thread; the HTTP call itself is the stdlib client, so there is no SDK to pin.

Setup:

1. Put the key in `~/.config/coco/credentials.toml`:

   ```toml
   openai_api_key = "sk-..."
   ```

2. Optional per-deployment settings under the plugin's own section of
   `config.toml` -- `base_url` makes any OpenAI-compatible endpoint work
   (vLLM, gateways):

   ```toml
   [openai]
   model = "gpt-4o-mini"
   base_url = "https://api.openai.com/v1"
   ```

3. The bundled `openai` profile carries two instances of one path --
   `openai-fast` and `openai-deep` (both section names above). Which one is
   the default is a config decision:

   ```toml
   [select]
   Model = "openai-deep"
   ```

   ```bash
   coco-agent chat -p openai
   ```

   Inside a session, `/model openai-fast` switches instances.

Errors raise `coco.api.provider.ProviderError`, naming the provider and the
HTTP status.
