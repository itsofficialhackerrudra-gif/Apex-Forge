# Truth Verification Proof: 3D Asset Factory

**Check date:** 25 December 2026. **Method:** web documentation aur public reports.

**Yeh live API proof nahi hai.** Kisi bhi API ko aapki keys se call nahi kiya gaya. Live proof `python scripts/verify_all_15_apis.py` chalane par milega.

## Result

- **10 API IDs** docs/listings mein mile.
- **1 uncertain:** Qwen4 (agent 10).
- **3 aapke diye roop mein free use ke layak nahi:** agents 2, 5, 8. Inke replacement lagaye gaye hain.
- **1 compute agent:** Kaggle.

## 15-agent table

✅ = listed, ⚠️ = uncertain, ❌ = requested ID badla gaya

| # | Requested | Status | Config mein active | Provider | Free limit |
|---|---|---|---|---|---|
| 1 | `gemma-4-31b-it` | ✅ | same | Google AI Studio | 30 RPM, 14,400 RPD, 16K TPM (third-party) |
| 2 | `gemini-2.5-flash` | ❌ | `gemini-3.5-flash-lite` | Google AI Studio | 15 RPM, 500 RPD, 250K TPM (third-party) |
| 3 | `openai/gpt-oss-120b` | ✅ | same | Groq | 10 RPM, 100 RPD (sources takraate hain) |
| 4 | `qwen/qwen3.8-27b` | ✅ | same | Groq | 10 RPM, 100 RPD (sources takraate hain) |
| 5 | `llama-3.3-70b-versatile` | ❌ | `openai/gpt-oss-20b` | Groq | 10 RPM, 100 RPD (sources takraate hain) |
| 6 | `@cf/black-forest-labs/flux-2-klein-4b` | ✅ | same | Cloudflare | 10,000 neurons/day (shared) |
| 7 | `@cf/moondream/moondream3.1-9B-A2B` | ✅ | same | Cloudflare | wahi shared pool |
| 8 | `microsoft/trellis-2` | ❌ | `microsoft/TRELLIS-image-large` | Kaggle par local | GPU hours |
| 9 | `nvidia/nemotron-3.5-super-vl-120b-a12b` | ✅ | same | NVIDIA NIM | ~40 RPM (publish nahi) |
| 10 | `Qwen/Qwen4-35B-A3B` | ⚠️ | `qwen/qwen4-35b-a3b` | NVIDIA NIM | ~40 RPM (publish nahi) |
| 11 | `openrouter/free` | ✅ | same | OpenRouter | 20 RPM, 50/day (shared) |
| 12 | `particle-ai/particle-1:free` | ✅ | same | OpenRouter | wahi shared 50/day |
| 13 | `nvidia/nemotron-3-ultra-550b-a55b:free` | ✅ | same | OpenRouter | wahi shared 50/day |
| 14 | `command-a-03-2025` | ✅ | same | Cohere | 20 RPM, 1,000 calls/month |
| 15 | Kaggle T4 x2 | ✅ | `NvidiaTeslaT4` | Kaggle | ~30 h/week, 12 h/session |

Exact endpoint URLs `config/agents.json` mein hain.

## Badlav aur unke saboot

**Agent 2.** `gemini-2.5-flash` 1 December 2026 ko band hua. Requests ab `gemini-3.5-flash-lite` par redirect hoti hain, aur yeh AI Studio mein select nahi hota.
Source: https://aistudio.google.com/docs/deprecations

**Agent 5.** Groq ne 16 August 2026 ko `llama-3.3-70b-versatile` Free aur Developer plans se hata diya. Ab yeh Enterprise model hai. `gpt-oss-20b` isliye chuna taaki agent 3 se alag quota bucket mile.
Source: https://www.maximem.ai/blog/groq-api-pricing-2026

**Agent 8.** TRELLIS.2 ka NVIDIA free endpoint "Not available" hai, sirf Docker download hai.
Source: https://build.nvidia.com/microsoft/trellis.2

TRELLIS.2 ko aam taur par 24 GB VRAM chahiye (kuch sources 512³ par 16 GB batate hain). Kaggle ka har T4 16 GB hai, aur do cards ki memory apne aap judti nahi. TRELLIS v1 ka minimum 16 GB hai, isliye wahi chuna. **Yeh tight fit hai.** Texture bake par out-of-memory ho sakta hai, aur yeh GPU par test hona baaki hai.
Sources: https://freeapihub.com/ai-models/trellis-2 , https://smeltcore.com/recipes/trellis-image-large-on-rtx-5060-ti-image-to-3d-mesh-generation-at-the-16-gb-floor/

## Jin par nazar rakhni hai

- **Groq limits:** ek source 30 RPM / 1,000 RPD kehta hai, doosra (December update) 10 RPM / 100 RPD. Config mein chhota number hai. Script live headers se asli RPD dikhati hai.
  https://aiforgeguide.com/groq-api-free-tier/ , https://luciqa.com/blog/groq-free-tier-rate-limits/
- **Qwen4:** NVIDIA page "Free Endpoint: Not available" (partner endpoint) dikhata hai, jabki 15 December ko NVIDIA key se live probe safal report hua. Model ID lowercase hai.
  https://build.nvidia.com/qwen/qwen4-35b-a3b , https://github.com/anomalyco/models.dev/pull/16623
- **Nemotron 3 Ultra (OpenRouter):** ek project ne HTTP 400 "DEGRADED" errors report kiye hain. Fallback zaroori hai.
  https://github.com/PriyojitComputerVision/ScannerAgent/wiki/OpenRouter-Model-Switching
- **Free models badalte rehte hain.** Har pipeline run se pehle verify script chalana samajhdari hai, lekin dhyan rahe ki har run quota kharch karta hai.

## Terms: commercial plan ho to zaroor padhein

- **NVIDIA hosted API** trial hai, production use ke liye nahi.
- **Cohere trial key** commercial use allow nahi karti.
- Agar assets bechne ya client ko dene hain, to agents 9, 10 aur 14 ko badalna ya paid licence lena padega.

## Baaki sources

- Google free limits: https://freeinference.dev/providers/google-ai-studio--gemini-api/
- Cloudflare models: https://developers.cloudflare.com/workers-ai/models/
- Cloudflare FLUX pricing: https://github.com/Mayerikson/Biblr/issues/160
- Nemotron VL: https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b
- OpenRouter limits: https://openrouter.ai/docs/api_reference/limits
- OpenRouter free list: https://www.betterclaw.io/blog/openrouter-free-models
- Cohere limits: https://docs.cohere.com/v2/docs/rate-limits
- Kaggle quota command: https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/quota.md
- Kaggle T4 x2: https://fastero.com/blog/kaggle-gpu

## "Remaining quota" kahan se aata hai

| Provider | Script kya dikhati hai |
|---|---|
| Groq | Response headers: requests/day, tokens/minute |
| OpenRouter | `/api/v1/key` ka daily free counter |
| Cloudflare | GraphQL analytics se neurons (token mein Account Analytics: Read chahiye) |
| Kaggle | `kaggle quota` se GPU hours |
| Cohere | Sirf agar response headers mein ho |
| Google, NVIDIA | API number nahi deti, script yahi saaf likhti hai |
