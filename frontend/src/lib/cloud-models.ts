/** Cloud provider definitions shared by the model picker and Settings. */
export interface CloudModel {
  id: string;
  desc: string;
  /** Display name for cost comparisons. */
  label?: string;
  /** Standard API price in USD per 1M tokens, for cost comparisons. */
  pricing?: { input: number; output: number };
}

export interface CloudProvider {
  name: string;
  envKey: string;
  models: CloudModel[];
}

export const CLOUD_PROVIDERS: CloudProvider[] = [
  {
    name: 'OpenAI',
    envKey: 'OPENAI_API_KEY',
    models: [
      { id: 'gpt-4o', desc: 'GPT-4o — fast, multimodal' },
      { id: 'gpt-4o-mini', desc: 'GPT-4o Mini — cheap, fast' },
      { id: 'o3-mini', desc: 'o3-mini — reasoning' },
    ],
  },
  {
    name: 'Anthropic',
    envKey: 'ANTHROPIC_API_KEY',
    models: [
      {
        id: 'claude-opus-5-5',
        desc: 'Claude Opus 5.5 — most capable',
        label: 'Claude Opus 5.5',
        pricing: { input: 4.0, output: 20.0 },
      },
      {
        id: 'claude-sonnet-5-5',
        desc: 'Claude Sonnet 5.5 — fast and capable',
        label: 'Claude Sonnet 5.5',
        pricing: { input: 2.0, output: 10.0 },
      },
      {
        id: 'claude-haiku-4-5',
        desc: 'Claude Haiku 4.5 — fastest',
        label: 'Claude Haiku 4.5',
        pricing: { input: 1.0, output: 5.0 },
      },
    ],
  },
  {
    name: 'Google',
    envKey: 'GEMINI_API_KEY',
    models: [
      { id: 'gemini-3.8-flash', desc: 'Gemini 3.8 Flash — fast' },
      { id: 'gemini-3.1-pro-preview', desc: 'Gemini 3.1 Pro Preview — reasoning' },
      { id: 'gemini-3.1-flash-lite', desc: 'Gemini 3.1 Flash Lite — lightweight' },
    ],
  },
  {
    name: 'OpenRouter',
    envKey: 'OPENROUTER_API_KEY',
    models: [
      { id: 'openrouter/auto', desc: 'Auto — best model for the task' },
      { id: 'openrouter/anthropic/claude-sonnet-4.5', desc: 'Claude Sonnet 4.5 via OpenRouter' },
      { id: 'openrouter/deepseek/deepseek-r1-0528', desc: 'DeepSeek R1 via OpenRouter' },
    ],
  },
  {
    name: 'Atlas Cloud',
    envKey: 'ATLASCLOUD_API_KEY',
    models: [
      { id: 'atlascloud/openai/gpt-4.1-mini', desc: 'GPT-4.1 Mini via Atlas Cloud' },
      { id: 'atlascloud/deepseek-ai/deepseek-v3.2', desc: 'DeepSeek V3.2 via Atlas Cloud' },
      { id: 'atlascloud/Qwen/Qwen3-235B-A22B-Instruct-2507', desc: 'Qwen3 235B via Atlas Cloud' },
    ],
  },
];

/**
 * Claude models from the picker that have a price, for the cost comparisons
 * (chat System panel, Dashboard, Agents page). Prices are USD per 1M tokens.
 */
export const COST_COMPARISON_MODELS: Array<{
  id: string;
  name: string;
  input: number;
  output: number;
}> = (
  CLOUD_PROVIDERS.find((p) => p.envKey === 'ANTHROPIC_API_KEY')?.models ?? []
).flatMap((m) =>
  m.pricing ? [{ id: m.id, name: m.label ?? m.id, ...m.pricing }] : [],
);

const CLOUD_MODEL_IDS = new Set(
  CLOUD_PROVIDERS.flatMap((provider) => provider.models.map((model) => model.id)),
);

/**
 * True for a model from the cloud picker. These never appear in /v1/models
 * (the server lists installed engine models only), so callers must not treat
 * them as "missing" when they are absent from that list.
 */
export function isCloudPickerModel(modelId: string): boolean {
  return CLOUD_MODEL_IDS.has(modelId);
}
