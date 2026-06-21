import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import {
  calculateCost,
  createAssistantMessageEventStream,
  type AssistantMessage,
  type Context,
  type Model,
  type SimpleStreamOptions,
} from "@earendil-works/pi-ai";
import { createSign } from "node:crypto";
import { readFileSync } from "node:fs";

const LOCATION = process.env.GOOGLE_CLOUD_LOCATION || process.env.VERTEX_LOCATION || "global";
const ANTHROPIC_VERSION = process.env.VERTEX_ANTHROPIC_VERSION || "vertex-2023-10-16";
const TOKEN_SCOPE = "https://www.googleapis.com/auth/cloud-platform";

type ServiceAccountKey = {
  private_key_id: string;
  private_key: string;
  client_email: string;
  token_uri?: string;
  project_id?: string;
};

let cachedKey: ServiceAccountKey | undefined;
let cachedToken: { accessToken: string; expiresAt: number } | undefined;

function vertexHost(location: string) {
  return location === "global" ? "aiplatform.googleapis.com" : `${location}-aiplatform.googleapis.com`;
}

function base64url(input: string | Buffer) {
  return Buffer.from(input).toString("base64").replace(/=/g, "").replace(/\+/g, "-").replace(/\//g, "_");
}

function serviceAccountKey() {
  if (cachedKey) return cachedKey;
  const file = process.env.GOOGLE_APPLICATION_CREDENTIALS;
  if (!file) {
    throw new Error("GOOGLE_APPLICATION_CREDENTIALS must point to a Google service-account JSON key file.");
  }
  cachedKey = JSON.parse(readFileSync(file, "utf8"));
  return cachedKey;
}

function projectId() {
  const explicit = process.env.GOOGLE_CLOUD_PROJECT || process.env.VERTEX_PROJECT_ID || process.env.GCLOUD_PROJECT;
  if (explicit) return explicit;
  const fromKey = serviceAccountKey().project_id;
  if (fromKey) return fromKey;
  throw new Error("Set GOOGLE_CLOUD_PROJECT or VERTEX_PROJECT_ID.");
}

async function accessToken() {
  if (process.env.GOOGLE_OAUTH_ACCESS_TOKEN) return process.env.GOOGLE_OAUTH_ACCESS_TOKEN;

  const now = Math.floor(Date.now() / 1000);
  if (cachedToken && cachedToken.expiresAt - now > 300) return cachedToken.accessToken;

  const key = serviceAccountKey();
  const header = { alg: "RS256", typ: "JWT", kid: key.private_key_id };
  const claim = {
    iss: key.client_email,
    scope: TOKEN_SCOPE,
    aud: key.token_uri || "https://oauth2.googleapis.com/token",
    iat: now,
    exp: now + 3600,
  };
  const unsigned = `${base64url(JSON.stringify(header))}.${base64url(JSON.stringify(claim))}`;
  const signature = createSign("RSA-SHA256").update(unsigned).sign(key.private_key);
  const assertion = `${unsigned}.${base64url(signature)}`;

  const res = await fetch(key.token_uri || "https://oauth2.googleapis.com/token", {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({
      grant_type: "urn:ietf:params:oauth:grant-type:jwt-bearer",
      assertion,
    }),
  });
  if (!res.ok) throw new Error(`Google token HTTP ${res.status}: ${await res.text()}`);
  const data: any = await res.json();
  cachedToken = { accessToken: data.access_token, expiresAt: now + (data.expires_in || 3600) };
  return cachedToken.accessToken;
}

function textFromContent(content: any): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return String(content ?? "");
  return content
    .map((block) => {
      if (block.type === "text") return block.text;
      if (block.type === "image") return "[image]";
      return "";
    })
    .filter(Boolean)
    .join("\n");
}

function convertUserContent(content: any): any {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return String(content ?? "");
  const blocks: any[] = [];
  for (const block of content) {
    if (block.type === "text") blocks.push({ type: "text", text: block.text });
    if (block.type === "image") {
      blocks.push({
        type: "image",
        source: { type: "base64", media_type: block.mimeType, data: block.data },
      });
    }
  }
  return blocks.length === 1 && blocks[0].type === "text" ? blocks[0].text : blocks;
}

function cacheControl(options?: SimpleStreamOptions): any | undefined {
  const retention = options?.cacheRetention ?? (process.env.PI_CACHE_RETENTION === "long" ? "long" : "short");
  if (retention === "none") return undefined;
  return { type: "ephemeral", ...(retention === "long" ? { ttl: "1h" } : {}) };
}

function addCacheToLastUserMessage(messages: any[], cache: any | undefined) {
  if (!cache || messages.length === 0) return;
  const last = messages[messages.length - 1];
  if (last.role !== "user") return;
  if (typeof last.content === "string") {
    last.content = [{ type: "text", text: last.content, cache_control: cache }];
    return;
  }
  if (Array.isArray(last.content) && last.content.length > 0) {
    const block = last.content[last.content.length - 1];
    if (block && ["text", "image", "tool_result"].includes(block.type)) {
      block.cache_control = cache;
    }
  }
}

function convertMessages(context: Context, cache?: any): any[] {
  const messages: any[] = [];
  for (const msg of context.messages) {
    if (msg.role === "user") {
      messages.push({ role: "user", content: convertUserContent(msg.content) });
      continue;
    }
    if (msg.role === "assistant") {
      const content: any[] = [];
      for (const block of msg.content) {
        if (block.type === "text" && block.text) content.push({ type: "text", text: block.text });
        if (block.type === "toolCall") {
          content.push({
            type: "tool_use",
            id: block.id,
            name: block.name,
            input: block.arguments ?? {},
          });
        }
      }
      if (content.length > 0) messages.push({ role: "assistant", content });
      continue;
    }
    if (msg.role === "toolResult") {
      messages.push({
        role: "user",
        content: [
          {
            type: "tool_result",
            tool_use_id: msg.toolCallId,
            is_error: !!msg.isError,
            content: textFromContent(msg.content),
          },
        ],
      });
    }
  }
  addCacheToLastUserMessage(messages, cache);
  return messages;
}

function convertTools(context: Context, cache?: any): any[] | undefined {
  if (!context.tools?.length) return undefined;
  return context.tools.map((tool, index) => ({
    name: tool.name,
    description: tool.description,
    input_schema: tool.parameters,
    ...(cache && index === context.tools!.length - 1 ? { cache_control: cache } : {}),
  }));
}

function makeUsage(usage: any, model: Model<any>) {
  const result = {
    input: usage?.input_tokens || 0,
    output: (usage?.output_tokens || 0) + (usage?.output_tokens_details?.thinking_tokens || 0),
    cacheRead: usage?.cache_read_input_tokens || 0,
    cacheWrite: usage?.cache_creation_input_tokens || 0,
    cacheWrite1h: usage?.cache_creation?.ephemeral_1h_input_tokens || 0,
    totalTokens: 0,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
  };
  result.totalTokens = result.input + result.output + result.cacheRead + result.cacheWrite;
  calculateCost(model, result);
  return result;
}

function stopReason(reason: string | null | undefined) {
  if (reason === "max_tokens") return "length";
  if (reason === "tool_use") return "toolUse";
  return "stop";
}

function parseVertexResponseBody(text: string, contentType: string): any[] {
  const trimmed = text.trim();
  if (!trimmed) return [];

  // Normal Vertex global response: one JSON object.
  try {
    const parsed = JSON.parse(trimmed);
    return Array.isArray(parsed) ? parsed : [parsed];
  } catch {}

  // SSE fallback: event/data lines.
  const out: any[] = [];
  for (const line of text.split(/\r?\n/)) {
    const trimmedLine = line.trim();
    if (!trimmedLine || trimmedLine === "data: [DONE]") continue;
    const payload = trimmedLine.startsWith("data:") ? trimmedLine.slice(5).trim() : trimmedLine;
    if (!payload || payload === "[DONE]") continue;
    try { out.push(JSON.parse(payload)); } catch {}
  }
  return out;
}

function applyAnthropicMessage(data: any, output: AssistantMessage, model: Model<any>, stream: ReturnType<typeof createAssistantMessageEventStream>) {
  if (!data || data.error) {
    if (data?.error) throw new Error(JSON.stringify(data.error));
    return;
  }

  if (data.type === "message_start" && data.message) {
    output.responseId = data.message.id;
    output.responseModel = data.message.model;
    output.usage = makeUsage(data.message.usage, model);
    return;
  }
  if (data.type === "message_delta") {
    output.stopReason = stopReason(data.delta?.stop_reason) as any;
    if (data.usage) output.usage = makeUsage({ ...output.usage, ...data.usage }, model);
    return;
  }
  if (data.type === "content_block_start") {
    const block = data.content_block;
    const idx = output.content.length;
    if (block?.type === "text") {
      output.content.push({ type: "text", text: block.text ?? "" });
      stream.push({ type: "text_start", contentIndex: idx, partial: output });
      if (block.text) stream.push({ type: "text_delta", contentIndex: idx, delta: block.text, partial: output });
    }
    if (block?.type === "tool_use") {
      const toolCall = { type: "toolCall" as const, id: block.id, name: block.name, arguments: block.input ?? {} };
      output.content.push(toolCall);
      stream.push({ type: "toolcall_start", contentIndex: idx, partial: output });
      stream.push({ type: "toolcall_delta", contentIndex: idx, delta: JSON.stringify(toolCall.arguments), partial: output });
      stream.push({ type: "toolcall_end", contentIndex: idx, toolCall, partial: output });
    }
    return;
  }
  if (data.type === "content_block_delta") {
    const idx = data.index ?? output.content.length - 1;
    const block: any = output.content[idx];
    const delta = data.delta?.text ?? data.delta?.partial_json ?? "";
    if (block?.type === "text" && delta) {
      block.text += delta;
      stream.push({ type: "text_delta", contentIndex: idx, delta, partial: output });
    }
    return;
  }
  if (data.type === "content_block_stop") {
    const idx = data.index ?? output.content.length - 1;
    const block: any = output.content[idx];
    if (block?.type === "text") stream.push({ type: "text_end", contentIndex: idx, content: block.text, partial: output });
    return;
  }

  // Non-stream rawPredict/streamRawPredict JSON object.
  if (data.id) output.responseId = data.id;
  if (data.model) output.responseModel = data.model;
  if (data.stop_reason) output.stopReason = stopReason(data.stop_reason) as any;
  if (data.usage) output.usage = makeUsage(data.usage, model);
  for (const block of data.content ?? []) {
    if (block.type === "text") {
      const idx = output.content.length;
      output.content.push({ type: "text", text: "" });
      stream.push({ type: "text_start", contentIndex: idx, partial: output });
      (output.content[idx] as any).text = block.text ?? "";
      stream.push({ type: "text_delta", contentIndex: idx, delta: block.text ?? "", partial: output });
      stream.push({ type: "text_end", contentIndex: idx, content: block.text ?? "", partial: output });
    }
    if (block.type === "tool_use") {
      const idx = output.content.length;
      const toolCall = { type: "toolCall" as const, id: block.id, name: block.name, arguments: block.input ?? {} };
      output.content.push(toolCall);
      stream.push({ type: "toolcall_start", contentIndex: idx, partial: output });
      stream.push({ type: "toolcall_delta", contentIndex: idx, delta: JSON.stringify(toolCall.arguments), partial: output });
      stream.push({ type: "toolcall_end", contentIndex: idx, toolCall, partial: output });
    }
  }
}

function streamVertexAnthropic(model: Model<any>, context: Context, options?: SimpleStreamOptions) {
  const stream = createAssistantMessageEventStream();
  (async () => {
    const output: AssistantMessage = {
      role: "assistant",
      content: [],
      api: model.api,
      provider: model.provider,
      model: model.id,
      usage: {
        input: 0,
        output: 0,
        cacheRead: 0,
        cacheWrite: 0,
        totalTokens: 0,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
      },
      stopReason: "stop",
      timestamp: Date.now(),
    };

    try {
      const token = options?.apiKey && options.apiKey !== "gcp-vertex-credentials" ? options.apiKey : await accessToken();
      const url = `https://${vertexHost(LOCATION)}/v1/projects/${projectId()}/locations/${LOCATION}/publishers/anthropic/models/${encodeURIComponent(model.id)}:streamRawPredict`;
      let maxTokens = options?.maxTokens ?? model.maxTokens ?? 16384;
      const cache = cacheControl(options);
      const payload: any = {
        anthropic_version: ANTHROPIC_VERSION,
        max_tokens: maxTokens,
        messages: convertMessages(context, cache),
      };
      if (context.systemPrompt) {
        payload.system = [{ type: "text", text: context.systemPrompt, ...(cache ? { cache_control: cache } : {}) }];
      }
      if (options?.temperature !== undefined) payload.temperature = options.temperature;
      const tools = convertTools(context, cache);
      if (tools) payload.tools = tools;

      // Keep thinking off for now. Claude thinking replay/signatures are easy to break in custom providers.
      // This is intentionally correctness-first.
      const nextPayload = await options?.onPayload?.(payload, model);
      const finalPayload = nextPayload === undefined ? payload : nextPayload;

      const res = await fetch(url, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${token}`,
          "Content-Type": "application/json",
          ...(options?.headers ?? {}),
        },
        body: JSON.stringify(finalPayload),
        signal: options?.signal,
      });
      await options?.onResponse?.({ status: res.status, headers: Object.fromEntries(res.headers.entries()) }, model);
      if (!res.ok) throw new Error(`Vertex Anthropic HTTP ${res.status}: ${await res.text()}`);

      stream.push({ type: "start", partial: output });

      // Vertex Anthropic currently returns a single JSON response for global streamRawPredict,
      // but some regions/proxies can return Anthropic-style SSE/JSON-lines. Handle both.
      const contentType = res.headers.get("content-type") || "";
      const bodyText = await res.text();
      const chunks = parseVertexResponseBody(bodyText, contentType);
      for (const data of chunks) {
        applyAnthropicMessage(data, output, model, stream);
      }

      stream.push({ type: "done", reason: output.stopReason as any, message: output });
      stream.end();
    } catch (error) {
      output.stopReason = options?.signal?.aborted ? "aborted" : "error";
      output.errorMessage = error instanceof Error ? error.message : String(error);
      stream.push({ type: "error", reason: output.stopReason, error: output });
      stream.end();
    }
  })();
  return stream;
}

export default function (pi: ExtensionAPI) {
  pi.registerProvider("vertex-anthropic", {
    name: "Vertex Anthropic",
    baseUrl: `https://${vertexHost(LOCATION)}`,
    apiKey: "gcp-vertex-credentials",
    api: "vertex-anthropic",
    streamSimple: streamVertexAnthropic,
    models: [
      {
        id: "claude-opus-4-8@default",
        name: "Claude Opus 4.8 (Vertex)",
        reasoning: false,
        input: ["text", "image"],
        contextWindow: 200000,
        maxTokens: 64000,
        cost: { input: 15, output: 75, cacheRead: 1.5, cacheWrite: 18.75 },
      },
      {
        id: "claude-opus-4-7@default",
        name: "Claude Opus 4.7 (Vertex)",
        reasoning: false,
        input: ["text", "image"],
        contextWindow: 200000,
        maxTokens: 64000,
        cost: { input: 15, output: 75, cacheRead: 1.5, cacheWrite: 18.75 },
      },
    ],
  });
}
