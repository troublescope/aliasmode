import { spawn, type ChildProcessByStdio } from "node:child_process";
import { randomUUID } from "node:crypto";
import { chmodSync, copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import { basename, dirname, isAbsolute, join, resolve, sep } from "node:path";
import { createInterface } from "node:readline";
import type { Readable, Writable } from "node:stream";
import { CloudApiError } from "./cloud-client.ts";

export type AgentApiFormat = "openai-chat" | "openai-responses" | "anthropic-messages";

export interface AgentMessage {
  role: "user" | "assistant" | "tool";
  content: string | null;
  tool_calls?: { id: string; type: "function"; function: { name: string; arguments: string } }[];
  tool_call_id?: string;
}

export type AgentStatus = "idle" | "running" | "paused" | "error";

export interface AgentConversation {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  status: AgentStatus;
  /** "credits": AliasMode credits ran out; the run continues after a top-up. */
  pauseReason?: "credits";
  error?: string;
  /** Spent AliasMode credits in micro-USD (1,000,000 = $1). Own models cost nothing here. */
  billedMicro: number;
  messages: AgentMessage[];
}

export type AgentConversationSummary = Omit<AgentConversation, "messages">;

export interface AgentSettings {
  source: "aliasmode" | "own";
  baseUrl?: string;
  model?: string;
  apiKey?: string;
  /** Missing means the original OpenAI Chat Completions format. */
  apiFormat?: AgentApiFormat;
}

export interface AgentSettingsView {
  source: "aliasmode" | "own";
  baseUrl: string;
  model: string;
  hasKey: boolean;
  apiFormat?: AgentApiFormat;
}

export interface AgentTool {
  name: string;
  description?: string;
  inputSchema?: Record<string, unknown>;
}

export interface AgentToolSession {
  /** The tool host stopped (crashed or closed); a new one is needed. */
  readonly exited?: boolean;
  listTools(): Promise<AgentTool[]>;
  callTool(name: string, args: Record<string, unknown>): Promise<string>;
  close(): void;
}

export interface AgentChatRequest {
  messages: ({ role: "system"; content: string } | AgentMessage)[];
  tools: { type: "function"; function: { name: string; description: string; parameters: Record<string, unknown> } }[];
  /** Used by Test connection to keep the probe inexpensive. */
  maxTokens?: number;
}

export interface AgentToolCall {
  id: string;
  name: string;
  args: Record<string, unknown>;
}

export interface AgentToolResult {
  id: string;
  result: string;
}

export interface AgentChatResult {
  /** Kept in Chat Completions shape for the stored transcript and existing Cloud adapter. */
  message: AgentMessage;
  /** Every provider adapter exposes tool calls in this normalized shape. */
  toolCalls?: AgentToolCall[];
  /** Normalized tool results when an adapter reads them from an input transcript. */
  toolResults?: AgentToolResult[];
  billedMicro?: number;
}

export type AgentChat = (request: AgentChatRequest, signal: AbortSignal) => Promise<AgentChatResult>;

export class AgentError extends Error {
  constructor(message: string, readonly status = 400) {
    super(message);
  }
}

/** AliasMode credits ran out; the conversation pauses until the workspace tops up. */
export class AgentCreditsError extends Error {}

/** Results above this are cut: one page snapshot of a busy feed can be 100k+ characters. */
export const TOOL_RESULT_MAX_CHARS = 40_000;
/** A script the agent reads is never cut: a cut source saved back would destroy the rest of the script. */
const SCRIPT_SOURCE_MAX_CHARS = 150_000;
/** Above this transcript size, old tool output is dropped once (keeps the cached prefix stable afterwards). */
const COMPACT_ABOVE_CHARS = 300_000;
const KEEP_RECENT_TOOL_RESULTS = 2;
const HELPER_IDLE_MS = 30 * 60_000;
const COMPACTED = "[Older tool output removed to save space. Call the tool again if you need it.]";
/** Tools that return files or images the agent cannot use. */
/** Tools that return files or images the agent cannot use, and browser_run_code: it runs in a Node `vm`,
    which is no sandbox, so a page that talks the agent into calling it could run code on this computer. */
const HIDDEN_TOOLS = new Set(["browser_take_screenshot", "browser_pdf_save", "browser_start_tracing", "browser_stop_tracing", "browser_install", "browser_run_code"]);
/** Downloads and upload files live in one folder; above this size the oldest files are deleted after a run. */
export const AGENT_FILES_MAX_BYTES = 1024 ** 3;
/** Older chats beyond this many are deleted when a new chat starts. */
export const AGENT_MAX_CONVERSATIONS = 200;

export const AGENT_SYSTEM_PROMPT = `You are the AliasMode agent. AliasMode is an antidetect browser manager: every profile is a separate browser identity with its own fingerprint, cookies and proxy. You work for the user inside their AliasMode app and act through tools.

How to work:
- Do the whole task yourself. Do not ask for confirmation; ask a question only when the task cannot be done without the answer.
- To act on a website in a profile: call aliasmode_browser_open without startupUrls (it opens the profile and selects it), then browser_navigate in the current tab. Profiles restore their saved tabs, so do not pile up new ones. Only one browser is selected at a time; use aliasmode_browser_select to switch between open browsers.
- Read pages with browser_snapshot and act with the element refs it returns. Prefer browser_navigate to a known URL over clicking through menus.
- Use aliasmode_profiles_list to find profiles by name, group, or proxy. When you create profiles that reuse proxies from other profiles, copy those proxy settings.
- Deleting a profile moves it to Trash. You can list Trash and restore profiles from it. You cannot empty Trash; only the user can.
- Close browsers you opened when the task no longer needs them, unless the user wants them open.
- You can run library scripts on profiles. Pass useCredentials when a script needs the profiles' saved logins. You can also create schedules and set a profile's run-on-open script.
- Use New identity only when the user asks for it and names the profile.
- When you write posts or messages, write natural text that fits the site and the account. Follow any SOP the user gives step by step.
- Finish with a brief report: the result first, then only what matters (findings, failures). Use a few short lines or a compact table; skip filler, step-by-step narration, side notes that do not change the result, and offers of further help.`;

const LOCAL_TOOLS: AgentTool[] = [
  {
    name: "aliasmode_trash_list",
    description: "List profiles in Trash.",
    inputSchema: { type: "object", properties: {}, additionalProperties: false },
  },
  {
    name: "aliasmode_trash_restore",
    description: "Restore profiles from Trash.",
    inputSchema: {
      type: "object",
      properties: { profileIds: { type: "array", items: { type: "string" }, minItems: 1 } },
      required: ["profileIds"],
      additionalProperties: false,
    },
  },
];

export interface AgentRunnerOptions {
  root: string;
  /** Storage scope: the signed-in Cloud account, or "local". Undefined when signed out of Cloud. */
  scope: () => string | undefined;
  /** Starts the MCP helper for one conversation; `filesDir` is its working folder (browser downloads land there). */
  openTools: (filesDir: string) => AgentToolSession;
  /** Model provider: AliasMode credits (undefined without a Cloud account) or the user's own model. */
  cloudChat?: () => AgentChat | undefined;
  ownChat?: (settings: Required<Pick<AgentSettings, "baseUrl" | "model">> & { apiKey?: string; apiFormat: AgentApiFormat }) => AgentChat;
  trash: (operation: "list" | "restore", profileIds?: string[]) => Promise<unknown>;
  log?: (message: string) => void;
}

interface Active {
  controller: AbortController;
  done: Promise<void>;
}

export class AgentRunner {
  private readonly active = new Map<string, Active>();
  private readonly helpers = new Map<string, { session: AgentToolSession; timer?: ReturnType<typeof setTimeout> }>();
  private pauses = 0;
  private closing = false;

  constructor(private readonly options: AgentRunnerOptions) {}

  private dir(): string {
    const scope = this.options.scope();
    if (!scope) throw new AgentError("Sign in to AliasMode Cloud first", 401);
    return join(this.options.root, "agent", scope.replace(/[^a-zA-Z0-9-]/g, "_"));
  }

  private conversationPath(id: string): string {
    if (!/^[a-f0-9-]{36}$/.test(id)) throw new AgentError("Unknown conversation", 404);
    return join(this.dir(), "conversations", `${id}.json`);
  }

  /** The only folder the agent may upload files from; browser downloads are saved inside it too. */
  filesDir(): string {
    return join(this.options.root, "agent", "files");
  }

  private settingsPath(): string {
    return join(this.options.root, "agent", "settings.json");
  }

  settings(): AgentSettings {
    try {
      const raw = JSON.parse(readFileSync(this.settingsPath(), "utf8"));
      return {
        source: raw.source === "own" ? "own" : "aliasmode",
        ...(typeof raw.baseUrl === "string" ? { baseUrl: raw.baseUrl } : {}),
        ...(typeof raw.model === "string" ? { model: raw.model } : {}),
        ...(typeof raw.apiKey === "string" && raw.apiKey ? { apiKey: raw.apiKey } : {}),
        ...(isApiFormat(raw.apiFormat) && raw.apiFormat !== "openai-chat" ? { apiFormat: raw.apiFormat } : detectApiFormat(raw.baseUrl)),
      };
    } catch {
      return { source: "aliasmode" };
    }
  }

  settingsView(): AgentSettingsView {
    const settings = this.settings();
    return { source: settings.source, baseUrl: settings.baseUrl ?? "", model: settings.model ?? "", hasKey: !!settings.apiKey,
      ...(settings.apiFormat && settings.apiFormat !== "openai-chat" ? { apiFormat: settings.apiFormat } : {}) };
  }

  /** `apiKey` undefined keeps the saved key; an empty string removes it. */
  saveSettings(input: unknown): AgentSettingsView {
    const body = (input ?? {}) as Record<string, unknown>;
    if (body.source !== "aliasmode" && body.source !== "own") throw new AgentError("Choose a model source");
    const current = this.settings();
    const baseUrl = typeof body.baseUrl === "string" ? normalizeGatewayBaseUrl(body.baseUrl) : current.baseUrl;
    const model = typeof body.model === "string" ? body.model.trim() : current.model;
    const apiFormat = typeof body.apiFormat === "string" && isApiFormat(body.apiFormat) ? body.apiFormat : (current.apiFormat ?? "openai-chat");
    if (body.source === "own") {
      if (!baseUrl || !/^https?:\/\//.test(baseUrl)) throw new AgentError("Enter the model server URL, for example http://localhost:11434/v1");
      if (!model) throw new AgentError("Enter the model name");
    }
    const apiKey = typeof body.apiKey === "string" ? body.apiKey.trim() : current.apiKey;
    if (body.source === "own" && apiFormat === "anthropic-messages" && !apiKey) throw new AgentError("An API key is required for Anthropic Messages");
    const next: AgentSettings = { source: body.source, ...(baseUrl ? { baseUrl } : {}), ...(model ? { model } : {}), ...(apiKey ? { apiKey } : {}), ...(apiFormat !== "openai-chat" ? { apiFormat } : {}) };
    writeJson(this.settingsPath(), next, true);
    return this.settingsView();
  }

  async testConnection(input: unknown): Promise<void> {
    const body = (input ?? {}) as Record<string, unknown>;
    if (body.source !== "own") throw new AgentError("Choose Your own model to test the connection");
    const current = this.settings();
    const baseUrl = typeof body.baseUrl === "string" ? normalizeGatewayBaseUrl(body.baseUrl) : current.baseUrl;
    const model = typeof body.model === "string" ? body.model.trim() : current.model;
    const apiFormat = typeof body.apiFormat === "string" && isApiFormat(body.apiFormat) ? body.apiFormat : (current.apiFormat ?? "openai-chat");
    const apiKey = typeof body.apiKey === "string" && body.apiKey.trim() ? body.apiKey.trim() : current.apiKey;
    if (!baseUrl || !/^https?:\/\//.test(baseUrl)) throw new AgentError("Enter the model server URL, for example http://localhost:11434/v1");
    if (!model) throw new AgentError("Enter the model name");
    if (apiFormat === "anthropic-messages" && !apiKey) throw new AgentError("An API key is required for Anthropic Messages");
    if (!this.options.ownChat) throw new AgentError("Your model is unavailable", 503);
    await this.options.ownChat({ baseUrl, model, apiKey, apiFormat })({ messages: [{ role: "user", content: "hi" }], tools: [], maxTokens: 16 }, new AbortController().signal);
  }

  list(): AgentConversationSummary[] {
    const dir = join(this.dir(), "conversations");
    if (!existsSync(dir)) return [];
    const items: AgentConversationSummary[] = [];
    for (const file of readdirSync(dir)) {
      if (!file.endsWith(".json")) continue;
      try {
        const { messages: _messages, ...summary } = this.read(file.slice(0, -5));
        items.push(summary);
      } catch {}
    }
    return items.sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
  }

  get(id: string): AgentConversation {
    return this.read(id);
  }

  private read(id: string): AgentConversation {
    const path = this.conversationPath(id);
    if (!existsSync(path)) throw new AgentError("Unknown conversation", 404);
    const conversation = JSON.parse(readFileSync(path, "utf8")) as AgentConversation;
    if (!this.active.has(id)) {
      // A run that was cut by an app exit is no longer running, and models refuse tool calls without results.
      if (conversation.status === "running") conversation.status = "idle";
      answerOpenToolCalls(conversation.messages);
    }
    return conversation;
  }

  private save(conversation: AgentConversation): void {
    conversation.updatedAt = new Date().toISOString();
    writeJson(this.conversationPath(conversation.id), conversation, false);
  }

  pause(): () => void {
    this.pauses++;
    return () => { this.pauses--; };
  }

  start(prompt: unknown): AgentConversation {
    const text = cleanPrompt(prompt);
    const now = new Date().toISOString();
    const conversation: AgentConversation = {
      id: randomUUID(),
      title: text.replace(/\s+/g, " ").slice(0, 80),
      createdAt: now,
      updatedAt: now,
      status: "idle",
      billedMicro: 0,
      messages: [{ role: "user", content: text }],
    };
    this.save(conversation);
    for (const old of this.list().slice(AGENT_MAX_CONVERSATIONS)) {
      if (!this.active.has(old.id)) rmSync(this.conversationPath(old.id), { force: true });
    }
    return this.launch(conversation);
  }

  send(id: string, prompt: unknown): AgentConversation {
    const text = cleanPrompt(prompt);
    if (this.active.has(id)) throw new AgentError("The agent is still working on this chat", 409);
    const conversation = this.read(id);
    conversation.messages.push({ role: "user", content: text });
    this.save(conversation);
    return this.launch(conversation);
  }

  /** Continues a paused or failed run from where it stopped. */
  resume(id: string): AgentConversation {
    if (this.active.has(id)) throw new AgentError("The agent is still working on this chat", 409);
    return this.launch(this.read(id));
  }

  async stop(id: string): Promise<AgentConversation> {
    const active = this.active.get(id);
    if (active) {
      active.controller.abort();
      await active.done;
    }
    return this.read(id);
  }

  async remove(id: string): Promise<void> {
    await this.stop(id);
    this.closeHelper(id);
    rmSync(this.conversationPath(id), { force: true });
  }

  /** Stops every run, for an account change or app exit. */
  async stopAll(): Promise<void> {
    for (const active of this.active.values()) active.controller.abort();
    await Promise.all([...this.active.values()].map((active) => active.done));
    for (const id of [...this.helpers.keys()]) this.closeHelper(id);
  }

  async shutdown(): Promise<void> {
    this.closing = true;
    await this.stopAll();
  }

  private launch(conversation: AgentConversation): AgentConversation {
    if (this.closing || this.pauses) throw new AgentError("The agent is paused while AliasMode changes accounts or shuts down", 409);
    const chat = this.chat();
    const controller = new AbortController();
    conversation.status = "running";
    delete conversation.pauseReason;
    delete conversation.error;
    this.save(conversation);
    const done = this.loop(conversation, chat, controller.signal)
      .catch((error) => {
        if (error instanceof AgentCreditsError) {
          conversation.status = "paused";
          conversation.pauseReason = "credits";
        } else if (controller.signal.aborted) {
          conversation.status = "idle";
        } else {
          conversation.status = "error";
          conversation.error = error instanceof Error ? error.message : String(error);
          this.options.log?.(`agent run failed: ${conversation.error}`);
        }
      })
      .finally(() => {
        if (conversation.status === "running") conversation.status = "idle";
        try { this.save(conversation); } catch {}
        this.active.delete(conversation.id);
        this.idleHelper(conversation.id);
        try { pruneFiles(this.filesDir(), AGENT_FILES_MAX_BYTES); } catch {}
      });
    this.active.set(conversation.id, { controller, done });
    return structuredClone(conversation);
  }

  private chat(): AgentChat {
    const settings = this.settings();
    if (settings.source === "own") {
      if (!settings.baseUrl || !settings.model || !this.options.ownChat) throw new AgentError("Set up your own model in Agent settings");
      return this.options.ownChat({ baseUrl: settings.baseUrl, model: settings.model, apiKey: settings.apiKey, apiFormat: settings.apiFormat ?? "openai-chat" });
    }
    const chat = this.options.cloudChat?.();
    if (!chat) throw new AgentError("Sign in to AliasMode Cloud to use AliasMode credits, or set up your own model in Agent settings", 401);
    return chat;
  }

  private helper(id: string): AgentToolSession {
    const existing = this.helpers.get(id);
    if (existing?.session.exited) this.closeHelper(id);
    else if (existing) {
      if (existing.timer) clearTimeout(existing.timer);
      existing.timer = undefined;
      return existing.session;
    }
    mkdirSync(this.filesDir(), { recursive: true });
    const session = this.options.openTools(this.filesDir());
    this.helpers.set(id, { session });
    return session;
  }

  /** Browsers the agent opened stay open between messages; an idle chat releases them. */
  private idleHelper(id: string): void {
    const helper = this.helpers.get(id);
    if (!helper) return;
    helper.timer = setTimeout(() => this.closeHelper(id), HELPER_IDLE_MS);
    if (typeof helper.timer === "object" && "unref" in helper.timer) helper.timer.unref();
  }

  private closeHelper(id: string): void {
    const helper = this.helpers.get(id);
    if (!helper) return;
    if (helper.timer) clearTimeout(helper.timer);
    this.helpers.delete(id);
    helper.session.close();
  }

  private async loop(conversation: AgentConversation, chat: AgentChat, signal: AbortSignal): Promise<void> {
    const tools = this.helper(conversation.id);
    while (!signal.aborted) {
      const available = [...(await tools.listTools()).filter((tool) => !HIDDEN_TOOLS.has(tool.name)), ...LOCAL_TOOLS];
      compact(conversation.messages);
      const result = await chat({
        messages: [{ role: "system", content: `${AGENT_SYSTEM_PROMPT}\n- You can upload files the user names in this chat, or files inside ${this.filesDir()}; files the browser downloads are saved there too.` }, ...conversation.messages],
        tools: available.map((tool) => ({
          type: "function",
          function: {
            name: tool.name,
            description: tool.description ?? "",
            parameters: tool.inputSchema ?? { type: "object", properties: {} },
          },
        })),
      }, signal);
      conversation.billedMicro += result.billedMicro ?? 0;
      const calls = (result.toolCalls ?? normalizeToolCalls(result.message.tool_calls)).filter((call) => call?.name);
      conversation.messages.push({
        role: "assistant",
        content: result.message.content ?? null,
        ...(calls.length ? { tool_calls: calls.map((call) => ({ id: call.id, type: "function" as const, function: { name: call.name, arguments: JSON.stringify(call.args) } })) } : {}),
      });
      this.save(conversation);
      if (!calls.length) return;
      for (const call of calls) {
        const content = signal.aborted ? "Stopped by the user." : await this.callTool(tools, call.name, call.args, conversation.messages);
        conversation.messages.push({ role: "tool", tool_call_id: call.id, content });
        this.save(conversation);
      }
    }
  }

  private async callTool(tools: AgentToolSession, name: string, rawArgs: unknown, messages: AgentMessage[]): Promise<string> {
    if (HIDDEN_TOOLS.has(name)) return "Error: this tool is not available.";
    let args: Record<string, unknown>;
    try {
      const parsed = typeof rawArgs === "string" ? JSON.parse(rawArgs || "{}") : (rawArgs ?? {});
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error();
      args = parsed;
    } catch {
      return "Error: the tool arguments were not a valid JSON object.";
    }
    try {
      let text: string;
      if (name === "aliasmode_trash_list") text = JSON.stringify(await this.options.trash("list"));
      else if (name === "aliasmode_trash_restore") {
        const ids = Array.isArray(args.profileIds) ? args.profileIds.filter((id): id is string => typeof id === "string") : [];
        text = JSON.stringify(await this.options.trash("restore", ids));
      } else if (name === "aliasmode_profile_new_identity") {
        if (!(await namedByUser(tools, args.profileId, messages))) return "Error: New identity deletes a profile's data. Ask the user to name the profile they want reset.";
        text = await tools.callTool(name, args);
      } else if (name === "browser_file_upload" && args.paths !== undefined) {
        const paths = uploadPaths(args.paths, this.filesDir(), messages);
        if (!paths) return `Error: upload only files the user named in this chat, or files inside ${this.filesDir()}.`;
        text = await tools.callTool(name, { ...args, paths });
      } else text = await tools.callTool(name, args);
      if (name === "aliasmode_scripts_get") {
        return text.length > SCRIPT_SOURCE_MAX_CHARS ? "Error: this script is too large for the agent to edit. Ask the user to edit it by hand." : text;
      }
      return text.length > TOOL_RESULT_MAX_CHARS
        ? `${text.slice(0, TOOL_RESULT_MAX_CHARS)}\n[Output cut at ${TOOL_RESULT_MAX_CHARS} characters.]`
        : text;
    } catch (error) {
      return `Error: ${error instanceof Error ? error.message : String(error)}`;
    }
  }
}

function answerOpenToolCalls(messages: AgentMessage[]): void {
  const index = messages.findLastIndex((message) => message.role === "assistant" && message.tool_calls?.length);
  if (index < 0) return;
  const answered = new Set(messages.slice(index + 1).map((message) => message.tool_call_id));
  for (const call of messages[index]!.tool_calls!) {
    if (!answered.has(call.id)) messages.push({ role: "tool", tool_call_id: call.id, content: "Stopped before this tool finished." });
  }
}

/**
 * New identity deletes a profile's data, so it runs only on a profile whose id or name the user typed in one
 * of their own messages; a web page cannot add to those. A name the agent gave in this chat does not count:
 * it could be any word the user typed.
 */
async function namedByUser(tools: AgentToolSession, profileId: unknown, messages: AgentMessage[]): Promise<boolean> {
  if (typeof profileId !== "string" || !profileId || renamedHere(profileId, messages)) return false;
  let profiles: { id: string; name: string }[] = [];
  try {
    const listed = (JSON.parse(await tools.callTool("aliasmode_profiles_list", {})) as { profiles?: unknown }).profiles;
    if (Array.isArray(listed)) profiles = listed;
  } catch { /* an error text, not a list */ }
  const name = profiles.find((profile) => profile.id === profileId)?.name;
  const candidates = [profileId, ...profiles.flatMap((profile) => [profile.id, profile.name])].filter((value) => typeof value === "string" && value);
  const named = new Set(messages.filter((message) => message.role === "user").flatMap((message) => namesIn(message.content ?? "", candidates)));
  return named.has(normalized(profileId)) || (typeof name === "string" && !!name && named.has(normalized(name)));
}

function renamedHere(profileId: string, messages: AgentMessage[]): boolean {
  return messages.some((message) => message.tool_calls?.some((call) => {
    if (call.function.name !== "aliasmode_profile_update") return false;
    try {
      const args = JSON.parse(call.function.arguments || "{}");
      return args?.profileId === profileId && !!args.set && typeof args.set === "object" && "name" in args.set;
    } catch { return false; }
  }));
}

function normalized(text: string): string {
  return text.normalize("NFKC").toLowerCase();
}

/**
 * The profile names and ids in `text`, compared case-insensitively. At each place only the longest one counts,
 * and only with no letter or digit right before or after it: "Shop 1" names Shop 1, not Shop, and nothing in "Shop 12".
 */
function namesIn(text: string, candidates: string[]): string[] {
  const word = /[\p{L}\p{N}]/u;
  const source = normalized(text);
  const values = [...new Set(candidates.map(normalized))].sort((a, b) => b.length - a.length);
  const found: string[] = [];
  for (let at = 0; at < source.length; at++) {
    if (word.test(source[at - 1] ?? "")) continue;
    const value = values.find((candidate) => source.startsWith(candidate, at));
    if (value && !word.test(source[at + value.length] ?? "")) found.push(value);
  }
  return found;
}

/**
 * Files inside the agent folder upload as they are. A web page cannot add to the user's own messages, so a
 * path the user typed is theirs to upload: it is copied into the agent folder, the only folder the browser
 * tools may read. Anything else is refused (null).
 */
function uploadPaths(paths: unknown, dir: string, messages: AgentMessage[]): string[] | null {
  const root = resolve(dir) + sep;
  const typed = messages.filter((message) => message.role === "user").map((message) => message.content ?? "").join("\n");
  if (!Array.isArray(paths)) return null;
  const result: string[] = [];
  for (const path of paths) {
    if (typeof path !== "string" || !isAbsolute(path)) return null;
    if (resolve(path).startsWith(root)) result.push(resolve(path));
    else if (typed.includes(path) && existsSync(path) && statSync(path).isFile()) {
      // Its own folder keeps the original file name, which the site sees.
      const copy = join(dir, "uploads", randomUUID().slice(0, 8), basename(path));
      mkdirSync(dirname(copy), { recursive: true });
      copyFileSync(path, copy);
      result.push(copy);
    } else return null;
  }
  return result;
}

/** Deletes the oldest files until the folder is under `maxBytes`. */
export function pruneFiles(dir: string, maxBytes: number): void {
  if (!existsSync(dir)) return;
  const files = (readdirSync(dir, { recursive: true }) as string[])
    .map((name) => join(dir, name))
    .flatMap((path) => {
      const stat = statSync(path);
      return stat.isFile() ? [{ path, size: stat.size, mtime: stat.mtimeMs }] : [];
    })
    .sort((a, b) => a.mtime - b.mtime);
  let total = files.reduce((sum, file) => sum + file.size, 0);
  for (const file of files) {
    if (total <= maxBytes) break;
    rmSync(file.path, { force: true });
    total -= file.size;
  }
}

function cleanPrompt(prompt: unknown): string {
  const text = typeof prompt === "string" ? prompt.trim() : "";
  if (!text) throw new AgentError("Write what the agent should do");
  return text;
}

/** Drops old tool output in one step when the transcript grows large, so later requests reuse a stable prefix. */
export function compact(messages: AgentMessage[]): void {
  const size = messages.reduce((sum, message) => sum + (message.content?.length ?? 0), 0);
  if (size <= COMPACT_ABOVE_CHARS) return;
  const toolIndexes = messages.flatMap((message, index) => message.role === "tool" ? [index] : []);
  for (const index of toolIndexes.slice(0, -KEEP_RECENT_TOOL_RESULTS)) {
    const message = messages[index]!;
    if ((message.content?.length ?? 0) > COMPACTED.length) message.content = COMPACTED;
  }
}

function writeJson(path: string, value: unknown, secret: boolean): void {
  mkdirSync(dirname(path), { recursive: true });
  const temp = `${path}.${process.pid}.tmp`;
  writeFileSync(temp, JSON.stringify(value), secret ? { mode: 0o600 } : undefined);
  if (secret) try { chmodSync(temp, 0o600); } catch {}
  renameSync(temp, path);
}

/** Text of an MCP tools/call result; images become a note, since the agent reads snapshots instead. */
export function toolResultText(result: any): string {
  const parts = Array.isArray(result?.content) ? result.content : [];
  const text = parts.map((part: any) => part?.type === "text" ? String(part.text ?? "") : `[${part?.type ?? "content"} omitted]`).join("\n");
  return result?.isError ? `Error: ${text}` : text;
}

type HelperChild = ChildProcessByStdio<Writable, Readable, null>;

/** One `aliasmode-mcp serve` process: the same tool host that Claude and the Cloud tunnel use. */
export class McpHelperSession implements AgentToolSession {
  private readonly child: HelperChild;
  private readonly pending = new Map<number, { resolve: (value: any) => void; reject: (error: Error) => void }>();
  private nextId = 1;
  exited = false;
  private readonly ready: Promise<void>;

  constructor(spawnChild: () => HelperChild) {
    this.child = spawnChild();
    createInterface({ input: this.child.stdout, crlfDelay: Infinity }).on("line", (line) => {
      let message: any;
      try { message = JSON.parse(line); } catch { return; }
      const waiter = typeof message?.id === "number" ? this.pending.get(message.id) : undefined;
      if (!waiter) return;
      this.pending.delete(message.id);
      if (message.error) waiter.reject(new Error(String(message.error.message ?? "MCP error")));
      else waiter.resolve(message.result);
    });
    const fail = () => {
      this.exited = true;
      for (const waiter of this.pending.values()) waiter.reject(new Error("The AliasMode tool host stopped"));
      this.pending.clear();
    };
    this.child.once("error", fail);
    this.child.once("close", fail);
    this.child.stdin.on("error", () => {});
    this.ready = this.request("initialize", {
      protocolVersion: "2025-06-18",
      capabilities: {},
      clientInfo: { name: "aliasmode-agent", version: "1" },
    }).then(() => this.write({ jsonrpc: "2.0", method: "notifications/initialized" }));
    this.ready.catch(() => {});
  }

  private write(message: unknown): void {
    if (!this.exited) this.child.stdin.write(`${JSON.stringify(message)}\n`);
  }

  private request(method: string, params: unknown): Promise<any> {
    if (this.exited) return Promise.reject(new Error("The AliasMode tool host stopped"));
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.write({ jsonrpc: "2.0", id, method, params });
    });
  }

  async listTools(): Promise<AgentTool[]> {
    await this.ready;
    return (await this.request("tools/list", {}))?.tools ?? [];
  }

  async callTool(name: string, args: Record<string, unknown>): Promise<string> {
    await this.ready;
    return toolResultText(await this.request("tools/call", { name, arguments: args }));
  }

  close(): void {
    if (this.exited) return;
    this.child.stdin.end();
    const timer = setTimeout(() => { if (!this.exited) this.child.kill(); }, 30_000);
    if (typeof timer === "object" && "unref" in timer) timer.unref();
  }
}

/** The same MCP host run inside this process (source checkouts), reached through an in-memory MCP client. */
export class InProcessToolSession implements AgentToolSession {
  exited = false;
  private readonly host: Promise<{ client: any; close(): Promise<void> }>;

  constructor(connect: () => Promise<{ client: any; close(): Promise<void> }>) {
    this.host = connect();
    this.host.catch(() => { this.exited = true; });
  }

  async listTools(): Promise<AgentTool[]> {
    return (await (await this.host).client.listTools()).tools ?? [];
  }

  async callTool(name: string, args: Record<string, unknown>): Promise<string> {
    // Opening a profile can take minutes; the SDK default would give up after one.
    return toolResultText(await (await this.host).client.callTool({ name, arguments: args }, undefined, { timeout: 30 * 60_000 }));
  }

  close(): void {
    this.exited = true;
    void this.host.then((host) => host.close(), () => {});
  }
}

export function spawnMcpHelper(helperPath: string, env: NodeJS.ProcessEnv, cwd: string): HelperChild {
  // Playwright saves browser downloads under the working folder, so it is the agent's files folder.
  return spawn(helperPath, ["serve"], { stdio: ["pipe", "pipe", "ignore"], windowsHide: true, env, cwd });
}

export function normalizeGatewayBaseUrl(value: string): string {
  const trimmed = value.trim().replace(/\/+$/, "");
  try {
    const url = new URL(trimmed);
    if (!/(^|\/)v1(?:\/|$)/i.test(url.pathname)) url.pathname = `${url.pathname.replace(/\/+$/, "")}/v1`;
    return `${url.origin}${url.pathname.replace(/\/+$/, "")}${url.search}`;
  } catch {
    return trimmed;
  }
}

export function detectApiFormat(baseUrl: string): AgentApiFormat | undefined {
  try { return new URL(baseUrl).hostname === "api.anthropic.com" ? "anthropic-messages" : undefined; } catch { return undefined; }
}

function isApiFormat(value: unknown): value is AgentApiFormat {
  return value === "openai-chat" || value === "openai-responses" || value === "anthropic-messages";
}

function parseArgsObject(value: unknown): Record<string, unknown> {
  try {
    const parsed = typeof value === "string" ? JSON.parse(value || "{}") : (value ?? {});
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed as Record<string, unknown> : {};
  } catch { return {}; }
}

export function normalizeToolCalls(calls: unknown): AgentToolCall[] {
  if (!Array.isArray(calls)) return [];
  return calls.flatMap((call: any, index) => {
    const name = typeof call?.name === "string" ? call.name : call?.function?.name;
    if (!name) return [];
    return [{ id: String(call?.id ?? call?.call_id ?? `call_${index}`), name, args: parseArgsObject(call?.args ?? call?.arguments ?? call?.function?.arguments) }];
  });
}

export function normalizeToolResults(messages: unknown): AgentToolResult[] {
  if (!Array.isArray(messages)) return [];
  return messages.flatMap((message: any) => {
    if (message?.role === "tool" && message.tool_call_id) return [{ id: String(message.tool_call_id), result: String(message.content ?? "") }];
    if (message?.type === "function_call_output" && message.call_id) return [{ id: String(message.call_id), result: String(message.output ?? "") }];
    if (message?.type === "tool_result" && message.tool_use_id) return [{ id: String(message.tool_use_id), result: String(message.content ?? "") }];
    return [];
  });
}

function normalizedResult(message: AgentMessage, toolCalls: AgentToolCall[] = []): AgentChatResult {
  return { message, toolCalls };
}

async function readGatewayResponse(response: Response): Promise<{ stream: boolean; data: any }> {
  const contentType = response.headers.get("content-type") ?? "";
  if (!contentType.includes("text/event-stream")) return { stream: false, data: await response.json().catch(() => undefined) };
  const reader = response.body?.getReader();
  if (!reader) return { stream: true, data: [] };
  const decoder = new TextDecoder();
  let text = "";
  for (;;) {
    const { value, done } = await reader.read();
    text += decoder.decode(value, { stream: !done });
    if (done) break;
  }
  const events: any[] = [];
  let event = "";
  for (const line of text.split(/\r?\n/)) {
    if (line.startsWith("event:")) { event = line.slice(6).trim(); continue; }
    if (!line.startsWith("data:")) continue;
    const raw = line.slice(5).trim();
    if (!raw || raw === "[DONE]") continue;
    try { events.push({ ...(JSON.parse(raw) as object), ...(event ? { __event: event } : {}) }); } catch {}
    event = "";
  }
  return { stream: true, data: events };
}

function gatewayError(response: Response, body: any): never {
  const detail = typeof body?.error === "string" ? body.error : body?.error?.message ?? body?.message;
  throw new AgentError(`Your model server answered ${response.status}${detail ? `: ${String(detail).slice(0, 300)}` : ""}`, 502);
}

async function callGateway(fetchFn: typeof fetch, url: string, init: RequestInit, signal: AbortSignal, server: string): Promise<{ stream: boolean; data: any }> {
  let response: Response;
  try { response = await fetchFn(url, { ...init, signal }); }
  catch (error) {
    if (signal.aborted) throw error;
    throw new AgentError(`Your model server at ${server} did not answer`, 502);
  }
  const result = await readGatewayResponse(response);
  if (!response.ok) gatewayError(response, result.data);
  return result;
}

function chatRequestMessages(request: AgentChatRequest): AgentMessage[] {
  return request.messages.filter((message): message is AgentMessage => message.role !== "system");
}

function chatCompletionsResult(data: any, stream = false): AgentChatResult {
  if (!stream) {
    const message = data?.choices?.[0]?.message;
    if (!message) throw new AgentError("Your model server sent no answer", 502);
    return normalizedResult({ role: "assistant", content: typeof message.content === "string" ? message.content : null, tool_calls: message.tool_calls }, normalizeToolCalls(message.tool_calls));
  }
  let content = "";
  const calls = new Map<number, AgentToolCall>();
  for (const event of data as any[]) {
    const delta = event?.choices?.[0]?.delta;
    if (typeof delta?.content === "string") content += delta.content;
    for (const call of delta?.tool_calls ?? []) {
      const index = Number(call.index ?? 0);
      const current = calls.get(index) ?? { id: String(call.id ?? `call_${index}`), name: "", args: {} };
      if (call.id) current.id = String(call.id);
      if (call.function?.name) current.name += String(call.function.name);
      if (call.function?.arguments) {
        const previous = (current as AgentToolCall & { raw?: string }).raw ?? "";
        (current as AgentToolCall & { raw: string }).raw = previous + String(call.function.arguments);
        current.args = parseArgsObject((current as AgentToolCall & { raw: string }).raw);
      }
      calls.set(index, current);
    }
  }
  const toolCalls = [...calls.values()].filter((call) => call.name).map(({ id, name, args }) => ({ id, name, args }));
  return normalizedResult({ role: "assistant", content: content || null, ...(toolCalls.length ? { tool_calls: toolCalls.map((call) => ({ id: call.id, type: "function" as const, function: { name: call.name, arguments: JSON.stringify(call.args) } })) } : {}) }, toolCalls);
}

function responsesInput(request: AgentChatRequest): { instructions?: string; input: any[] } {
  const system = request.messages.find((message) => message.role === "system");
  const input: any[] = [];
  for (const message of chatRequestMessages(request)) {
    if (message.role === "tool") input.push({ type: "function_call_output", call_id: message.tool_call_id, output: message.content ?? "" });
    else if (message.role === "assistant") {
      if (message.content) input.push({ role: "assistant", content: [{ type: "output_text", text: message.content }] });
      for (const call of message.tool_calls ?? []) input.push({ type: "function_call", call_id: call.id, name: call.function.name, arguments: call.function.arguments });
    } else input.push({ role: "user", content: [{ type: "input_text", text: message.content ?? "" }] });
  }
  return { ...(system?.content ? { instructions: system.content } : {}), input };
}

function responsesResult(data: any, stream = false): AgentChatResult {
  if (!stream) return responsesOutputResult(data?.output ?? []);
  let content = "";
  const calls = new Map<string, AgentToolCall>();
  const indexes = new Map<number, string>();
  const itemIds = new Map<string, string>();
  for (const event of data as any[]) {
    const type = event?.__event ?? event?.type;
    if (type === "response.output_text.delta") content += String(event.delta ?? "");
    if (type === "response.output_item.added" && event.item?.type === "function_call") {
      const id = String(event.item.call_id ?? event.item.id ?? `call_${event.output_index ?? calls.size}`);
      calls.set(id, { id, name: String(event.item.name ?? ""), args: {} });
      if (event.item.id) itemIds.set(String(event.item.id), id);
      if (Number.isFinite(event.output_index)) indexes.set(Number(event.output_index), id);
    }
    if (type === "response.output_item.done" && event.item?.type === "function_call") {
      const id = String(event.item.call_id ?? event.item.id ?? `call_${event.output_index ?? calls.size}`);
      calls.set(id, { id, name: String(event.item.name ?? ""), args: parseArgsObject(event.item.arguments) });
      if (event.item.id) itemIds.set(String(event.item.id), id);
      if (Number.isFinite(event.output_index)) indexes.set(Number(event.output_index), id);
    }
    if (type === "response.function_call_arguments.delta") {
      const id = itemIds.get(String(event.item_id)) ?? (Number.isFinite(event.output_index) ? indexes.get(Number(event.output_index)) : undefined) ?? `call_${calls.size}`;
      const current = calls.get(id) ?? { id, name: String(event.name ?? ""), args: {} };
      const raw = ((current as AgentToolCall & { raw?: string }).raw ?? "") + String(event.delta ?? "");
      (current as AgentToolCall & { raw: string }).raw = raw;
      current.args = parseArgsObject(raw);
      calls.set(id, current);
    }
  }
  const toolCalls = [...calls.values()].filter((call) => call.name).map(({ id, name, args }) => ({ id, name, args }));
  return normalizedResult({ role: "assistant", content: content || null, ...(toolCalls.length ? { tool_calls: toolCalls.map((call) => ({ id: call.id, type: "function" as const, function: { name: call.name, arguments: JSON.stringify(call.args) } })) } : {}) }, toolCalls);
}

function responsesOutputResult(output: any[]): AgentChatResult {
  let content = "";
  const toolCalls: AgentToolCall[] = [];
  for (const item of output) {
    if (item?.type === "message") for (const part of item.content ?? []) if (part?.type === "output_text") content += String(part.text ?? "");
    if (item?.type === "function_call") toolCalls.push({ id: String(item.call_id ?? item.id), name: String(item.name ?? ""), args: parseArgsObject(item.arguments) });
  }
  return normalizedResult({ role: "assistant", content: content || null, ...(toolCalls.length ? { tool_calls: toolCalls.map((call) => ({ id: call.id, type: "function" as const, function: { name: call.name, arguments: JSON.stringify(call.args) } })) } : {}) }, toolCalls);
}

function anthropicMessages(request: AgentChatRequest): { system?: string; messages: any[] } {
  const system = request.messages.find((message) => message.role === "system");
  const messages: any[] = [];
  const append = (role: "user" | "assistant", content: any[]) => {
    const previous = messages.at(-1);
    if (previous?.role === role) previous.content.push(...content);
    else messages.push({ role, content });
  };
  for (const message of chatRequestMessages(request)) {
    if (message.role === "tool") append("user", [{ type: "tool_result", tool_use_id: message.tool_call_id, content: message.content ?? "" }]);
    else if (message.role === "assistant") append("assistant", [
      ...(message.content ? [{ type: "text", text: message.content }] : []),
      ...(message.tool_calls ?? []).map((call) => ({ type: "tool_use", id: call.id, name: call.function.name, input: parseArgsObject(call.function.arguments) })),
    ]);
    else append("user", [{ type: "text", text: message.content ?? "" }]);
  }
  return { ...(system?.content ? { system: system.content } : {}), messages };
}

function anthropicResult(data: any, stream = false): AgentChatResult {
  if (!stream) return anthropicContentResult(data?.content ?? []);
  let content = "";
  const calls = new Map<string, AgentToolCall>();
  const indexes = new Map<number, string>();
  for (const event of data as any[]) {
    const type = event?.__event ?? event?.type;
    if (type === "content_block_start" && event.content_block?.type === "tool_use") {
      const block = event.content_block;
      calls.set(String(block.id), { id: String(block.id), name: String(block.name ?? ""), args: parseArgsObject(block.input) });
      if (Number.isFinite(event.index)) indexes.set(Number(event.index), String(block.id));
    }
    if (type === "content_block_delta") {
      if (event.delta?.type === "text_delta") content += String(event.delta.text ?? "");
      if (event.delta?.type === "input_json_delta") {
        const id = indexes.get(Number(event.index)) ?? String(event.index ?? calls.keys().next().value ?? `call_${calls.size}`);
        const current = calls.get(id) ?? { id, name: "", args: {} };
        const raw = ((current as AgentToolCall & { raw?: string }).raw ?? "") + String(event.delta.partial_json ?? "");
        (current as AgentToolCall & { raw: string }).raw = raw;
        current.args = parseArgsObject(raw);
        calls.set(id, current);
      }
    }
  }
  const toolCalls = [...calls.values()].filter((call) => call.name).map(({ id, name, args }) => ({ id, name, args }));
  return normalizedResult({ role: "assistant", content: content || null, ...(toolCalls.length ? { tool_calls: toolCalls.map((call) => ({ id: call.id, type: "function" as const, function: { name: call.name, arguments: JSON.stringify(call.args) } })) } : {}) }, toolCalls);
}

function anthropicContentResult(content: any[]): AgentChatResult {
  let text = "";
  const toolCalls: AgentToolCall[] = [];
  for (const block of content) {
    if (block?.type === "text") text += String(block.text ?? "");
    if (block?.type === "tool_use") toolCalls.push({ id: String(block.id), name: String(block.name ?? ""), args: parseArgsObject(block.input) });
  }
  return normalizedResult({ role: "assistant", content: text || null, ...(toolCalls.length ? { tool_calls: toolCalls.map((call) => ({ id: call.id, type: "function" as const, function: { name: call.name, arguments: JSON.stringify(call.args) } })) } : {}) }, toolCalls);
}

type OwnModelSettings = { baseUrl: string; model: string; apiKey?: string };

export function openAiChatCompletionsChat(settings: OwnModelSettings, fetchFn: typeof fetch = fetch): AgentChat {
  const baseUrl = normalizeGatewayBaseUrl(settings.baseUrl);
  return async (request, signal) => {
    const response = await callGateway(fetchFn, `${baseUrl}/chat/completions`, {
      method: "POST", headers: { "content-type": "application/json", ...(settings.apiKey ? { authorization: `Bearer ${settings.apiKey}` } : {}) },
      body: JSON.stringify({ model: settings.model, messages: request.messages, tools: request.tools, stream: true, ...(request.maxTokens ? { max_tokens: request.maxTokens } : {}) }),
    }, signal, baseUrl);
    return chatCompletionsResult(response.data, response.stream);
  };
}

export function openAiResponsesChat(settings: OwnModelSettings, fetchFn: typeof fetch = fetch): AgentChat {
  const baseUrl = normalizeGatewayBaseUrl(settings.baseUrl);
  return async (request, signal) => {
    const converted = responsesInput(request);
    const response = await callGateway(fetchFn, `${baseUrl}/responses`, {
      method: "POST", headers: { "content-type": "application/json", ...(settings.apiKey ? { authorization: `Bearer ${settings.apiKey}` } : {}) },
      body: JSON.stringify({ model: settings.model, ...converted, tools: request.tools.map((tool) => ({ type: "function", name: tool.function.name, description: tool.function.description, parameters: tool.function.parameters })), store: false, stream: true, ...(request.maxTokens ? { max_output_tokens: request.maxTokens } : {}) }),
    }, signal, baseUrl);
    return responsesResult(response.data, response.stream);
  };
}

export function anthropicMessagesChat(settings: OwnModelSettings, fetchFn: typeof fetch = fetch): AgentChat {
  const baseUrl = normalizeGatewayBaseUrl(settings.baseUrl);
  return async (request, signal) => {
    if (!settings.apiKey) throw new AgentError("An API key is required for Anthropic Messages");
    const converted = anthropicMessages(request);
    const response = await callGateway(fetchFn, `${baseUrl}/messages`, {
      method: "POST", headers: { "content-type": "application/json", "x-api-key": settings.apiKey, "anthropic-version": "2023-06-01" },
      body: JSON.stringify({ model: settings.model, ...converted, tools: request.tools.map((tool) => ({ name: tool.function.name, description: tool.function.description, input_schema: tool.function.parameters })), max_tokens: request.maxTokens ?? 4096, stream: true }),
    }, signal, baseUrl);
    return anthropicResult(response.data, response.stream);
  };
}

/** Selects one gateway adapter; all adapters expose the same AgentChat interface. */
export function ownModelChat(
  settings: OwnModelSettings & { apiFormat?: AgentApiFormat },
  fetchFn: typeof fetch = fetch,
): AgentChat {
  if (settings.apiFormat === "openai-responses") return openAiResponsesChat(settings, fetchFn);
  if (settings.apiFormat === "anthropic-messages") return anthropicMessagesChat(settings, fetchFn);
  return openAiChatCompletionsChat(settings, fetchFn);
}

/** AliasMode credits: Cloud forwards to the agent model and charges the free allowance, then the wallet. */
export function cloudChat(call: (body: unknown, signal: AbortSignal) => Promise<any>): AgentChat {
  return async (request, signal) => {
    let body: any;
    try {
      body = await call({ messages: request.messages, tools: request.tools }, signal);
    } catch (error) {
      if (error instanceof CloudApiError && error.status === 402) throw new AgentCreditsError(error.message);
      throw error;
    }
    const message = body?.choices?.[0]?.message;
    if (!message) throw new AgentError("The AliasMode agent model sent no answer", 502);
    return { message, billedMicro: Number(body?.aliasmode?.billedMicro) || 0 };
  };
}
