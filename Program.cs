//Program.cs(disk - backed chat history + thread resume)

// Program.cs
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Azure.AI.OpenAI;
using Azure.Identity;
using Microsoft.Agents.AI;
using Microsoft.Extensions.AI;
using OpenAI;

namespace PersistentChatHistoryDemo
{
    internal class Program
    {
        // Where we persist both: thread state and chat history files
        private static readonly string AppDataDir =
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "PersistentChatHistoryDemo");

        private static readonly string ThreadStatePath = Path.Combine(AppDataDir, "thread_state.json");

        private static async Task Main()
        {
            Directory.CreateDirectory(AppDataDir);

            // Create agent using our custom disk-backed ChatMessageStore
            AIAgent agent = new AzureOpenAIClient(
                    new Uri("https://myaiserviceluiscoco.openai.azure.com"),
                    new AzureCliCredential())
                .GetChatClient("gpt-4o-mini")
                .CreateAIAgent(new ChatClientAgentOptions
                {
                    Name = "Joker",
                    Instructions = "You are good at telling short, friendly jokes.",
                    ChatMessageStoreFactory = ctx =>
                        new FileChatMessageStore(AppDataDir, ctx.SerializedState, ctx.JsonSerializerOptions)
                });

            AgentThread thread;

            if (File.Exists(ThreadStatePath))
            {
                // Resume previous conversation
                Console.WriteLine("Resuming previous conversation...\n");
                var loadedJson = await File.ReadAllTextAsync(ThreadStatePath);
                var reloaded = JsonSerializer.Deserialize<JsonElement>(loadedJson)!;
                thread = agent.DeserializeThread(reloaded);
            }
            else
            {
                // Start a new conversation
                Console.WriteLine("Starting new conversation...\n");
                thread = agent.GetNewThread();
            }

            // Use the agent: messages are persisted by FileChatMessageStore
            Console.WriteLine(await agent.RunAsync("Tell me a very short pirate joke.", thread));
            Console.WriteLine(await agent.RunAsync("Now rephrase it as a haiku.", thread));

            // Persist the thread state so we can resume next run
            var serializedThread = thread.Serialize();
            var serializedJson = JsonSerializer.Serialize(serializedThread, JsonSerializerOptions.Web);
            await File.WriteAllTextAsync(ThreadStatePath, serializedJson);
            Console.WriteLine($"\nSaved thread state to: {ThreadStatePath}");
        }
    }

    /// <summary>
    /// Disk-backed ChatMessageStore: stores each thread's messages in a JSONL file.
    /// </summary>
    internal sealed class FileChatMessageStore : ChatMessageStore
    {
        private readonly string _rootDir;
        public string? ThreadDbKey { get; private set; }

        public FileChatMessageStore(
            string rootDirectory,
            JsonElement serializedStoreState,
            JsonSerializerOptions? jsonSerializerOptions = null)
        {
            _rootDir = rootDirectory ?? throw new ArgumentNullException(nameof(rootDirectory));
            Directory.CreateDirectory(_rootDir);

            if (serializedStoreState.ValueKind == JsonValueKind.String)
            {
                ThreadDbKey = serializedStoreState.Deserialize<string>(jsonSerializerOptions);
            }
        }

        // Persist minimal state so the same per-thread file is reused on resume
        public override JsonElement Serialize(JsonSerializerOptions? jsonSerializerOptions = null) =>
            JsonSerializer.SerializeToElement(ThreadDbKey, jsonSerializerOptions);

        public override async Task AddMessagesAsync(
            IEnumerable<ChatMessage> messages,
            CancellationToken cancellationToken)
        {
            ThreadDbKey ??= Guid.NewGuid().ToString("N");

            var filePath = GetThreadFilePath(ThreadDbKey);
            Directory.CreateDirectory(Path.GetDirectoryName(filePath)!);

            // Append JSON lines: { timestamp, serializedMessage }
            using var stream = new FileStream(filePath, FileMode.Append, FileAccess.Write, FileShare.Read);
            await using var writer = new StreamWriter(stream);

            foreach (var msg in messages)
            {
                cancellationToken.ThrowIfCancellationRequested();

                var record = new ChatRecord
                {
                    Timestamp = DateTimeOffset.UtcNow,
                    SerializedMessage = JsonSerializer.Serialize(msg)
                };
                string line = JsonSerializer.Serialize(record);
                await writer.WriteLineAsync(line);
            }
        }

        public override async Task<IEnumerable<ChatMessage>> GetMessagesAsync(
            CancellationToken cancellationToken)
        {
            // If we don't yet have a thread key or file, return empty history
            if (string.IsNullOrEmpty(ThreadDbKey))
                return Array.Empty<ChatMessage>();

            var filePath = GetThreadFilePath(ThreadDbKey);
            if (!File.Exists(filePath))
                return Array.Empty<ChatMessage>();

            var records = new List<ChatRecord>();

            // Read all JSONL lines
            using (var stream = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
            using (var reader = new StreamReader(stream))
            {
                string? line;
                while ((line = await reader.ReadLineAsync()) is not null)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    if (string.IsNullOrWhiteSpace(line)) continue;

                    try
                    {
                        var rec = JsonSerializer.Deserialize<ChatRecord>(line);
                        if (rec is not null) records.Add(rec);
                    }
                    catch
                    {
                        // Corrupt line? Skip it to keep things robust.
                    }
                }
            }

            // IMPORTANT: return in ascending chronological order (oldest first)
            var ordered = records
                .OrderBy(r => r.Timestamp)
                .ToList();

            // Optional: trim to model limits (e.g., last 100 messages)
            const int maxMessages = 100;
            if (ordered.Count > maxMessages)
                ordered = ordered.Skip(ordered.Count - maxMessages).ToList();

            // Deserialize stored ChatMessage payloads
            var messages = new List<ChatMessage>(ordered.Count);
            foreach (var rec in ordered)
            {
                var msg = JsonSerializer.Deserialize<ChatMessage>(rec.SerializedMessage)!;
                messages.Add(msg);
            }

            return messages;
        }

        private string GetThreadFilePath(string threadKey)
        {
            var threadDir = Path.Combine(_rootDir, "threads");
            Directory.CreateDirectory(threadDir);
            // One file per thread
            return Path.Combine(threadDir, $"{threadKey}.jsonl");
        }

        // Simple on-disk record format
        private sealed class ChatRecord
        {
            public DateTimeOffset Timestamp { get; set; }
            public string? SerializedMessage { get; set; }
        }
    }
}
