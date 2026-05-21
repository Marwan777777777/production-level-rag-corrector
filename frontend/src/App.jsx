import { useState, useRef, useEffect } from "react";

function ThinkingStep({ event, data }) {
  const icons = {
    thinking: "🧠",
    retrieving: "🔍",
    relevance_check: "⚖️",
    hallucination_check: "🔬",
    refining: "🔄",
    safety_check: "🛡️",
    generation_start: "✍️",
    hyde_triggered: "💡",
  };

  const labels = {
    thinking: "Analyzing intent",
    retrieving: data?.engine === "hyde" ? "HyDE retrieval" : "Searching knowledge base",
    relevance_check: `Relevance check — ${data?.passed ?? 0}/${data?.total_chunks_evaluated ?? 0} chunks passed`,
    hallucination_check: data?.status === "complete"
      ? `Verification complete — ${Math.round((data?.confidence ?? 0) * 100)}% confidence`
      : "Verifying against sources",
    refining: `Refining query (attempt ${data?.attempt ?? 1})`,
    safety_check: `Safety check — ${data?.reason ?? "flagged"}`,
    generation_start: "Generating answer",
    hyde_triggered: "Low confidence — triggering HyDE",
  };

  return (
    <div className="flex items-center gap-2 py-1 text-sm text-gray-400">
      <span>{icons[event] ?? "•"}</span>
      <span>{labels[event] ?? event}</span>
    </div>
  );
}

function ConfidenceBadge({ score, level, warning }) {
  const colors = {
    high: "bg-emerald-500/20 text-emerald-400 border-emerald-500/30",
    medium: "bg-yellow-500/20 text-yellow-400 border-yellow-500/30",
    low: "bg-red-500/20 text-red-400 border-red-500/30",
    critical: "bg-red-900/30 text-red-400 border-red-500/30",
  };

  return (
    <div className="flex items-center gap-2 mt-2">
      <span className={`text-xs px-2 py-0.5 rounded-full border ${colors[level] ?? colors.low}`}>
        {Math.round(score * 100)}% confidence · {level}
      </span>
      {warning && <span className="text-xs text-yellow-500">⚠️ {warning}</span>}
    </div>
  );
}

function Sources({ sources }) {
  if (!sources || sources.length === 0) return null;
  return (
    <div className="mt-3 pt-3 border-t border-white/10">
      <p className="text-xs text-gray-500 mb-2">Sources</p>
      <div className="flex flex-wrap gap-2">
        {sources.map((s, i) => (
          <span
            key={i}
            className="text-xs bg-white/5 border border-white/10 rounded px-2 py-1 text-gray-400"
            title={s.source}
          >
            [{s.index}] {s.source?.split("/").pop() ?? s.source}
          </span>
        ))}
      </div>
    </div>
  );
}

function Message({ msg }) {
  const [thoughtsOpen, setThoughtsOpen] = useState(false);

  if (msg.role === "user") {
    return (
      <div className="flex justify-end mb-6">
        <div className="max-w-[70%] bg-indigo-600 text-white rounded-2xl rounded-tr-sm px-4 py-3 text-sm leading-relaxed">
          {msg.content}
        </div>
      </div>
    );
  }

  return (
    <div className="flex justify-start mb-6">
      <div className="max-w-[80%]">
        {msg.thoughts && msg.thoughts.length > 0 && (
          <div className="mb-2">
            <button
              onClick={() => setThoughtsOpen(!thoughtsOpen)}
              className="flex items-center gap-1 text-xs text-gray-500 hover:text-gray-300 transition-colors"
            >
              <span>{thoughtsOpen ? "▼" : "▶"}</span>
              <span>Thought process ({msg.thoughts.length} steps)</span>
            </button>
            {thoughtsOpen && (
              <div className="mt-1 pl-3 border-l border-white/10">
                {msg.thoughts.map((t, i) => (
                  <ThinkingStep key={i} event={t.event} data={t.data} />
                ))}
              </div>
            )}
          </div>
        )}

        <div className="bg-[#1e1e2e] border border-white/10 rounded-2xl rounded-tl-sm px-4 py-3 text-sm leading-relaxed text-gray-100 whitespace-pre-wrap">
          {msg.content || <span className="animate-pulse text-gray-500">●●●</span>}

          {msg.confidence && (
            <ConfidenceBadge
              score={msg.confidence.score}
              level={msg.confidence.level}
              warning={msg.confidence.warning}
            />
          )}

          {msg.sources && <Sources sources={msg.sources} />}
        </div>
      </div>
    </div>
  );
}

function Sidebar({ conversations, activeId, onSelect, onNew }) {
  return (
    <div className="w-64 bg-[#0f0f17] border-r border-white/10 flex flex-col h-full">
      <div className="p-4 border-b border-white/10">
        <button
          onClick={onNew}
          className="w-full bg-indigo-600 hover:bg-indigo-500 text-white text-sm rounded-lg px-4 py-2 transition-colors flex items-center justify-center gap-2"
        >
          <span>+</span> New Chat
        </button>
      </div>
      <div className="flex-1 overflow-y-auto p-2">
        {conversations.map((conv) => (
          <button
            key={conv.id}
            onClick={() => onSelect(conv.id)}
            className={`w-full text-left px-3 py-2 rounded-lg text-sm mb-1 truncate transition-colors ${
              conv.id === activeId
                ? "bg-white/10 text-white"
                : "text-gray-400 hover:bg-white/5 hover:text-gray-200"
            }`}
          >
            {conv.title || "New conversation"}
          </button>
        ))}
      </div>
      <div className="p-4 border-t border-white/10">
        <p className="text-xs text-gray-600 text-center">RAG Corrector</p>
      </div>
    </div>
  );
}

export default function App() {
  const [conversations, setConversations] = useState([
    { id: "1", title: "New conversation", messages: [] },
  ]);
  const [activeId, setActiveId] = useState("1");
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);

  const bottomRef = useRef(null);
  const activeConv = conversations.find((c) => c.id === activeId);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeConv?.messages]);

  function updateConv(id, updater) {
    setConversations((prev) =>
      prev.map((c) => (c.id === id ? { ...c, ...updater(c) } : c))
    );
  }

  function newChat() {
    const id = Date.now().toString();
    setConversations((prev) => [
      ...prev,
      { id, title: "New conversation", messages: [] },
    ]);
    setActiveId(id);
  }

  async function sendMessage() {
    if (!input.trim() || loading) return;

    const question = input.trim();
    setInput("");
    setLoading(true);

    const userMsg = { role: "user", content: question, id: Date.now() };
    updateConv(activeId, (c) => ({
      messages: [...c.messages, userMsg],
      title: c.messages.length === 0 ? question.slice(0, 40) : c.title,
    }));

    const assistantMsgId = Date.now() + 1;
    const assistantMsg = {
      role: "assistant",
      content: "",
      thoughts: [],
      sources: null,
      confidence: null,
      id: assistantMsgId,
    };

    updateConv(activeId, (c) => ({
      messages: [...c.messages, assistantMsg],
    }));

    try {
      const response = await fetch(`/api/v1/query`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-API-Key": "marwan-secret-123",
        },
        body: JSON.stringify({
          query: question,
          collection_name: "rag-corrector",
        }),
      });

      if (!response.ok) throw new Error("Server error");

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";

        for (const line of lines) {
          if (!line.startsWith("data:")) continue;

          const jsonStr = line.replace(/^data:\s*/, "").trim();
          if (!jsonStr) continue;

          try {
            const event = JSON.parse(jsonStr);
            handleSSEEvent(event, assistantMsgId);
          } catch (e) {
            console.error("SSE Parse Error:", e);
          }
        }
      }
    } catch (err) {
      updateConv(activeId, (c) => ({
        messages: c.messages.map((m) =>
          m.id === assistantMsgId
            ? { ...m, content: "Error connecting to the server. Is the backend running?" }
            : m
        ),
      }));
    } finally {
      setLoading(false);
    }
  }

  function handleSSEEvent(rawEvent, msgId) {
    const eventType = rawEvent.event || rawEvent.type;
    const eventData = rawEvent.data || rawEvent;

    const thoughtEvents = [
      "thinking", "retrieving", "relevance_check",
      "hallucination_check", "refining", "safety_check",
      "generation_start", "hyde_triggered",
    ];

    if (thoughtEvents.includes(eventType)) {
      updateConv(activeId, (c) => ({
        messages: c.messages.map((m) =>
          m.id === msgId
            ? {
                ...m,
                thoughts: [...(m.thoughts ?? []), { event: eventType, data: eventData }],
              }
            : m
        ),
      }));
    } else if (eventType === "final_answer" && eventData?.delta) {
      updateConv(activeId, (c) => ({
        messages: c.messages.map((m) =>
          m.id === msgId
            ? { ...m, content: (m.content ?? "") + eventData.delta }
            : m
        ),
      }));
    } else if (eventType === "sources") {
      updateConv(activeId, (c) => ({
        messages: c.messages.map((m) =>
          m.id === msgId ? { ...m, sources: eventData } : m
        ),
      }));
    } else if (eventType === "confidence_score") {
      updateConv(activeId, (c) => ({
        messages: c.messages.map((m) =>
          m.id === msgId ? { ...m, confidence: eventData } : m
        ),
      }));
    } else if (eventType === "error") {
      updateConv(activeId, (c) => ({
        messages: c.messages.map((m) =>
          m.id === msgId
            ? { ...m, content: `Error: ${eventData?.message ?? "Something went wrong"}` }
            : m
        ),
      }));
    }
  }

  function handleKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  }

  return (
    <div className="flex h-screen bg-[#13131f] text-white font-sans">
      <Sidebar
        conversations={conversations}
        activeId={activeId}
        onSelect={setActiveId}
        onNew={newChat}
      />

      <div className="flex-1 flex flex-col">
        <div className="px-6 py-4 border-b border-white/10 flex items-center gap-3">
          <div className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
          <span className="text-sm text-gray-400">RAG Corrector — Llama 3.1 8B</span>
        </div>

        <div className="flex-1 overflow-y-auto px-6 py-6">
          {activeConv?.messages.length === 0 && (
            <div className="h-full flex flex-col items-center justify-center text-center">
              <div className="text-4xl mb-4">🔍</div>
              <h2 className="text-xl font-semibold text-white mb-2">RAG Corrector</h2>
              <p className="text-gray-500 text-sm max-w-sm">
                Ask anything about your ingested documents. The system will retrieve, verify, and correct its answers automatically.
              </p>
            </div>
          )}

          {activeConv?.messages.map((msg) => (
            <Message key={msg.id} msg={msg} />
          ))}
          <div ref={bottomRef} />
        </div>

        <div className="px-6 py-4 border-t border-white/10">
          <div className="flex items-end gap-3 bg-[#1e1e2e] border border-white/10 rounded-2xl px-4 py-3">
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Ask a question about your documents..."
              rows={1}
              className="flex-1 bg-transparent text-sm text-white placeholder-gray-600 resize-none outline-none max-h-40 overflow-y-auto"
              style={{ lineHeight: "1.5" }}
            />
            <button
              onClick={sendMessage}
              disabled={loading || !input.trim()}
              className="bg-indigo-600 hover:bg-indigo-500 disabled:opacity-30 disabled:cursor-not-allowed text-white rounded-xl px-4 py-2 text-sm transition-colors flex-shrink-0"
            >
              {loading ? "..." : "Send"}
            </button>
          </div>
          <p className="text-xs text-gray-700 text-center mt-2">
            Press Enter to send · Shift+Enter for new line
          </p>
        </div>
      </div>
    </div>
  );
}