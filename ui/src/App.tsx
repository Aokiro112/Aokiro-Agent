import React, { useEffect, useRef, useState } from "react";
import { AgentVisualState, OpenAIDotsCanvas } from "./components/OpenAIDotsCanvas";

declare global {
  interface Window {
    aokiroShell?: {
      getBridgeUrl: () => Promise<string>;
      setExpanded: (expanded: boolean) => Promise<void>;
      moveBy: (dx: number, dy: number) => Promise<void>;
      resetPosition: () => Promise<void>;
    };
  }
}

export function App(): React.ReactElement {
  const [bridgeUrl, setBridgeUrl] = useState("http://127.0.0.1:8766");
  const [state, setState] = useState<AgentVisualState>("idle");
  const [muted, setMuted] = useState(false);
  const [rms, setRms] = useState(0);
  const [bands, setBands] = useState<number[]>([0, 0, 0, 0]);
  const [hovered, setHovered] = useState(false);
  const [showTextBox, setShowTextBox] = useState(false);
  const [activeTool, setActiveTool] = useState("");
  const [inputText, setInputText] = useState("");

  const dragRef = useRef<{ active: boolean; moved: boolean; lastX: number; lastY: number }>({
    active: false,
    moved: false,
    lastX: 0,
    lastY: 0,
  });

  useEffect(() => {
    void window.aokiroShell?.setExpanded(showTextBox || Boolean(activeTool));
  }, [showTextBox, activeTool]);

  useEffect(() => {
    let disposed = false;
    let ws: WebSocket | null = null;
    let retryTimer: number | null = null;

    const init = async () => {
      const url = (await window.aokiroShell?.getBridgeUrl()) || "http://127.0.0.1:8766";
      if (disposed) return;
      setBridgeUrl(url);

      const connect = () => {
        if (disposed) return;
        const wsUrl = url.replace(/^http/, "ws") + "/ws";
        ws = new WebSocket(wsUrl);
        ws.onmessage = (ev) => {
          try {
            const msg = JSON.parse(ev.data);
            if (msg.state) setState(msg.state as AgentVisualState);
            if (typeof msg.muted === "boolean") setMuted(msg.muted);

            if (msg.type === "audio_level") {
              setRms(msg.payload?.rms ?? 0);
              setBands(msg.payload?.bands ?? [0, 0, 0, 0]);
            } else if (msg.type === "tool_start") {
              setActiveTool(msg.payload?.tool || "tool");
            } else if (msg.type === "tool_finish") {
              setActiveTool("");
            } else if (msg.type === "state") {
              if (msg.payload?.state !== "tool_use") {
                setActiveTool("");
              }
              if (msg.payload?.state === "idle") {
                setRms(0);
                setBands([0, 0, 0, 0]);
              }
            } else if (msg.type === "snapshot") {
              setActiveTool(msg.payload?.active_tool || "");
            }
          } catch {
            // Ignore malformed WS frames
          }
        };
        ws.onclose = () => {
          if (!disposed) {
            retryTimer = window.setTimeout(connect, 1500);
          }
        };
        ws.onerror = () => ws?.close();
      };

      connect();
    };

    void init();
    return () => {
      disposed = true;
      if (retryTimer) window.clearTimeout(retryTimer);
      ws?.close();
    };
  }, []);

  const handleDotsClick = async () => {
    if (dragRef.current.moved) return;
    if (state === "speaking" || state === "thinking" || state === "tool_use") {
      await fetch(`${bridgeUrl}/stop`, { method: "POST" }).catch(() => {});
    } else {
      await fetch(`${bridgeUrl}/trigger`, { method: "POST" }).catch(() => {});
    }
  };

  const handleMute = async (e: React.MouseEvent) => {
    e.stopPropagation();
    await fetch(`${bridgeUrl}/mute`, { method: "POST" }).catch(() => {});
  };

  const handleStop = async (e: React.MouseEvent) => {
    e.stopPropagation();
    await fetch(`${bridgeUrl}/stop`, { method: "POST" }).catch(() => {});
  };

  const handleSendText = async (e: React.FormEvent) => {
    e.preventDefault();
    const text = inputText.trim();
    if (!text) return;
    setInputText("");
    setShowTextBox(false);
    await fetch(`${bridgeUrl}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    }).catch(() => {});
  };

  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest("button, input")) return;
    dragRef.current = { active: true, moved: false, lastX: e.screenX, lastY: e.screenY };
  };

  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragRef.current.active) return;
    const dx = e.screenX - dragRef.current.lastX;
    const dy = e.screenY - dragRef.current.lastY;
    if (Math.abs(dx) > 2 || Math.abs(dy) > 2) {
      dragRef.current.moved = true;
      dragRef.current.lastX = e.screenX;
      dragRef.current.lastY = e.screenY;
      void window.aokiroShell?.moveBy(dx, dy);
    }
  };

  const onPointerUp = () => {
    dragRef.current.active = false;
    window.setTimeout(() => {
      dragRef.current.moved = false;
    }, 50);
  };

  const isExpanded = showTextBox || Boolean(activeTool);

  return (
    <div
      className={`shell ${isExpanded ? "expanded" : "compact"}`}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onDoubleClick={() => void window.aokiroShell?.resetPosition()}
    >
      <div className="pill" onClick={() => void handleDotsClick()} title="Click to talk / interrupt (drag to move, double-click to re-center)">
        {hovered && (
          <button
            className={`mini-btn left ${muted ? "is-muted" : ""}`}
            onClick={(e) => void handleMute(e)}
            title={muted ? "Unmute mic" : "Mute mic"}
          >
            {muted ? "✕" : "●"}
          </button>
        )}

        <OpenAIDotsCanvas state={state} muted={muted} rms={rms} bands={bands} />

        {hovered && (
          <button
            className="mini-btn right"
            onClick={(e) => {
              e.stopPropagation();
              if (state === "speaking" || state === "thinking" || state === "tool_use") {
                void handleStop(e);
              } else {
                setShowTextBox((v) => !v);
              }
            }}
            title={state === "speaking" ? "Stop" : "Type command"}
          >
            {state === "speaking" || state === "thinking" ? "■" : "⌘"}
          </button>
        )}
      </div>

      {activeTool && !showTextBox && (
        <div className="tool-chip">{activeTool}</div>
      )}

      {showTextBox && (
        <form className="chat-row" onSubmit={(e) => void handleSendText(e)}>
          <input
            type="text"
            autoFocus
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
            placeholder="Ask Aokiro..."
            onKeyDown={(e) => {
              if (e.key === "Escape") setShowTextBox(false);
            }}
          />
        </form>
      )}
    </div>
  );
}
