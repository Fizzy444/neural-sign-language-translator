import { useState, useEffect, useRef } from "react";

const API = "http://localhost:5000";

export default function App() {
    const [label, setLabel] = useState("—");
    const [confidence, setConfidence] = useState(0);
    const [sentence, setSentence] = useState("");
    const [stable, setStable] = useState(null);
    const intervalRef = useRef(null);

    useEffect(() => {
        intervalRef.current = setInterval(async () => {
            try {
                const res = await fetch(`${API}/state`);
                const data = await res.json();
                setLabel(data.label);
                setConfidence(data.confidence);
                setSentence(data.sentence);
                setStable(data.stable);
            } catch { }
        }, 80);
        return () => clearInterval(intervalRef.current);
    }, []);

    const clearSentence = async () => {
        await fetch(`${API}/clear`, { method: "POST" });
        setSentence("");
    };

    const confColor =
        confidence > 85 ? "#4ade80" : confidence > 65 ? "#fbbf24" : "#f87171";

    return (
        <div style={{
            minHeight: "100vh", background: "#0f0f0f", color: "#fff",
            fontFamily: "'Segoe UI', sans-serif", display: "flex",
            flexDirection: "column", alignItems: "center", padding: "2rem", gap: "1.5rem"
        }}>
            <h1 style={{ margin: 0, fontSize: "1.5rem", fontWeight: 500, color: "#aaa" }}>
                Sign Language → Text
            </h1>

            <div style={{ display: "flex", gap: "1.5rem", flexWrap: "wrap", justifyContent: "center" }}>
                <div style={{ position: "relative" }}>
                    <img
                        src={`${API}/video_feed`}
                        alt="webcam"
                        style={{ borderRadius: 12, width: 640, maxWidth: "100%", display: "block" }}
                    />
                    <div style={{
                        position: "absolute", bottom: 12, left: 12, right: 12,
                        background: "rgba(0,0,0,0.65)", borderRadius: 8,
                        padding: "10px 14px", backdropFilter: "blur(4px)"
                    }}>
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                            <span style={{ fontSize: "2rem", fontWeight: 600 }}>{label}</span>
                            <span style={{ fontSize: "1rem", color: confColor, fontWeight: 500 }}>
                                {confidence}%
                            </span>
                        </div>
                        <div style={{
                            marginTop: 6, height: 4, borderRadius: 2,
                            background: "#333", overflow: "hidden"
                        }}>
                            <div style={{
                                height: "100%", width: `${confidence}%`,
                                background: confColor, transition: "width 0.1s, background 0.2s"
                            }} />
                        </div>
                    </div>
                </div>

                <div style={{
                    display: "flex", flexDirection: "column", gap: "1rem",
                    minWidth: 260, justifyContent: "flex-start"
                }}>
                    <div style={{
                        background: "#1a1a1a", borderRadius: 12, padding: "1rem",
                        border: "1px solid #2a2a2a"
                    }}>
                        <p style={{ margin: "0 0 6px", fontSize: 12, color: "#666" }}>SENTENCE</p>
                        <p style={{
                            margin: 0, fontSize: "1.25rem", minHeight: 40,
                            color: sentence ? "#fff" : "#444", wordBreak: "break-all"
                        }}>
                            {sentence || "Start signing..."}<span style={{ animation: "blink 1s infinite", color: "#888" }}>|</span>
                        </p>
                    </div>

                    <div style={{
                        background: "#1a1a1a", borderRadius: 12, padding: "1rem",
                        border: stable ? "1px solid #4ade8044" : "1px solid #2a2a2a"
                    }}>
                        <p style={{ margin: "0 0 4px", fontSize: 12, color: "#666" }}>STABLE SIGN</p>
                        <p style={{
                            margin: 0, fontSize: "1.5rem", fontWeight: 600,
                            color: stable ? "#4ade80" : "#333"
                        }}>
                            {stable || "—"}
                        </p>
                    </div>

                    <button
                        onClick={clearSentence}
                        style={{
                            padding: "10px 20px", background: "transparent", color: "#f87171",
                            border: "1px solid #f8717144", borderRadius: 8, cursor: "pointer",
                            fontSize: 14, transition: "background 0.15s"
                        }}
                        onMouseEnter={e => e.target.style.background = "#f8717111"}
                        onMouseLeave={e => e.target.style.background = "transparent"}
                    >
                        Clear sentence
                    </button>

                    <div style={{
                        background: "#1a1a1a", borderRadius: 12, padding: "1rem",
                        border: "1px solid #2a2a2a", fontSize: 13, color: "#666", lineHeight: 1.8
                    }}>
                        <strong style={{ color: "#888" }}>Auto-mode:</strong><br />
                        Hold a sign steady for ~1 second and it auto-appends.<br /><br />
                        Sign <strong style={{ color: "#ccc" }}>SPACE</strong> → add space<br />
                        Sign <strong style={{ color: "#ccc" }}>DEL</strong> → backspace
                    </div>
                </div>
            </div>

            <style>{`@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0} }`}</style>
        </div>
    );
}
